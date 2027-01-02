"""Train the direction of the executed opening leg on the existing dispatch policy.

Build minimal pairs only from attested clauses and approved training poses.
There is no label for the destination, number of decisions or stop distance
of a short clause. The target is a set of physical first actions.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
import random
import re

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from cognitive_vln.map_policy.rollout import Start
from goal_route_grpo import exact_credit
from keypoint_grpo import point_logits
from keypoint_plan import destination_choice

LOOKAHEAD = 1.75
OPENING = re.compile(
    r"^(?:turn(?: to (?:the|your))?|go|walk(?: to (?:the|your))?|take a|make a) "
    r"(left|right)\b(?: and (?:go|walk|move)(?: (?:straight|forward|ahead))?)?"
)


def opening(text):
    match = OPENING.match(" ".join(re.findall("[a-z]+", text.lower())))
    if match:
        return match[0].replace(match[1], "{}"), -1 if match[1] == "left" else 1


def branch_sides(index, start, rotation):
    """Classify the executed path to every graph column in the original body frame.

    Follow predecessors to the edge straddling LOOKAHEAD. Pointer doubling
    avoids traversing a long path once per goal. Unreachable points, STOP
    and nearly longitudinal or vertical displacements have label zero.
    """
    dist, _, parent = index.tree(start)
    origin = index.column[start]
    valid = np.isfinite(dist) & (dist > 0)
    cols = np.arange(len(dist))
    pred = np.where(valid, parent, origin)
    end = np.where(valid, cols, origin)
    jump = np.where(dist[pred] >= LOOKAHEAD, pred, cols)
    for _ in range(len(dist).bit_length()):
        advanced = jump[end]
        if np.array_equal(advanced, end):
            break
        end = advanced
        jump = jump[jump]
    prev = pred[end]
    xyz = index.graph.xyz
    a, b = xyz[index.rows[prev]], xyz[index.rows[end]]
    t = np.clip((LOOKAHEAD-dist[prev]) / np.maximum(dist[end]-dist[prev], 1.e-8), 0, 1)
    delta = a + t[:, None]*(b-a) - xyz[start]
    local = delta @ Rotation.from_quat(rotation).as_matrix()
    norm = np.hypot(local[:, 0], local[:, 2])
    side = np.where(valid & (norm >= .7) & (abs(local[:, 0]) > .5*norm),
                    np.sign(local[:, 0]), 0).astype(np.int8)
    near = side[(dist >= LOOKAHEAD) & (dist < 4)]
    return side, bool((near < 0).any() and (near > 0).any())


@dataclass
class Case:
    eid: str
    start: int
    rotation: tuple
    text: str
    target: int
    sides: np.ndarray
    kind: str
    terminal_sites: tuple = ()


def training_rows(maps, samples, seed):
    """One pair per distinct real pose, plus its reverse heading if new.

    Keep authentic full commands when their first demonstrated keypoint
    and at least one valid direct stop both support the stated side.
    """
    poses = defaultdict(list)
    sources = defaultdict(dict)
    for eid, (sc, row) in samples.items():
        pose = (sc, row["route"][0], tuple(row["rotation"]))
        poses[pose].append(eid)
        cue = opening(row["text"])
        if cue:
            sources[cue[0]].setdefault(cue[1], eid)
    forms = sorted(s for s, refs in sources.items() if len(refs) == 2)
    if not forms:
        raise ValueError("Missing attested left and right commands in training")
    rng = random.Random(seed)
    rows, totals = defaultdict(list), Counter()
    orientations = set()

    def key(sc, start, quat):
        axis = Rotation.from_quat(quat).as_matrix()[:, 0]
        return sc, start, tuple(np.round(axis, 6))

    actual = {key(*p) for p in poses}
    for (sc, start, rot), ids in poses.items():
        index = maps[sc].index
        sides, both = branch_sides(index, start, rot)
        if not both:
            continue
        totals["two_sides"] += 1
        eid = ids[0]
        reverse = tuple((Rotation.from_quat(rot)*Rotation.from_quat([0, 1, 0, 0])).as_quat())
        form = rng.choice(forms)
        for heading, mask, kind in ((rot, sides, "paired"), (reverse, -sides, "reversed")):
            pose = key(sc, start, heading)
            if pose in orientations or (kind == "reversed" and pose in actual):
                continue
            orientations.add(pose)
            for sign, word in ((-1, "left"), (1, "right")):
                text = form.format(word).capitalize() + "."
                rows[eid].append(Case(eid, start, heading, text, sign, mask, kind))
                totals[kind] += 1
        for i in ids:
            row = samples[i][1]
            cue = opening(row["text"])
            if not cue:
                continue
            target = cue[1]
            totals["explicit"] += 1
            first = row["labels"][0]
            if sides[first] != target or index.tree(start)[0][first] < LOOKAHEAD:
                totals["unverified"] += 1
                continue
            if not any(sides[index.column[u]] == target for u in row["stops"]):
                totals["conflicting_direct"] += 1
                continue
            stops = tuple(int(index.column[u]) for u in row["stops"])
            rows[i].append(Case(i, start, rot, row["text"], target, sides, "full", stops))
            totals["full"] += 1
    if not totals["paired"]:
        raise ValueError("No training pose with two reachable branches")
    return dict(rows), dict(poses=len(poses), counts=dict(totals),
                            clauses={s: sources[s] for s in forms})


def first_action(model, state, nearby):
    """Differentiate the deployed first dispatch with the discrete horizon fixed."""
    if model.training:
        raise ValueError("Use the deployment policy for opening actions")
    owner = torch.arange(len(state.here), device=state.here.device)
    d = model.decision(state, owner, owner.new_empty((len(owner), 0)), torch.zeros_like(owner))
    length = d.lengths.detach().argmax(1) + 1
    terminal = length == 1
    group = owner[~terminal]
    scores = point_logits(d.goal, terminal, nearby)
    chosen = destination_choice(d.goal.detach(), nearby)
    if len(group):
        horizon = length[group]
        draft = group.new_full((len(group), int(horizon.max())), -1)
        move = model.navigation(state, draft, horizon, group, keys=state.keys[group],
                                conditioned_task=d.task[group], goal=d.goal[group], output_slot=0)[:, 0]
        move = move.float().masked_fill(~d.possible()[group], -torch.inf)
        scores = scores.index_copy(0, group, move)
        chosen[group] = move.detach().argmax(-1)
    return scores, chosen, length


def action_loss(scores, valid, draws):
    """Exact binary GRPO plus set supervision, even if both prompts split mass equally."""
    logits = scores.float()
    valid = valid & logits.isfinite()
    log_hit = logits.masked_fill(~valid, -torch.inf).logsumexp(1) - logits.logsumexp(1)
    prob = log_hit.exp()
    miss = (1.-prob.detach()).clamp(0., 1.)
    gain = exact_credit(prob.detach(), miss, draws)
    return -gain*prob - log_hit, prob.detach()


def paired_preference(logits, target):
    """Compare the two instructions at the very same candidate.

    Rows are adjacent [left, right] pairs. 'target' is the mask of all
    correct actions for each row. Points matching neither cue abstain.
    Normalize each side separately so richer branches get no larger vote.
    """
    legal = logits.isfinite().view(-1, 2, logits.size(1)).all(1)
    pair = logits.float().reshape(-1, 2, logits.size(1))
    pair = pair.masked_fill(~legal[:, None], -torch.inf).log_softmax(-1)
    left, right = pair.masked_fill(~legal[:, None], 0.).unbind(1)
    odds = torch.stack((left-right, right-left), 1)
    use = target.view_as(pair) & legal[:, None]
    return (torch.nn.functional.softplus(-odds)*use).sum(-1).flatten() / use.sum(-1).flatten()


def winning_action(scores, valid):
    """The path with the largest deployed score must actually depart to the correct side."""
    x = scores.float()
    good = x.masked_fill(~valid, -torch.inf).amax(1)
    wrong = x.masked_fill(valid, -torch.inf).amax(1)
    return torch.nn.functional.softplus(wrong-good)


def direction_objective(scores, raw, rows, valid, draws):
    """Only the two variants of a clause compare point preferences across prompts."""
    likelihood, prob = action_loss(scores, valid, draws)
    positions = [i for i, r in enumerate(rows) if r.kind != "full"]
    loss = winning_action(scores, valid) + .25*likelihood
    if positions:
        for a, b in zip(positions[::2], positions[1::2], strict=True):
            x, y = rows[a], rows[b]
            if (x.eid != y.eid or x.kind != y.kind or x.start != y.start or x.rotation != y.rotation
                    or (x.target, y.target) != (-1, 1) or x.text.replace("left", "right") != y.text):
                raise ValueError("Unmatched direction pair")
        index = scores.new_tensor(positions, dtype=torch.long)
        preference = paired_preference(raw[index], valid[index])
        loss = loss.index_add(0, index, preference)
    return loss, prob


def action_targets(rows, valid, length):
    """For a complete instruction a direct move must also end at a valid stop."""
    allowed = torch.ones_like(valid)
    for i, row in enumerate(rows):
        if row.kind == "full":
            if not row.terminal_sites:
                raise ValueError("Full command has no precise stop")
            allowed[i] = False
            allowed[i, list(row.terminal_sites)] = True
    return valid & ((length > 1)[:, None] | allowed)


def read_directions(model, tokenizer, encoded, rows, register, nearby, draws):
    memory = encoded.memory
    device = memory.xyz.device
    entries = [(f"opening-{i}", r.text) for i, r in enumerate(rows)]
    register(model, tokenizer, memory.scene, entries)
    starts = [Start(i, r.start, list(r.rotation), model.bank.rows[memory.scene, i][0][0])
              for (i, _), r in zip(entries, rows, strict=True)]
    sides = torch.as_tensor(np.stack([r.sides for r in rows]), device=device)
    target = torch.tensor([r.target for r in rows], device=device)
    valid = sides == target[:, None]
    with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.bfloat16):
        state = model(encoded, starts)
        scores, chosen, length = first_action(model, state, nearby)
    valid = action_targets(rows, valid, length)
    loss, prob = direction_objective(scores, state.destination, rows, valid, draws)
    return loss, prob, scores, chosen, length, valid, sides


class DirectionTasks:
    """Add paired first actions without reducing the human or auxiliary rosters."""

    def __init__(self, maps, samples, seed):
        self.rows, self.manifest = training_rows(maps, samples, seed)
        self.totals = {}
        self.pending = set(self.rows)

    def stats(self, final=False):
        if final and self.pending:
            raise ValueError("Missing directional examples")
        summary = {}
        for kind, t in self.totals.items():
            n, direct, correct, mass, both = t.tolist()
            if final and n != self.manifest["counts"][kind]:
                raise ValueError("Direction count mismatch")
            summary[kind] = dict(n=int(n), direct=int(direct), correct=int(correct),
                                 mean_mass=mass/n, both=int(both))
        return summary

    def backward(self, model, tokenizer, memory, ids, register, encode, policy, *, audit):
        batch = []
        for i in ids:
            if i in self.rows:
                self.pending.remove(i)
                batch.extend(self.rows[i])
        if not batch:
            return []
        was_training = model.training
        model.eval()
        device = memory.xyz.device
        proofs = []
        width = max(4, 48000 // len(memory.xyz))
        try:
            nearby = policy._nearby(memory, device, model.radius)
            pos = 0
            while pos < len(batch):
                end = min(pos + width, len(batch))
                if end < len(batch) and batch[end].kind != "full" and batch[end].target == 1:
                    end -= 1  # never split the left and right variants
                rows = batch[pos:end]
                pos = end
                encoded = encode(model, memory)
                loss, prob, scores, chosen, length, valid, sides = read_directions(
                    model, tokenizer, encoded, rows, register, nearby, policy.draws)
                if audit:
                    scores.retain_grad()
                (.25 * loss.sum() / max(len(batch), len(ids))).backward()
                ok = valid.gather(1, chosen[:, None]).flatten()
                for name in {r.kind for r in rows}:
                    ix = [i for i, r in enumerate(rows) if r.kind == name]
                    pair = ok[ix].view(-1, 2).all(1).sum() if name != "full" else ok.new_zeros(())
                    stats = torch.stack([ok.new_tensor(len(ix), dtype=torch.long),
                                         (length[ix] == 1).sum(), ok[ix].sum(), prob[ix].sum(), pair])
                    self.totals[name] = self.totals.get(name, 0) + stats
                if audit:
                    g = scores.grad.masked_fill(~valid, 0.).sum(1)
                    if not g.isfinite().all() or (g > 1.e-6).any():
                        raise ValueError("Gradient away from a verified side")
                    for i, r in enumerate(rows):
                        proofs.append(dict(id=r.eid, text=r.text, kind=r.kind, rotation=r.rotation,
                                           start=r.start, target=r.target, length=int(length[i]),
                                           chosen=int(memory.index.rows[int(chosen[i])]),
                                           side=int(sides[i, chosen[i]]), valid=int(valid[i].sum()),
                                           p=float(prob[i]), gradient=float(g[i])))
                del encoded, loss, scores
            return proofs
        finally:
            model.bank.rows.clear()
            model.train(was_training)
            model.lower.eval()

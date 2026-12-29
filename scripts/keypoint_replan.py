"""One learned rejection before departure, followed by goal-conditioned masked planning."""

from collections import defaultdict
from types import SimpleNamespace

import keypoint_ranking as rank
import torch
from keypoint_plan import decision_geometry, destination_loss, legal_slots, plan_losses
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

WIDTH = 1 + rank.DRAWS
# Joint likelihoods use the existing three-way normalization for plan targets.
AUX_WEIGHT = 1 / 3


class Review(nn.Module):
    """An absolute all-miss prediction, invariant to proposal order and repeats."""

    def __init__(self, dim):
        super().__init__()
        self.evidence = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim // 4), nn.GELU()
        )
        self.read = nn.Sequential(
            nn.Linear(2 * (dim // 4 + 2) + 1, dim // 4),
            nn.GELU(),
            nn.Linear(dim // 4, 2),
        )
        # A new head initially has no evidence for overturning the parent.
        nn.init.zeros_(self.read[-1].weight)
        nn.init.zeros_(self.read[-1].bias)

    def forward(self, ends, scores, mass, unique, covered):
        votes = torch.cat(
            (self.evidence(ends), scores.sigmoid()[..., None], mass[..., None]), -1
        )
        keep = unique[..., None]
        avg = votes.masked_fill(~keep, 0.0).sum(1) / keep.sum(1).clamp_min(1)
        top = (
            votes.masked_fill(~keep, -torch.inf).amax(1).masked_fill(~keep.any(1), 0.0)
        )
        return self.read(torch.cat((avg, top, covered[:, None]), -1)).float()


def coverage(state, features, nearby):
    # A stop can cover several possible goals. Count the union only once.
    ids, unique = features[0], features[-2]
    region = (nearby[ids].bool() & unique[..., None]).any(1)
    return (state.destination.float().softmax(1) * region).sum(1), region


def review(critic, features, covered):
    scores, ends = critic(*features, grounded=True)
    logits = critic.review(ends, scores, features[-1], features[-2], covered)
    return scores, logits


def all_miss(labels, keep):
    return ~(labels.bool() & keep).any(1)


def review_loss(critic, items, audit):
    """Only actual proposal sets. Never mix in positives from other wordings or gold stops."""
    losses, records, ranking = [], [], []
    for (features, labels, keep), covered in items:
        scores, logits = review(
            critic, tuple(x.detach() for x in features), covered.detach()
        )
        miss = all_miss(labels, keep)
        if labels.shape[1] != WIDTH or (audit and not torch.equal(keep, features[-2])):
            raise ValueError("Expected one vote per distinct completed route endpoint")
        losses.append(F.cross_entropy(logits, miss.long()))
        ranking.append(rank.ranking_loss(scores, labels, keep))
        if audit:
            if not torch.isfinite(logits).all():
                raise ValueError("Nonfinite all-miss predictor")
            records.append(
                {
                    "labels": labels.tolist(),
                    "valid": keep.tolist(),
                    "all_wrong": miss.tolist(),
                    "predicted": logits.argmax(1).tolist(),
                    "mass": covered.detach().tolist(),
                }
            )
    return torch.stack(losses).mean() + torch.stack(ranking).mean(), records


def goal_task(net, state, owners, goals):
    """Substitute a concrete goal for the expected map node in the existing intent."""
    mean = torch.bmm(state.destination.softmax(1)[:, None], state.nodes).squeeze(1)
    change = net.condition(state.nodes[owners, goals] - mean[owners])
    task = state.task[owners]
    return torch.cat((task[:, :1] + change[:, None], task[:, 1:]), 1)


def conditioned_loss(net, state, y, choices):
    """Train the same length and diffusion layers to fill turns before a given end."""
    sizes = (y >= 0).sum(1)
    if y.size(1) == 0:
        return state.task.sum() * 0
    owner = torch.arange(len(y), device=y.device)
    last = (sizes - 1).clamp_min(0)
    goals = torch.where(sizes > 0, y[owner, last], state.here)
    task = goal_task(net, state, owner, goals)
    count = net.navigation.count(task[:, 0]).float()
    lengths = F.cross_entropy(count, last, reduction="none")
    tokens = torch.full_like(y, -1)
    tokens[owner, last] = y[owner, last]
    turns = torch.arange(y.size(1), device=y.device)[None] < last[:, None]
    scores = net.navigation(
        state, tokens, sizes.clamp_min(1), owner, keys=state.keys, conditioned_task=task
    )
    exact, spatial, _ = plan_losses(scores, y, choices, turns[:, None])
    return ((lengths + 0.5 * (exact[:, 0] + spatial[:, 0])) * (sizes > 0)).mean()


def next_goals(logits, eligible, occupied, previous, nearby, width=WIDTH):
    """Maximize remaining predicted mass at each step, without seeing goal labels."""
    with torch.autocast(logits.device.type, enabled=False):
        residual = logits.float().softmax(1).masked_fill(occupied, 0.0)
        valid = eligible.clone()
        # Sentinel column handles incomplete proposals without suppressing a real stop.
        valid = F.pad(valid, (0, 1), value=False)
        prev = previous.masked_fill(previous < 0, logits.size(1))
        valid.scatter_(1, prev, False)
        valid = valid[:, :-1]
        out = []
        for _ in range(width):
            mass = residual @ nearby.float().T
            value, goal = mass.masked_fill(~valid, -torch.inf).max(1)
            live = value > 0
            out.append(goal.masked_fill(~live, -1))
            valid.scatter_(1, goal[:, None], False)
            residual = residual.masked_fill(nearby[goal].bool() & live[:, None], 0.0)
        return torch.stack(out, 1)


@torch.no_grad()
def regenerate(net, state, starts, geometry, original, rows):
    """Recompute route length and all turns only for the requested starts."""
    if net.training or not rows:
        raise ValueError("Regeneration expects requested departures in evaluation mode")
    reach, nearby = geometry
    selected = torch.as_tensor(rows, device=state.here.device)
    ids, unique = original[0][selected], original[-2][selected]
    occupied = (nearby[ids].bool() & unique[..., None]).any(1)
    feasible = state.reachable[selected] & (state.depth[selected] <= net.budget)
    # Incomplete trips have no valid stop and must not exclude an alternative.
    goals = next_goals(
        state.destination[selected],
        feasible,
        occupied,
        ids.masked_fill(~unique, -1),
        nearby,
    )
    owners = selected.repeat_interleave(WIDTH)
    target = goals.flatten()
    task = goal_task(net, state, owners, target.clamp_min(0))
    length = net.navigation.count(task[:, 0]).float().argmax(1) + 1
    length = length.masked_fill((target < 0) | (target == state.here[owners]), 0)
    count = length.clamp_min(1)
    width = int(count.max())
    tokens = count.new_full((len(count), width), -1)
    batch = torch.arange(len(count), device=count.device)
    tokens[batch, count - 1] = target
    slots = torch.arange(width, device=count.device)
    keys = state.keys[selected]
    for _ in range(width - 1):
        scores = net.navigation(
            state, tokens, count, owners, keys=keys, draws=WIDTH, conditioned_task=task
        )
        scores = legal_slots(scores, tokens, reach, state.here[owners])
        pending = (tokens < 0) & (slots < length[:, None]) & scores.isfinite().any(-1)
        prob, pick = scores.masked_fill(~pending[..., None], 0.0).softmax(-1).max(-1)
        top = prob.masked_fill(~pending, -1.0).argmax(1)
        tokens = torch.where((slots == top[:, None]) & pending, pick, tokens)
    groups = [[] for _ in rows]
    for j, (seq, size, end) in enumerate(
        zip(tokens.tolist(), length.tolist(), target.tolist(), strict=True)
    ):
        plan = None
        if end >= 0 and -1 not in seq[:size]:
            plan = tuple(int(state.index.rows[c]) for c in seq[:size])
        start = starts[rows[j // WIDTH]].node
        proposal = rank.expand(state.index, start, plan, net.budget)
        if proposal.complete and proposal.route[-1] != int(state.index.rows[end]):
            raise ValueError("Conditioned route lost its proposed endpoint")
        groups[j // WIDTH].append(proposal)
    return groups


def rivals(data):
    """Only disjoint terminal sets at the exact same train scene, node and rotation."""
    poses = defaultdict(dict)
    for b in data:
        for s, r in zip(b.starts, b.rows, strict=True):
            poses[b.scene, s.node, tuple(s.rotation)][s.eid] = frozenset(r["stops"])
    return {
        (scene, eid): sorted(
            set().union(*(z for z in set(rows.values()) if z.isdisjoint(stop)))
        )
        for (scene, _, _), rows in poses.items()
        for eid, stop in rows.items()
    }


def task_loss(state, batch, groups, competitors, audit):
    """Transfer executable positives between verified paraphrases and separate rival commands."""
    positive = []
    negative = []
    owners = []
    rescue = []
    witnesses = []
    for span in batch.spans:
        # pack() already checked initial pose, trajectory and terminal sets.
        stops = set(batch.rows[span[0]]["stops"])
        hits = {
            i: {q.route[-1] for q in groups[i] if q.complete and q.route[-1] in stops}
            for i in span
        }
        pool = set().union(*hits.values())
        for i in span:
            rival = competitors[batch.scene, batch.starts[i].eid]
            if rival:
                if not stops.isdisjoint(rival):
                    raise ValueError(
                        "Overlapping terminal sets in instruction contrast"
                    )
                owners.append(i)
                positive.append(sorted(stops))
                negative.append(rival)
            if pool and not hits[i]:
                rescue.append(i)
                witnesses.append(sorted(pool))

    def nll(indices, sets):
        cols = pad_sequence(
            [torch.tensor([state.index.column[u] for u in sites]) for sites in sets],
            batch_first=True,
            padding_value=-1,
        ).to(state.destination.device)
        return destination_loss(state.destination[indices], cols)

    total = state.task.new_zeros((), dtype=torch.float32)
    if owners:
        total = total + F.softplus(nll(owners, positive) - nll(owners, negative)).sum()
    if rescue:
        total = total + nll(rescue, witnesses).sum()
    trace = (
        {
            "contrast": owners,
            "rivals": negative,
            "recovered": rescue,
            "stops": witnesses,
        }
        if audit
        else None
    )
    return total / len(groups), trace


@torch.no_grad()
def train_review(net, state, batch, groups, examples, stops, geom, deploy, audit):
    """Run the retry on deployment-like batches irrespective of the current gate.

    This gives the critic labels for the counterfactual retry even when it
    would keep the first set. No truth is used to generate either set.
    """
    first = examples[0]
    covered, _ = coverage(state, first[0], geom[1])
    items = [(first, covered)]
    if deploy:
        new = regenerate(
            net, state, batch.starts, geom, first[0], list(range(len(groups)))
        )
        features = rank.EndpointCritic.inputs(state, new, geom[1], batch.starts)
        labels, keep = rank.targets(new, batch.starts, stops)
        retry = (features, labels.to(covered.device), keep.to(covered.device))
        items.append((retry, coverage(state, features, geom[1])[0]))
    if audit:
        from keypoint_grpo import score

        for proposals, (example, _) in zip(
            [groups, new] if deploy else [groups], items, strict=True
        ):
            expected = [
                [
                    score(
                        state.index,
                        start,
                        q.points if q.complete or q.points else None,
                        net.budget,
                        stops[start.eid],
                    )[0]
                    for q in row
                ]
                for start, row in zip(batch.starts, proposals, strict=True)
            ]
            if expected != example[1].bool().tolist():
                raise ValueError("Actual execution disagrees with group supervision")
    return items


def evaluate_group(critic, state, starts, groups, nearby):
    features = rank.EndpointCritic.inputs(state, groups, nearby, starts)
    covered, _ = coverage(state, features, nearby)
    logits, verdict = review(critic, features, covered)
    chosen = rank.winners(logits.sigmoid(), groups)
    if not torch.isfinite(verdict).all():
        raise ValueError("Invalid decision to regenerate")
    margin = verdict[:, 1] - verdict[:, 0]
    logs = []
    for i, (j, scores, mass, risk) in enumerate(
        zip(
            chosen.tolist(),
            logits.sigmoid().tolist(),
            features[-1].tolist(),
            margin.tolist(),
            strict=True,
        )
    ):
        row = groups[i]
        logs.append(
            {
                "chosen": j,
                "scores": scores,
                "mass": mass,
                "risk": risk,
                "complete": [q.complete for q in row],
                "options": [[state.index.graph.ids[u] for u in q.points] for q in row],
            }
        )
    return features, logs


def rejected(record):
    # Binary argmax. A set with no executable route is always rejected.
    return record["risk"] > 0 or not any(record["complete"])


def use_retry(first, second):
    # Even when both sets are rejected, terminate after the second pass.
    # Prefer the less risky feasible set and keep the original on ties.
    return (
        rejected(first)
        and any(second["complete"])
        and (not any(first["complete"]) or second["risk"] < first["risk"])
    )


@torch.no_grad()
def choose(net, state, starts):
    geom = decision_geometry(state.index, state.here.device, net.radius)
    groups = rank.propose(net, state, starts, geom, None)
    features, base = evaluate_group(net.critic, state, starts, groups, geom[1])
    requested = [i for i, v in enumerate(base) if rejected(v)]
    decisions = {}
    if requested:
        new = regenerate(net, state, starts, geom, features, requested)
        partial = SimpleNamespace(
            index=state.index,
            map_memory=state.map_memory,
            here=state.here[requested],
            destination=state.destination[requested],
            task=state.task[requested],
            joint_words=state.joint_words[requested],
        )
        _, logs = evaluate_group(
            net.critic, partial, [starts[i] for i in requested], new, geom[1]
        )
        decisions = dict(zip(requested, zip(new, logs, strict=True), strict=True))
    plans = []
    for i, first in enumerate(base):
        new, second = decisions.get(i, (None, None))
        replace = second is not None and use_retry(first, second)
        group, chosen = (new, second) if replace else (groups[i], first)
        plans.append(
            (
                group[chosen["chosen"]].points,
                dict(**chosen, first=first, retry=second, replaced=replace),
            )
        )
    return plans

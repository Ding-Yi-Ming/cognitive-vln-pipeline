"""Training-only interventions on the deterministic GoalRoutePolicy.

A trace records executed graph rows, including the final choice even when the
agent stayed in place. Convert to model columns only after checking the walk.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from math import dist, isfinite
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from goal_route_room import contrast
from keypoint_decisions import corrections, narrow_expert


@dataclass(frozen=True)
class Turn:
    prefix: tuple
    horizon: int
    choices: tuple
    recovery: bool
    dispatch: int
    split: int
    early: bool = False


@dataclass(frozen=True)
class Duel:
    prefix: tuple
    positive: tuple
    negative: tuple
    rival: int
    kind: str
    target: int


@dataclass(frozen=True)
class Departure:
    candidates: tuple  # Graph rows, in the order sampled by the learner.
    positive: tuple  # Model columns for the two disjoint sets below.
    negative: tuple


def departure(index, row, record, radius):
    """Correct the learner's first destination, before any prefix is available.

    The old trace's prior was masked at the *last* decision. On a directed map
    it can differ from the initial choice, so require the actual start choices.
    """
    picks = record.get("departure_candidates")
    if (not isinstance(picks, (list, tuple)) or not picks
            or any(type(u) is not int or u not in index.column for u in picks)
            or len(set(picks)) != len(picks)):
        raise ValueError("Expected distinct departure candidate node IDs in policy order")
    legal = np.isfinite(index.tree(row["route"][0])[0])
    if any(not legal[index.column[u]] for u in picks):
        raise ValueError("Unreachable departure candidate")
    valid = set(row["stops"])
    if row["route"][-1] not in valid or not legal[index.column[row["route"][-1]]]:
        raise ValueError("No verified expert destination at departure")
    if picks[0] in valid:
        return None

    # The expert supplies all reachable valid stops, even when the proposal
    # set misses the goal. Merge repeated votes from overlapping wrong sites.
    positive = tuple(sorted(index.column[u] for u in valid if legal[index.column[u]]))
    rivals = np.zeros_like(legal)
    for u in picks:
        if u not in valid:
            rivals |= index.tree(u)[0] < radius
    rivals &= legal
    rivals[list(positive)] = False
    if not rivals.any():
        raise ValueError("No distinct rival for a failed departure")
    return Departure(tuple(picks), positive, tuple(np.flatnonzero(rivals).tolist()))


def opposite_goals(samples, training, radius):
    """Keep disjoint destinations, not different descriptions of the same path."""
    groups = defaultdict(dict)
    rivals = defaultdict(set)
    for scene, episodes in training.items():
        for e in episodes:
            if e["id"] not in samples:
                continue
            sc, row = samples[e["id"]]
            if (sc != scene or row["source"] != "r2r" or row["text"] != e["text"]
                    or row["rotation"] != e["rotation"] or row["trajectory"] != str(e["trajectory"])):
                raise ValueError("Unmatched contrast instruction")
            pose = (sc, tuple(e["start"]), tuple(e["rotation"]))
            routes = groups[pose]
            route = routes.setdefault(row["trajectory"], (e["goal"], row, []))
            if (route[0] != e["goal"] or route[1]["route"] != row["route"]
                    or route[1]["stops"] != row["stops"]):
                raise ValueError("Mismatched paraphrase")
            route[2].append(e["id"])
    count = 0
    for routes in groups.values():
        for a, b in combinations(routes.values(), 2):
            if dist(a[0], b[0]) < 2*radius or not set(a[1]["stops"]).isdisjoint(b[1]["stops"]):
                continue
            if a[1]["route"][0] != b[1]["route"][0]:
                raise ValueError("Contrasts must share a start node")
            count += 1
            for own, other in ((a, b), (b, a)):
                for eid in own[2]:
                    rivals[eid].add(other[1]["route"][-1])
    return rivals, count


def replay(index, row, record, slots):
    moves = tuple(record["moves"])
    end = record["end"]
    path = [row["route"][0]]
    hs = record["horizons"]
    if (record["start"] != path[0] or row["source"] != record["source"]
            or len(hs) != len(moves)+1 or hs[-1] != len(hs)
            or any(not i+1 < h <= slots for i, h in enumerate(hs[:-1]))
            or (end in row["stops"]) != record["success"]):
        raise ValueError("Stale or malformed policy trace")
    points = moves if end == (moves or path)[-1] else moves + (end,)
    for node in points:
        path.extend(index.path(path[-1], node))
    if len(path)-1 != record["edges"] or path[-1] != end:
        raise ValueError("Invalid trace execution")
    return SimpleNamespace(complete=True, route=tuple(path), points=points)


def interventions(index, row, record, plan, *, slots):
    """Assign errors to a real intermediate action, never to a virtual junction."""
    if record["success"]:
        return []
    candidates = corrections(index, 0, plan, [], row["route"], set(row["stops"]), float("inf"))
    anchors = {int(index.rows[c]) for options in row["choices"] for c in options}
    accepted = narrow_expert(candidates, plan, [], anchors)
    turns = []
    for t in accepted:
        k = len(t.prefix)
        if k > len(record["moves"]) or t.stop:
            # The executor has no decision after the terminal dispatch.
            continue
        if list(t.prefix) != record["moves"][:k] or t.at != (t.prefix or row["route"][:1])[-1]:
            raise ValueError("Correction outside the learner history")
        early = k == len(record["moves"])
        end = row["route"][-1]
        good = tuple(index.column[u] for u in t.targets if u != end)
        if not good:
            continue
        h = record["horizons"][k]
        if early:
            # A direct leg that can reproduce the demonstration needs only
            # endpoint supervision. Never manufacture an intermediate move.
            if end in t.targets or t.at in row["stops"]:
                continue
            # Only use an unambiguous, executable rejoin. A candidate may be
            # an equivalent boundary. The rest of that demonstration must
            # still fit after this particular learner prefix.
            anchors = [(j, tuple(c for c in good if c in opts))
                       for j, opts in enumerate(row["choices"][:-1]) if set(opts).intersection(good)]
            if len(anchors) != 1:
                continue
            j, good = anchors[0]
            h = k + len(row["choices"]) - j
            if h > slots:
                continue
        elif index.column[record["moves"][k]] in good:
            raise ValueError("Already compatible with the reference")
        turns.append(Turn(tuple(index.column[u] for u in t.prefix), h, good,
                          t.recovery, t.spent, t.split, early))
    return turns


def duel(index, row, record, radius):
    """Compare the two neighbourhood masses using the policy's selection window.

    When history rescued a mistake, retain the verified successful choice.
    When it overturned a success, contrast those same choices in reverse.
    No unrelated start-pose comparisons are mixed into this intervention.
    """
    prefix = tuple(record["moves"])
    here = (prefix or row["route"][:1])[-1]
    prior, end = record["prior"], record["end"]
    valid = set(row["stops"])
    if prior not in index.column or not isfinite(index.tree(here)[0][index.column[prior]]):
        raise ValueError("Departure choice is unreachable from the terminal dispatch")
    if (end in valid) != record["success"] or row["route"][-1] not in valid:
        raise ValueError("Invalid training stop set")
    if end in valid:
        if not prefix or prior in valid:
            return None
        good, rival, kind = end, prior, "retain"
    elif prior in valid:
        good, rival, kind = prior, end, "restore"
    elif prefix and here in valid:
        # This is a real last dispatch, not a point traversed inside a leg.
        # A successful location is already available even when the exact
        # demonstration endpoint cannot be reached from the learner's pose.
        good, rival, kind = here, end, "leave_valid"
    else:
        good, rival, kind = row["route"][-1], end, "terminal"
    reachable = index.tree(here)[0]
    if any(not isfinite(reachable[index.column[u]]) for u in (good, rival)):
        return None
    positive = index.tree(good)[0] < radius
    negative = index.tree(rival)[0] < radius
    # Avoid contradicting the demonstrated destination when the two distance
    # conventions (navigation surface vs decision graph) disagree.
    legal = np.isfinite(reachable)
    accepted = np.zeros_like(legal)
    accepted[[index.column[u] for u in valid]] = True
    if kind == "leave_valid":
        # Include staying here as well as every other legal success. Do not
        # force a stop, invent an earlier decision or teach the route length.
        positive = legal & accepted
    else:
        positive &= legal & accepted
    negative &= legal
    if kind != "leave_valid" and (
            negative[index.column[good]] or negative[index.column[row["route"][-1]]]):
        return None
    negative &= ~accepted
    if not negative.any():
        return None
    return Duel(tuple(index.column[u] for u in prefix), tuple(np.flatnonzero(positive).tolist()),
                tuple(np.flatnonzero(negative).tolist()), rival, kind, good)


def attach(maps, samples, records, training, slots, radius):
    if records.keys() != samples.keys():
        raise ValueError("Missing or extra training rollouts")
    # Audit language contrast coverage without adding static pairs to DAgger.
    rivals, pairs = opposite_goals(samples, training, radius)
    counts = defaultdict(Counter)
    for eid, (sc, row) in samples.items():
        index = maps[sc].index
        r = records[eid]
        if r["scene"] != sc:
            raise ValueError("Wrong scene for learner history")
        plan = replay(index, row, r, slots)
        c = counts[row["source"]]
        if "without_inventory" in r:
            other = r["without_inventory"]
            replay(index, row, other, slots)
            departure(index, row, other, radius)
            paired = contrast(r, other, row["stops"])
            if paired is not None:
                row["room_pair"] = paired
                c["room_" + paired[0]] += 1
            c["room_tested"] += 1
        c["total"] += 1
        c["success"] += int(r["success"])
        c["decisions"] += len(r["horizons"])
        c["passed"] += int(not r["success"] and not set(plan.route).isdisjoint(row["stops"]))
        first = departure(index, row, r, radius)
        picks = r["departure_candidates"]
        if not r["moves"] and picks[0] != r["end"]:
            raise ValueError("Direct stop differs from the recorded departure choice")
        row["departure"] = first
        covered = not set(row["stops"]).isdisjoint(picks)
        c["departure_candidates"] += len(picks)
        c["departure_wrong"] += int(first is not None)
        c["departure_covered"] += int(covered)
        c["departure_missed"] += int(not covered)
        c["departure_recovered"] += int(first is not None and r["success"])
        c["departure_lost"] += int(first is None and not r["success"])
        turns = interventions(index, row, r, plan, slots=slots)
        c["correction"] += sum(not t.recovery for t in turns)
        c["inside_leg"] += sum(not t.recovery and t.split > t.dispatch for t in turns)
        c["recovery"] += sum(t.recovery for t in turns)
        c["early"] += sum(t.early for t in turns)
        # A direct stop has only one decision. Its loss already belongs to
        # the departure, even if the demonstrator would have made more turns.
        example = duel(index, row, r, radius) if r["moves"] else None
        duels = [example] if example else []
        if example:
            c[example.kind] += 1
        c["extra_examples"] += int(bool(first or duels or turns))
        row["duels"], row["turns"] = duels, turns
    for c in counts.values():
        c["departure_error_rate"] = c["departure_wrong"] / c["total"]
        c["departure_coverage"] = c["departure_covered"] / c["total"]
    return dict(start_pose_audit=dict(r2r_route_pairs=pairs, instructions=len(rivals)),
                by_source=dict(counts))


def _columns(rows, device):
    return pad_sequence([torch.tensor(r, dtype=torch.long) for r in rows],
                        batch_first=True, padding_value=-1).to(device)


def _mass(scores, cols):
    """Log of unnormalized mass. Common normalizer cancels for a pair."""
    selected = scores.float().gather(1, cols.clamp_min(0)).masked_fill(cols < 0, -torch.inf)
    return selected.logsumexp(1)


def contrast_loss(scores, positive, negative):
    # Only the positive and the negative site are labelled. A model may spread
    # probability across several equivalent nodes near either site.
    return F.softplus(_mass(scores, negative) - _mass(scores, positive))


def objective(model, state, rows, *, audit=False):
    """Extra terms per original instruction, without upweighting tiny microbatches."""
    device = state.here.device
    turns = [(i, t) for i, row in enumerate(rows) for t in row["turns"]]
    duels = [(i, t) for i, row in enumerate(rows) for t in row["duels"]]
    records = turns + duels
    terms = {k: state.destination.new_zeros(()) for k in ("turn", "continue", "terminal")}
    proof = []
    starts = [(i, r["departure"]) for i, r in enumerate(rows) if r.get("departure")]
    if starts:
        # Train the original map read directly. Later revisions cannot take
        # credit or blame for an error present before the first move.
        scores = state.destination[[i for i, _ in starts]]
        positive = _columns([x.positive for _, x in starts], device)
        negative = _columns([x.negative for _, x in starts], device)
        losses = contrast_loss(scores, positive, negative)
        terms["departure"] = losses.sum()/len(rows)
        if audit:
            if not torch.isfinite(losses).all():
                raise ValueError("Non-finite departure loss")
            for (i, t), value in zip(starts, losses.detach().tolist()):
                node = int(state.index.rows[state.here[i].item()])
                if node != rows[i]["route"][0]:
                    raise ValueError("Departure correction outside the initial pose")
                proof.append(dict(row=i, prefix=[], at=node, kind="departure",
                                  candidates=list(t.candidates), rival=t.candidates[0],
                                  accepted=[u for u in t.candidates if u in rows[i]["stops"]],
                                  positive=len(t.positive), negative=len(t.negative), loss=value))
    if not records:
        return .5 * sum(terms.values()), {k: v.detach() for k, v in terms.items()}, proof
    owner = torch.tensor([i for i, _ in records], device=device)
    prefixes = _columns([x.prefix for _, x in records], device)
    done = (prefixes >= 0).sum(1)
    d = model.decision(state, owner, prefixes, done)
    n = len(turns)
    if turns:
        horizons = [t.horizon for _, t in turns]
        length = torch.tensor(horizons, device=device)
        tokens = F.pad(prefixes[:n, :max(horizons)],
                       (0, max(0, max(horizons) - prefixes.size(1))), value=-1)
        logits = model.navigation(state, tokens, length, owner[:n], keys=state.keys[owner[:n]],
                                  conditioned_task=d.task[:n], goal=d.goal[:n])
        step = done[:n]
        logits = logits[torch.arange(n, device=device), step]
        allowed = d.possible()[:n]
        choices = _columns([t.choices for _, t in turns], device)
        out = logits.masked_fill(~allowed, -torch.inf).log_softmax(1)
        loss = -_mass(out, choices)
        weights = loss.new_tensor([.5 if t.recovery else 1. for _, t in turns])
        terms["turn"] = (weights * loss).sum()/len(rows)
        early = [j for j, (_, t) in enumerate(turns) if t.early]
        if early:
            # Only require at least one further intermediate. How many to
            # use remains the policy's choice at each subsequent arrival.
            lengths = d.lengths[early].float()
            later = torch.arange(lengths.size(1), device=device) > step[early, None]
            more = lengths.masked_fill(~later, -torch.inf)
            nll = lengths.logsumexp(-1) - more.logsumexp(-1)
            terms["continue"] = (weights[early] * nll).sum()/len(rows)
    if duels:
        positive = _columns([t.positive for _, t in duels], device)
        negative = _columns([t.negative for _, t in duels], device)
        mass = contrast_loss(d.goal[n:], positive, negative)
        terms["terminal"] = mass.sum()/len(rows)
    extra = (.25 * (terms["turn"] + terms["continue"])
             + .5 * (terms["terminal"] + terms.get("departure", 0.)))
    if audit:
        if not torch.isfinite(extra):
            raise ValueError("Non-finite decision loss")
        for (i, t), node in zip(records, d.here.tolist(), strict=True):
            index = state.index
            path = [rows[i]["route"][0]]
            for point in t.prefix:
                path.extend(index.path(path[-1], int(index.rows[point])))
            if path[-1] != index.rows[node]:
                raise ValueError("Action supervision and actual position disagree")
            row = dict(row=i, prefix=list(t.prefix), at=node)
            if isinstance(t, Turn):
                row.update(kind="recovery" if t.recovery else "turn", horizon=t.horizon, early=t.early,
                           choices=list(t.choices), dispatch=t.dispatch, split=t.split)
            else:
                row.update(kind=t.kind, rival=t.rival, target=t.target,
                           positive=len(t.positive), negative=len(t.negative))
            proof.append(row)
    return extra, {k: v.detach() for k, v in terms.items()}, proof

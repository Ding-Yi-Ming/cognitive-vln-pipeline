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

from keypoint_decisions import corrections, narrow_expert


@dataclass(frozen=True)
class Turn:
    prefix: tuple
    horizon: int
    choices: tuple
    recovery: bool
    dispatch: int
    split: int


@dataclass(frozen=True)
class Duel:
    prefix: tuple
    positive: tuple
    negative: tuple
    rival: int
    kind: str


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


def replay(index, row, record, budget):
    moves = tuple(record["moves"])
    end = record["end"]
    path = [row["route"][0]]
    hs = record["horizons"]
    if (record["start"] != path[0] or row["source"] != record["source"]
            or len(hs) != len(moves)+1 or hs[-1] != len(hs)
            or any(not i+1 < h <= budget for i, h in enumerate(hs[:-1]))
            or (end in row["stops"]) != record["success"]):
        raise ValueError("Stale or malformed policy trace")
    points = moves if end == (moves or path)[-1] else moves + (end,)
    for j, node in enumerate(points):
        path.extend(index.path(path[-1], node))
        if len(path)-1 + hs[j]-j-1 > budget:
            raise ValueError("Infeasible policy forecast")
    if len(path)-1 != record["edges"] or path[-1] != end:
        raise ValueError("Invalid trace execution")
    return SimpleNamespace(complete=True, route=tuple(path), points=points)


def interventions(index, row, record, plan, budget):
    """Assign errors to a real intermediate action, never to a virtual junction."""
    if record["success"]:
        return []
    candidates = corrections(index, 0, plan, [], row["route"], set(row["stops"]), budget)
    anchors = {int(index.rows[c]) for options in row["choices"] for c in options}
    accepted = narrow_expert(candidates, plan, [], anchors)
    turns = []
    for t in accepted:
        k = len(t.prefix)
        if k >= len(record["moves"]):
            # Re-choosing the terminal dispatch is addressed by the stop duel.
            # There is no model decision after the final leg.
            continue
        if list(t.prefix) != record["moves"][:k] or t.at != (t.prefix or row["route"][:1])[-1]:
            raise ValueError("Correction outside the learner history")
        h = record["horizons"][k]
        left = budget - t.spent - (h-k-1)
        # A point within the evaluation radius is not a direction label.
        # Only teach movement via demonstrated nonterminal anchors.
        good = tuple(index.column[u] for u in t.targets if u != row["route"][-1]
                     and len(index.path(t.at, u)) <= left)
        if good:
            if index.column[record["moves"][k]] in good:
                raise ValueError("Already compatible with the reference")
            turns.append(Turn(tuple(index.column[u] for u in t.prefix), h, good,
                              t.recovery, t.spent, t.split))
    return turns


def duel(index, row, record, rival, radius, budget, *, at_start):
    """Compare the same two 3 m neighbourhood masses used at deployment.

    A terminal example is conditioned on the entire *learner* history. A
    paired-instruction example is anchored at the shared initial pose.
    """
    if rival in row["stops"] or row["route"][-1] not in row["stops"]:
        raise ValueError("A valid stop cannot be used as a negative")
    prefix = () if at_start else tuple(record["moves"])
    here = (prefix or row["route"][:1])[-1]
    good = row["route"][-1]
    remaining = budget
    if not at_start:
        remaining -= record["edges"] - (0 if here == rival else len(index.path(here, rival)))
    reachable = index.tree(here)[0]
    if any(not isfinite(reachable[index.column[u]]) or (
            not at_start and u != here and len(index.path(here, u)) > remaining)
            for u in (good, rival)):
        return None
    positive = index.tree(good)[0] < radius
    negative = index.tree(rival)[0] < radius
    # Avoid contradicting the demonstrated destination when the two distance
    # conventions (navigation surface vs decision graph) disagree.
    if negative[index.column[good]] or not np.any(negative & ~positive):
        return None
    return Duel(tuple(index.column[u] for u in prefix), tuple(np.flatnonzero(positive).tolist()),
                tuple(np.flatnonzero(negative).tolist()), rival, "pair" if at_start else "terminal")


def attach(maps, samples, records, training, budget, radius):
    if records.keys() != samples.keys():
        raise ValueError("Missing or extra training rollouts")
    rivals, pairs = opposite_goals(samples, training, radius)
    counts = defaultdict(Counter)
    for eid, (sc, row) in samples.items():
        index = maps[sc].index
        r = records[eid]
        if r["scene"] != sc:
            raise ValueError("Wrong scene for learner history")
        plan = replay(index, row, r, budget)
        c = counts[row["source"]]
        c["total"] += 1
        c["success"] += int(r["success"])
        c["decisions"] += len(r["horizons"])
        c["passed"] += int(not r["success"] and not set(plan.route).isdisjoint(row["stops"]))
        turns = interventions(index, row, r, plan, budget)
        c["correction"] += sum(not t.recovery for t in turns)
        c["inside_leg"] += sum(not t.recovery and t.split > t.dispatch for t in turns)
        c["recovery"] += sum(t.recovery for t in turns)
        duels = []
        if not r["success"]:
            example = duel(index, row, r, r["end"], radius, budget, at_start=False)
            if example:
                duels.append(example)
                c["terminal"] += 1
        for node in sorted(rivals.get(eid, ())):
            if not r["moves"] and r["end"] == node:
                continue
            example = duel(index, row, r, node, radius, budget, at_start=True)
            if example:
                duels.append(example)
                c["pair"] += 1
        c["extra_examples"] += int(bool(duels or turns))
        row["duels"], row["turns"] = duels, turns
    return dict(pairs=pairs, by_source=dict(counts))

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
    terms = {k: state.destination.new_zeros(()) for k in ("turn", "terminal", "pair")}
    if not records:
        return sum(terms.values()), terms, []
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
        remaining = d.left[:n] - (length-step-1)
        allowed = d.possible()[:n] & (d.depth[:n] <= remaining[:, None])
        choices = _columns([t.choices for _, t in turns], device)
        out = logits.masked_fill(~allowed, -torch.inf).log_softmax(1)
        loss = -_mass(out, choices)
        weights = loss.new_tensor([.5 if t.recovery else 1. for _, t in turns])
        terms["turn"] = (weights * loss).sum()/len(rows)
    if duels:
        positive = _columns([t.positive for _, t in duels], device)
        negative = _columns([t.negative for _, t in duels], device)
        terminal = torch.tensor([t.kind == "terminal" for _, t in duels], device=device)
        legal = (d.depth[n:] <= d.left[n:, None]) | ~terminal[:, None]
        mass = contrast_loss(d.goal[n:].masked_fill(~legal, -torch.inf), positive, negative)
        # A start may have many alternative goals. Cap its total weight at one.
        peers = ~terminal
        frequency = mass.new_zeros(len(rows)).scatter_add_(0, owner[n:], peers.float())
        terms["terminal"] = mass.masked_fill(peers, 0.).sum()/len(rows)
        terms["pair"] = (mass.masked_fill(terminal, 0.) / frequency[owner[n:]].clamp_min(1)).sum()/len(rows)
    extra = .25 * terms["turn"] + .5 * (terms["terminal"] + terms["pair"])
    proof = []
    if audit:
        if not torch.isfinite(extra):
            raise ValueError("Non-finite decision loss")
        for (i, t), node, budget in zip(records, d.here.tolist(), d.left.tolist(), strict=True):
            index = state.index
            path = [rows[i]["route"][0]]
            for point in t.prefix:
                path.extend(index.path(path[-1], int(index.rows[point])))
            if path[-1] != index.rows[node] or len(path)-1 + budget != model.budget:
                raise ValueError("Action supervision and actual position disagree")
            row = dict(row=i, prefix=list(t.prefix), at=node, remaining=budget)
            if isinstance(t, Turn):
                row.update(kind="recovery" if t.recovery else "turn", horizon=t.horizon,
                           choices=list(t.choices), dispatch=t.dispatch, split=t.split)
            else:
                row.update(kind=t.kind, rival=t.rival, target=rows[i]["route"][-1],
                           positive=len(t.positive), negative=len(t.negative))
            proof.append(row)
    return extra, {k: v.detach() for k, v in terms.items()}, proof

"""Rank feasible destinations using only the departure context and predicted map."""

from dataclasses import dataclass
from itertools import groupby

import torch
from torch.nn import functional as F

from keypoint_comparison import EndpointCritic, contrasting_stops, site_table

# One deterministic anchor plus four stochastic masked completions.
DRAWS = 4
EXTRA_STOPS = 4
CONTRASTS = ("earlier", "overshoot", "next_room")
EVAL_SEED = 240923


@dataclass(frozen=True)
class Proposal:
    points: tuple
    route: tuple
    complete: bool


def expand(index, start, plan, budget):
    """Follow the real directed shortest paths, respecting the physical edge budget."""
    if plan is None:
        return Proposal((), (start,), False)
    route = [start]
    for u, _ in groupby(plan):
        leg = index.path(route[-1], u)
        left = budget + 1 - len(route)
        route.extend(leg[:left])
        if len(leg) > left:
            return Proposal(plan, tuple(route), False)
    return Proposal(plan, tuple(route), True)


@torch.no_grad()
def propose(net, state, starts, geometry, seed):
    from keypoint_grpo import sample

    if net.training or len(starts) != len(state.here):
        raise ValueError("Expected one start per proposal group with dropout disabled")
    generator = torch.Generator(device=state.here.device)
    generator.manual_seed(EVAL_SEED if seed is None else seed)
    anchor = net.plan(state)
    sampled, _, _, _ = sample(net, state, geometry, generator, shared_noise=seed is None)
    return [[expand(state.index, e.node, seq, net.budget)
             for seq in [anchor[i], *sampled[i*DRAWS:(i+1)*DRAWS]]]
            for i, e in enumerate(starts)]


@torch.no_grad()
def alternatives(state, groups, nearby, budget):
    """Training only. Mine competing map peaks without seeing any goal labels."""
    with torch.autocast(state.here.device.type, enabled=False):
        mass = state.destination.float().softmax(1) @ nearby.T
    eligible = state.reachable & (state.depth <= budget)
    ids = endpoint_ids(state, groups)
    eligible = eligible.scatter(1, ids, False)
    peaks = []
    for _ in range(EXTRA_STOPS):
        col = mass.masked_fill(~eligible, -torch.inf).argmax(1)
        peaks.append(col.masked_fill(~eligible.any(1), -1))
        eligible = eligible & ~nearby[col].bool()
    sites = site_table(state.map_memory, nearby)
    out = []
    for g, row in zip(groups, torch.stack(peaks, 1).tolist(), strict=True):
        start = g[0].route[0]
        added = []
        for col in row:
            if col < 0:
                added.append(expand(state.index, start, None, budget))
                continue
            target = int(state.index.rows[col])
            added.append(expand(state.index, start, () if target == start else (target,), budget))
        for plan in contrasting_stops(state.index, sites, g[0]):
            added.append(expand(state.index, start, plan, budget))
        out.append([*g, *added])
    return out


def endpoint_ids(state, groups):
    if len(groups) != len(state.task) or not groups[0] or any(len(g) != len(groups[0]) for g in groups):
        raise ValueError("Expected equally many proposals for each instruction")
    return torch.tensor([[state.index.column[q.route[-1]] for q in g] for g in groups],
                        device=state.here.device)


def winners(scores, groups):
    """Exclude plans that cannot finish. Keep the anchor's real failure if none can."""
    feasible = torch.tensor([[r.complete for r in g] for g in groups], device=scores.device)
    if scores.shape != feasible.shape or not torch.isfinite(scores).all():
        raise ValueError("Invalid proposal scores")
    return scores.masked_fill(~feasible, -torch.inf).argmax(-1)


@torch.no_grad()
def choose(net, state, starts, *, record_coverage=False):
    from keypoint_plan import decision_geometry
    geom = decision_geometry(state.index, state.here.device, net.radius)
    groups = propose(net, state, starts, geom, None)
    features = EndpointCritic.inputs(state, groups, geom[1], starts)
    values = net.critic(*features).sigmoid()
    selected = winners(values, groups).tolist()
    plans = [(grp[j].points, dict(chosen=j, scores=row, complete=[q.complete for q in grp],
                                  options=[[state.index.graph.ids[u] for u in q.points] for q in grp]))
             for grp, j, row in zip(groups, selected, values.tolist(), strict=True)]
    if record_coverage:
        # Retain exactly the same five draws, including infeasible ones. Only
        # the normal learned winner above is executed and used for selection.
        coverage = EndpointCritic.coverage_logits(features[-1]).sigmoid()
        for (_, record), scores in zip(plans, coverage.tolist(), strict=True):
            record["coverage_scores"] = scores
    return plans


def targets(groups, starts, stops):
    """One vote per reachable physical stop. Never train against padding or duplicates."""
    labels, keep = [], []
    for g, d in zip(groups, starts, strict=True):
        if not stops[d.eid] or any(q.route[0] != d.node for q in g):
            raise ValueError("Inconsistent training path or terminal set")
        seen = set()
        hits, valid = [], []
        for q in g:
            end = q.route[-1]
            hits.append(float(q.complete and end in stops[d.eid]))
            valid.append(q.complete and end not in seen)
            if q.complete:
                seen.add(end)
        labels.append(hits)
        keep.append(valid)
    return torch.tensor(labels), torch.tensor(keep)


def ranking_loss(logits, labels, keep, *, listwise=False):
    """Calibrate each distinct executable endpoint and rank hits over misses per task."""
    if (labels.shape != logits.shape or labels.ndim != 2 or keep.shape != labels.shape
            or keep.dtype != torch.bool):
        raise ValueError("Expected grouped binary endpoint targets and eligibility")
    bce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    present = keep.any(1)
    per_task = (bce * keep).sum(1) / keep.sum(1).clamp_min(1)
    calibration = per_task.sum() / present.sum().clamp_min(1)
    if listwise:
        # A correct stop anywhere in the actual five is sufficient. On homogeneous
        # sets retain calibration only. Never differentiate logsumexp of all -inf.
        positive = keep & labels.bool()
        mixed = positive.any(1) & (keep & ~positive).any(1)
        def mass(mask):
            valid = mask | ~mixed[:, None]
            return logits.float().masked_fill(~valid, -torch.inf).logsumexp(1)
        selection = (mass(keep) - mass(positive)).masked_fill(~mixed, 0.)
        return calibration + selection.sum() / mixed.sum().clamp_min(1)
    pairs = (keep & labels.bool())[:, :, None] & (keep & ~labels.bool())[:, None, :]
    penalties = F.softplus(logits[:, None, :] - logits[:, :, None])
    counts = pairs.sum((1, 2))
    ranking = (penalties * pairs).sum((1, 2)) / counts.clamp_min(1)
    return calibration + ranking.sum() / (counts > 0).sum().clamp_min(1)

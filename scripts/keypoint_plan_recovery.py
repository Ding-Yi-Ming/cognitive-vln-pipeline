"""Training-only corrections on visited masked plans. No expert proposals at inference."""

from collections import Counter
from itertools import groupby
import math

import torch

from keypoint_ranking import expand
from keypoint_plan import destination_loss

WEIGHT = .25


def valid_stops(index, start, prefix, budget, stops):
    """Change only the last leg. Ignore stops that would exceed the edge budget."""
    used = 0
    u = start
    for v, _ in groupby(prefix):
        if u != v:
            used += len(index.path(u, v))
        if used > budget:
            return []
        u = v
    distance = index.tree(u)[0]
    return [index.column[v] for v in sorted(stops)
            if v == u or (math.isfinite(distance[index.column[v]])
                          and len(index.path(u, v)) + used <= budget)]


def first_error(index, start, points, order, stops, budget, labels):
    """Follow the actual reveal order, which need not be left-to-right.

    A proposed turn is compatible if completing the remaining slots with the
    demonstration still reproduces the physical route. Once the end changes,
    preserve the demonstrated turns and check that the new stop is reachable.
    A different plan length has no known intermediate targets.
    """
    n = len(points)
    if not n or len(order) != n or sorted(order) != list(range(n)):
        return None
    if labels is None or len(labels) != n:
        cols = valid_stops(index, start, points[:-1], budget, stops)
        if cols and index.column[points[-1]] not in cols:
            return order.index(n-1), cols, "terminal"
        return None
    teacher = [int(index.rows[x]) for x in labels]
    route = expand(index, start, teacher, budget)
    if not route.complete or route.route[-1] not in stops:
        raise ValueError("Expert target cannot be executed")
    for step, slot in enumerate(order):
        u = points[slot]
        if slot == n-1:
            good = valid_stops(index, start, teacher[:-1], budget, stops)
            if index.column[u] not in good:
                return step, good, "terminal"
            # A permissible nearby endpoint does not erase the earlier turns.
            teacher[-1] = u
            route = expand(index, start, teacher, budget)
        elif u != teacher[slot]:
            candidate = teacher.copy()
            candidate[slot] = u
            trial = expand(index, start, candidate, budget)
            if not trial.complete or trial.route != route.route:
                return step, [index.column[teacher[slot]]], "turn"
            teacher = candidate
    return None


def set_loss(scores, cols):
    """Exact negative log probability of taking any feasible corrective action."""
    values = scores.float()
    keep = values[cols]
    return values.logsumexp(0) - keep.logsumexp(0)


def correct(state, batch, groups, failed, stops, budget, reveals, audit):
    """One predesignated draw per all-failed group, with its original live logits.

    Never give expert actions a policy-gradient ratio. Unknown or impossible
    contexts fall back to the verified departure destination, not fake turns.
    """
    stats, trace = Counter(), []
    if not failed:
        return None, stats, trace
    idx = state.index
    order = (torch.stack([slot for slot, _ in reveals], 1).tolist()
             if reveals else [[] for _ in groups])
    gold = batch.labels.tolist() if batch.labels is not None else [None]*len(groups)
    losses, fallback = [], []
    pending = []
    for i in failed:
        s, plan = batch.starts[i], groups[i][1].points
        labels = None if gold[i] is None else [x for x in gold[i] if x >= 0]
        answer = first_error(idx, s.node, plan, order[i][:len(plan)], stops[s.eid], budget, labels)
        if answer is None:
            fallback.append(i)
            continue
        step, cols, kind = answer
        scores = reveals[step][1][i]
        pending.append((i, step, cols, kind, scores))
    # A valid stop after a full trajectory can be masked at its earlier
    # reveal. Never train against an impossible action or a future token.
    feasible = torch.stack([s[c].isfinite().any() for _, _, c, _, s in pending]).tolist() if pending else []
    for legal, (i, step, cols, kind, scores) in zip(feasible, pending, strict=True):
        if not legal:
            fallback.append(i)
            continue
        losses.append(set_loss(scores, cols))
        stats[kind] += 1
        if audit:
            s, plan = batch.starts[i], groups[i][1].points
            slot = order[i][step]
            chosen = idx.column[plan[slot]]
            if chosen in cols or not scores[cols].isfinite().any() or not scores[chosen].isfinite():
                raise ValueError("Correction is incompatible with observed action")
            trace.append(dict(eid=s.eid, draw=0, step=step, slot=slot, order=order[i][:len(plan)],
                              points=plan, targets=[int(idx.rows[x]) for x in cols], kind=kind))
    if fallback:
        cols = [torch.tensor([idx.column[v] for v in sorted(stops[batch.starts[i].eid])])
                for i in fallback]
        sites = torch.nn.utils.rnn.pad_sequence(cols, batch_first=True, padding_value=-1)
        losses.append(destination_loss(state.destination[fallback], sites.to(state.here.device)).sum())
        stats["destination_only"] = len(fallback)
    if stats.total() != len(failed):
        raise ValueError("Missing failed-group supervision")
    return torch.stack(losses).sum()/len(groups), stats, trace

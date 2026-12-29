"""Training-only contrasts for two real instructions from exactly the same pose."""

from collections import defaultdict

import torch
from torch.nn import functional as F

from keypoint_comparison import forks
from keypoint_ranking import expand


def align_groups(bins, keys):
    """Move intact triples between equal-size slots in this scene. No extra draws."""
    slots = []
    by_pose = defaultdict(list)
    for batch, groups in enumerate(bins):
        positions = []
        for col, group in enumerate(groups):
            if len(group) != 3:
                continue
            start, row = group[0][:2]
            source, scene, _, origin, rotation, goal, _ = keys[start.eid]
            if source != "r2r" or tuple(start.rotation) != rotation:
                raise ValueError("Wrong training source or orientation")
            by_pose[scene, origin, rotation, start.node].append(
                (group, goal, frozenset(row["stops"]))
            )
            positions.append((batch, col))
        slots.extend(zip(positions[::2], positions[1::2]))

    matches = []
    for candidates in by_pose.values():
        for i, (left, goal, stops) in enumerate(candidates):
            if left is None:
                continue
            for j in range(i + 1, len(candidates)):
                right, other, valid = candidates[j]
                if right is not None and goal != other and stops.isdisjoint(valid):
                    matches.append((left, right))
                    candidates[j] = (None, other, valid)
                    break
    # Keep similar token lengths together to limit attention padding.
    size = lambda g: max(len(item[0].words) for item in g)
    matches.sort(key=lambda pair: max(map(size, pair)))
    slots.sort(key=lambda pair: max(size(bins[i][j]) for i, j in pair))
    n = min(len(matches), len(slots))
    slots = [slots[(2 * i + 1) * len(slots) // (2 * n)] for i in range(n)]
    paired = defaultdict(list)
    placed = set()
    occupied = set()
    for pair, positions in zip(matches, slots):
        (i, a), (k, b) = positions
        assert i == k
        paired[i].append((a, b))
        placed.update(id(g) for g in pair)
        occupied.update(positions)
    remaining = iter([g for groups in bins for g in groups if len(g) == 3 and id(g) not in placed])
    for i, groups in enumerate(bins):
        for j in range(len(groups)):
            if len(groups[j]) == 3 and (i, j) not in occupied:
                groups[j] = next(remaining)
    for pair, positions in zip(matches, slots):
        for g, (i, j) in zip(pair, positions, strict=True):
            bins[i][j] = g
    return paired


def paired_preference(logits):
    """An endpoint-only bias cancels when the instruction changes its goal."""
    if logits.ndim != 2 or logits.size(1) != 2 or not len(logits) or len(logits) % 6:
        raise ValueError("Expected both endpoints for three wordings on each side")
    gap = (logits[:, 0] - logits[:, 1]).view(-1, 2, 3)
    change = .5 * (gap[:, 0, :, None] - gap[:, 1, None, :])
    return F.softplus(-change).mean(), gap


def goal_loss(critic, batch, index, features, budget, audit, *, ranking_nodes=None):
    """Keep both options fixed, detach the shared language and omit the stop prior."""
    _, words, mask, sites, *_ = features
    owners, candidates, rows, ends = [], [], [], []
    for a, b in batch.goal_pairs:
        spans = batch.spans[a], batch.spans[b]
        origin = batch.starts[spans[0][0]]
        stops = [set(batch.rows[span[0]]["stops"]) for span in spans]
        targets = [batch.rows[span[0]]["route"][-1] for span in spans]
        if not stops[0].isdisjoint(stops[1]):
            raise ValueError("Both instructions could accept the same stop")
        for span, accepted, end in zip(spans, stops, targets, strict=True):
            if len(span) != 3 or end not in accepted:
                raise ValueError("Invalid contrasting demonstration")
            for i in span:
                s = batch.starts[i]
                if (s.node != origin.node or tuple(s.rotation) != tuple(origin.rotation)
                        or set(batch.rows[i]["stops"]) != accepted):
                    raise ValueError("Changed pose or stop set in a matched group")
            rows.extend(span)
        proposals = [expand(index, origin.node, (n,) if n != origin.node else (), budget)
                     for n in targets]
        if any(not q.complete or q.route[-1] != n for q, n in zip(proposals, targets, strict=True)):
            raise ValueError("Unexecutable contrast endpoint")
        owners.append(origin)
        candidates.append(proposals)
        ends.append([index.column[n] for n in targets])

    split, motion, unique = forks(index, candidates, owners)
    device = words.device
    def repeat(x):
        return torch.as_tensor(x, device=device).repeat_interleave(6, dim=0)
    ix = torch.tensor(rows, device=device)
    columns = repeat(ends)
    # Use the demonstrated endpoints, not either wording's generated five.
    # Every wording reads its own map states at the same two physical columns.
    context = () if ranking_nodes is None else (ranking_nodes.detach()[ix[:, None], columns],)
    # Disable independent dropout masks across the two questions. This forward
    # computes only the additional preference, with the same two stops in order.
    training = critic.training
    try:
        critic.eval()
        with torch.autocast(device.type, enabled=False):
            score = critic(columns, words.detach()[ix].float(), mask[ix],
                           sites.detach().float(), repeat(split), repeat(motion).float(),
                           repeat(unique), torch.full((len(rows), 2), .5, device=device), *context)
            loss, gaps = paired_preference(score)
    finally:
        critic.train(training)
    proof = None
    if audit:
        proof = dict(rows=rows, endpoint_columns=ends, gaps=gaps.detach().tolist(),
                     loss=float(loss.detach()))
    return loss, proof

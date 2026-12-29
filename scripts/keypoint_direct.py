"""Make a direct leg compete with learned detours, using training references only."""

from collections import Counter, defaultdict
from dataclasses import replace
from functools import lru_cache

import numpy as np
import torch
from keypoint_plan import decision_geometry, destination_choice


@torch.no_grad()
def direct_plan(state, radius):
    """The same deterministic alternative for online training and deployment."""
    geometry = getattr(state, "geometry", None)
    if geometry is None:
        geometry = decision_geometry(state.index, state.here.device, radius)
    legal = state.reachable & (state.depth <= state.remaining[:, None])
    logits = state.destination.masked_fill(~legal, -torch.inf)
    end = destination_choice(logits, geometry[1])
    # The current point is legal. Its direct route has no movement before STOP.
    return [
        () if u == start else (int(state.index.rows[u]),)
        for u, start in zip(end.tolist(), state.here.tolist(), strict=True)
    ]


def ordered_error(path, anchors):
    """Smallest possible worst distance when visiting reference anchors in order."""
    xyz = np.asarray(path, dtype=np.float64)
    cost = np.zeros(len(xyz))
    for point in anchors:
        distances = np.linalg.norm(xyz - point, axis=1)
        cost = np.maximum(np.minimum.accumulate(cost), distances)
    return float(cost.min())


def edge_path(graph, route):
    points = [graph.xyz[route[0]]]
    for u, v in zip(route, route[1:]):
        points.extend(graph.edge(u, v).path[1:])
    return points


def direct_target(index, route, locations, anchors, budget, radius):
    """Allow removal only when the same endpoint preserves both reference checks."""
    from cognitive_vln.map_policy.scoring import ndtw

    start, goal = route[0], route[-1]
    if start == goal:
        return "loop", None
    shortcut = (start, *index.path(start, goal))
    if len(shortcut) - 1 > budget:
        return "budget", None
    if not anchors or not locations:
        raise ValueError("Missing human path or ordered reference anchors")
    original = edge_path(index.graph, route)
    direct = edge_path(index.graph, shortcut)
    old, new = (ndtw(path, locations, radius) for path in (original, direct))
    if not np.isfinite([old, new]).all():
        raise ValueError("Nonfinite training path agreement")
    if new < old:
        return "path", None
    before, after = (ordered_error(path, anchors) for path in (original, direct))
    if not np.isfinite([before, after]).all():
        raise ValueError("Nonfinite ordered reference distance")
    if after > before:
        return "order", None
    return "direct", dict(
        route=shortcut, ndtw=[old, new], anchor_error=[before, after]
    )


def shorten_batch(batch, index, records, compare, budget, changes, counts):
    if batch.labels is None:
        return batch
    rows = list(batch.rows)
    labels = batch.labels.clone()
    options = batch.choices
    # A direct leg can admit more alternatives than a constrained final segment.
    if options.size(-1) < batch.sites.size(1):
        options = torch.nn.functional.pad(
            options, (0, batch.sites.size(1) - options.size(-1)), value=-1
        )
    else:
        options = options.clone()
    for i, row in enumerate(rows):
        eid = row["eid"]
        n = int((labels[i] >= 0).sum())
        counts["original_points"] += n
        if n == 1:
            counts["single"] += 1
            continue
        source, ref = records[eid]
        route = tuple(row["route"])
        if (
            source != batch.source
            or ref["scene"] != batch.scene
            or ref["id"] != batch.starts[i].eid
            or n < 1
            or route[0] != batch.starts[i].node
            or route[-1] != index.rows[int(labels[i, n - 1])]
            or route[-1] not in row["stops"]
        ):
            raise ValueError("Mismatched instruction or demonstration")
        reason, proof = compare(
            route, tuple(map(tuple, ref["locations"])), tuple(map(tuple, ref["anchors"]))
        )
        counts[reason] += 1
        if proof is None:
            continue
        if eid in changes or proof["route"][-1] != route[-1]:
            raise ValueError("Duplicate or altered destination")
        valid = [
            col for col in batch.sites[i].tolist()
            if col >= 0 and index.rows[col] != route[0]
            and len(index.path(route[0], int(index.rows[col]))) <= budget
        ]
        end = index.column[route[-1]]
        if end not in valid:
            raise ValueError("The direct label is not a legal executed stop")
        labels[i].fill_(-1)
        labels[i, 0] = end
        options[i].fill_(-1)
        options[i, 0, :len(valid)] = torch.tensor(valid, dtype=options.dtype)
        rows[i] = dict(row, route=proof["route"])
        counts["removed"] += n - 1
        changes[eid] = dict(
            **proof, source=source, scene=batch.scene, original=n, column=end
        )
    width = int((labels >= 0).sum(1).max())
    labels = labels[:, :width]
    options = options[:, :width]
    if not torch.equal(
        ((options == labels[..., None]) & (options >= 0)).any(-1), labels >= 0
    ):
        raise ValueError("Missing or padded alternative in shortened batch")
    return replace(batch, rows=rows, labels=labels, choices=options)


def prepare_direct(ctx, jobs, write, exit_if_paused):
    """Preserve the original batch order, real endpoints and all instructions."""
    pending = defaultdict(list)
    for i, batch in enumerate(ctx.data):
        if batch.scene not in ctx.maps.allowed or batch.scene in ctx.maps.unseen:
            raise ValueError("Only verified training buildings can supply labels")
        if batch.labels is not None:
            pending[batch.scene].append(i)
    counts = defaultdict(Counter)
    changes = {}
    data = list(ctx.data)
    budget = ctx.c["policy"]["edge_budget"]
    radius = ctx.c["navigation"]["success_m"]
    for scene, indices in pending.items():
        exit_if_paused(ctx.out)
        index = ctx.maps.memories[scene].index
        records = {r["id"]: (src, r) for src, r in jobs(scene)}
        compare = lru_cache(maxsize=1024)(
            lambda route, locations, anchors, idx=index: direct_target(
                idx, route, locations, anchors, budget, radius
            )
        )
        for i in indices:
            batch = data[i]
            data[i] = shorten_batch(
                batch, index, records, compare, budget, changes, counts[batch.source]
            )
        compare.cache_clear()
    points = sum(int((b.labels >= 0).sum()) for b in data if b.labels is not None)
    if (
        ctx.points != sum(v["original_points"] for v in counts.values())
        or points != ctx.points - sum(v["removed"] for v in counts.values())
        or len(changes) != sum(v["direct"] for v in counts.values())
        or not changes
    ):
        raise ValueError("Inconsistent direct route supervision")
    write(ctx.out / "direct-targets.json", changes)
    ctx.data, ctx.points = data, points
    return dict(counts)

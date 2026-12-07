"""One conservative, measured recovery attempt for GPT-flagged core landmarks.

No ground truth, new masks, synthetic surface or guessed category is used.
Comparable competing clusters stay pending. A strongly dominant cluster may
be recovered; residual observations stay in the frozen audit, not silently
certified or labeled as other objects.
"""
from collections import defaultdict
from copy import deepcopy

import numpy as np
from scipy.spatial import cKDTree

from ..pipeline.surface_voxels import (FIELD, GRAPH_FIELD, GRAPH_VOXEL_M,
                                       encode_surface, decode_surface, voxel_centers)
from .observation_repair import observation_key, trim_observations

PROTOCOL = "mixed_landmark_independent_pose_surface_v1"
POSE_BIN_M = .25
MIN_POSES = 3
MIN_CELLS = 12
MIN_MASK_FRACTION = .35
MIN_DOMINANCE = 3
# Packed 21-bit world voxel coordinates; +/- one axial cell (25 mm).
NEIGHBORS = (0, -1, 1, -(1 << 21), 1 << 21, -(1 << 42), 1 << 42)


def camera_bin(obs):
    try:
        p = np.asarray(obs["values"].get("camera_xyz"), dtype=float)
        if p.shape == (3,) and np.isfinite(p).all():
            return tuple(np.floor(p / POSE_BIN_M + .5).astype(np.int64))
    except (TypeError, ValueError):
        pass
    return None


def _coherent_group(points, poses, radius):
    """Density-connected observation centers; count camera stations, not masks."""
    neighbors = cKDTree(points).query_ball_point(points, radius)
    core = {i for i, ns in enumerate(neighbors)
            if len({poses[j] for j in ns}) >= MIN_POSES}
    groups = []
    while core:
        seed = min(core)
        core.remove(seed)
        group, stack = {seed}, [seed]
        while stack:
            linked = core.intersection(neighbors[stack.pop()])
            core.difference_update(linked)
            group.update(linked)
            stack.extend(linked)
        groups.append(set(j for i in group for j in neighbors[i]))
    supports = [len({poses[j] for j in group}) for group in groups]
    ordered = sorted(range(len(groups)), key=lambda i: (-supports[i], -len(groups[i]), i))
    if not ordered:
        raise ValueError("no unique independently supported spatial cluster")
    best = ordered[0]
    # Strong dominance in independent positions, not repeated frames. Do
    # not force a partition when multiple landmarks have comparable evidence.
    if len(ordered) > 1 and supports[best] < MIN_DOMINANCE * sum(supports[i] for i in ordered[1:]):
        raise ValueError("no unique independently supported spatial cluster")
    return sorted(groups[best]), [{"independent_positions": supports[i],
                                  "observation_indices": sorted(groups[i])}
                                 for i in ordered]


def prepare(row):
    """Propose a reproducible subset of the measured per-mask 25 mm voxels."""
    obs = row["attributes"]
    eligible, points, poses, centers, widths = [], [], [], [], []
    for i, o in enumerate(obs):
        v = o["values"]
        cells = decode_surface(v.get(GRAPH_FIELD) or "")
        pose = camera_bin(o)
        if v.get("possible_reflection") or pose is None or len(cells) < MIN_CELLS:
            continue
        xyz = voxel_centers(cells, GRAPH_VOXEL_M)
        box = np.quantile(xyz, [.05, .95], axis=0)
        eligible.append(i)
        points.append(cells)
        poses.append(pose)
        centers.append(np.median(xyz[:, [0, 2]], axis=0))
        widths.append(max((box[1] - box[0])[[0, 2]]))
    if len(set(poses)) < MIN_POSES:
        raise ValueError("insufficient independent camera positions")
    # Scale by typical observed mask size, bounded to avoid joining distant
    # furniture via one huge contaminated mask.
    radius = float(np.clip(.35 * np.median(widths), .15, .35))
    group, clusters = _coherent_group(np.asarray(centers), poses, radius)
    votes = defaultdict(set)
    for j in group:
        for cell in points[j]:
            votes[cell].add(poses[j])
    stable = set()
    for cell, support in votes.items():
        nearby = support.copy()
        for offset in NEIGHBORS[1:]:
            nearby.update(votes.get(cell + offset, ()))
        if len(nearby) >= MIN_POSES:
            stable.add(cell)
    retained = []
    for j in group:
        cells = points[j] & stable
        fraction = len(cells) / len(points[j])
        if len(cells) < MIN_CELLS or fraction < MIN_MASK_FRACTION:
            continue
        i = eligible[j]
        retained.append({"index": i, "ref": obs[i]["frame"], "key": observation_key(obs[i]),
                         GRAPH_FIELD: encode_surface(voxel_centers(cells, GRAPH_VOXEL_M), GRAPH_VOXEL_M),
                         "before_voxels": len(points[j]), "after_voxels": len(cells),
                         "fraction": fraction})
    if len({camera_bin(obs[r["index"]]) for r in retained}) < MIN_POSES:
        raise ValueError("clean surface not supported by independent retained views")
    # Re-vote using ONLY the masks actually retained. No points backed only
    # by removed observations may survive.
    while True:
        votes = defaultdict(set)
        for r in retained:
            for c in decode_surface(r[GRAPH_FIELD]):
                votes[c].add(camera_bin(obs[r["index"]]))
        stable = {c for c in votes if len(set().union(*(votes.get(c+d, ()) for d in NEIGHBORS))) >= MIN_POSES}
        next_retained = []
        for r in retained:
            cells = decode_surface(r[GRAPH_FIELD]) & stable
            fraction = len(cells) / r["before_voxels"]
            if len(cells) >= MIN_CELLS and fraction >= MIN_MASK_FRACTION:
                next_retained.append({**r, GRAPH_FIELD: encode_surface(voxel_centers(cells, GRAPH_VOXEL_M), GRAPH_VOXEL_M),
                                      "after_voxels": len(cells), "fraction": fraction})
        if len({camera_bin(obs[r["index"]]) for r in next_retained}) < MIN_POSES:
            raise ValueError("insufficient stable surface after removing outlier masks")
        if next_retained == retained:
            break
        retained = next_retained
    indices = {r["index"] for r in retained}
    removed = [{"index": i, "ref": o["frame"], "key": observation_key(o),
                "reason": "outside supported clean observation group"}
               for i, o in enumerate(obs) if i not in indices]
    if not removed and all(r["before_voxels"] == r["after_voxels"] for r in retained):
        raise ValueError("mixed instance geometry did not change")
    plan = {"protocol": PROTOCOL, "removed": removed, "retained_surfaces": retained,
            "center_radius_m": radius, "pose_bin_m": POSE_BIN_M,
            "spatial_clusters": [{**c, "observation_indices": [eligible[i] for i in c["observation_indices"]]}
                                 for c in clusters],
            "min_independent_positions": MIN_POSES, "before_position": row["position"],
            "before_count": len(obs), "after_count": len(retained)}
    repaired = apply(row, plan)
    plan["after_position"] = repaired["position"]
    return plan, repaired


def apply(row, plan):
    """Replay only verified subsets; preserve original raw masks and geometry."""
    if plan.get("protocol") != PROTOCOL:
        raise ValueError("unknown mixed instance recovery protocol")
    out = deepcopy(row)
    obs = out["attributes"]
    by_index = {r["index"]: r for r in plan["retained_surfaces"]}
    removed = {r["index"] for r in plan["removed"]}
    if (len(by_index) != len(plan["retained_surfaces"]) or
            by_index.keys() & removed or by_index.keys() | removed != set(range(len(obs)))):
        raise ValueError("invalid mixed recovery observation partition")
    for i, r in by_index.items():
        o = obs[i]
        v = o["values"]
        cells = decode_surface(r[GRAPH_FIELD])
        if (o["frame"] != r["ref"] or observation_key(o) != r["key"] or
                v.get("possible_reflection") or not cells or
                not cells <= decode_surface(v.get(GRAPH_FIELD) or "")):
            raise ValueError("mixed recovery surface is not original measured evidence")
        xyz = voxel_centers(cells, GRAPH_VOXEL_M)
        bounds = np.quantile(xyz, [.05, .95], axis=0)
        v.update({GRAPH_FIELD: r[GRAPH_FIELD], FIELD: encode_surface(xyz),
                  "center_xyz": bounds.mean(axis=0).tolist(), "bounds_xyz": bounds.tolist(),
                  "mixed_recovery_surface_fraction": r["fraction"]})
    out = trim_observations(out, plan["removed"])
    out["observation_repair"]["protocol"] = PROTOCOL
    return out


def evidence_records(row, record, plan, limit):
    """Use exact frozen outlines, favoring high support and distinct positions."""
    from .observation_repair import observation_key
    entries = {**record.get("survey_views", {}), **record.get("view_images", {})}
    candidates = []
    for r in plan["retained_surfaces"]:
        i, ref = r["index"], r["ref"]
        entry = entries.get(ref, {})
        if entry.get("observation_index") == i and entry.get("observation_key") == observation_key(row["attributes"][i]):
            candidates.append(r)
    candidates.sort(key=lambda r: (-r["fraction"], -r["after_voxels"], r["index"]))
    chosen, poses, refs = [], set(), set()
    for distinct in (True, False):
        for r in candidates:
            pos = camera_bin(row["attributes"][r["index"]])
            if r["ref"] in refs or (distinct and pos in poses):
                continue
            if len(chosen) >= max(MIN_POSES, limit):
                break
            chosen.append(r)
            poses.add(pos)
            refs.add(r["ref"])
    if len(poses) < MIN_POSES:
        raise ValueError("insufficient independent frozen visual evidence for recovery")
    return chosen


def surface_image(repaired, path):
    """Orthographic XZ and XY views of measured surviving voxels, not a mask."""
    from PIL import Image, ImageDraw
    cells = set().union(*(decode_surface(o["values"][GRAPH_FIELD]) for o in repaired["attributes"]))
    xyz = voxel_centers(cells, GRAPH_VOXEL_M)
    image = Image.new("RGB", (720, 400), "#f4f4f4")
    draw = ImageDraw.Draw(image)
    scale = 300 / max(float(np.ptp(xyz, axis=0).max()), GRAPH_VOXEL_M)
    center = (xyz.min(axis=0) + xyz.max(axis=0)) / 2
    for i, (axes, label) in enumerate((((0, 2), "XZ top view"), ((0, 1), "XY elevation"))):
        cx, cy = 180 + i * 360, 200
        draw.text((i * 360 + 16, 12), label, fill="black")
        xy = (xyz[:, axes] - center[list(axes)]) * scale
        xy[:, 1] *= -1
        for x, y in xy + [cx, cy]:
            draw.ellipse((x-1, y-1, x+1, y+1), fill="#006b92")
    draw.text((16, 380), "Retained measured 25 mm cells only; no filled or inferred surface.", fill="black")
    image.save(path)

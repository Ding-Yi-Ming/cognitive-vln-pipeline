"""Offline proximity refinement without enlarging the observed free-space map."""
from collections import Counter, defaultdict
from heapq import heappop, heappush
from math import dist

import numpy as np

from ..v2.navigation import line_checked
from ..v2.coverage import pose_floor
from .annotation import approach_fact
from .evidence_trust import object_trust

NEAR_M = 1.10
PROTOCOL = "near_visibility_verified_landing_v3"


def footprint(obj):
    center = np.asarray(obj["position"], dtype=float)[[0, 2]]
    bounds = []
    for d in obj.get("detections", []):
        box = np.asarray(d.get("values", {}).get("bounds_xyz"), dtype=float)
        if box.shape == (2, 3) and np.all(np.isfinite(box)) and np.all(box[0] <= box[1]):
            bounds.append(box[:, [0, 2]])
    if bounds:
        lo = np.quantile([b[0] for b in bounds], .10, axis=0)
        hi = np.quantile([b[1] for b in bounds], .90, axis=0)
        if np.max(hi-lo) >= 1.5:
            return lo, hi
    return center, center


def approach_range(point, bounds):
    xz = np.asarray(point, dtype=float)[[0, 2]]
    return dist(xz, np.clip(xz, *bounds))


def refine_object_approaches(data, floors, observer):
    """Prefer visible, <=1.1m landings; add at most one missing landing per
    trusted entity. Only existing verified floor cells and links may be used.
    A remote sighting remains an observation, not a semantic arrival goal.
    """
    nodes, edges = data["geometry"]["nodes"], data["geometry"]["edges"]
    regions = data["semantic"]["regions"]
    floors = {f.id: f for f in floors}
    cells, stations, region_cells, blocked = {}, defaultdict(list), defaultdict(list), {}
    for f in floors.values():
        blocked[f.id] = f.blocked
    for rid, r in regions.items():
        f = floors[r["floor"]]
        for p in r.get("cells", []):
            c = tuple(p)
            if f.contains(c) and not blocked[f.id][c]:
                key = f.id, c
                # Ambiguous cell ownership cannot justify a new node.
                cells[key] = rid if key not in cells else None
    for (fid, c), rid in cells.items():
        if rid is not None:
            region_cells[fid].append(c)
    for n, row in nodes.items():
        f = floors[row["floor"]]
        stations[f.id, f.index(row["position"])].append(n)
    audit = Counter()
    next_id = len(nodes)

    def connect(f, start, rid, ref):
        nonlocal next_id
        # Find an existing node through verified links wholly in the same leaf.
        # This preserves both geometry connectivity and the reviewed region graph.
        queue = [(0., start)]
        costs, parents = {start: 0.}, {}
        while queue:
            cost, c = heappop(queue)
            if cost != costs[c]:
                continue
            anchor = next((n for n in stations[f.id, c]
                           if nodes[n].get("regions") == [rid]
                           and not nodes[n].get("generated_for_approach")), None)
            if anchor is not None:
                if c == start:
                    return anchor, False
                chain = [c]
                while chain[-1] != start:
                    chain.append(parents[chain[-1]])
                chain.reverse()
                points = [f.xyz(p) for p in chain]
                points[-1] = nodes[anchor]["position"]
                if not line_checked(f, f.xyz(c), points[-1]):
                    continue
                while f"g{next_id:05}" in nodes:
                    next_id += 1
                ident = f"g{next_id:05}"
                next_id += 1
                nodes[ident] = {"position": points[0], "floor": f.id,
                    "cell": list(start), "clearance_m": float(f.clearance[start]),
                    "adjacent": [], "regions": [rid], "roles": [], "entities": [],
                    "generated_for_approach": True, "evidence_refs": [ref]}
                radius = float(min(f.clearance[p] for p in chain))
                length = sum(dist(a, b) for a, b in zip(points, points[1:]))
                for a, b, path, route in ((ident, anchor, points, chain),
                                          (anchor, ident, points[::-1], chain[::-1])):
                    eid = f"{a}>{b}"
                    edges[eid] = {"from": a, "to": b, "path": path,
                        "cells": [list(p) for p in route], "length_m": length,
                        "clearance_m": radius, "width_estimate_m": 2*radius,
                        "status": "geometry_verified", "evidence": "verified floor links for object approach"}
                    nodes[a]["adjacent"].append(eid)
                stations[f.id, start].append(ident)
                regions[rid]["nodes"].append(ident)
                for group in data["semantic"].get("region_groups", {}).values():
                    if rid in group["leaf_regions"]:
                        group["nodes"] = sorted(set(group["nodes"]) | {ident})
                return ident, True
            for p, delta in f.neighbors(c):
                if cells.get((f.id, p)) != rid:
                    continue
                total = cost + delta
                if total < costs.get(p, float("inf")):
                    costs[p], parents[p] = total, c
                    heappush(queue, (total, p))
        return None, False

    def recover(obj, bounds):
        views = defaultdict(list)
        surfaces = defaultdict(list)
        for d in obj.get("detections", []):
            p = d.get("values", {}).get("center_xyz")
            if p is not None and d.get("frame") and len(p) == 3 and np.all(np.isfinite(p)):
                surfaces[d["frame"]].append(p)
        # A pose may not have had a graph sample within the old registration
        # tolerance at all. The raw detector/pin references still carry its
        # real camera location, so they can justify a new station.
        refs = dict.fromkeys([v["frame"] for v in obj.get("views", [])] +
                             [r for r in obj.get("evidence_refs", []) if ":" in r])
        owner = regions.get(obj.get("region"), {})
        for ref in refs:
            try:
                pose = observer.pose(ref)
            except KeyError:
                continue
            f = pose_floor(list(floors.values()), pose)
            if (f is not None and (not owner or owner["floor"] == f.id)
                    and abs(f.xyz(f.index(pose))[1]-pose[1]) <= .22):
                views[f.id].append((ref, pose))
        # First reuse a verified existing station; then prefer real observed
        # pose cells; only then search other supported near cells. The ray
        # budget is local and bounded, independent of GPT.
        candidates = []
        for fid, refs in views.items():
            f = floors[fid]
            # Vectorized local radius filter; do not scan all graph paths.
            pool = region_cells[fid]
            if not pool or f.links is None:
                continue
            xz = (np.asarray(pool) + f.origin + .5)*f.cell
            if f.offsets is not None:
                xz += f.offsets[tuple(np.asarray(pool).T)]
            gaps = np.linalg.norm(xz - np.clip(xz, *bounds), axis=1)
            for i in np.flatnonzero(gaps <= NEAR_M + 1e-8):
                c = pool[i]
                choices = stations.get((fid, c), [])
                if choices:
                    n = min(choices)
                    point = nodes[n]["position"]
                else:
                    n = None
                    point = f.xyz(c)
                if approach_range(point, bounds) > NEAR_M + 1e-8:
                    continue
                nearby = sorted((dist(p, point), ref, p) for ref, p in refs
                                if dist(p, point) <= .95)
                if not nearby:
                    continue
                direct = any(f.index(p) == c and d <= min(.15, f.cell*1.5)
                             for d, _, p in nearby)
                candidates.append((0 if n else 1 if direct else 2,
                                   approach_range(point, bounds), fid, c, n, point, nearby))
        ray_candidates = 0
        for priority, _, fid, c, node, point, nearby in sorted(candidates, key=lambda x: x[:4]):
            f = floors[fid]
            proof = next(((ref, p, "registered_observation") for d, ref, p in nearby
                          if f.index(p) == c and d <= min(.15, f.cell*1.5)
                          and line_checked(f, p, point)), None)
            if proof is None:
                if ray_candidates >= 64:
                    continue
                ray_candidates += 1
                for _, ref, p in nearby[:12]:
                    if not line_checked(f, p, point):
                        continue
                    if any(observer.depth_visible_at(ref, point, q)
                           for q in surfaces.get(ref, [obj["position"]])):
                        proof = ref, p, "rgbd_sightline"
                        break
            if proof is None:
                continue
            ref, pose, method = proof
            generated = False
            if node is None:
                node, generated = connect(f, c, cells[fid, c], ref)
            if node is not None:
                audit["generated_nodes" if generated else "reused_existing_nodes"] += 1
                return approach_fact(nodes, obj["position"], node,
                    evidence_ref=ref, visibility_method=method, approach_role="primary",
                    observation_offset_m=round(dist(pose, nodes[node]["position"]), 3),
                    status="observation_supported_landing")
        return None

    for eid, obj in sorted(data["semantic"]["entities"].items()):
        if obj.get("position") is None or object_trust(obj) == "rejected":
            continue
        bounds = footprint(obj)
        others, near, far = [], [], []
        for t in obj.get("targets", []):
            if t["kind"] not in {"near_landmark", "observe_landmark"}:
                others.append(t)
                continue
            if t["node"] not in nodes:
                continue
            station = nodes[t["node"]]
            f = floors[station["floor"]]
            cell = f.index(station["position"])
            if not f.contains(cell) or blocked[f.id][cell]:
                continue
            gap = approach_range(station["position"], bounds)
            t["approach_range_m"] = round(gap, 3)
            owner = regions.get(obj.get("region"), {})
            same_floor = not owner or owner["floor"] == f.id
            t["approach_quality"] = "near" if same_floor and gap <= NEAR_M + 1e-8 else "observation_only"
            t["kind"] = "near_landmark" if t["approach_quality"] == "near" else "observe_landmark"
            (near if t["approach_quality"] == "near" else far).append(t)
        trusted = object_trust(obj) in {"verified", "reliable"}
        audit["localized_entities"] += 1
        audit["trusted_entities"] += trusted
        audit["near_before"] += bool(near)
        audit["trusted_near_before"] += trusted and bool(near)
        if trusted and not near:
            recovered = recover(obj, bounds)
            if recovered is not None:
                recovered.update(approach_quality="near", approach_range_m=round(
                    approach_range(nodes[recovered["node"]]["position"], bounds), 3))
                near.append(recovered)
        if near:
            obj.pop("approach_refinement_reason", None)
            near.sort(key=lambda t: (t["approach_range_m"], t["node"]))
            for i, t in enumerate(near):
                t["approach_role"] = "primary" if i == 0 else "alternative"
            obj["targets"] = near + others
            obj["anchor"] = near[0]["node"]
            audit["near_after"] += 1
            audit["trusted_near_after"] += trusted
            obj["approach_state"] = "near"
        else:
            far.sort(key=lambda t: (t["approach_range_m"], t["node"]))
            for i, t in enumerate(far):
                t["approach_role"] = "primary" if i == 0 else "alternative"
            obj["targets"] = far + others
            obj["anchor"] = far[0]["node"] if far else (others[0]["node"] if others else None)
            obj["approach_state"] = "observation_only" if far else "no_visible_landing"
            obj["approach_refinement_reason"] = "no_supported_near_landing" if trusted else "unconfirmed_entity_no_new_node"
            audit[obj["approach_state"]] += 1
    data["source"]["object_approach_protocol"] = PROTOCOL
    data.setdefault("semantic_observation_audit", {})["approach_refinement"] = {
        "near_threshold_m": NEAR_M, **{k: audit[k] for k in (
            "localized_entities", "trusted_entities", "near_before", "near_after",
            "trusted_near_before", "trusted_near_after",
            "generated_nodes", "reused_existing_nodes", "observation_only", "no_visible_landing")}}
    return data

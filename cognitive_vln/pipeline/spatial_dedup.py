"""Position and instance-evidence consolidation for the offline object layer."""
from collections import defaultdict
from math import isfinite

import numpy as np
from scipy.spatial import cKDTree

from ..sam31_detector import UNLABELED
from .object_fusion import LARGE_OBJECTS, summarize_observations, landmark_hint_conflict
from .surface_voxels import profile, repeated_surface_match, overlap


SAM31_SPATIAL_MERGE_M = .40
SPATIAL_PROTOCOL = "observed_surface_voxel_instance_v4"


def _box(value):
    if value is None:
        return None
    box = np.asarray(value, dtype=float)
    return box if box.shape == (2, 3) and np.isfinite(box).all() and np.all(box[1] >= box[0]) else None


def _observations(row):
    by_frame = defaultdict(list)
    boxes = []
    for obs in row.get("attributes", []):
        v = obs["values"]
        box = _box(v.get("bounds_xyz"))
        if box is None:
            continue
        boxes.append(box)
        poly = np.asarray(v.get("polygon", []), dtype=float)
        if poly.ndim == 2 and poly.shape[1] == 2 and len(poly) >= 3 and np.isfinite(poly).all():
            by_frame[obs["frame"]].append((box, poly.min(axis=0), poly.max(axis=0)))
    extent = (np.array([np.quantile(np.array(boxes)[:, 0], .10, axis=0),
                        np.quantile(np.array(boxes)[:, 1], .90, axis=0)]) if boxes else None)
    return by_frame, extent


def _distinct(a, b):
    # A single frame can depict two different physical objects. Require both
    # disjoint image support and distinct 3-D support, not just two SAM masks.
    for frame in a.keys() & b.keys():
        for box_a, lo_a, hi_a in a[frame]:
            for box_b, lo_b, hi_b in b[frame]:
                if not np.any(np.maximum(lo_a, lo_b) - np.minimum(hi_a, hi_b) > .01):
                    continue
                gap = np.linalg.norm(np.maximum(np.maximum(box_a[0]-box_b[1], box_b[0]-box_a[1]), 0.))
                center_gap = np.linalg.norm(box_a.mean(axis=0)-box_b.mean(axis=0))
                if gap >= .04 and center_gap >= .15:
                    return True
    return False


def _extent_match(a, b, center_gap):
    if a is None or b is None or center_gap > 1.10:
        return False
    # Thin TV/curtain surfaces need depth-noise padding; substantial bilateral
    # overlap prevents simply joining nearby large objects or parallel surfaces.
    size_a, size_b = a[1]-a[0], b[1]-b[0]
    if min(np.linalg.norm(size_a), np.linalg.norm(size_b)) < .45:
        return False
    if center_gap > .45 + .40*min(np.linalg.norm(size_a), np.linalg.norm(size_b)):
        return False
    small_share, large_share = _extent_overlap(a, b)
    return small_share >= .55 and large_share >= .20


def _extent_overlap(a, b):
    ex_a, ex_b = np.maximum(a[1]-a[0], .08), np.maximum(b[1]-b[0], .08)
    ma, mb = a.mean(axis=0), b.mean(axis=0)
    overlap = np.maximum(0., np.minimum(ma+ex_a/2, mb+ex_b/2)-np.maximum(ma-ex_a/2, mb-ex_b/2))
    inter = np.prod(overlap)
    va, vb = np.prod(ex_a), np.prod(ex_b)
    return inter/min(va, vb), inter/max(va, vb)



def continuous_furniture_replay_match(item, reviewed, policy):
    """Preserve reviewed identities only on measured repeated surface support."""
    label = item.get("category")
    if label not in LARGE_OBJECTS or reviewed.get("category") != label:
        return False
    prior = {"attributes": reviewed.get("detections", [])}
    return (repeated_surface_match(profile(item.get("attributes", []), label),
                                   profile(prior["attributes"], label))
            and not _distinct(_observations(item)[0], _observations(prior)[0]))


def consolidate_spatial_entities(entities, policy, radius_m=SAM31_SPATIAL_MERGE_M, *, method="legacy"):
    """Conservatively fuse only measured, repeatedly overlapping large surfaces.

    No AABB-only association, distance fallback, fixed furniture-size cap or
    semantic alias merge for SAM large instances. Ambiguity survives for the
    separate group-level GPT reviewer. Ordinary objects keep the 40cm rule.
    """
    if not isfinite(radius_m) or radius_m <= 0:
        raise ValueError("spatial merge radius must be finite and positive")
    if method != "legacy":
        from .mask_graph_fusion import consolidate_mask_graph
        return consolidate_mask_graph(entities, policy, method=method)
    groups = defaultdict(list)
    for eid, row in sorted(entities.items()):
        if row.get("source") not in {"sam31_rgbd", "yoloe_rgbd"} or row.get("kind") != "landmark":
            continue
        point = row.get("position")
        if point is not None and np.shape(point) == (3,) and np.isfinite(point).all():
            groups[(row["category"].strip().lower(), row["source"])].append((eid, point))
    clusters, blocked, extent_edges, surface_edges = [], [], [], []
    missing_surface = 0
    for (label, source), rows in sorted(groups.items()):
        large = label in LARGE_OBJECTS | {UNLABELED} and source == "sam31_rgbd"
        measured = [profile(entities[eid].get("attributes", []), label) for eid, _ in rows] if large else []
        if large:
            missing_surface += sum(not pr[0] for pr in measured)
        if len(rows) < 2:
            continue
        points = np.asarray([p for _, p in rows], dtype=float)
        evidence = [_observations(entities[eid]) for eid, _ in rows]
        parent = list(range(len(rows)))
        members = {i: {i} for i in range(len(rows))}
        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        candidates = []
        compatible = set()
        if large:
            # Inverted measured-surface index: no pair has to be compared
            # unless it actually shares occupied surface cells. No size cap.
            by_cell = defaultdict(list)
            shared = defaultdict(int)
            for i, pr in enumerate(measured):
                for cell in pr[0]:
                    for j in by_cell[cell]:
                        shared[j, i] += 1
                    by_cell[cell].append(i)
            for (i, j), n in shared.items():
                if n < 12 or not repeated_surface_match(measured[i], measured[j]):
                    continue
                compatible.add((i,j))
                _, small, large_share, iou = overlap(measured[i][0], measured[j][0])
                candidates.append((0, -iou, float(np.linalg.norm(points[i]-points[j])), i, j))
        else:
            search = max(radius_m, 1.10) if label in LARGE_OBJECTS else radius_m
            for i,j in cKDTree(points).query_pairs(search):
                gap = float(np.linalg.norm(points[i]-points[j]))
                if gap <= radius_m:
                    candidates.append((1, 0., gap, i,j))
                elif label in LARGE_OBJECTS and _extent_match(evidence[i][1], evidence[j][1], gap):
                    candidates.append((2, -_extent_overlap(evidence[i][1],evidence[j][1])[0],gap,i,j))
        extended_components = set()
        for mode, score, gap, i,j in sorted(candidates):
            a,b = root(i),root(j)
            if a == b:
                continue
            # Complete-link measured support prevents a single noisy mask
            # bridging distinct large objects. GPT handles true longer chains.
            if large and any(tuple(sorted((x,y))) not in compatible for x in members[a] for y in members[b]):
                continue
            conflict = next(((x,y) for x in sorted(members[a]) for y in sorted(members[b])
                             if _distinct(evidence[x][0], evidence[y][0]) or any(
                                 landmark_hint_conflict(u["values"],v["values"],same_view=u["frame"]==v["frame"])
                                 for u in entities[rows[x][0]].get("attributes",[])
                                 for v in entities[rows[y][0]].get("attributes",[]))), None)
            if conflict is not None:
                x,y=conflict
                blocked.append({"category": label, "pair": [rows[i][0], rows[j][0]],
                                "distinct_evidence": [rows[x][0],rows[y][0]], "distance_m": gap})
                continue
            extended = mode == 2 or a in extended_components or b in extended_components
            if extended and any(np.linalg.norm(points[x]-points[y]) > radius_m and not
                                _extent_match(evidence[x][1],evidence[y][1],np.linalg.norm(points[x]-points[y]))
                                for x in members[a] for y in members[b]):
                continue
            if large:
                surface_edges.append({"category": label,"pair":[rows[i][0],rows[j][0]],"distance_m":gap,"voxel_iou":-score})
            elif mode == 2:
                extent_edges.append({"category":label,"pair":[rows[i][0],rows[j][0]],"distance_m":gap})
            keep,drop=min(a,b),max(a,b)
            if extended:
                extended_components.discard(drop);extended_components.add(keep)
            parent[drop]=keep;members[keep].update(members.pop(drop))
        components=defaultdict(list)
        for i,(eid,_) in enumerate(rows):
            components[root(i)].append(eid)
        clusters.extend((label,ids) for ids in components.values() if len(ids)>1)

    before = len(entities)
    audit = []
    for label, ids in clusters:
        # Preserve the most strongly supported ID; deterministic tie-break.
        keeper = min(ids, key=lambda eid: (
            entities[eid].get("category") != label,
            -len(entities[eid].get("views", [])), -entities[eid].get("confidence", 0.), eid))
        rows = [entities[eid] for eid in ids]
        merged = entities[keeper]
        merged["views"] = sorted({v for r in rows for v in r.get("views", [])})
        merged["evidence_refs"] = sorted({v for r in rows for v in r.get("evidence_refs", [])})
        merged["anchors"] = sorted({a for r in rows for a in r.get("anchors", [])})
        # Keep ALL original observations, including same-frame masks. The
        # evidence scorer counts at most one vote per frame / view direction.
        merged["attributes"] = [obs for r in rows for obs in r.get("attributes", [])]
        centers = [obs["values"]["center_xyz"] for obs in merged["attributes"]
                   if obs["values"].get("center_xyz") is not None]
        merged["position"] = np.median(centers or [r["position"] for r in rows], axis=0).tolist()
        merged["instance_observations"] = len(merged["views"])
        merged["merged_entity_ids"] = sorted({old for r, eid in zip(rows, ids)
                                                   for old in [eid, *r.get("merged_entity_ids", [])]})
        if any(obs["values"].get("category") for obs in merged["attributes"]):
            winner, confidence, evidence = summarize_observations(merged["attributes"], policy)
            merged["category"], merged["confidence"], merged["detector_evidence"] = winner, confidence, evidence
        else:
            merged["confidence"] = max(r.get("confidence", 0.) for r in rows)
        for eid in ids:
            if eid != keeper:
                del entities[eid]
        audit.append({"category": label, "retained_id": keeper, "merged_ids": ids,
                      "position": merged["position"], "observations": len(merged["attributes"])})
    return {"protocol": SPATIAL_PROTOCOL, "radius_m": radius_m, "before": before,
            "after": len(entities), "removed_entities": before-len(entities),
            "merged_clusters": len(audit), "clusters": audit,
            "blocked_distinct_pairs": blocked, "extent_merge_edges": extent_edges,
            "blocked_distinct_count": len(blocked), "extent_merge_count": len(extent_edges),
            "surface_merge_edges": surface_edges, "surface_merge_count": len(surface_edges),
            "large_entities_without_surface": missing_surface,
            "continuous_furniture_edges": surface_edges,
            "continuous_furniture_merge_count": len(surface_edges),
            "ambiguous_sofa_edges": [], "ambiguous_sofa_merge_count": 0}


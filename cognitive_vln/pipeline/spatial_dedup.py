"""Position-only same-category consolidation for the offline SAM object layer."""
from collections import defaultdict
from math import isfinite

import numpy as np
from scipy.spatial import cKDTree

from .object_fusion import summarize_observations


SAM31_SPATIAL_MERGE_M = .40
SPATIAL_PROTOCOL = "same_category_xyz_connected_components_v1"


def consolidate_spatial_entities(entities, policy, radius_m=SAM31_SPATIAL_MERGE_M):
    """Merge every same-category pair within radius_m in full XYZ (metres).

    Apply the rule to the existing RGB-D entities before publishing the map.
    Do not require bounding-box overlap or distinct views: a same-frame
    duplicate can also be merged. Connected components make the rule transitive
    and independent of encounter order. Leave different categories and entities
    without a finite 3-D location alone; no room labels or ground truth are used.
    """
    if not isfinite(radius_m) or radius_m <= 0:
        raise ValueError("spatial merge radius must be finite and positive")
    groups = defaultdict(list)
    for eid, row in sorted(entities.items()):
        if row.get("source") not in {"sam31_rgbd", "yoloe_rgbd"} or row.get("kind") != "landmark":
            continue
        point = row.get("position")
        if point is not None and np.shape(point) == (3,) and np.isfinite(point).all():
            groups[row["category"].strip().lower()].append((eid, point))

    clusters = []
    for label, rows in sorted(groups.items()):
        if len(rows) < 2:
            continue
        points = np.asarray([p for _, p in rows], dtype=float)
        parent = list(range(len(rows)))

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i, j in sorted(cKDTree(points).query_pairs(radius_m)):
            a, b = root(i), root(j)
            if a != b:
                parent[max(a, b)] = min(a, b)
        components = defaultdict(list)
        for i, (eid, _) in enumerate(rows):
            components[root(i)].append(eid)
        clusters.extend((label, ids) for ids in components.values() if len(ids) > 1)

    before = len(entities)
    audit = []
    for label, ids in clusters:
        # Preserve the most strongly supported ID; deterministic tie-break.
        keeper = min(ids, key=lambda eid: (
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
            "merged_clusters": len(audit), "clusters": audit}

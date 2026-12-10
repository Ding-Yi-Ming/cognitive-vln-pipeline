"""Point-only visual landmarks; no depth completion, plane or surface fusion.

A point is an approximate acquired foreground sample, not a measured object
extent. With no such sample, preserve the RGB observation and leave XYZ null.
The downstream graph can link the observation to an existing viewing station.
"""
from math import dist

import numpy as np

from ..habitat import camera_points

POINT_MODE = "semantic_point_only_v1"


def point_only(row):
    return row.get("localization_mode") == POINT_MODE


def point_from_mask(depth, v, u, valid, camera, max_depth):
    """Pick one actual near-foreground return; never use transmitted background.

    This is deliberately a cheap depth check, not a recovery of geometry.
    If there is no nearby background reference or no distinct nearer samples,
    the position stays unknown. Do not fill it with the camera position.
    """
    info = {"method": POINT_MODE, "mask_pixels": len(u),
            "valid_depth_pixels": int(np.count_nonzero(valid)),
            "point_depth_pixels": 0}
    if len(u) < 3 or np.count_nonzero(valid) < 3:
        return None, {**info, "point_reason": "no_measured_point"}
    h, w = depth.shape
    pad = max(2, min(16, int(.1 * max(np.ptp(u), np.ptp(v)))))
    y0, y1 = max(0, int(v.min()) - pad), min(h, int(v.max()) + pad + 1)
    x0, x1 = max(0, int(u.min()) - pad), min(w, int(u.max()) + pad + 1)
    exterior = np.ones((y1-y0, x1-x0), bool)
    exterior[v-y0, u-x0] = False
    rim = depth[y0:y1, x0:x1][exterior]
    rim = rim[np.isfinite(rim) & (rim > .15) & (rim < max_depth)]
    if len(rim) < 3:
        return None, {**info, "point_reason": "no_local_depth_reference"}
    z = depth[v, u]
    reference = float(np.median(rim))
    ids = np.flatnonzero(valid & (z < reference - .08))
    if len(ids) < 3:
        return None, {**info, "point_reason": "no_distinct_foreground"}
    # Choose a measured sample near the median foreground depth and pixel
    # center. Do not project the center pixel with another pixel's depth.
    median_z = float(np.median(z[ids]))
    band = ids[np.abs(z[ids]-median_z) <= max(.08, .04*median_z)]
    if len(band) < 3:
        return None, {**info, "point_reason": "unstable_foreground_depth"}
    k = int(band[np.argmin((u[band]-np.median(u[band]))**2 +
                           (v[band]-np.median(v[band]))**2)])
    point = camera_points(u[k:k+1], v[k:k+1], z[k:k+1], camera)[0].tolist()
    return point, {**info, "point_reason": "approximate_measured_foreground",
                   "point_depth_pixels": len(band),
                   "median_range_m": float(dist(point, camera["position"]))}


def representative_point(observations):
    """Keep an acquired point, not an invented mean or object bounding box."""
    points = [o["values"]["center_xyz"] for o in observations
              if o["values"].get("center_xyz") is not None]
    if not points:
        return None
    median = np.median(points, axis=0)
    return min(points, key=lambda p: dist(p, median))


def merge_point_observations(entities, policy, max_gap=.35):
    """Conservative same-hint point deduplication outside MaskClustering.

    Never merge co-visible masks, unlocalized observations, or a point that
    matches several possible identities. Every measured point of a cluster
    must agree; do not chain distant points. Duplicates are preferable to
    wrongly collapsing distinct objects. Existing measured instances are
    never changed by a point observation.
    """
    from .object_fusion import summarize_observations
    raw = sorted(eid for eid, row in entities.items() if point_only(row))
    kept = []
    merges = []
    def hint(row):
        values = row["attributes"][0]["values"]
        return values.get("proposal_hint") or values.get("discovery_category")
    for eid in raw:
        row = entities[eid]
        p, label = row["position"], hint(row)
        matches = []
        if p is not None and label:
            for other in kept:
                target = entities[other]
                if hint(target) != label or set(row["views"]) & set(target["views"]):
                    continue
                points = [o["values"].get("center_xyz") for o in target["attributes"]]
                if points and all(q is not None and dist(p, q) <= max_gap for q in points):
                    matches.append(other)
        if len(matches) != 1:
            kept.append(eid)
            continue
        other = matches[0]
        target = entities[other]
        target["attributes"].extend(row["attributes"])
        for field in ("views", "evidence_refs", "anchors"):
            target[field] = sorted(set(target[field]) | set(row[field]))
        target["position"] = representative_point(target["attributes"])
        target["instance_observations"] = len(target["views"])
        target["category"], target["confidence"], target["detector_evidence"] = summarize_observations(
            target["attributes"], policy)
        target.setdefault("merged_entity_ids", [other]).append(eid)
        merges.append({"retained_id": other, "merged_id": eid})
        del entities[eid]
    return {"protocol": POINT_MODE, "observations": len(raw), "landmarks": len(kept),
            "approximate_xyz": sum(entities[e]["position"] is not None for e in kept),
            "view_only": sum(entities[e]["position"] is None for e in kept),
            "merged_observations": merges}

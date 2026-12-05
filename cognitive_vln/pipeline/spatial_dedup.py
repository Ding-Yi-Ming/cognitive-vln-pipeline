"""Position and instance-evidence consolidation for the offline object layer."""
from collections import defaultdict
from math import isfinite

import numpy as np
from scipy.spatial import cKDTree

from .object_fusion import LARGE_OBJECTS, summarize_observations


SAM31_SPATIAL_MERGE_M = .40
SPATIAL_PROTOCOL = "xyz_extent_and_continuous_furniture_v3"
# Connected furniture can be several metres long. These are whole-component
# horizontal diagonal limits, NOT a new distance-only merge threshold.
CONTINUOUS_FURNITURE_SPAN_M = {"sofa": 4.8, "bed": 3.4}
SOFA_AMBIGUOUS_LABELS = frozenset({"bed", "bench", "chair", "armchair"})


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



def _furniture_profile(row, label, policy):
    """Use only same-label, depth-backed, non-reflection geometry."""
    frames, boxes = [], []
    for obs in row.get("attributes", []):
        v = obs["values"]
        if (v.get("category") != label or v.get("possible_reflection")
                or v.get("depth_supported_pixels", 0) < policy["min_depth_pixels"]):
            continue
        box = _box(v.get("bounds_xyz"))
        if box is not None:
            frames.append(obs["frame"])
            boxes.append(box)
    if not boxes:
        return None
    boxes = np.asarray(boxes)
    extent = np.array([np.quantile(boxes[:, 0], .10, axis=0),
                       np.quantile(boxes[:, 1], .90, axis=0)])
    return extent, boxes, np.asarray(frames)


def _floor_overlap(a, b):
    """Broadcastable XZ area overlap and vertical intersection.

    The 6 cm minimum thickness only compensates for thin reconstructed
    surfaces; a nontrivial intersection area is still required.
    """
    sa, sb = np.maximum(a[..., 1, :] - a[..., 0, :], .06), np.maximum(b[..., 1, :] - b[..., 0, :], .06)
    ma, mb = a.mean(axis=-2), b.mean(axis=-2)
    overlap = np.maximum(0., np.minimum(ma+sa/2, mb+sb/2) - np.maximum(ma-sa/2, mb-sb/2))
    area = overlap[..., 0] * overlap[..., 2]
    share = area / np.minimum(sa[..., 0] * sa[..., 2], sb[..., 0] * sb[..., 2])
    return share, overlap[..., 1], area


def _furniture_span(profiles):
    extents = np.asarray([p[0] for p in profiles if p is not None])
    if not len(extents):
        return 0.
    size = extents[:, 1, :].max(axis=0) - extents[:, 0, :].min(axis=0)
    return float(np.linalg.norm(size[[0, 2]]))


def _furniture_match(a, b, max_span, *, strict=False):
    """Positive links require robust overlap AND corroborating raw masks.

    A large union AABB alone is not evidence: actual per-view XYZ bounds
    must repeatedly agree. Do not promote one-view fragments on proximity.
    """
    if a is None or b is None or _furniture_span([a, b]) > max_span:
        return None
    share, height, area = _floor_overlap(a[0], b[0])
    if share < (.45 if strict else .15) or height < .06 or area < .02:
        return None
    if min(len(set(a[2])), len(set(b[2]))) < 2:
        return None
    # Chunk the pairwise comparisons so repeated observations do not create
    # a quadratic-size temporary array.
    left, right = set(), set()
    for start in range(0, len(a[1]), 128):
        for end in range(0, len(b[1]), 128):
            aa, bb = a[1][start:start+128], b[1][end:end+128]
            s, h, ar = _floor_overlap(aa[:, None], bb[None, :])
            mask = (s >= (.35 if strict else .20)) & (h >= .06) & (ar >= .02)
            left.update(a[2][start:start+128][mask.any(axis=1)])
            right.update(b[2][end:end+128][mask.any(axis=0)])
            if min(len(left), len(right)) >= 2:
                return float(share)
    return None


def continuous_furniture_replay_match(item, reviewed, policy):
    """Match newly consolidated evidence against a previously reviewed map ID.

    A large object's median position can shift when its missing end is
    discovered. Do not add a duplicate just because the old center is distant.
    This stricter match requires the same confirmed label and both sets of
    observations, rather than replacing the existing review decision.
    """
    label = item.get("category")
    span = CONTINUOUS_FURNITURE_SPAN_M.get(label)
    if span is None or reviewed.get("category") != label:
        return False
    prior = {"attributes": reviewed.get("detections", [])}
    if _furniture_match(_furniture_profile(item, label, policy),
                        _furniture_profile(prior, label, policy), span, strict=True) is None:
        return False
    return not _distinct(_observations(item)[0], _observations(prior)[0])


def _ambiguous_sofa(row, policy):
    """Only attach a genuinely ambiguous label to an established sofa.

    Ordinary chairs/beds and previously confirmed entities are not
    reclassified merely because some masks were called sofa.
    """
    if (row.get("category") not in SOFA_AMBIGUOUS_LABELS
            or row.get("status") in {"confirmed", "corrected", "gpt_observed", "verified", "gpt_confirmed", "gpt_corrected"}
            or row.get("detector_evidence", {}).get("tier") == "reliable"):
        return False
    frames, sofa_frames = set(), set()
    for obs in row.get("attributes", []):
        v = obs["values"]
        if (not v.get("category") or v.get("possible_reflection")
                or v.get("depth_supported_pixels", 0) < policy["min_depth_pixels"]
                or _box(v.get("bounds_xyz")) is None):
            continue
        frames.add(obs["frame"])
        if v["category"] == "sofa":
            sofa_frames.add(obs["frame"])
    return len(sofa_frames) >= 3 and len(sofa_frames) / max(1, len(frames)) >= .60


def consolidate_spatial_entities(entities, policy, radius_m=SAM31_SPATIAL_MERGE_M):
    """Keep the 40 cm rule unless co-visible evidence contradicts it.

    Sofa/bed fragments can form a bounded component of positively overlapping
    depth-backed views; opposite ends need not overlap one another. All
    components retain the co-visible distinct-object veto. Other categories
    retain the previous 40 cm / bilateral extent rules.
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
    blocked = []
    extent_edges = []
    furniture_edges = []
    alias_edges = []
    # Ambiguous alternate labels stay in their own groups unless they have a
    # unique, positively supported sofa component; never bridge two sofas.
    # Resolve sofas first so attached aliases are excluded from later groups.
    attached = set()
    for label, rows in sorted(groups.items(), key=lambda item: (item[0] != "sofa", item[0])):
        rows = [(eid, point) for eid, point in rows if eid not in attached]
        if not rows or (len(rows) < 2 and label != "sofa"):
            continue
        points = np.asarray([p for _, p in rows], dtype=float)
        parent = list(range(len(rows)))

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        evidence = [_observations(entities[eid]) for eid, _ in rows]
        span = CONTINUOUS_FURNITURE_SPAN_M.get(label)
        profiles = [_furniture_profile(entities[eid], label, policy) for eid, _ in rows] if span else []
        members = {i: {i} for i in range(len(rows))}
        candidates = []
        extended_components = set()
        furniture_components = set()
        search_radius = max(radius_m, span or (1.10 if label in LARGE_OBJECTS else radius_m))
        for i, j in cKDTree(points).query_pairs(search_radius):
            gap = float(np.linalg.norm(points[i]-points[j]))
            connected = _furniture_match(profiles[i], profiles[j], span) if span else None
            if connected is not None:
                candidates.append((0, -connected, gap, i, j))
            elif gap <= radius_m:
                # For supported sofas/beds, disjoint measured footprints do
                # not become one object just because centers are close.
                if span and profiles[i] is not None and profiles[j] is not None:
                    share, height, area = _floor_overlap(profiles[i][0], profiles[j][0])
                    if share < .10 or height < .04 or area < .01:
                        continue
                candidates.append((1, 0., gap, i, j))
            elif not span and label in LARGE_OBJECTS and _extent_match(evidence[i][1], evidence[j][1], gap):
                candidates.append((2, -_extent_overlap(evidence[i][1], evidence[j][1])[0], gap, i, j))
        for mode, score, gap, i, j in sorted(candidates):
            furniture = mode == 0
            extended = mode == 2
            a, b = root(i), root(j)
            if a == b:
                continue
            continuous = furniture or a in furniture_components or b in furniture_components
            if span and _furniture_span([profiles[x] for x in members[a] | members[b]]) > span:
                continue
            if continuous and not furniture:
                # Only positive-overlap links may extend a furniture group;
                # a legacy center-only association cannot create a bridge.
                continue
            conflict = next(((x, y) for x in sorted(members[a]) for y in sorted(members[b])
                             if _distinct(evidence[x][0], evidence[y][0])), None)
            if conflict is not None:
                x, y = conflict
                blocked.append({"category": label, "pair": [rows[i][0], rows[j][0]],
                                "distinct_evidence": [rows[x][0], rows[y][0]], "distance_m": gap})
                continue
            # Extended associations must be coherent across the entire component,
            # unlike the historical uncontradicted 40 cm connected components.
            # Prevent a row of adjacent curtains/sofas chaining indefinitely.
            if (extended or a in extended_components or b in extended_components) and any(
                np.linalg.norm(points[x]-points[y]) > radius_m and not
                _extent_match(evidence[x][1], evidence[y][1], np.linalg.norm(points[x]-points[y]))
                for x in members[a] for y in members[b]):
                continue
            if furniture:
                furniture_edges.append({"category": label, "pair": [rows[i][0], rows[j][0]],
                                        "distance_m": gap, "footprint_overlap": -score})
            if extended:
                extent_edges.append({"category": label, "pair": [rows[i][0], rows[j][0]], "distance_m": gap})
            keep, drop = min(a,b), max(a,b)
            if extended or a in extended_components or b in extended_components:
                extended_components.discard(drop)
                extended_components.add(keep)
            if continuous:
                furniture_components.discard(drop)
                furniture_components.add(keep)
            parent[drop] = keep
            members[keep].update(members.pop(drop))
        components = defaultdict(list)
        for i, (eid, _) in enumerate(rows):
            components[root(i)].append(eid)
        if label == "sofa":
            # Attach an ambiguous fragment only when exactly one established
            # sofa component has a strict positive connection. Never use an
            # alias to join two components or extend towards another alias.
            aliases = []
            for other_label in sorted(SOFA_AMBIGUOUS_LABELS):
                for eid, _ in groups.get(other_label, []):
                    row = entities[eid]
                    if not _ambiguous_sofa(row, policy):
                        continue
                    profile = _furniture_profile(row, "sofa", policy)
                    alias_evidence = _observations(row)[0]
                    matches = []
                    for group in sorted(components):
                        indices = members[group]
                        scores = [_furniture_match(profiles[x], profile, span, strict=True) for x in indices]
                        if not any(score is not None for score in scores):
                            continue
                        if any(_distinct(evidence[x][0], alias_evidence) for x in indices):
                            continue
                        if _furniture_span([profile, *[profiles[x] for x in indices]]) > span:
                            continue
                        matches.append(group)
                    if len(matches) == 1:
                        aliases.append((eid, matches[0], profile, alias_evidence))
            accepted = defaultdict(list)
            for eid, group, profile, alias_evidence in aliases:
                previous = accepted[group]
                if (_furniture_span([profile, *[profiles[x] for x in members[group]],
                                     *[p for _, p, _ in previous]]) > span
                        or any(_distinct(alias_evidence, ev) for _, _, ev in previous)):
                    continue
                attached.add(eid)
                previous.append((eid, profile, alias_evidence))
                alias_edges.append({"category": "sofa", "pair": [components[group][0], eid],
                                    "original_category": entities[eid]["category"]})
            for group, aliases_in_group in accepted.items():
                components[group].extend(eid for eid, _, _ in aliases_in_group)
        clusters.extend((label, ids) for ids in components.values() if len(ids) > 1)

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
            "continuous_furniture_edges": furniture_edges,
            "continuous_furniture_merge_count": len(furniture_edges),
            "ambiguous_sofa_edges": alias_edges, "ambiguous_sofa_merge_count": len(alias_edges)}

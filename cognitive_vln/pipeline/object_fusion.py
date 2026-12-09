"""Geometry-first RGB-D instance association and transparent detector evidence."""
from math import cos, radians

import numpy as np


PROTOCOL = "rgbd_geometry_first_label_evidence_v5_material_surface"
LARGE_OBJECTS = frozenset({"bed", "sofa", "television", "cabinet", "counter", "curtain",
                           "shelf", "bookshelf", "table", "dining table", "coffee table",
                           "desk", "bathtub", "bench", "fireplace", "piano"})

DEFAULT_POLICY = {
    "min_confidence": .45, "min_independent_views": 2,
    "min_label_share": .70, "min_label_margin": .20,
    "min_depth_fraction": .25, "min_depth_pixels": 5,
    "sam31_max_range_m": None, "min_mask_area_fraction": .003,
    "depth_quality": "local_surface_quality_v1",
    "view_angle_deg": 15.,
    "class_thresholds": {"mirror": .65, "curtain": .65, "thermostat": .65,
                         "bench": .60, "bathtub": .60, "aquarium": .60,
                         "cat tree": .60, "desk": .60},
}


def evidence_policy(settings):
    overrides = settings.get("object_evidence", {})
    policy = {**DEFAULT_POLICY, **overrides, "class_thresholds": {
        **DEFAULT_POLICY["class_thresholds"], **overrides.get("class_thresholds", {})}}
    # Historical captured configs must never reactivate retired admission arms.
    policy.update(sam31_max_range_m=None, min_mask_area_fraction=.003,
                  depth_quality="local_surface_quality_v1")
    return policy


def supported(obs, policy):
    if (obs.get("center_xyz") is None or obs.get("bounds_xyz") is None or
            obs.get("depth_supported_pixels",0)<policy["min_depth_pixels"]):
        return False
    # A sparse, actually measured glass plane is a different support
    # hypothesis, not permission to relax all object's depth thresholds.
    # Independent viewing angles and semantic review still apply.
    from .transparent_surface import PROTOCOL as GLASS_SURFACE_PROTOCOL
    quality=obs.get("depth_quality",{})
    if ((obs.get("material_hint")=="glass" or obs.get("surface_risk_profile")=="horizontal")
            and quality.get("method")==GLASS_SURFACE_PROTOCOL
            and quality.get("reason")=="measured_horizontal_surface"
            and quality.get("measured_plane_area_m2",0)>=.012
            and obs["depth_supported_pixels"]>=12):
        return True
    from .material_recovery import sparse_support_verified
    if sparse_support_verified(obs):
        return True
    return (obs["depth_supported_pixels"]/max(1,obs.get("mask_pixels",0))
            >=policy["min_depth_fraction"])


def geometry_match(position, bounds, prior_position, prior_bounds, *, same_label, merge_m=.10):
    """Rank strong bilateral overlap above weak same-label associations.

    No label can override incompatible geometry. Thin planar support is padded
    modestly for depth noise; a contained small object is not the same large one.
    """
    gap = float(np.linalg.norm(np.asarray(position) - prior_position))
    if bounds is None or prior_bounds is None:
        return (1, gap) if same_label and gap < merge_m else None
    lo, hi = np.asarray(bounds, dtype=float)
    a, b = np.asarray(prior_bounds, dtype=float)
    size = max(np.linalg.norm(hi-lo), np.linalg.norm(b-a))
    tolerance = min(.50, max(merge_m, .12 + .30*size))
    if gap > tolerance:
        return None
    if gap <= min(.30, .08+.20*size):
        # 6 cm minimum thickness handles walls of thin physical objects.
        ext1 = np.maximum(hi-lo, .06)
        ext2 = np.maximum(b-a, .06)
        mid1, mid2 = (lo+hi)/2, (a+b)/2
        overlap = np.maximum(0., np.minimum(mid1+ext1/2, mid2+ext2/2)
                             - np.maximum(mid1-ext1/2, mid2-ext2/2))
        bilateral = np.prod(overlap) / max(np.prod(ext1), np.prod(ext2))
        if bilateral >= .45:
            return (0, float(1-bilateral), gap)
    separation = np.maximum(np.maximum(a-hi, lo-b), 0.)
    if same_label and np.linalg.norm(separation) <= .10:
        return (1, gap)
    return None


# Closely related detector prompts are ambiguity, not severe conflicts.
RELATED_LABELS = ({"chair", "armchair"}, {"stool", "bar stool"},
                  {"table", "coffee table", "dining table", "desk"},
                  {"shelf", "bookshelf"}, {"runner carpet", "mat"})


def severe_conflicts(primary, labels):
    return sorted(label for label in set(labels) - {primary}
                  if not any({primary, label} <= family for family in RELATED_LABELS))


def summarize_observations(observations, policy):
    """Score labels using depth-weighted evidence, not max single-view confidence.

    Nearby viewing directions contribute at most one vote, selected by detector
    confidence and depth support, irrespective of the proposed label.
    """
    records = []
    for item in observations:
        v = item["values"]
        if not v.get("category"):
            continue
        confidence = float(v.get("confidence", 0.))
        depth_fraction = min(1., v.get("depth_supported_pixels", 0) / max(1, v.get("mask_pixels", 0)))
        valid = supported(v, policy)
        direction = None
        if valid and v.get("camera_xyz") is not None:
            delta = np.asarray(v["camera_xyz"]) - np.asarray(v["center_xyz"])
            norm = np.linalg.norm(delta)
            if norm > 1e-6:
                direction = delta/norm
        weight = confidence * (.25 + .75*depth_fraction) if valid else confidence*.10
        records.append((weight, confidence, v["category"], item["frame"], direction, valid))
    if not records:
        raise ValueError("detector observations require category evidence")
    # Deterministic selection; highly correlated observations cannot inflate votes.
    selected = []
    angle_limit = cos(radians(policy["view_angle_deg"]))
    for record in sorted(records, key=lambda r: (-r[0], -r[1], r[2], r[3])):
        direction = record[4]
        if any(record[3] == other[3] or (direction is not None and other[4] is not None
               and np.dot(direction, other[4]) >= angle_limit) for other in selected):
            continue
        # No pose/depth: retain one fallback per label only if no supported label vote.
        if direction is None and any(other[2] == record[2] for other in selected):
            continue
        selected.append(record)
    scores = {}
    for weight, _, label, *_ in selected:
        scores[label] = scores.get(label, 0.) + weight
    ranked = sorted(scores, key=lambda label: (-scores[label], label))
    winner = ranked[0]
    total = sum(scores.values())
    share = scores[winner] / total if total else 0.
    margin = (scores[winner] - (scores[ranked[1]] if len(ranked)>1 else 0.)) / total if total else 0.
    votes = [r for r in selected if r[2] == winner]
    independent = sum(r[4] is not None for r in votes)
    # Equal view weight for reported confidence (not a calibrated probability).
    confidence = float(np.mean([r[1] for r in votes]))
    threshold = max(policy["min_confidence"], policy["class_thresholds"].get(winner, 0.))
    reasons = []
    if confidence < threshold: reasons.append("low_confidence")
    if independent < policy["min_independent_views"]: reasons.append("insufficient_independent_views")
    if share < policy["min_label_share"] or margin < policy["min_label_margin"]: reasons.append("label_disagreement")
    if not any(r[5] for r in votes): reasons.append("insufficient_depth_support")
    observed = {r[2] for r in records}
    alternatives = {a["category"] for item in observations
                    for a in item["values"].get("alternative_categories", [])
                    if isinstance(a, dict) and a.get("category")}
    conflicts = severe_conflicts(winner, observed | alternatives)
    reflection = any(item["values"].get("possible_reflection") for item in observations)
    if conflicts: reasons.append("cross_category_conflict")
    if reflection: reasons.append("possible_reflection")
    return winner, confidence, {
        "tier": "candidate" if reasons else "reliable", "reasons": reasons,
        "label_weights": {k: round(v, 6) for k,v in scores.items()},
        "observed_labels": sorted(observed), "alternative_labels": sorted(alternatives),
        "severe_conflicts": conflicts, "possible_reflection": reflection,
        "label_share": round(share, 6), "label_margin": round(margin, 6),
        "independent_winner_views": independent,
        "max_confidence": max(r[1] for r in records),
        "mean_confidence": confidence, "required_confidence": threshold,
        "observation_count": len(records), "confidence_is_calibrated": False,
    }


def detector_status(evidence):
    return "multi_view_detection" if evidence["tier"] == "reliable" else "unconfirmed_detection"

def landmark_hint_conflict(a, b, *, same_view=False):
    """Conservative discovery semantic veto; never a positive association."""
    if not (a.get("landmark_proposal") and b.get("landmark_proposal")):
        return False
    if same_view and a.get("discovery_instance") is not None and b.get("discovery_instance") is not None:
        if a["discovery_instance"] != b["discovery_instance"]:
            return True
    from ..v2.object_vocabulary import object_category_relation
    ha=a.get("discovery_category") or a.get("proposal_hint")
    hb=b.get("discovery_category") or b.get("proposal_hint")
    return bool(ha and hb and not object_category_relation(ha,hb))

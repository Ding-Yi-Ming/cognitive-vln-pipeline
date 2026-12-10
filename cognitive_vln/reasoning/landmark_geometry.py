"""Measured-surface gates for important landmarks; never fabricate geometry.

Shape priors are review cues, not detection/fusion thresholds. Nested surface
identity is separate from proximity and from filled bounding-box containment.
"""
from collections import defaultdict, Counter

import numpy as np

from ..pipeline.surface_voxels import GRAPH_FIELD, GRAPH_VOXEL_M, decode_surface, voxel_centers
from ..mapping.landmark_tiers import is_core_review_category
from ..mapping.object_vocabulary import known_object_category, object_category_relation
from .navigation_attachment_policy import DETAIL_CARRIERS, CARRIER_CATEGORIES
from .local_category_agreement import same_carrier_names

PROTOCOL = "core_landmark_measured_geometry_v10_any_trusted_containment"
NESTED_REVIEW_FRACTION = .95
# MaskClustering-style asymmetric suppression is safe for a verified
# subordinate detail: it does not claim that the two physical objects are
# identical. Compatible cross-label furniture fragments use the same 80%
# threshold, with the existing identity safeguards; other core pairs do not.
NESTED_ATTACHMENT_FRACTION = .80
NESTED_CROSS_LABEL_AUTO_FRACTION = .80
MIN_SHARED_CELLS = 12
# Cross-category consolidation is restricted to alternative descriptions of
# the same physical body, not arbitrary containment (e.g. sink/counter).
_BODY_GROUPS = (
    frozenset({"sofa", "chair", "armchair", "stool", "bar stool", "bench"}),
    frozenset({"table", "coffee table", "dining table", "desk", "pool table"}),
)
# Newly promoted specific labels may absorb a generic fragment only when the
# specific carrier is independently trusted. Do not make all siblings equal
# or let a generic carrier erase the more informative specific label.
_SPECIFIC_BODY_CARRIERS = {
    "chair": frozenset({"recliner", "rocking chair", "office chair", "dining chair"}),
    "table": frozenset({"side table", "nightstand", "table tennis table"}),
    "cabinet": frozenset({"dresser", "wardrobe"}),
    "bed": frozenset({"bunk bed"}),
    "picture": frozenset({"painting"}),
    "clock": frozenset({"wall clock"}),
    "rug": frozenset({"bath mat", "mat", "runner carpet"}),
    "mat": frozenset({"bath mat", "doormat"}),
}


def _compatible_body_fragment(small, large):
    small = known_object_category(small, strip_modifiers=False)
    large = known_object_category(large, strip_modifiers=False)
    return (any({small, large} <= group for group in _BODY_GROUPS)
            or large in _SPECIFIC_BODY_CARRIERS.get(small, ()))


# Deliberately broad lower bounds on *observed* long/short horizontal span
# and vertical span in metres. Even legitimate partial views may flag.
_BULKY_MIN = {
    "bed": (.65, .30, .12), "sofa": (.60, .20, .18),
    "chair": (.20, .10, .18), "armchair": (.25, .12, .18),
    "stool": (.18, .10, .15), "bar stool": (.18, .10, .20),
    "bench": (.45, .10, .15),
    "table": (.40, .20, .20), "dining table": (.50, .25, .25),
    "coffee table": (.30, .15, .10), "desk": (.40, .20, .20),
    "pool table": (.75, .35, .20), "counter": (.30, .10, .12),
    "cabinet": (.20, .04, .20), "refrigerator": (.25, .05, .40),
    "washing machine": (.25, .05, .25), "sink": (.20, .10, .06),
    "toilet": (.20, .12, .20), "bathtub": (.45, .20, .12),
    "stove": (.25, .10, .04), "piano": (.45, .12, .25),
    # Broader visible-surface bounds, not full physical dimensions. An oven
    # attached to a cabinet may be visible almost entirely from the front.
    "oven": (.25, .04, .20), "table tennis table": (.75, .35, .20),
    "treadmill": (.55, .20, .12), "water cooler": (.16, .05, .25),
    "side table": (.22, .10, .12), "nightstand": (.22, .10, .12),
    "dresser": (.25, .04, .20), "wardrobe": (.30, .04, .40),
    "recliner": (.30, .12, .18), "rocking chair": (.20, .10, .18),
    "office chair": (.20, .10, .18), "vanity": (.25, .06, .12),
    "bunk bed": (.65, .30, .12), "crib": (.35, .25, .15),
    "dining chair": (.20, .10, .18), "ottoman": (.20, .12, .10), "step stool": (.15, .10, .10),
    # Broad safeguards against tiny fragments, not full-object dimensions.
    "chandelier": (.20, .08, .10), "fountain": (.20, .08, .08),
}
_VERTICAL_MIN = {
    "picture": (.10, .10), "mirror": (.10, .10), "television": (.20, .12),
    "curtain": (.15, .30), "shower": (.15, .30), "fireplace": (.25, .15),
    "shelf": (.15, .025), "bookshelf": (.20, .10), "sign": (.06, .06),
    # Wall-mounted/flat objects need no horizontal depth minimum.
    "clock": (.06, .06), "wall clock": (.06, .06), "painting": (.10, .10),
    "poster": (.10, .10), "shower curtain": (.15, .30),
    "fire extinguisher": (.04, .12),
}
_FLOOR_COVERINGS = frozenset({"runner carpet", "mat", "rug", "bath mat", "doormat"})
# Legitimate dimensions and shape vary too widely for a useful lower bound.
# These still receive the normal core review and containment checks.
_VARIABLE_SHAPES = frozenset({
    "plant", "potted plant", "vase", "flower", "sculpture", "lamp",
    "table lamp", "wall lamp", "floor lamp", "ceiling light", "light fixture",
})


def is_core(category):
    return is_core_review_category(category)


def measured_cells(row):
    # Same actual measured union as the PLY exporter; not an occupied AABB.
    return set().union(*(decode_surface(o["values"].get(GRAPH_FIELD) or "")
                         for o in row.get("attributes", [])
                         if not o["values"].get("possible_reflection")))


def shape_risk_from_cells(category, cells):
    """Return auditable physical measurements and weak review cues, or None."""
    category = known_object_category(category, strip_modifiers=False)
    if not is_core(category) or category in _VARIABLE_SHAPES or len(cells) < 48:
        return None
    # Horizontal PCA catches a thin diagonal wall falsely labelled furniture,
    # whereas world-aligned XYZ alone can make it look deep.
    xyz = voxel_centers(cells, GRAPH_VOXEL_M)
    xz = xyz[:, [0, 2]]
    _, axes = np.linalg.eigh(np.cov(xz.T))
    spans = np.diff(np.quantile((xz - xz.mean(0)) @ axes, [.05, .95], axis=0), axis=0)[0]
    short, long = sorted(map(float, spans))
    height = float(np.diff(np.quantile(xyz[:, 1], [.05, .95]))[0])
    reasons = []
    rule = _BULKY_MIN.get(category)
    if rule:
        for name, value, limit in zip(("horizontal_span", "horizontal_depth", "vertical_span"),
                                      (long, short, height), rule):
            if value + GRAPH_VOXEL_M / 2 < limit:
                reasons.append({"cue": "small_observed_" + name, "measured_m": round(value, 4), "review_below_m": limit})
    elif category in _VERTICAL_MIN:
        for name, value, limit in zip(("horizontal_span", "vertical_span"), (long, height), _VERTICAL_MIN[category]):
            if value + GRAPH_VOXEL_M / 2 < limit:
                reasons.append({"cue": "small_observed_" + name, "measured_m": round(value, 4), "review_below_m": limit})
    elif category in _FLOOR_COVERINGS and height > .20 and height > short * .5:
        reasons.append({"cue": "unusually_large_vertical_span_for_floor_covering", "measured_m": round(height, 4)})
    return {"surface_voxels": len(cells), "horizontal_long_m": round(long, 4),
            "horizontal_short_m": round(short, 4), "vertical_span_m": round(height, 4),
            "cues": reasons} if reasons else None


def landmark_shape_risk(row, category):
    from ..pipeline.point_landmarks import point_only
    if point_only(row):
        return None
    # Partial single-view observations already use the weak-evidence policy.
    # Require independent acquired positions before using a shape prior here.
    from .mixed_instance_recovery import camera_position, pose_count
    if pose_count(camera_position(o) for o in row.get("attributes", [])) < 2:
        return None
    return shape_risk_from_cells(category, measured_cells(row))


def nested_core_pairs(rows, labels):
    """Find exact asymmetric containment across important landmark surfaces.

    Index cells to avoid a scene-wide quadratic point distance search. All
    ratios are calculated from unrounded integer counts.
    """
    # A detail may be absorbed as a semantic attribute (not physical
    # identity) only for a permitted carrier. Never classify a core landmark
    # such as a chair, lamp or sink as a disposable attachment.
    core = {eid for eid,c in labels.items() if is_core(c)}
    cells = {eid: measured_cells(rows[eid]) for eid,c in labels.items()
             if eid in core or c in DETAIL_CARRIERS or c in CARRIER_CATEGORIES}
    cells = {eid: ps for eid, ps in cells.items() if len(ps) >= MIN_SHARED_CELLS}
    index = defaultdict(list)
    for eid, ps in cells.items():
        for c in ps:
            index[c].append(eid)
    pairs = {}
    for target in sorted(cells, key=lambda k: (len(cells[k]), k)):
        ps = cells[target]
        counts = Counter(other for c in ps for other in index[c]
                         if (len(cells[other]), other) > (len(ps), target))
        for ref, shared in sorted(counts.items()):
            attachment = (target not in core and
                          labels[ref] in DETAIL_CARRIERS.get(labels[target], ()) and
                          len(cells[ref]) > len(ps))
            if not attachment and not (target in core and ref in core):
                continue
            same = object_category_relation(labels[target], labels[ref]) == "exact"
            body_fragment = (not attachment and not same and
                             (_compatible_body_fragment(labels[target], labels[ref]) or
                              same_carrier_names(labels[target], labels[ref])))
            fraction = (NESTED_ATTACHMENT_FRACTION if attachment else
                        NESTED_CROSS_LABEL_AUTO_FRACTION if body_fragment else
                        NESTED_REVIEW_FRACTION)
            if shared < MIN_SHARED_CELLS or shared < fraction * len(ps):
                continue
            # Existing policy already handles the ordinary same-label case.
            # Extend it for very small nested fragments without a carrier ratio.
            if same and shared >= .10 * len(cells[ref]):
                continue
            common = set(rows[target].get("views", [])) & set(rows[ref].get("views", []))
            pairs[f"n{len(pairs)+1:05d}"] = {
                "target": target, "reference": ref, "shared_voxels": shared,
                "target_voxels": len(ps), "reference_voxels": len(cells[ref]),
                "target_surface_fraction": shared / len(ps),
                "reference_surface_fraction": shared / len(cells[ref]),
                "same_category": same, "attachment": attachment,
                "common_acquired_views": len(common), "shared_view_ref": None,
            }
    return pairs


def _safe_row(row):
    return (not row.get("experimental_geometry_pending") and
            not any(o["values"].get("possible_reflection") or o["values"].get("possible_reflection_hint")
                    for o in row.get("attributes", [])))


def nested_core_merges(rows, result, pairs, trusted, distinct, *, protected=(), recovered=()):
    """Suppress a redundant measured fragment covered by a trusted carrier.

    Never copy a differently-labelled/partly contaminated observation into a
    carrier. Keep the raw observations and backlink for audit and replay.
    """
    effective = {eid: dict(v) for eid, v in result.items()}
    merges, options = {}, defaultdict(list)
    protected, recovered = set(protected), set(recovered)
    def active(eid):
        v = effective.get(eid, {})
        return (v.get("status") == "confirmed" and not v.get("requires_external_review")
                and not v.get("issues") and not v.get("suspect_refs"))
    def eligible(pair):
        a,b=pair["target"],pair["reference"]
        if (not active(a) or not active(b) or b not in trusted or
                b in recovered and a not in recovered or
                not _safe_row(rows[a]) or not _safe_row(rows[b])):
            return False
        small,large=effective[a]["category"],effective[b]["category"]
        if pair.get("attachment"):
            return (not is_core(small) and large in DETAIL_CARRIERS.get(small, ()) and
                    pair["shared_voxels"] >= NESTED_ATTACHMENT_FRACTION*pair["target_voxels"])
        if frozenset((a,b)) in distinct:
            return False
        if object_category_relation(small,large)=="exact":
            return True
        return (_compatible_body_fragment(small,large) and
                pair["shared_voxels"] >= NESTED_CROSS_LABEL_AUTO_FRACTION*pair["target_voxels"])
    for pid, pair in pairs.items():
        # Any eligible carrier suffices to suppress a redundant fragment.
        if eligible(pair):
            options[pair["target"]].append((pid, pair))
    for a, links in sorted(options.items(), key=lambda item: (-item[1][0][1]["target_voxels"], item[0])):
        if a in protected or a in {m["reference"] for m in merges.values()}:
            continue
        # Keep a single deterministic backlink for audit; this is not a
        # uniqueness requirement and does not combine point-cloud geometry.
        selected = min((link for link in links if eligible(link[1])),
                       key=lambda link: (-link[1]["shared_voxels"], -link[1]["reference_voxels"],
                                         link[1]["reference"], link[0]), default=None)
        if selected is None:
            continue
        pid, pair = selected
        b = pair["reference"]
        small, large = effective[a]["category"], effective[b]["category"]
        attachment = pair.get("attachment",False)
        merges[a] = {"reference": b, "reference_category": large, "donor_category": small,
                     "pair_id": pid, "shared_voxels": pair["shared_voxels"],
                     "target_surface_fraction": pair["target_surface_fraction"],
                     "reference_surface_fraction": pair["reference_surface_fraction"],
                     "observation_keys": [], "preserve_reference": True,
                     "reason": "nested_semantic_detail" if attachment else "nested_core_measured_surface",
                     "relation": "attachment" if attachment else "identity"}
        effective[a].update(status="rejected", category=None,
                            object_type="independent_object" if attachment else "partial_object",
                            issues=[], suspect_refs=[], requires_external_review=False,
                            local_validation_passed=False, review_stage="geometry")
        effective[a]["subordinate_of" if attachment else "duplicate_of"] = b
    return effective, merges


def hold_nested_category_conflicts(result, pairs, distinct, external, *, protected=(), recovered=()):
    """Distinguish compatible naming from a genuinely unresolved label conflict."""
    held, retained = {}, {}
    for pid,pair in pairs.items():
        a,b=pair["target"],pair["reference"]
        if (pair["same_category"] or pair.get("attachment") or frozenset((a,b)) in distinct or
                any(result[e]["status"]!="confirmed" for e in (a,b))):
            continue
        # A broad/fine name difference is not a category error. Never erase
        # a verified fine label simply because the duplicate could not merge.
        if same_carrier_names(result[a].get("category"),result[b].get("category")):
            retained.setdefault(a,[]).append(pid)
            continue
        candidate=b if b in recovered and a not in recovered else a
        if candidate in protected or (candidate in external and candidate not in recovered):
            continue
        result[candidate].update(status="uncertain",category=None,object_type="unclear",
                                 issues=["duplicate"],requires_external_review=True,
                                 local_validation_passed=False)
        held.setdefault(candidate,[]).append(pid)
    return held, retained


def subordinate_metadata(eid, source, plan):
    return {"id":eid,"category":plan["donor_category"],"position":source["position"],
            "evidence_refs":list(source.get("evidence_refs") or source.get("views",[])),
            "surface_fraction":plan["target_surface_fraction"]}



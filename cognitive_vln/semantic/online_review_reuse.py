"""Conservative native validation of previously observed GPT semantic facts.

A GPT point by itself is not a mask/instance verdict. Only a completely
supported, measured, risk-free canonical candidate may avoid a redundant
visual category call. Ambiguous, mixed, optical, core-weak, native-supplement
or geometrically conflicting candidates retain the original review pipeline.
"""
from collections import defaultdict
from math import isfinite
from ..mapping.deferred_objects import valid_observations
from ..mapping.landmark_measurement import canonical_ref
from ..mapping.landmark_discovery import online_detection_category
from ..pipeline.mask_graph_fusion import observation_domain
from ..pipeline.point_landmarks import point_only
from ..pipeline.surface_voxels import GRAPH_FIELD,decode_surface,strong_surface_match
from .local_category_agreement import gpt_category
from .online_identity import _contains

PROTOCOL="online_gpt_exact_mask_native_validation_v2"
LEGACY_PROTOCOL="online_gpt_exact_mask_native_validation_v1"

def collect_mask_seeds(state):
    index=state.get("evidence_index",{})
    out=defaultdict(list)
    for lid,row in state.get("working_landmarks",{}).items():
        if (row.get("semantic_status")!="gpt_assessed" or row.get("visibility")!="clear"
                or row.get("conflicting_proposals") or row.get("status")=="uncertain"):
            continue
        category=online_detection_category(row.get("detector_category") or row.get("proposed_category"))
        try:
            semantic_category=gpt_category(row.get("proposed_category") or row.get("detector_category"))
        except ValueError:
            continue
        if not category or not semantic_category:continue
        for ref,obs in valid_observations(row,index).items():
            out[obs["raw_mask_id"]].append({"landmark_id":lid,"category":category,
                "semantic_category":semantic_category,
                "ref":canonical_ref(ref,index),"point":obs["point"]})
    return dict(out)

def reusable_verdicts(frozen,proposals,pending,conflicts,cfg):
    from .landmark_mapping import gpt_review_reasons
    from .landmark_geometry import landmark_shape_risk, thickness_rejection
    from .observation_repair import surface_risks
    from .local_category_agreement import category_agreement
    seeds=frozen.get("metadata",{}).get("online_mask_seeds",{})
    if not seeds:return {}
    rows=frozen["instances"]
    conflicting={v[k] for v in conflicts.values() for k in ("target","reference")}
    owners=defaultdict(set)
    for eid,row in rows.items():
        for o in row.get("attributes",[]):
            k=o.get("values",{}).get("raw_mask_id")
            for seed in seeds.get(k,[]):owners[seed["landmark_id"]].add(eid)
    out={}
    for eid in pending:
        row=rows[eid];proposal=proposals[eid]
        observations=row.get("attributes",[])
        position=row.get("position")
        if (eid in conflicting or not observations or point_only(row) or observation_domain(row)!="simulator"
                or row.get("experimental_geometry_pending") or row.get("fusion_geometry_review_required")
                or not isinstance(position,(list,tuple)) or len(position)!=3 or not all(isfinite(v) for v in position)
                or len({o["frame"] for o in observations})!=len(observations)):
            continue
        identities=set();names=set();direct=[];additional=[];invalid=False
        for o in observations:
            v=o["values"]
            if (not v.get(GRAPH_FIELD) or v.get("possible_reflection") or v.get("possible_reflection_hint")
                    or v.get("material_prompt") or v.get("material_hint") in {"glass","transparent_plastic","specular"}
                    or len(v.get("polygon",[]))<3):
                invalid=True;break
            raw=seeds.get(v.get("raw_mask_id"),[])
            matched=[seed for seed in raw if seed["ref"]==o["frame"]
                     and owners[seed["landmark_id"]]=={eid} and _contains(seed["point"],v["polygon"])]
            if raw and (not matched or len({seed["landmark_id"] for seed in matched})!=1
                        or any(seed["landmark_id"]!=matched[0]["landmark_id"] for seed in raw)):
                invalid=True;break
            if matched:
                identities.update(seed["landmark_id"] for seed in matched)
                names.update(seed.get("semantic_category") or seed["category"] for seed in matched)
                direct.append(o)
            else:
                additional.append(o)
        if invalid or len(identities)!=1 or len(names)!=1 or not direct:continue
        category=next(iter(names))
        # Additional SAM views do not need additional GPT labels. They must
        # have measured overlap with a directly GPT-grounded observation,
        # or with its certified surface-connected continuation. No proximity-only association.
        grounded=[decode_surface(o["values"][GRAPH_FIELD]) for o in direct]
        rest=[decode_surface(o["values"][GRAPH_FIELD]) for o in additional]
        while rest:
            supported=[cells for cells in rest if any(strong_surface_match(cells,base) for base in grounded)]
            if not supported:break
            grounded.extend(supported)
            rest=[cells for cells in rest if cells not in supported]
        if rest:continue
        risk=landmark_shape_risk(row,category)
        if risk and not thickness_rejection(risk):continue
        if len(observations)>1 and any(v["unique_fraction"]>.5 for v in surface_risks(row).values()):continue
        refs=sorted(o["frame"] for o in direct)
        verdict={"status":"confirmed","category":category,"proposed_category":proposal.get("proposed_category"),
                 "qwen_category":None,"category_agreement":"online_gpt_authoritative",
                 "validation_protocol":PROTOCOL,"checks":{"category_correct":True,"mask_correct":True,"instance_consistent":True},
                 "object_type":"independent_object","alternative_categories":[],"evidence_refs":refs,
                 "judged_refs":refs,"evidence_ref_source":"online_gpt_points_and_native_mask_checks",
                 "online_landmark_ids":sorted(identities),"online_direct_refs":refs,
                 "native_geometry_refs":sorted(o["frame"] for o in additional),
                 "visual_cues":{},"issues":[],"suspect_refs":[],
                 "reason":"Reuse the original online GPT physical name. Exact unique raw-mask identity and measured continuation validated."}
        if gpt_review_reasons(row,verdict,cfg):continue
        out[eid]=verdict
    return out

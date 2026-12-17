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
from ..pipeline.surface_voxels import GRAPH_FIELD
from .online_identity import _contains

PROTOCOL="online_gpt_exact_mask_native_validation_v1"

def collect_mask_seeds(state):
    index=state.get("evidence_index",{})
    out=defaultdict(list)
    for lid,row in state.get("working_landmarks",{}).items():
        if (row.get("semantic_status")!="gpt_assessed" or row.get("visibility")!="clear"
                or row.get("conflicting_proposals") or row.get("status")=="uncertain"):
            continue
        category=online_detection_category(row.get("detector_category") or row.get("proposed_category"))
        if not category:continue
        for ref,obs in valid_observations(row,index).items():
            out[obs["raw_mask_id"]].append({"landmark_id":lid,"category":category,
                "ref":canonical_ref(ref,index),"point":obs["point"]})
    return dict(out)

def reusable_verdicts(frozen,proposals,pending,conflicts,cfg):
    from .landmark_mapping import gpt_review_reasons
    from .landmark_geometry import landmark_shape_risk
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
        row=rows[eid];proposal=proposals[eid];category=proposal.get("proposed_category")
        norm=online_detection_category(category)
        observations=row.get("attributes",[])
        position=row.get("position")
        if (eid in conflicting or not norm or proposal.get("hint_agreement")!=1
                or not observations or point_only(row) or observation_domain(row)!="simulator"
                or row.get("experimental_geometry_pending") or row.get("fusion_geometry_review_required")
                or not isinstance(position,(list,tuple)) or len(position)!=3 or not all(isfinite(v) for v in position)
                or len({o["frame"] for o in observations})!=len(observations)):
            continue
        identities=None
        for o in observations:
            v=o["values"]
            if (not v.get(GRAPH_FIELD) or v.get("possible_reflection") or v.get("possible_reflection_hint")
                    or v.get("material_prompt") or v.get("material_hint") in {"glass","transparent_plastic","specular"}
                    or len(v.get("polygon",[]))<3):
                identities=set();break
            matched={seed["landmark_id"] for seed in seeds.get(v.get("raw_mask_id"),[])
                     if seed["category"]==norm and seed["ref"]==o["frame"]
                     and owners[seed["landmark_id"]]=={eid} and _contains(seed["point"],v["polygon"])}
            # Two GPT objects claiming the same raw mask is not reliable.
            if len(matched)!=1:
                identities=set();break
            identities=matched if identities is None else identities&matched
        if not identities or len(identities)!=1:continue
        if landmark_shape_risk(row,category):continue
        if len(observations)>1 and any(v["unique_fraction"]>.5 for v in surface_risks(row).values()):continue
        refs=sorted(o["frame"] for o in observations)
        verdict={"status":"confirmed","category":category,"proposed_category":category,
                 "qwen_category":None,"category_agreement":category_agreement(category,category),
                 "validation_protocol":PROTOCOL,"checks":{"category_correct":True,"mask_correct":True,"instance_consistent":True},
                 "object_type":"independent_object","alternative_categories":[],"evidence_refs":refs,
                 "judged_refs":refs,"evidence_ref_source":"online_gpt_points_and_native_mask_checks",
                 "visual_cues":{},"issues":[],"suspect_refs":[],
                 "reason":"All retained measured masks agree with one clear online GPT object identity; native geometry checks passed."}
        # This is the existing routing gate, including mandatory categories,
        # point/optical risks and the independent-view threshold for core objects.
        if gpt_review_reasons(row,verdict,cfg):continue
        out[eid]=verdict
    return out

"""Mandatory metric acquisition for GPT-selected navigation landmarks.

No additional GPT call or full-vocabulary pass. Use captured calibrated RGB-D;
batch by view and category. Semantic confirmation never implies 3D completeness.
"""
from collections import defaultdict
from math import dist,sqrt
from .landmark_discovery import online_detection_category
from .room_knowledge_state import physical

def canonical_ref(ref,index):
    return index.get(ref,{}).get("canonical_ref") or ref

def measured_view(ref,index):
    row=index.get(ref,{})
    return bool(physical(row) and all(row.get(k) for k in ("rgb_sha256","depth_sha256","camera_pose_world","camera_intrinsics")))

def _close_view(a,b,index):
    if canonical_ref(a,index)==canonical_ref(b,index):return True
    p=index.get(a,{}).get("camera_pose_world") or {}
    q=index.get(b,{}).get("camera_pose_world") or {}
    try:
        pa,qa=p["position"],q["position"]
        ra,rb=p["rotation_xyzw"],q["rotation_xyzw"]
        if len(pa)!=3 or len(qa)!=3 or len(ra)!=4 or len(rb)!=4:return False
        dot=abs(sum(x*y for x,y in zip(ra,rb)))/(sqrt(sum(x*x for x in ra))*sqrt(sum(x*x for x in rb)))
        return dist(pa,qa)<0.15 and dot>=0.9961947
    except (KeyError,TypeError,ValueError,ZeroDivisionError):return False

def distinct_view_refs(refs,index):
    selected=[]
    for ref in refs:
        if ref in index and not any(_close_view(ref,old,index) for old in selected):
            selected.append(ref)
    return selected

def _coverage(state,index):
    completed=set();pending=set();attempts=defaultdict(int)
    by_id={x.get("request_id"):x for x in state.get("perception_results",[])}
    for row in state.get("perception_results",[]):
        if row.get("request",{}).get("tool")!="sam":continue
        for view in row.get("views",[]):
            ref=canonical_ref(view.get("ref"),index)
            for cat,status in view.get("category_status",{}).items():
                if status in {"completed","completed_empty"}:completed.add((ref,cat))
    for decision in state.get("joint_decisions",{}).values():
        for job in decision.get("perception_plan",[]):
            req=job.get("request",{})
            if req.get("tool")!="sam":continue
            result=by_id.get(job.get("request_id"))
            for ref in req.get("frame_refs",[]):
                for label in req.get("requested_categories",[]):
                    cat=online_detection_category(label)
                    if not cat:continue
                    pair=(canonical_ref(ref,index),cat)
                    if result is None:pending.add(pair)
                    elif result.get("status") not in {"budget_exhausted","stale","disabled"}:
                        attempts[pair]+=1
    return completed,pending,attempts

def required_measurements(state,config=None):
    """Every confirmed point landmark is eligible, independent of size.
    Three distinct views are the target; unresolved objects can use six.
    """
    cfg=config or {}
    target=max(1,int(cfg.get("landmark_target_views",3)))
    maximum=max(target,int(cfg.get("landmark_max_measurement_views",6)))
    index=state.get("evidence_index",{})
    completed,pending,attempts=_coverage(state,index)
    covered_pairs=completed|pending
    batches={}
    for lid,row in sorted(state.get("working_landmarks",{}).items()):
        if row.get("semantic_status")!="gpt_assessed":continue
        points=row.get("image_points",{})
        if not points:continue
        category=online_detection_category(row.get("proposed_category"))
        if not category:continue
        if row.get("canonical_entity_id") and row["canonical_entity_id"] in state.get("entities",{}):continue
        ordinary=cfg.get("defer_instance_fusion",False) and row.get("navigation_role")=="none" and row.get("importance")=="low"
        # Preserve initial measurement for every object, but do not seek extra
        # online views for ordinary objects merely for the deferred fusion.
        row_target=1 if ordinary else target
        row_maximum=min(3,maximum) if ordinary else maximum
        if row.get("geometry_status")=="online_localized" and row.get("measurement_view_count",0)>=row_target:continue
        if cfg.get("defer_instance_fusion",False):
            from .deferred_objects import valid_observations
            if len(distinct_view_refs(valid_observations(row,index),index))>=row_target:continue
        refs=[ref for ref in points if measured_view(ref,index)]
        covered=lambda ref:(canonical_ref(ref,index),category) in covered_pairs
        used=distinct_view_refs([ref for ref in refs if covered(ref)],index)
        tried=distinct_view_refs([*used,*[ref for ref in refs if attempts[(canonical_ref(ref,index),category)]>0]],index)
        # Once a view has actually been tried, continue toward the larger
        # cap if 3D is still incomplete. Pending batches are not confirmation.
        desired=row_maximum if len(tried)>=row_target and not any((canonical_ref(ref,index),category) in pending for ref in refs) else row_target
        for ref in refs:
            pair=(canonical_ref(ref,index),category)
            if covered(ref) or attempts[pair]>=2:continue
            retry=attempts[pair]>0
            if not retry and any(_close_view(ref,old,index) for old in tried):continue
            if not retry and len(tried)>=desired:continue
            if not retry:tried.append(ref)
            batch=batches.setdefault(pair[0],{"tool":"sam","frame_refs":[ref],
                "vocabulary_tier":"full","requested_categories":[],"target_entity_ids":[],
                "reason":"required multiview geometry of GPT navigation landmarks",
                "required_landmark_measurement":True,"directed_landmark_categories":[]})
            if category not in batch["requested_categories"]:
                batch["requested_categories"].append(category)
                batch["directed_landmark_categories"].append(category)
    return list(batches.values())


def decision_measurements(joint,state):
    """Only the current GPT response selects photos; no history view quota.

    A clear point-backed discovery is an implicit request on that specific
    photo, so ordinary compact object output still reaches SAM. Explicit SAM
    requests are handled by the caller; raw ledger deduplication remains.
    """
    index=state.get("evidence_index",{})
    batches={}
    for row in joint.landmark_discovery:
        if row.status=="uncertain":continue
        category=online_detection_category(row.proposed_category)
        if not category:continue
        for ref in row.image_points:
            if not measured_view(ref,index):continue
            key=canonical_ref(ref,index)
            batch=batches.setdefault(key,{"tool":"sam","frame_refs":[ref],"vocabulary_tier":"full",
                "requested_categories":[],"directed_landmark_categories":[],"target_entity_ids":[],
                "reason":"GPT-selected object on this acquired photo","required_landmark_measurement":True})
            if category not in batch["requested_categories"]:
                batch["requested_categories"].append(category)
                batch["directed_landmark_categories"].append(category)
    return list(batches.values())

def directed_points_index(state):
    """Index point-backed semantics once per fusion, rather than once per photo."""
    result=defaultdict(lambda:defaultdict(list))
    index=state.get("evidence_index",{})
    for row in state.get("working_landmarks",{}).values():
        if row.get("semantic_status")!="gpt_assessed":continue
        category=online_detection_category(row.get("proposed_category"))
        if not category:continue
        for source,point in row.get("image_points",{}).items():
            if measured_view(source,index):result[canonical_ref(source,index)][category].append(point)
    return result


def directed_mapping_proposals(response,permitted,directed_categories,state,ref,*,point_index=None):
    """Reuse fixed admission, with explicit GPT point-backed navigation masks.

    A small mask can be valuable. The exception requires a matching category
    and a GPT point inside that specific mask; never bypass depth quality.
    """
    from .object_vocabulary import sam31_mapping_detections
    from ..sam31_detector import UNLABELED
    from ..semantic.landmark_mapping import mark_fixed_proposals
    from ..semantic.online_identity import _contains
    active,excluded=sam31_mapping_detections(response,permitted)
    directed={c for c in directed_categories if online_detection_category(c)==c}
    extras=[v for v in excluded if v.get("category") in directed]
    active["detections"].extend({**v,"category":UNLABELED,"proposal_hint":v["category"],"proposal_source":"text"} for v in extras)
    excluded=[v for v in excluded if v.get("category") not in directed]
    active=mark_fixed_proposals(active)
    index=state.get("evidence_index",{})
    canonical=canonical_ref(ref,index)
    points=(directed_points_index(state) if point_index is None else point_index).get(canonical,{})
    points={c:p for c,p in points.items() if c in directed}
    for mask in active["detections"]:
        polygon=mask.get("polygon",[])
        if len(polygon)<3:continue
        labels=[mask.get("proposal_hint"),mask.get("category"),mask.get("discovery_category")]
        labels.extend(v.get("category") for k in ("proposal_alternatives","alternative_categories") for v in mask.get(k,[]) if isinstance(v,dict))
        categories={online_detection_category(c) for c in labels}
        supported=sorted(c for c in categories if c and any(_contains(p,polygon) for p in points.get(c,[])))
        if supported:mask["gpt_navigation_point_categories"]=supported
    return active,excluded

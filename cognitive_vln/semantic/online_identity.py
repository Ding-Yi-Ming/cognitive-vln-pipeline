"""Join GPT semantic identity to native masks without a second classifier.

Only explicit GPT identity matches or uniquely containing measured masks can
establish the physical association. Class and shared frame alone never suffice.
"""
from copy import deepcopy
from collections import defaultdict

def mask_evidence(row):
    output=defaultdict(list)
    for obs in row.get("attributes",row.get("detections",[])):
        ref=obs.get("frame");v=obs.get("values",{});polygon=v.get("polygon")
        if not ref or not polygon or len(polygon)<3:continue
        hints={v.get("proposal_hint"),v.get("discovery_category"),v.get("raw_category")}
        hints.update(x.get("category") for k in ("proposal_alternatives","alternative_categories") for x in v.get(k,[]) if isinstance(x,dict))
        output[ref].append({"polygon":polygon,"hints":sorted(h for h in hints if isinstance(h,str) and not h.startswith("__"))})
    return dict(output)

def _contains(point,polygon):
    x,y=point;inside=False
    for i,(a,b) in enumerate(polygon):
        c,d=polygon[i-1]
        if (b>y)!=(d>y) and x<(c-a)*(y-b)/(d-b)+a:inside=not inside
    return inside

def _identity_indexes(rows):
    """Inverted indexes over the exact same native masks and lineage keys."""
    by_ref=defaultdict(dict)
    by_key=defaultdict(set)
    for ident,row in rows.items():
        for ref,masks in row.get("mask_evidence",{}).items():
            by_ref[ref][ident]=masks
        for key in row.get("mask_observation_keys",[]):
            by_key[key].add(ident)
    return by_ref,by_key

def _lineage_match(landmark,rows,by_key=None):
    ident=landmark.get("matched_entity_id");sig=landmark.get("matched_entity_signature")
    keys=set(landmark.get("matched_entity_mask_keys",[]))
    if ident in rows and sig and rows[ident].get("signature")==sig:return ident
    if keys:
        if by_key is None:
            matches={i for i,r in rows.items() if keys<=set(r.get("mask_observation_keys",[]))}
        else:
            groups=[by_key.get(key,set()) for key in keys]
            # Start from the smallest posting list, without mutating it.
            groups.sort(key=len)
            matches=set(groups[0])
            for group in groups[1:]:
                matches.intersection_update(group)
                if not matches:break
        return next(iter(matches)) if len(matches)==1 else None
    if ident in rows and not sig:return ident
    return None

def _point_matches(landmark,rows,index,by_ref=None):
    matched=[]
    for ref,point in landmark.get("image_points",{}).items():
        canonical=index.get(ref,{}).get("canonical_ref") or ref
        candidates={}
        masks_by_id=by_ref.get(canonical,{}) if by_ref is not None else (
            (ident,row.get("mask_evidence",{}).get(canonical,[])) for ident,row in rows.items())
        candidates_on_view=masks_by_id.items() if isinstance(masks_by_id,dict) else masks_by_id
        for ident,masks in candidates_on_view:
            hits=[m for m in masks if _contains(point,m["polygon"])]
            if hits:candidates[ident]=hits
        if not candidates:continue
        cat=landmark.get("detector_category")
        matching={i for i,ms in candidates.items() if cat and any(cat in m["hints"] for m in ms)}
        matched.append(matching or set(candidates))
    return set.intersection(*matched) if matched else set()

def reconcile_online_identity(state):
    landmarks=deepcopy(state.get("working_landmarks",{}))
    rows=deepcopy(state.get("online_instances",{}))
    # Undo only the derived GPT overlay; raw physical identity stays intact.
    for row in rows.values():
        if row.get("matched_landmark_id"):
            row["category"]=row.pop("raw_instance_category",row.get("category"))
            row["requires_independent_review"]=row.get("review_status")!="confirmed_by_review"
            for field in ("matched_landmark_id","region_id","region_binding_status","region_binding_source","semantic_status","semantic_identity_source"):
                row.pop(field,None)
    by_ref,by_key=_identity_indexes(rows)
    claims=defaultdict(list);choices={}
    for lid,landmark in landmarks.items():
        if landmark.get("semantic_status")!="gpt_assessed":continue
        if landmark.get("matched_entity_id") in state.get("entities",{}):continue
        match=_lineage_match(landmark,rows,by_key)
        source="gpt_identity" if match else None
        if not match:
            candidates=_point_matches(landmark,rows,state.get("evidence_index",{}),by_ref)
            if len(candidates)==1:match=next(iter(candidates));source="gpt_point_native_mask"
        if match:
            choices[lid]=(match,source);claims[match].append(lid)
        elif landmark.get("matched_entity_id"):
            landmark["geometry_status"]="pending"
            landmark["measurement_view_count"]=0
            landmark["instance_association_status"]="lineage_unresolved"
    for lid,(ident,source) in choices.items():
        landmark=landmarks[lid]
        if len(claims[ident])!=1:
            landmark["geometry_status"]="pending"
            landmark["measurement_view_count"]=0
            landmark["instance_association_status"]="ambiguous_mask_identity"
            continue
        row=rows[ident]
        from ..mapping.landmark_measurement import distinct_view_refs
        index=state.get("evidence_index",{})
        measured=distinct_view_refs(row.get("mask_evidence",{}),index)
        landmark.update(measurement_view_count=len(measured),matched_entity_id=ident,matched_entity_signature=row.get("signature"),
            matched_entity_mask_keys=row.get("mask_observation_keys",[]),
            geometry_status="online_localized",instance_association_status=source)
        row.update(raw_instance_category=row.get("category"),category=landmark.get("proposed_category"),
            matched_landmark_id=lid,semantic_identity_source=source,semantic_status="gpt_assessed",
            requires_independent_review=False)
        if landmark.get("region_binding_status")=="established":
            row.update(region_id=landmark.get("region_id"),region_binding_status="established",region_binding_source="gpt")
    return landmarks,rows

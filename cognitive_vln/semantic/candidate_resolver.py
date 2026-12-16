"""Durable online semantic records. No semantic distance/score thresholds."""
from copy import deepcopy
from uuid import NAMESPACE_URL,uuid5

def _id(state,key,kind,index):
    return kind+"_"+uuid5(NAMESPACE_URL,f"{state['run_id']}:{key}:{kind}:{index}").hex

def _union(a,b):return sorted(set(a)|set(b))

EVIDENCE_FIELDS=("rgb_sha256","depth_sha256","camera_pose_world","camera_intrinsics")

def evidence_fingerprint(row):
    return {k:deepcopy(row.get(k)) for k in EVIDENCE_FIELDS}

def evidence_matches(record,ref,row):
    expected=record.get("evidence_fingerprints",{}).get(ref)
    return bool(expected and all(expected.get(k) is not None for k in EVIDENCE_FIELDS) and expected==evidence_fingerprint(row))

def resolve_candidates(state,key,row):
    revision=state["revision"]+1
    regions=deepcopy(state["working_regions"])
    portals=deepcopy(state["working_portals"])
    relations=deepcopy(state["working_relations"])
    entities=deepcopy(state["working_entity_assessments"])
    landmarks=deepcopy(state.get("working_landmarks",{}))
    gaps=deepcopy(state["knowledge_gaps"])
    def gap(ident,kind,reason,refs):
        k="online:"+ident+":"+reason
        old=gaps.get(k,{})
        gaps[k]={**old,"kind":kind,"target_id":ident,"reason":reason,"status":"pending",
                 "evidence_refs":_union(old.get("evidence_refs",[]),refs),"candidate_nodes":[]}
    def resolve_semantic_gap(ident,reason,refs):
        k="online:"+ident+":"+reason
        if k in gaps and set(refs)&set(gaps[k].get("observation_evidence_refs",[])):
            gaps[k].update(status="resolved",resolved_revision=revision,resolution="GPT semantic reassessment using acquired observation; geometry still separate")
    def base(proposal):
        return {"semantic_status":"unresolved" if proposal.get("status")=="uncertain" else "gpt_assessed",
                "geometry_status":"pending","evidence_refs":list(proposal["evidence_refs"]),
                "last_assessed_revision":revision,"source":"gpt_task_semantics",
                "evidence_fingerprints":{ref:evidence_fingerprint(state["evidence_index"][ref]) for ref in proposal["evidence_refs"]}}
    items=([row["scene_understanding"]] if row.get("scene_understanding") else [])+row.get("region_updates",[])
    for i,item in enumerate(items):
        action=item.get("region_action","uncertain")
        ident=item.get("region_id")
        if action=="uncertain" and not ident:
            gap(_id(state,key,"region_gap",i),"region","region_identity_unresolved",item["evidence_refs"])
            continue
        ident=ident or _id(state,key,"region",i)
        old=regions.get(ident,{})
        new=base(item)
        inside=item["perspective"]=="camera_inside_candidate"
        refs=item["evidence_refs"]
        new["inside_evidence_refs"]=_union(old.get("inside_evidence_refs",[]),refs if inside else [])
        new["visible_evidence_refs"]=_union(old.get("visible_evidence_refs",[]),[] if inside else refs)
        new["evidence_refs"]=_union(old.get("evidence_refs",[]),refs)
        new["evidence_fingerprints"]={**old.get("evidence_fingerprints",{}),**new["evidence_fingerprints"]}
        new["category"]=item.get("region_category") or old.get("category")
        new["features"]=item.get("features") or old.get("features",[])
        new["observation_status"]="inside_observed" if new["inside_evidence_refs"] else "visible_candidate"
        # Model adjacency is a proposal, not verified graph membership.
        new["adjacent_region_ids"]=_union(old.get("adjacent_region_ids",[]),item.get("adjacent_region_ids",[]))
        new["adjacency_status"]="proposed"
        new["boundary_hypotheses"]=item.get("boundary_hypotheses",[]) or old.get("boundary_hypotheses",[])
        new["representative_evidence_refs"]=(new["inside_evidence_refs"] or new["visible_evidence_refs"])[:3]
        new["region_id"]=ident
        if action=="uncertain" or (old.get("category") and new["category"]!=old["category"] and action!="update_existing"):
            new["category"]=old.get("category") or new["category"]
            new["semantic_status"]="unresolved"
        if new["semantic_status"]=="unresolved" or not new["inside_evidence_refs"]:
            gap(ident,"region","region_inside_or_semantics_unresolved",new["evidence_refs"])
        else:resolve_semantic_gap(ident,"region_inside_or_semantics_unresolved",refs)
        regions[ident]=new
    # A physical view cannot be the inside observation of two distinct leaves.
    claims={}
    for ident,region in regions.items():
        for ref in region["inside_evidence_refs"]:claims.setdefault(ref,[]).append(ident)
    for ref,ids in claims.items():
        if len(ids)>1:
            for ident in ids:
                regions[ident]["semantic_status"]="unresolved"
                gap(ident,"region","conflicting_inside_evidence",[ref])
    for i,item in enumerate(row.get("portal_proposals",[])):
        ident=item.get("portal_id") or _id(state,key,"portal",i)
        old=portals.get(ident,{})
        new=base(item)
        new.update(portal_id=ident,description=item["opening_description"],
                   candidate_region_ids=item["candidate_region_ids"] or old.get("candidate_region_ids",[]),
                   evidence_refs=_union(old.get("evidence_refs",[]),item["evidence_refs"]),
                   threshold_pixels={**old.get("threshold_pixels",{}),**item.get("threshold_pixels",{})},
                   motion_status="unknown",
                   evidence_fingerprints={**old.get("evidence_fingerprints",{}),**new["evidence_fingerprints"]})
        if not new["candidate_region_ids"] or not new["threshold_pixels"] or new["semantic_status"]=="unresolved":
            gap(ident,"portal","portal_evidence_unresolved",new["evidence_refs"])
        portals[ident]=new
    for i,item in enumerate(row.get("spatial_relations",[])):
        fields=("subject_id","relation","object_id")
        ident=next((k for k,v in relations.items() if all(v.get(field)==item[field] for field in fields)),_id(state,key,"relation",i))
        old=relations.get(ident,{});fresh=base(item)
        relations[ident]={**old,**fresh,**{k:item[k] for k in fields},
            "evidence_refs":_union(old.get("evidence_refs",[]),item["evidence_refs"]),
            "evidence_fingerprints":{**old.get("evidence_fingerprints",{}),**fresh["evidence_fingerprints"]}}
    for i,item in enumerate(row.get("entity_associations",[])):
        ident=_id(state,key,"assessment",i)
        entities[ident]={**base(item),**{k:item[k] for k in ("category","candidate_entity_ids","hypothesis","requires_detection")}}
        if item["requires_detection"] or item["hypothesis"]=="ambiguous":
            gap(ident,"entity","instance_association_unresolved",item["evidence_refs"])
    prior_landmarks=deepcopy(landmarks)
    claimed_landmarks=set()
    for i,item in enumerate(row.get("landmark_discovery",[])):
        from ..mapping.landmark_discovery import normalize_detection_category,is_background_category
        if is_background_category(item["proposed_category"]):continue
        normalized=normalize_detection_category(item["proposed_category"])
        # Merge only evidence-overlapping descriptions; same category in a room is
        # not sufficient proof of object identity.
        description=" ".join(item["visual_description"].casefold().split())
        matches=[k for k,v in prior_landmarks.items() if k not in claimed_landmarks and
            " ".join(v.get("visual_description","").casefold().split())==description and
            v.get("detector_category")==normalized and
            set(v.get("evidence_refs",[]))&set(item["evidence_refs"])]
        ident=item.get("landmark_id") or (matches[0] if len(matches)==1 else _id(state,key,"landmark",i))
        claimed_landmarks.add(ident)
        old=landmarks.get(ident,{})
        fresh=base(item)
        from ..mapping.decision_scope import established_owner_region
        owner=established_owner_region(state,old)
        conflict=bool(old and ((old.get("detector_category") and normalized and old["detector_category"]!=normalized) or
            (owner and item.get("region_id") and owner!=item["region_id"])))
        if conflict:
            # Preserve the identity hypothesis, but do not silently replace
            # its category/region when a new view contradicts it.
            gap(ident,"landmark","landmark_identity_conflict",_union(old.get("evidence_refs",[]),item["evidence_refs"]))
            landmarks[ident]={**old,"semantic_status":"unresolved","last_assessed_revision":revision,
                "conflicting_proposals":[*old.get("conflicting_proposals",[]),{**fresh,**item}]}
            continue
        landmarks[ident]={**old,**fresh,**item,"landmark_id":ident,"detector_category":normalized,
            "region_id":owner,"region_binding_status":"established" if owner is not None else "pending",
            "candidate_entity_ids":_union(old.get("candidate_entity_ids",[]),item.get("candidate_entity_ids",[])),
            "visual_attributes":_union(old.get("visual_attributes",[]),item.get("visual_attributes",[])),
            "canonical_entity_id":old.get("canonical_entity_id"),
            "evidence_refs":_union(old.get("evidence_refs",[]),item["evidence_refs"]),
            "evidence_fingerprints":{**old.get("evidence_fingerprints",{}),**fresh["evidence_fingerprints"]},
            "detection_status":"pending" if normalized and item["requested_detection"] and not set(item["evidence_refs"])<=set(old.get("detection_tasks",{})) else "unsupported_open_vocab" if normalized is None else old.get("detection_status","not_requested")}
    return {"working_regions":regions,"working_portals":portals,"working_relations":relations,"working_landmarks":landmarks,
            "working_entity_assessments":entities,"knowledge_gaps":gaps}

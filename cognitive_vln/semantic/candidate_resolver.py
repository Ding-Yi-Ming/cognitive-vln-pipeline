"""Durable online semantic records. No semantic distance/score thresholds."""
from copy import deepcopy
from uuid import NAMESPACE_URL,uuid5

def _id(state,key,kind,index):
    return kind+"_"+uuid5(NAMESPACE_URL,f"{state['run_id']}:{key}:{kind}:{index}").hex

def _union(a,b):return sorted(set(a)|set(b))

def region_identity(state,key,proposal,index=0):
    if not proposal or (proposal.get("region_action","uncertain")=="uncertain" and not proposal.get("region_id")):return None
    return proposal.get("region_id") or _id(state,key,"region",index)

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
        if k in gaps and (set(refs)&set(gaps[k].get("observation_evidence_refs",[])) or set(refs)-set(gaps[k].get("evidence_refs",[]))):
            gaps[k].update(status="resolved",resolved_revision=revision,resolution="GPT semantic reassessment using acquired observation; geometry still separate")
    def base(proposal):
        return {"semantic_status":"unresolved" if proposal.get("status")=="uncertain" else "gpt_assessed",
                "geometry_status":"pending","evidence_refs":list(proposal["evidence_refs"]),
                "last_assessed_revision":revision,"source":"gpt_task_semantics",
                "evidence_fingerprints":{ref:evidence_fingerprint(state["evidence_index"][ref]) for ref in proposal["evidence_refs"]}}
    items=([(0,row["scene_understanding"])] if row.get("scene_understanding") else [])+[(i+1,v) for i,v in enumerate(row.get("region_updates",[]))]
    region_ids={i:region_identity(state,key,item,i) for i,item in items}
    for i,item in items:
        action=item.get("region_action","uncertain")
        ident=item.get("region_id")
        if action=="uncertain" and not ident:
            gap(_id(state,key,"region_gap",i),"region","region_identity_unresolved",item["evidence_refs"])
            continue
        ident=region_ids[i]
        old=regions.get(ident,{})
        new={**old,**base(item),"geometry_status":old.get("geometry_status","pending")}
        inside=item["perspective"]=="camera_inside_candidate"
        refs=item["evidence_refs"]
        # Historical identity evidence must never become a new partition seed.
        current=[r for r in refs if state["evidence_index"][r].get("frame_id")==row["frame"]] if row.get("frame") is not None else refs
        inside_refs=current if inside else []
        new["inside_evidence_refs"]=_union(old.get("inside_evidence_refs",[]),inside_refs)
        new["identity_evidence_refs"]=_union(old.get("identity_evidence_refs",[]),[r for r in refs if inside and r not in inside_refs])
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
        if action=="uncertain" or item.get("status")=="uncertain":
            new["category"]=old.get("category") or new["category"]
            new["semantic_status"]="unresolved"
        elif old.get("category") and new["category"]!=old["category"]:
            # Explicit reuse is an identity decision. A category correction
            # does not create another physical region or demand a review.
            new["category_history"]=[*old.get("category_history",[]),{"category":old["category"],"revision":revision}]
        if new["semantic_status"]=="unresolved":
            gap(ident,"region","region_inside_or_semantics_unresolved",new["evidence_refs"])
        else:resolve_semantic_gap(ident,"region_inside_or_semantics_unresolved",refs)
        regions[ident]=new
    # All camera directions of a historical frame share one robot position.
    # Preserve the images and their identity evidence without giving another
    # room an inside visit based on a recalled photo.
    for update in row.get("map_updates",[]):
        if update["operation"]!="withdraw_inside_visit":
            continue
        room=regions[update["target_id"]]
        frames={state["evidence_index"][r]["frame_id"] for r in update["evidence_refs"]}
        withdrawn={r for r in room["inside_evidence_refs"]
                   if state["evidence_index"].get(r,{}).get("frame_id") in frames}
        room["inside_evidence_refs"]=sorted(set(room["inside_evidence_refs"])-withdrawn)
        room["identity_evidence_refs"]=_union(room.get("identity_evidence_refs",[]),withdrawn)
        room["observation_status"]="inside_observed" if room["inside_evidence_refs"] else "visible_candidate"
        room["representative_evidence_refs"]=(room["inside_evidence_refs"] or room.get("visible_evidence_refs",[]))[:3]
        room["last_assessed_revision"]=revision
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
        sides=list(dict.fromkeys([*item["candidate_region_ids"],*(region_ids[j] for j in item.get("region_proposal_indices",[]))]))
        ident=item.get("portal_id")
        if ident is None:
            from math import dist
            matches=[pid for pid,p in portals.items() if not (sides and p.get("candidate_region_ids") and len(set(sides)|set(p["candidate_region_ids"]))>2)
                and any(ref in p.get("threshold_pixels",{}) and dist(uv,p["threshold_pixels"][ref])<=0.01 for ref,uv in item.get("threshold_pixels",{}).items())]
            if len(matches)==1:ident=matches[0]
        ident=ident or _id(state,key,"portal",i)
        old=portals.get(ident,{})
        new={**old,**base(item),"geometry_status":old.get("geometry_status","pending")}
        previous_sides=old.get("candidate_region_ids",[])
        if len(sides)<2 and len(set(sides)|set(previous_sides))<=2:sides=list(dict.fromkeys([*previous_sides,*sides]))
        new.update(portal_id=ident,description=item["opening_description"],
                   candidate_region_ids=sides or previous_sides,
                   evidence_refs=_union(old.get("evidence_refs",[]),item["evidence_refs"]),
                   threshold_pixels={**old.get("threshold_pixels",{}),**item.get("threshold_pixels",{})},
                   motion_status=old.get("motion_status","unknown"),
                   evidence_fingerprints={**old.get("evidence_fingerprints",{}),**new["evidence_fingerprints"]})
        if len(new["candidate_region_ids"])<2 or new["semantic_status"]=="unresolved":
            gap(ident,"portal","portal_evidence_unresolved",new["evidence_refs"])
        else:resolve_semantic_gap(ident,"portal_evidence_unresolved",item["evidence_refs"])
        # Portal adjacency is derived from this authoritative semantic pair
        # in decision_scope, not copied into region adjacency or motion edges.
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
        if item["hypothesis"]=="ambiguous":
            gap(ident,"entity","instance_association_unresolved",item["evidence_refs"])
    from collections import defaultdict
    prior_landmarks=dict(landmarks)
    descriptions=defaultdict(set);instances=defaultdict(set);points=defaultdict(set)
    def point_keys(v):
        return [(v.get("detector_category"),ref,tuple(p)) for ref,p in v.get("image_points",{}).items()]
    for k,v in prior_landmarks.items():
        descriptions[(v.get("detector_category")," ".join(v.get("visual_description","").casefold().split()))].add(k)
        if v.get("matched_entity_id"):instances[v["matched_entity_id"]].add(k)
        for p in point_keys(v):points[p].add(k)
    claimed_landmarks=set()
    for i,item in enumerate(row.get("landmark_discovery",[])):
        from ..mapping.landmark_discovery import normalize_detection_category,online_detection_category,is_background_category
        if is_background_category(item["proposed_category"]):continue
        normalized=(online_detection_category(item["proposed_category"]) if item.get("image_points") and item.get("status")!="uncertain" else normalize_detection_category(item["proposed_category"]))
        # Merge only evidence-overlapping descriptions; same category in a room is
        # not sufficient proof of object identity.
        description=" ".join(item["visual_description"].casefold().split())
        def point_conflict(v):
            # Two different points in the same image can be two adjacent
            # chairs. Never erase that distinction based on identical text.
            return any(point!=v["image_points"][ref] for ref,point in item.get("image_points",{}).items()
                       if ref in v.get("image_points",{}))
        matches=[k for k in descriptions.get((normalized,description),()) if k not in claimed_landmarks and not point_conflict(prior_landmarks[k]) and
            set(prior_landmarks[k].get("evidence_refs",[]))&set(item["evidence_refs"])]
        explicit_match=item.get("matched_entity_id")
        by_instance=[k for k in instances.get(explicit_match,()) if k not in claimed_landmarks]
        # Exact same-image point and standard category are strong identity
        # evidence. Near-but-distinct points are left to GPT, not thresholded.
        point_candidates=set()
        if normalized:
            for ref,point in item.get("image_points",{}).items():
                point_candidates.update(points.get((normalized,ref,tuple(point)),()))
        by_point=[k for k in point_candidates if not point_conflict(landmarks[k])]
        ident=item.get("landmark_id") or (by_instance[0] if len(by_instance)==1 else by_point[0] if len(by_point)==1 else matches[0] if len(matches)==1 else _id(state,key,"landmark",i))
        claimed_landmarks.add(ident)
        old=landmarks.get(ident,{})
        fresh=base(item)
        from ..mapping.decision_scope import established_owner_region
        owner=established_owner_region(state,old)
        asserted_owner=item.get("region_id") or region_ids.get(item.get("region_proposal_index"))
        matched=item.get("matched_entity_id") or old.get("matched_entity_id")
        changed=bool(old and ((old.get("proposed_category") and old["proposed_category"]!=item["proposed_category"]) or
            (owner and asserted_owner and owner!=asserted_owner)))
        correction=bool(item.get("correct_existing") or item.get("landmark_id") or (explicit_match and len(by_instance)==1))
        conflict=bool(changed and not correction and ((old.get("detector_category") and normalized and old["detector_category"]!=normalized) or
            (owner and asserted_owner and owner!=asserted_owner)))
        if item.get("status")!="uncertain" and not conflict:
            owner=asserted_owner or owner
        if item.get("status")=="uncertain":matched=old.get("matched_entity_id")
        match_row=state.get("online_instances",{}).get(matched,{}) if matched else {}
        if old and item.get("status")=="uncertain":
            landmarks[ident]={**old,"uncertain_observations":[*old.get("uncertain_observations",[]),{**fresh,**item}]}
            continue
        if conflict:
            # Preserve the identity hypothesis, but do not silently replace
            # its category/region when a new view contradicts it.
            gap(ident,"landmark","landmark_identity_conflict",_union(old.get("evidence_refs",[]),item["evidence_refs"]))
            landmarks[ident]={**old,"semantic_status":"unresolved","last_assessed_revision":revision,
                "conflicting_proposals":[*old.get("conflicting_proposals",[]),{**fresh,**item}]}
            continue
        landmarks[ident]={**old,**fresh,**item,"landmark_id":ident,"detector_category":normalized,
            "region_id":owner,"region_binding_status":"established" if owner is not None else "pending",
            "region_binding_source":"gpt" if owner is not None and asserted_owner and item.get("status")!="uncertain" else old.get("region_binding_source"),
            "matched_entity_id":matched,
            "image_points":{**old.get("image_points",{}),**item.get("image_points",{})},
            "matched_entity_signature":match_row.get("signature") or old.get("matched_entity_signature"),
            "matched_entity_mask_keys":match_row.get("mask_observation_keys") or old.get("matched_entity_mask_keys",[]),
            "candidate_entity_ids":_union(old.get("candidate_entity_ids",[]),item.get("candidate_entity_ids",[])),
            "visual_attributes":_union(old.get("visual_attributes",[]),item.get("visual_attributes",[])),
            "canonical_entity_id":matched if matched in state.get("entities",{}) else old.get("canonical_entity_id"),
            "semantic_correction_history":[*old.get("semantic_correction_history",[]),*([{"revision":revision,"category":old.get("proposed_category"),"region_id":old.get("region_id")} ] if changed and correction else [])],
            "evidence_refs":_union(old.get("evidence_refs",[]),item["evidence_refs"]),
            "evidence_fingerprints":{**old.get("evidence_fingerprints",{}),**fresh["evidence_fingerprints"]},
            "detection_status":"pending" if normalized and (item["requested_detection"] or (item.get("image_points") and item.get("status")!="uncertain")) and not set(item["evidence_refs"])<=set(old.get("detection_tasks",{})) else "unsupported_open_vocab" if normalized is None else old.get("detection_status","not_requested")}
        for p in point_keys(old):points[p].discard(ident)
        for p in point_keys(landmarks[ident]):points[p].add(ident)
        if owner is not None and item.get("status")!="uncertain":
            fields={"subject_id":ident,"relation":"object_region","object_id":owner}
            relation_id=next((k for k,v in relations.items() if all(v.get(x)==y for x,y in fields.items())),_id(state,key,"landmark_owner",i))
            for k,v in list(relations.items()):
                if v.get("subject_id")==ident and v.get("relation")=="object_region" and v.get("object_id")!=owner:
                    relations[k]={**v,"semantic_status":"superseded"}
            relations[relation_id]={**base(item),**fields}
    return {"working_regions":regions,"working_portals":portals,"working_relations":relations,"working_landmarks":landmarks,
            "working_entity_assessments":entities,"knowledge_gaps":gaps}

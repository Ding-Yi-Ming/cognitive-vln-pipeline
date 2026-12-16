"""Apply explicit GPT semantic equivalence, with immutable measurement/history.

This module never matches by category or proximity and never merges native
masks, geometry, navigable nodes or edges. It canonicalizes the live semantic
view; journaled requests, decisions and raw evidence remain immutable.
"""
from copy import deepcopy

TABLES={"region":"working_regions","landmark":"working_landmarks","portal":"working_portals"}
SINGULAR={"region_id","landmark_id","portal_id","room_id","subject_id","object_id","target_id",
          "matched_landmark_id","last_assessed_room_id","active_room_id"}
PLURAL={"adjacent_region_ids","candidate_region_ids","target_region_ids","target_portal_ids",
        "landmark_ids","portal_ids","important_relations","portal_assessments","resolved_knowledge_refs"}

def _unique(values):
    result=[]
    for value in values:
        if value not in result:result.append(deepcopy(value))
    return result

def _canonical(ident,redirect):
    while ident in redirect:ident=redirect[ident]
    return ident

def canonical_identity(state,section,ident):
    """Resolve a historical semantic ID without altering historical receipts."""
    table=state.get(section,{})
    if ident is None or ident in table:return ident
    key="merged_room_ids" if section=="room_knowledge" else "merged_identity_ids"
    return next((k for k,v in table.items() if ident in v.get(key,[])),ident)

def merge_plan(state,proposals):
    redirects={}
    for p in proposals:
        table=TABLES[p["kind"]];a=p["merge_id"];b=p["keep_id"]
        if a==b or a not in state.get(table,{}) or b not in state.get(table,{}):
            raise ValueError("identity merge requires two distinct existing semantic IDs of the same kind")
        if a in redirects and redirects[a]!=b:
            raise ValueError("conflicting identity merge destinations")
        redirects[a]=b
    for start in redirects:
        seen=set();value=start
        while value in redirects:
            if value in seen:raise ValueError("cyclic identity merges")
            seen.add(value);value=redirects[value]
    return {k:_canonical(v,redirects) for k,v in redirects.items()}

def _remap(value,redirect,field=None):
    # Do not rewrite text, raw evidence IDs, historical proposals or native IDs.
    if field in {"identity_merge_history","exploration_decisions","conflicting_proposals","uncertain_observations",
                 "semantic_correction_history","evidence_fingerprints","image_points","threshold_pixels","detection_tasks","coarse_observations"}:
        return deepcopy(value)
    if isinstance(value,dict):return {k:_remap(v,redirect,k) for k,v in value.items()}
    if isinstance(value,list):
        items=[_remap(v,redirect,field) for v in value]
        return _unique(items) if field in PLURAL else items
    if isinstance(value,str) and (field in SINGULAR or field in PLURAL):return redirect.get(value,value)
    return value

def _combine(keep,removed,kind,proposal,revision,decision_key):
    result=deepcopy(keep)
    # Only evidence/semantic history is unioned. A selected keep_id retains
    # its category and ownership unless GPT explicitly corrected it this turn.
    list_fields=("evidence_refs","inside_evidence_refs","visible_evidence_refs","identity_evidence_refs",
        "representative_evidence_refs","features","boundary_hypotheses","adjacent_region_ids",
        "visual_attributes","candidate_entity_ids","semantic_correction_history","uncertain_observations",
        "conflicting_proposals","merged_identity_ids")
    for field in list_fields:
        if field in keep or field in removed:result[field]=_unique([*keep.get(field,[]),*removed.get(field,[])])
    for field in ("evidence_fingerprints","image_points","threshold_pixels","detection_tasks","coarse_observations"):
        if field in keep or field in removed:result[field]={**removed.get(field,{}),**keep.get(field,{})}
    result["evidence_refs"]=_unique([*result.get("evidence_refs",[]),*proposal["evidence_refs"]])
    result["merged_identity_ids"]=_unique([*result.get("merged_identity_ids",[]),proposal["merge_id"]])
    history=deepcopy(keep.get("identity_merge_history",[]))+deepcopy(removed.get("identity_merge_history",[]))
    history.append({"decision_key":decision_key,"revision":revision,**deepcopy(proposal),
                    "previous_identity":{k:deepcopy(v) for k,v in removed.items() if k!="identity_merge_history"}})
    result["identity_merge_history"]=history
    result["semantic_status"]=keep.get("semantic_status",removed.get("semantic_status","gpt_assessed"))
    result["last_assessed_revision"]=revision
    if kind=="region":
        result["observation_status"]="inside_observed" if result.get("inside_evidence_refs") else "visible_candidate"
        result["representative_evidence_refs"]=(result.get("inside_evidence_refs") or result.get("visible_evidence_refs",[]))[:3]
    elif kind=="landmark":
        if not result.get("region_id") and removed.get("region_binding_status")=="established":
            for field in ("region_id","region_binding_status","region_binding_source"):result[field]=removed.get(field)
        a=keep.get("matched_entity_id");b=removed.get("matched_entity_id")
        physical_claims=_unique([*keep.get("merged_physical_candidates",[]),*removed.get("merged_physical_candidates",[]),
                                 *[x for x in (a,b) if x]])
        if len(physical_claims)>1:
            # Semantic equivalence alone is not a license to join two measured
            # surfaces. Keep both physical candidates, defer metric association.
            result["candidate_entity_ids"]=_unique([*result.get("candidate_entity_ids",[]),*physical_claims])
            result["merged_physical_candidates"]=physical_claims
            result["matched_entity_id"]=None;result["matched_entity_signature"]=None
            result["matched_entity_mask_keys"]=[];result["canonical_entity_id"]=None
            result["geometry_status"]="pending";result["instance_association_status"]="merged_semantics_multiple_masks"
        elif b and not a:
            for field in ("matched_entity_id","matched_entity_signature","matched_entity_mask_keys",
                          "canonical_entity_id","geometry_status","instance_association_status"):
                if field in removed:result[field]=deepcopy(removed[field])
    else:
        sides=_unique([*keep.get("candidate_region_ids",[]),*removed.get("candidate_region_ids",[])])
        if len(sides)<=2:result["candidate_region_ids"]=sides
        # Keep original geometry state, never manufacture passage.
    return result

def apply_identity_merges(state,proposals,decision_key):
    if not proposals:return {}
    redirect=merge_plan(state,proposals)
    revision=state["revision"]+1
    live={key:deepcopy(state.get(key,{})) for key in (*TABLES.values(),"working_relations",
        "working_entity_assessments","knowledge_gaps","online_instances","room_knowledge")}
    # Flatten chains first; merge directly to their chosen surviving root.
    from .candidate_resolver import evidence_fingerprint
    # Region equivalence precedes portal/landmark union so their owner IDs
    # and endpoint sets refer to the same physical region.
    for p in sorted(proposals,key=lambda x:{"region":0,"landmark":1,"portal":2}[x["kind"]]):
        table=live[TABLES[p["kind"]]];src=p["merge_id"];dst=redirect[src]
        if src not in table:continue
        removed=table.pop(src)
        table[dst]=_combine(_remap(table[dst],redirect),_remap(removed,redirect),p["kind"],{**p,"keep_id":dst},revision,decision_key)
        table[dst].setdefault("evidence_fingerprints",{}).update({ref:evidence_fingerprint(state["evidence_index"][ref]) for ref in p["evidence_refs"]})
    # Collapse room summaries belonging to the same canonical region.
    rooms=live["room_knowledge"];active=state.get("active_room")
    groups={}
    for ident,row in rooms.items():
        rid=row.get("region_id")
        if rid in redirect or rid in redirect.values():groups.setdefault(redirect.get(rid,rid),[]).append(ident)
    room_redirect={}
    for rid,ids in groups.items():
        if len(ids)<2:continue
        # Preserve the room record of the canonical region, or active one if
        # it already belongs to that region. Preserve the newest assessment.
        ids.sort(key=lambda x:(rooms[x].get("region_id")!=rid,x!=active,x))
        keeper=ids[0];all_rows=[rooms[x] for x in ids]
        latest=max(all_rows,key=lambda x:x.get("last_assessed_revision",0))
        combined={**rooms[keeper],**deepcopy(latest),"room_id":keeper,"region_id":rid}
        for field in ("task_ids","evidence_refs","region_evidence_refs","region_features",
                      "observed_view_sectors","exploration_decisions","merged_room_ids"):
            combined[field]=_unique([v for row in all_rows for v in row.get(field,[])])
        combined["merged_room_ids"]=_unique([*combined["merged_room_ids"],*ids[1:]])
        for old in ids[1:]:room_redirect[old]=keeper;rooms.pop(old)
        if active in ids:
            combined["left"]=False
            current=next(row for x,row in zip(ids,all_rows) if x==active)
            for field in ("pending_observation","last_observation","phase"):
                if field in current:combined[field]=deepcopy(current[field])
                elif field=="pending_observation":combined.pop(field,None)
        rooms[keeper]=combined
    redirects={**redirect,**room_redirect}
    active=redirects.get(active,active)
    # Canonicalize all live semantic references, not the historical journal.
    for section,table in live.items():
        live[section]={k:_remap(v,redirects) for k,v in table.items()}
    for rid,row in live["working_regions"].items():
        row["adjacent_region_ids"]=[x for x in row.get("adjacent_region_ids",[]) if x!=rid]
    for row in live["working_portals"].values():
        if len(row.get("candidate_region_ids",[]))<2 and row.get("candidate_region_ids"):
            row["semantic_connection_status"]="internal_or_single_side"
    relations=live["working_relations"];seen={}
    for ident,row in relations.items():
        if row.get("semantic_status")=="superseded":continue
        key=(row.get("subject_id"),row.get("relation"),row.get("object_id"))
        owner=live["working_landmarks"].get(key[0],{})
        if key[1]=="object_region" and owner.get("region_binding_status")=="established" and owner.get("region_id")!=key[2]:
            row["semantic_status"]="superseded";continue
        if key[0]==key[2]:
            row["semantic_status"]="superseded";continue
        if key in seen:
            prior=relations[seen[key]]
            prior["evidence_refs"]=_unique([*prior.get("evidence_refs",[]),*row.get("evidence_refs",[])])
            prior["evidence_fingerprints"]={**row.get("evidence_fingerprints",{}),**prior.get("evidence_fingerprints",{})}
            row["semantic_status"]="superseded"
        else:seen[key]=ident
    # A merge settles equivalence, not every uncertainty associated with
    # that object. Existing gap IDs and dispositions remain unless GPT
    # explicitly updates them in the same joint decision.
    for rid,room in live["room_knowledge"].items():
        canonical=live["working_regions"].get(room.get("region_id"),{})
        if canonical.get("category"):room["region_category"]=canonical["category"]
        room["knowledge_gaps"]={k:deepcopy(v) for k,v in live["knowledge_gaps"].items() if v.get("room_id")==rid}
        room["unexplored_hypotheses"]=[v.get("reason","") for v in room["knowledge_gaps"].values()
                                      if v.get("status") not in {"resolved","rejected"}]
    live["active_room"]=active
    tasks=deepcopy(state.get("tasks",{}))
    if tasks.get("active_observation") and room_redirect:
        tasks["active_observation"]=_remap(tasks["active_observation"],room_redirect)
        live["tasks"]=tasks
    return live

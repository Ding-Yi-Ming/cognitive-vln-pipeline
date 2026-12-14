"""Durable online semantic records. No semantic distance/score thresholds."""
from copy import deepcopy
from uuid import NAMESPACE_URL,uuid5

def _id(state,key,kind,index):
    return kind+"_"+uuid5(NAMESPACE_URL,f"{state['run_id']}:{key}:{kind}:{index}").hex

def _union(a,b):return sorted(set(a)|set(b))

def resolve_candidates(state,key,row):
    revision=state["revision"]+1
    regions=deepcopy(state["working_regions"])
    portals=deepcopy(state["working_portals"])
    relations=deepcopy(state["working_relations"])
    entities=deepcopy(state["working_entity_assessments"])
    gaps=deepcopy(state["knowledge_gaps"])
    def gap(ident,kind,reason,refs):
        k="online:"+ident+":"+reason
        gaps[k]={"kind":kind,"target_id":ident,"reason":reason,"status":"pending",
                 "evidence_refs":list(refs),"candidate_nodes":[]}
    def base(proposal):
        return {"semantic_status":"unresolved" if proposal.get("status")=="uncertain" else "gpt_assessed",
                "geometry_status":"pending","evidence_refs":list(proposal["evidence_refs"]),
                "last_assessed_revision":revision,"source":"gpt_task_semantics"}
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
        new["category"]=item.get("region_category") or old.get("category")
        new["features"]=item.get("features") or old.get("features",[])
        new["observation_status"]="inside_observed" if new["inside_evidence_refs"] else "visible_candidate"
        new["adjacent_region_ids"]=_union(old.get("adjacent_region_ids",[]),item.get("adjacent_region_ids",[]))
        new["boundary_hypotheses"]=item.get("boundary_hypotheses",[]) or old.get("boundary_hypotheses",[])
        new["representative_evidence_refs"]=(new["inside_evidence_refs"] or new["visible_evidence_refs"])[:3]
        new["region_id"]=ident
        if action=="uncertain" or (old.get("category") and new["category"]!=old["category"] and action!="update_existing"):
            new["category"]=old.get("category") or new["category"]
            new["semantic_status"]="unresolved"
        if new["semantic_status"]=="unresolved" or not new["inside_evidence_refs"]:
            gap(ident,"region","region_inside_or_semantics_unresolved",new["evidence_refs"])
        regions[ident]=new
    for i,item in enumerate(row.get("portal_proposals",[])):
        ident=item.get("portal_id") or _id(state,key,"portal",i)
        old=portals.get(ident,{})
        new=base(item)
        new.update(portal_id=ident,description=item["opening_description"],
                   candidate_region_ids=item["candidate_region_ids"] or old.get("candidate_region_ids",[]),
                   evidence_refs=_union(old.get("evidence_refs",[]),item["evidence_refs"]),
                   threshold_pixels={**old.get("threshold_pixels",{}),**item.get("threshold_pixels",{})},
                   motion_status="unknown")
        if not new["candidate_region_ids"] or not new["threshold_pixels"] or new["semantic_status"]=="unresolved":
            gap(ident,"portal","portal_evidence_unresolved",new["evidence_refs"])
        portals[ident]=new
    for i,item in enumerate(row.get("spatial_relations",[])):
        ident=_id(state,key,"relation",i)
        relations[ident]={**base(item),**{k:item[k] for k in ("subject_id","relation","object_id")}}
    for i,item in enumerate(row.get("entity_associations",[])):
        ident=_id(state,key,"assessment",i)
        entities[ident]={**base(item),**{k:item[k] for k in ("category","candidate_entity_ids","hypothesis","requires_detection")}}
        if item["requires_detection"] or item["hypothesis"]=="ambiguous":
            gap(ident,"entity","instance_association_unresolved",item["evidence_refs"])
    return {"working_regions":regions,"working_portals":portals,"working_relations":relations,
            "working_entity_assessments":entities,"knowledge_gaps":gaps}

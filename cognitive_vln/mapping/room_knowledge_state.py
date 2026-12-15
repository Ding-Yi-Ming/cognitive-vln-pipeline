"""Evidence-bound room memory. Semantic sufficiency is not physical verification."""
from copy import deepcopy
from uuid import NAMESPACE_URL, uuid5

def room_candidate_id(state, request):
    return "room_"+uuid5(NAMESPACE_URL,f"{state['run_id']}:{request['task']}:{request['frame']}").hex

def new_room(room_id, revision):
    return dict(room_id=room_id, task_ids=[], status="observing", phase="ENTERED",
                region_id=None, region_category=None, region_features=[], region_evidence_refs=[],
                evidence_refs=[], landmarks={}, entity_candidates={}, portals={}, spatial_relations={},
                knowledge_gaps={}, observed_view_sectors=[], unexplored_hypotheses=[],
                exploration_decisions=[], last_assessed_revision=revision,
                completion_decision_id=None, source="measured_candidate",
                revision=revision, left=False)

def physical(row):
    return row.get("source")!="matterport3d_original_rgbd" and all(row.get(k) is not None for k in
        ("rgb_sha256","depth_sha256","camera_pose_world","camera_intrinsics"))

def union(a,b):
    return sorted(set(a)|set(b))

def summarize(room):
    from .map_agent_models import RoomKnowledgeSummary
    values={k:deepcopy(v) for k,v in room.items() if k in RoomKnowledgeSummary.model_fields}
    values["evidence_refs"]=values.get("evidence_refs",[])[-12:]
    values["observed_view_sectors"]=values.get("observed_view_sectors",[])[-12:]
    allowed={"landmark_id","entity_id","portal_id","relation_id","region_id","category","proposed_category",
             "detector_category","visual_description","visual_attributes","navigation_role","importance","visibility",
             "confidence","semantic_status","geometry_status","detection_status","identity_status","status","source",
             "description","opening_description","candidate_region_ids","candidate_entity_ids","subject_id","object_id",
             "relation","reason","evidence_refs","last_assessed_revision","revision","canonical_entity_id","motion_status"}
    for key in ("landmarks","entity_candidates","portals","spatial_relations"):
        values[key]={ident:{k:v for k,v in record.items() if k in allowed}
                     for ident,record in list(values.get(key,{}).items())[-16:]}
    # Keep retained relationship endpoints in the same room snapshot, if owned here.
    endpoints={v[k] for v in values["spatial_relations"].values() for k in ("subject_id","object_id") if isinstance(v.get(k),str)}
    for key in ("landmarks","entity_candidates","portals"):
        for ident in endpoints & set(room.get(key,{})):
            values[key][ident]={k:deepcopy(v) for k,v in room[key][ident].items() if k in allowed}
    return RoomKnowledgeSummary.model_validate(values).model_dump(mode="json")

def gap_id(room_id, proposal):
    description=" ".join(proposal.description.casefold().split())
    return "online:room:"+room_id+":"+uuid5(NAMESPACE_URL,proposal.kind+":"+description).hex

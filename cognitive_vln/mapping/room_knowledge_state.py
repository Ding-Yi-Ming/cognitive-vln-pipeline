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

def summarize(room,selected=None):
    if selected is not None:
        # Production room views carry only metadata and selected IDs.
        view={k:deepcopy(room[k]) for k in ("region_id","status","phase","region_category","region_features") if k in room}
        for field,sections in (("landmarks",("working_landmarks",)),("entity_candidates",("entities","online_instances")),
                               ("portals",("working_portals",)),("spatial_relations",("working_relations",)),
                               ("knowledge_gaps",("knowledge_gaps",))):
            ids=set().union(*(set(selected.get(s,{})) for s in sections))
            view[field]={k:{} for k in room.get(field,{}) if k in ids}
        for key in ("object_visibility_assessment","traversable_space_assessment"):
            if room.get(key):view[key]={k:deepcopy(room[key][k]) for k in ("status","unresolved_areas") if k in room[key]}
        return view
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
    # No relationship endpoint may silently expand the selected record set.
    return RoomKnowledgeSummary.model_validate(values).model_dump(mode="json")

def gap_id(room_id, proposal):
    description=" ".join(proposal.description.casefold().split())
    return "online:room:"+room_id+":"+uuid5(NAMESPACE_URL,proposal.kind+":"+description).hex

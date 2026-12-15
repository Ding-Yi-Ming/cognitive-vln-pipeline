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
    for key in ("landmarks","entity_candidates","portals","spatial_relations"):
        values[key]=dict(list(values.get(key,{}).items())[-16:])
        # A single view may support many records. Keep the references and
        # measured sectors in the prompt, and the full replay data in the store.
        for record in values[key].values():
            record.pop("evidence_fingerprints",None)
            record.pop("mask_observation_keys",None)
    return RoomKnowledgeSummary.model_validate(values).model_dump(mode="json")

def gap_id(room_id, proposal):
    description=" ".join(proposal.description.casefold().split())
    return "online:room:"+room_id+":"+uuid5(NAMESPACE_URL,proposal.kind+":"+description).hex

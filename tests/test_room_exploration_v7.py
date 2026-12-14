from cognitive_vln.mapping.map_agent_models import JointMappingDecision
from cognitive_vln.mapping.room_exploration import validate_room, apply_room, finish_room
from cognitive_vln.mapping.room_knowledge_state import room_candidate_id
from cognitive_vln.mapping.event_detector import EventDetector
from cognitive_vln.semantic.map_knowledge_state import MapKnowledgeState
import pytest

def fixture(tmp_path):
    store=MapKnowledgeState(tmp_path,"scene",{},"test")
    store.register_evidence({"f0:front":{"ref":"f0:front","frame_id":"f0","rgb_sha256":"rgb",
        "depth_sha256":"depth","camera_pose_world":[0,0,0],"camera_intrinsics":[1,1,1]}})
    req={"task":"task","frame":"f0","joint_evidence_refs":["f0:front"],"remaining_observation_budget":2}
    return store,req

def decision(state,req,status="continue",**extra):
    return JointMappingDecision.model_validate({"navigation":{"operation":"STOP","purpose":"test","reason":"test"},
        "task_progress":{},"decision_summary":"test","scene_understanding":{"evidence_refs":["f0:front"],
        "region_action":"create_candidate","region_category":"living room","perspective":"camera_inside_candidate"},
        "room_exploration":{"room_id":room_candidate_id(state,req),"room_understanding":"room candidate",
        "region_category":"living room","exploration_status":status,"sufficiency_reason":"test reason",
        "evidence_refs":["f0:front"],**extra}})

def test_room_sufficient_persists_and_exit(tmp_path):
    store,req=fixture(tmp_path)
    joint=decision(store.state,req,"sufficient",resolved_knowledge_refs=["f0:front"])
    validate_room(joint,req,store.state)
    store.program_update(**apply_room(store.state,{},joint,req,"task:1"))
    finish_room(store,"teacher_stop")
    restored=MapKnowledgeState(tmp_path,"scene",{},"test")
    room=next(iter(restored.state["room_knowledge"].values()))
    assert room["status"]=="sufficient" and room["left"] and room["completion_decision_id"]=="task:1"

def test_room_blocked_and_budget_are_not_sufficient(tmp_path):
    store,req=fixture(tmp_path)
    joint=decision(store.state,req,"blocked")
    validate_room(joint,req,store.state)
    updates=apply_room(store.state,{},joint,req,"task:1")
    assert next(iter(updates["room_knowledge"].values()))["status"]=="blocked"
    joint=decision(store.state,req)
    assert next(iter(apply_room(store.state,{},joint,{**req,"remaining_observation_budget":0},"task:2")["room_knowledge"].values()))["status"]=="partial"

def test_room_rejects_unreferenced_sufficiency(tmp_path):
    store,req=fixture(tmp_path)
    with pytest.raises(ValueError):validate_room(decision(store.state,req,"sufficient"),req,store.state)

def test_event_distinguishes_navigation_and_cognition():
    e=EventDetector()
    e.detect(task="t",position=(0,0,0),heading=0,now=0)
    idle=e.detect(task="t",position=(0,0,0),heading=0,now=1)
    assert not idle.spatial_cognition_required and not idle.navigation_replan_required
    nav=e.detect(task="t",position=(0,0,0),heading=0,now=2,needs_navigation=True)
    assert nav.navigation_replan_required and not nav.spatial_cognition_required

def test_new_gap_slot_and_guarded_viewpoint(tmp_path):
    store,req=fixture(tmp_path)
    req.update(navigation_targets=[{"id":"P1","known_path_distance_m":1.0},
        {"id":"P2","known_path_distance_m":9.0}])
    rid=room_candidate_id(store.state,req)
    gid=f"online:room:{rid}:slot:1"
    joint=decision(store.state,req,unresolved_knowledge=[{"gap_id":gid,"kind":"landmark",
        "description":"identify landmark","evidence_refs":["f0:front"]}],
        candidate_viewpoint_id="P1",next_observation_goal="new view")
    raw=joint.model_dump(mode="json")
    raw["navigation"]={"operation":"NAVIGATE_TO_VIEWPOINT","target_id":"P1",
        "target_knowledge_gap":gid,"purpose":"observe","reason":"gap"}
    raw["observation_request"]={"target_id":"P1","expected_knowledge":"new view"}
    joint=JointMappingDecision.model_validate(raw)
    validate_room(joint,req,store.state)
    updates=apply_room(store.state,{},joint,req,"task:1")
    assert updates["knowledge_gaps"][gid]["status"]=="pending"
    assert updates["room_knowledge"][rid]["pending_observation"]["target_id"]=="P1"
    raw["room_exploration"]["candidate_viewpoint_id"]="P2"
    with pytest.raises(ValueError):validate_room(JointMappingDecision.model_validate(raw),req,store.state)

def test_historical_view_cannot_support_room_decision(tmp_path):
    store,req=fixture(tmp_path)
    rows=store.state["evidence_index"].copy()
    rows["f0:front"]={**rows["f0:front"],"source":"matterport3d_original_rgbd"}
    store.program_update(evidence_index=rows)
    with pytest.raises(ValueError):
        validate_room(decision(store.state,req,"sufficient",resolved_knowledge_refs=["f0:front"]),req,store.state)

def test_missing_room_response_remains_observing(tmp_path):
    store,req=fixture(tmp_path)
    joint=decision(store.state,req).model_copy(update={"room_exploration":None})
    updates=apply_room(store.state,{},joint,req,"task:1")
    assert updates["room_knowledge"][updates["active_room"]]["status"]=="observing"
    store.program_update(**updates)
    finish_room(store,"decision_budget")
    assert next(iter(store.state["room_knowledge"].values()))["status"]=="partial"

def test_room_gap_resolution_requires_new_observation(tmp_path):
    store,req=fixture(tmp_path)
    rid=room_candidate_id(store.state,req)
    gid=f"online:room:{rid}:slot:1"
    gap={"gap_id":gid,"kind":"landmark","description":"identify landmark","evidence_refs":["f0:front"]}
    joint=decision(store.state,req,unresolved_knowledge=[gap])
    store.program_update(**apply_room(store.state,{},joint,req,"task:1"))
    with pytest.raises(ValueError):validate_room(decision(store.state,req,unresolved_knowledge=[{**gap,"status":"resolved"}]),req,store.state)

from cognitive_vln.mapping.decision_scope import build_decision_scope,select_local_records,rebuild_room_memberships
from cognitive_vln.mapping.model_context import project_prompt_context

def state():
    return {"active_room":"a","room_knowledge":{"a":{"region_id":"A","landmarks":{"sofa":{}}},"b":{"region_id":"B"},"c":{"region_id":"C","region_evidence_refs":["f:front"]}},
            "working_regions":{"A":{"adjacent_region_ids":["C"]},"B":{},"C":{}},
            "portals":{"ab":{"binding_status":"bound","connections":["A","B"],"motion":"blocked"},"bc":{"binding_status":"bound","connections":["B","C"]}},
            "evidence_index":{"f:front":{"frame_id":"f","rgb_sha256":"x"}},
            "working_landmarks":{"sofa":{"region_id":"B","region_binding_status":"established","evidence_refs":["f:front"]},"unknown":{"region_id":"A","evidence_refs":["f:front"]},"far":{"region_id":"C","region_binding_status":"established","evidence_refs":["f:front"]}},
            "knowledge_gaps":{}}

def test_owner_not_camera_or_shared_evidence():
    s=state()
    rooms=rebuild_room_memberships(s)
    assert rooms["a"]["landmarks"]=={}
    assert set(rooms["b"]["landmarks"])=={"sofa"}
    assert set(rooms["c"]["landmarks"])=={"far"}
    assert "unknown" in s["working_landmarks"]

def test_one_hop_blocked_adjacency_and_no_refill():
    s=state()
    scope=build_decision_scope(s,{"frame":"f"})
    assert scope.allowed_region_ids=={"A","B"}
    assert scope.room_ids=={"a","b"}
    for i in range(500):
        s["working_landmarks"][str(i)]={"region_id":"A","region_binding_status":"established","proposed_category":"irrelevant"}
    selected,_=select_local_records(s,{"frame":"f"},scope)
    assert set(selected["working_landmarks"])=={"sofa","unknown"}

def test_project_never_refills_and_refs_are_current():
    req={"joint_evidence_refs":["f:front"],"working_landmarks":{"sofa":{"evidence_refs":["f:front","old:front"]}},
         "room_context":{"active_room_id":"a","room_index":{"c":{}},"rooms":{"a":{"region_id":"A","landmarks":{"sofa":{},"extra":{}},"resume_task_subgoal":{"instruction":"old"}}}}}
    view=project_prompt_context(req)
    assert set(view["working_landmarks"])=={"sofa"}
    assert view["working_landmarks"]["sofa"]["evidence_refs"]==["f:front"]
    assert view["room_context"]["rooms"]["a"]["landmark_ids"]==["sofa"]
    assert "room_index" not in view["room_context"]
    assert "resume_task_subgoal" not in view["room_context"]["rooms"]["a"]

def test_unknown_room_no_global_fallback():
    s=state();s["active_room"]=None
    selected,_=select_local_records(s,{"frame":"f"})
    assert selected["working_regions"]=={}
    assert set(selected["working_landmarks"])=={"unknown"}

def test_real_verified_crossing_and_point_proxy_not_owner():
    from cognitive_vln.mapping.decision_scope import verified_portal_sides,established_owner_region
    assert verified_portal_sides({"binding_status":"verified_crossing","connections":["A","B"],"motion":"blocked"})=={"A","B"}
    assert established_owner_region({},{"region":"A","region_binding":{"method":"point_observation_region_proxy"}}) is None

def test_unbound_region_proposal_is_not_model_ownership():
    s=state()
    selected,_=select_local_records(s,{"frame":"f"})
    assert selected["working_landmarks"]["unknown"]["region_id"] is None

def test_remote_gap_shared_evidence_does_not_leak():
    s=state()
    s["knowledge_gaps"]["remote"]={"room_id":"c","target_id":"C","status":"pending","evidence_refs":["f:front"]}
    selected,_=select_local_records(s,{"frame":"f"})
    assert not selected["knowledge_gaps"]

def test_visible_semantic_allowlist_rejects_hidden_known_identity():
    import pytest
    from cognitive_vln.mapping.decision_scope import validate_visible_decision
    from cognitive_vln.mapping.map_agent_models import JointMappingDecision
    joint=JointMappingDecision.model_validate({"navigation":{"operation":"STOP","purpose":"task","reason":"done"},
        "task_progress":{},"decision_summary":"done","map_updates":[{"target_id":"hidden","operation":"request_review","reason":"review","evidence_refs":["f:front"]}]})
    with pytest.raises(ValueError,match="not offered"):
        validate_visible_decision(joint,{"joint_evidence_refs":["f:front"]})

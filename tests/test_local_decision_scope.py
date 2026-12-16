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

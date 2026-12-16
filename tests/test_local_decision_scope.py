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


def test_request_local_alias_roundtrip_and_unknown_rejection():
    import pytest
    from cognitive_vln.mapping.model_context import alias_context,restore_response_aliases
    ident="landmark_"+"x"*32
    context={"instruction":ident,"working_landmarks":{ident:{"category":"chair"}},"operation_catalog":[{"operation":"navigate","target_id":"native"}],"room_context":{"rooms":{"a":{"landmark_ids":[ident]}}}}
    view,reverse=alias_context(context)
    assert list(view["working_landmarks"])==["@l1"]
    assert view["room_context"]["rooms"]["a"]["landmark_ids"]==["@l1"]
    assert view["instruction"]==ident and view["operation_catalog"]==context["operation_catalog"]
    assert restore_response_aliases({"landmark_id":"@l1"},reverse)=={"landmark_id":ident}
    with pytest.raises(ValueError,match="not offered"):
        restore_response_aliases({"landmark_id":"@l2"},reverse)

def test_remote_rooms_do_not_expand_local_projection():
    s=state();req={"frame":"f","instruction":"find sofa"}
    baseline,_=select_local_records(s,req)
    for i in range(10000):
        s["room_knowledge"][f"remote{i}"]={"region_id":f"R{i}"}
        s["working_regions"][f"R{i}"]={}
    actual,_=select_local_records(s,req)
    assert baseline==actual


def test_owner_change_rebuilds_both_room_indexes():
    s=state();s["room_knowledge"]=rebuild_room_memberships(s)
    s["working_landmarks"]["sofa"]["region_id"]="A"
    rooms=rebuild_room_memberships(s)
    assert "sofa" in rooms["a"]["landmarks"] and "sofa" not in rooms["b"]["landmarks"]
    assert s["working_landmarks"]["sofa"]["evidence_refs"]==["f:front"]

def test_history_reference_bound_and_distinct_identity():
    req={"joint_evidence_refs":["f:front","h:front"],"working_landmarks":{k:{"category":"chair","evidence_refs":["f:front","h:front"]+[f"old{i}:front" for i in range(49)]} for k in ("chair1","chair2")}}
    result=project_prompt_context(req)
    assert set(result["working_landmarks"])=={"chair1","chair2"}
    assert all(v["evidence_refs"]==["f:front","h:front"] for v in result["working_landmarks"].values())
    assert len(req["working_landmarks"]["chair1"]["evidence_refs"])==51


def test_previous_task_observation_cleared_without_losing_knowledge():
    from types import SimpleNamespace
    from cognitive_vln.mapping.room_exploration import clear_stale_task_observation
    s={"revision":2,"tasks":{"active_observation":{"task":"A","room_id":"r","decision_key":"A:1"}},
       "room_knowledge":{"r":{"pending_observation":{"target_id":"p"},"resume_task_subgoal":{"instruction":"old"},"evidence_refs":["f:front"]}}}
    store=SimpleNamespace(state=s,program_update=lambda **kw:s.update(kw))
    clear_stale_task_observation(store,"B")
    assert "active_observation" not in s["tasks"]
    assert "pending_observation" not in s["room_knowledge"]["r"]
    assert s["room_knowledge"]["r"]["evidence_refs"]==["f:front"]


def test_two_repairs_share_one_source_panel(tmp_path):
    from PIL import Image
    from cognitive_vln.mapping.geometry_repair import review_image
    rgb=tmp_path/"f.png";Image.new("RGB",(100,100),"black").save(rgb)
    frames={"f":{"views":{"front":{"rgb":"f.png"}}}}
    rows=[{"id":"R"+str(i),"kind":"contradicted_rgbd_wall","evidence_refs":["f:front"],
           "markers":{"f:front":{"points":[[.25+i*.5,.5]]}}} for i in range(2)]
    out=review_image(rows,frames,tmp_path,tmp_path/"review.jpg")
    with Image.open(out) as image:
        assert image.size==(540,306)
    assert [row["id"] for row in rows]==["R0","R1"]

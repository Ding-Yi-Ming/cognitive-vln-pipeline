from cognitive_vln.mapping.map_agent_models import JointMappingDecision
from cognitive_vln.mapping.room_exploration import validate_room, apply_room, finish_room, bind_new_gap, proposed_gaps
from cognitive_vln.mapping.room_knowledge_state import room_candidate_id, gap_id
from cognitive_vln.mapping.event_detector import EventDetector
from cognitive_vln.semantic.map_knowledge_state import MapKnowledgeState
import pytest

def fixture(tmp_path):
    store=MapKnowledgeState(tmp_path,"scene",{},"test")
    store.register_evidence({"f0:front":{"ref":"f0:front","frame_id":"f0","rgb_sha256":"rgb",
        "depth_sha256":"depth","camera_pose_world":[0,0,0],"camera_intrinsics":[1,1,1]}})
    req={"task":"task","frame":"f0","joint_evidence_refs":["f0:front"],"remaining_observation_budget":2}
    return store,req

def dimension(ref="f0:front",status="sufficient",fact="main room landmarks and layout observed"):
    return {"status":status,"reason":"visual assessment", "observed_facts":[fact],
            "unresolved_areas":[] if status=="sufficient" else ["important unseen area"],
            "evidence_refs":[ref]}

def decision(state,req,status="continue",**extra):
    return JointMappingDecision.model_validate({"navigation":{"operation":"STOP","purpose":"test","reason":"test"},
        "task_progress":{},"decision_summary":"test","scene_understanding":{"evidence_refs":["f0:front"],
        "region_action":"create_candidate","region_category":"living room","perspective":"camera_inside_candidate"},
        "room_exploration":{"room_id":room_candidate_id(state,req),"room_understanding":"room candidate",
        "region_category":"living room","exploration_status":status,"sufficiency_reason":"test reason",
        "evidence_refs":["f0:front"],
        "object_visibility_assessment":dimension(status="sufficient" if status=="sufficient" else "insufficient"),
        "traversable_space_assessment":dimension(),**extra}})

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

@pytest.mark.parametrize("field,registry", [
    ("important_relations","working_relations"), ("portal_assessments","working_portals")
])
def test_room_references_require_registered_ids(tmp_path,field,registry):
    store,req=fixture(tmp_path)
    state={**store.state,registry:{"registered":{}}}
    validate_room(decision(state,req,**{field:["registered"]}),req,state)
    with pytest.raises(ValueError,match="unknown room"):
        validate_room(decision(state,req,**{field:["door beside sofa"]}),req,state)

def test_room_context_keeps_evidence_without_repeating_internal_records():
    from cognitive_vln.mapping.room_knowledge_state import new_room,summarize
    room=new_room("room",1)
    room["landmarks"]["lamp"]={"evidence_refs":["f0:front"],"evidence_fingerprints":{"f0:front":{}}}
    room["entity_candidates"]["chair"]={"evidence_refs":["f0:left"],"mask_observation_keys":["mask1"]}
    summary=summarize(room)
    assert summary["landmarks"]["lamp"]=={"evidence_refs":["f0:front"]}
    assert summary["entity_candidates"]["chair"]=={"evidence_refs":["f0:left"]}
    assert room["landmarks"]["lamp"]["evidence_fingerprints"]=={"f0:front":{}}
    assert room["entity_candidates"]["chair"]["mask_observation_keys"]==["mask1"]

def test_event_distinguishes_navigation_and_cognition():
    e=EventDetector()
    e.detect(task="t",position=(0,0,0),heading=0,now=0)
    idle=e.detect(task="t",position=(0,0,0),heading=0,now=1)
    assert not idle.spatial_cognition_required and not idle.navigation_replan_required
    nav=e.detect(task="t",position=(0,0,0),heading=0,now=2,needs_navigation=True)
    assert nav.navigation_replan_required and not nav.spatial_cognition_required

def test_new_gap_program_binding_and_guarded_viewpoint(tmp_path):
    store,req=fixture(tmp_path)
    req.update(navigation_targets=[{"id":"P1","known_path_distance_m":1.0},
        {"id":"P2","known_path_distance_m":9.0}])
    rid=room_candidate_id(store.state,req)
    joint=decision(store.state,req,unresolved_knowledge=[{"kind":"landmark",
        "description":"identify landmark","evidence_refs":["f0:front"]}],
        candidate_viewpoint_id="P1",next_observation_goal="new view")
    raw=joint.model_dump(mode="json")
    raw["navigation"]={"operation":"NAVIGATE_TO_VIEWPOINT","target_id":"P1",
        "target_new_gap_index":0,"purpose":"observe","reason":"gap"}
    raw["observation_request"]={"target_id":"P1","expected_knowledge":"new view"}
    joint=bind_new_gap(JointMappingDecision.model_validate(raw),store.state)
    gid=gap_id(rid,joint.room_exploration.unresolved_knowledge[0])
    assert joint.navigation.target_knowledge_gap==gid
    assert joint.navigation.target_new_gap_index is None
    validate_room(joint,req,store.state)
    updates=apply_room(store.state,{},joint,req,"task:1")
    assert updates["knowledge_gaps"][gid]["status"]=="pending"
    assert updates["room_knowledge"][rid]["pending_observation"]["target_id"]=="P1"
    raw["room_exploration"]["candidate_viewpoint_id"]="P2"
    with pytest.raises(ValueError):validate_room(bind_new_gap(JointMappingDecision.model_validate(raw),store.state),req,store.state)
    raw["navigation"]["target_new_gap_index"]=1
    with pytest.raises(ValueError,match="index"):bind_new_gap(JointMappingDecision.model_validate(raw),store.state)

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
    gap={"kind":"landmark","description":"identify landmark","evidence_refs":["f0:front"]}
    joint=decision(store.state,req,unresolved_knowledge=[gap])
    gid=gap_id(rid,joint.room_exploration.unresolved_knowledge[0])
    store.program_update(**apply_room(store.state,{},joint,req,"task:1"))
    assert list(proposed_gaps(store.state,joint.room_exploration))==[gid]
    with pytest.raises(ValueError):validate_room(decision(store.state,req,unresolved_knowledge=[{**gap,"gap_id":gid,"status":"resolved"}]),req,store.state)
    with pytest.raises(ValueError,match="existing gap"):proposed_gaps(store.state,decision(store.state,req,unresolved_knowledge=[{**gap,"gap_id":"invented"}]).room_exploration)


def test_agent_observation_round_trip_and_exact_replay(tmp_path):
    from cognitive_vln.mapping.map_agent import MapAgent
    from cognitive_vln.mapping.room_exploration import begin_observation
    from PIL import Image
    import numpy as np
    agent=MapAgent.open(tmp_path,{"scene":"s"},"sensor")
    def frame(i):
        rgb=f"f{i}.png";depth=f"f{i}.npy"
        Image.new("RGB",(4,4),(i*100,0,0)).save(tmp_path/rgb)
        np.save(tmp_path/depth,np.ones((4,4),dtype=np.float32))
        pose={"position":[float(i),0.,0.],"rotation_xyzw":[0.,0.,0.,1.]}
        return {"id":f"f{i}","pose":pose,"views":{"front":{"rgb":rgb,"depth":depth,
            "camera":{**pose,"fx":2.,"fy":2.,"cx":1.5,"cy":1.5,"width":4,"height":4}}}}
    f0=frame(0);f1=frame(1)
    agent.observe(f0,root=tmp_path)
    base={"task":"t","seq":1,"frame":"f0","phase":"TASK","exploration_scope":"task_integrated",
        "instruction":"Find a useful landmark","views":["front"],"navigation_targets":[],
        "scan_yaws":[15],"max_forward_steps_by_yaw":{},"survey_available":True,
        "cognition_event":{"requires_joint_cognition":True,"reasons":["ROOM_SELECTED_VIEW"]}}
    class Teacher:
        calls=0
        def request_settings(self,request):return {"model":"test"}
        def json_request(self,prompt,request,images):
            self.calls+=1;ctx=request["room_context"];ref=request["frame"]+":front"
            assert request["room_assessment_required"] is True
            assert "room_exploration" in request["action_schema"]["required"]
            assert request["working_relations"]=={}
            assert "important_relations accepts keys of working_relations" in prompt
            assert "portal_assessments accepts keys of working_portals" in prompt
            rid=ctx["active_room_id"] or ctx["room_candidate_id"]
            old=ctx["rooms"].get(rid,{})
            assert "new_room_gap_ids" not in ctx
            gid=old["knowledge_gap_ids"][0] if old else None
            scene={"evidence_refs":[ref],"region_category":"living room","perspective":"camera_inside_candidate",
                "region_action":"same_region" if old else "create_candidate","region_id":old.get("region_id")}
            gap={"gap_id":gid,"kind":"landmark","description":"identify landmark","evidence_refs":[ref]}
            room={"room_id":rid,"region_category":"living room","room_understanding":"navigation room",
                "sufficiency_reason":"new evidence needed" if not old else "new evidence identifies landmark",
                "evidence_refs":[ref],"exploration_status":"continue" if not old else "sufficient"}
            room.update(object_visibility_assessment=dimension(ref, "sufficient" if old else "insufficient"),
                        traversable_space_assessment=dimension(ref))
            if not old:
                room.update(unresolved_knowledge=[gap],candidate_viewpoint_id="survey",next_observation_goal="inspect landmark")
                nav={"operation":"REQUEST_SURVEY","target_id":"survey","target_new_gap_index":0,"purpose":"observe","reason":"inspect"}
                observation={"target_id":"survey","expected_knowledge":"identify landmark"}
            else:
                room.update(unresolved_knowledge=[{**gap,"status":"resolved"}],resolved_knowledge_refs=[gid])
                nav={"operation":"STOP","purpose":"complete task","reason":"observed evidence"}
                observation=None
            return {"navigation":nav,"scene_understanding":scene,"room_exploration":room,
                "observation_request":observation,"task_progress":{},"decision_summary":"test"}
    teacher=Teacher()
    assert agent.decide(teacher,base,[tmp_path/"f0.png"],supplement_enabled=False)["survey"]
    assert agent.decide(teacher,base,[tmp_path/"f0.png"],supplement_enabled=False)["survey"]
    assert teacher.calls==1
    rid=agent.store.state["active_room"];gid=next(iter(agent.store.state["room_knowledge"][rid]["knowledge_gaps"]))
    begin_observation(agent.store,base)
    assert agent.store.state["room_knowledge"][rid]["phase"]=="OBSERVATION_EXECUTING"
    agent.record_execution(base,{"moves":1,"arrived":True},[f1],tmp_path)
    assert agent.store.state["knowledge_gaps"][gid]["status"]=="pending"
    assert agent.store.state["knowledge_gaps"][gid]["observation_evidence_refs"]==["f1:front"]
    resumed=MapAgent.open(tmp_path,{"scene":"s"},"sensor")
    assert resumed.decide(teacher,{**base,"frame":"f1","seq":2},[tmp_path/"f1.png"],supplement_enabled=False)["stop"]
    assert resumed.store.state["room_knowledge"][rid]["status"]=="sufficient"
    assert resumed.store.state["knowledge_gaps"][gid]["status"]=="resolved"
    assert teacher.calls==2


@pytest.mark.parametrize("a,b,ok",[
    ("sufficient","sufficient",True),
    ("sufficient","insufficient",False),
    ("insufficient","sufficient",False),
    ("insufficient","insufficient",False),
    ("sufficient","uncertain",False),
    ("uncertain","sufficient",False),
    ("uncertain","uncertain",False),
    ("insufficient","uncertain",False),
    ("uncertain","insufficient",False),
])
def test_room_two_required_dimensions(tmp_path,a,b,ok):
    store,req=fixture(tmp_path)
    joint=decision(store.state,req,"sufficient",resolved_knowledge_refs=["f0:front"],
                   object_visibility_assessment=dimension(status=a),
                   traversable_space_assessment=dimension(status=b))
    if ok:
        validate_room(joint,req,store.state)
        room=apply_room(store.state,{},joint,req,"task:1")["room_knowledge"][joint.room_exploration.room_id]
        assert room["object_visibility_assessment"]["status"]=="sufficient"
        assert room["traversable_space_assessment"]["status"]=="sufficient"
    else:
        with pytest.raises(ValueError,match="both object visibility"):
            validate_room(joint,req,store.state)

@pytest.mark.parametrize("field",["object_visibility_assessment","traversable_space_assessment"])
def test_room_dimensions_required_strict_and_evidence_bound(tmp_path,field):
    store,req=fixture(tmp_path)
    joint=decision(store.state,req,"sufficient",resolved_knowledge_refs=["f0:front"])
    from pydantic import ValidationError
    raw=joint.model_dump(mode="json")
    del raw["room_exploration"][field]
    with pytest.raises(ValidationError):
        JointMappingDecision.model_validate(raw)
    for patch in ({"evidence_refs":["invented"]},{"reason":" "},{"observed_facts":[]},{"unresolved_areas":["unknown extent"]}):
        raw=joint.model_dump(mode="json")
        raw["room_exploration"][field].update(patch)
        with pytest.raises(ValueError):
            validate_room(JointMappingDecision.model_validate(raw),req,store.state)

@pytest.mark.parametrize("unknown",["unobserved wall corner","hidden space behind furniture",
    "partly visible corridor opening","doorway connection unknown","unknown floor depth",
    "apparently open space not yet measured"])
def test_room_boundary_unknown_requires_more_evidence(tmp_path,unknown):
    store,req=fixture(tmp_path)
    space=dimension(status="uncertain")
    space["unresolved_areas"]=[unknown]
    for status in ("continue","blocked"):
        joint=decision(store.state,req,status,object_visibility_assessment=dimension(),
                       traversable_space_assessment=space)
        validate_room(joint,req,store.state)
    joint=decision(store.state,req,"sufficient",resolved_knowledge_refs=["f0:front"],
                   traversable_space_assessment=space)
    with pytest.raises(ValueError):
        validate_room(joint,req,store.state)

def test_room_small_clutter_does_not_prevent_sufficiency(tmp_path):
    store,req=fixture(tmp_path)
    joint=decision(store.state,req,"sufficient",resolved_knowledge_refs=["f0:front"],
                   object_visibility_assessment=dimension(fact="major furniture identified; tiny decorations omitted"),
                   traversable_space_assessment=dimension(fact="main walkable extent and wall boundaries observed"))
    validate_room(joint,req,store.state)

def test_space_cannot_be_certified_by_historical_rgb_only(tmp_path):
    store,req=fixture(tmp_path)
    rows=dict(store.state["evidence_index"])
    rows["original:front"]={"source":"matterport3d_original_rgbd","rgb_sha256":"old",
        "depth_sha256":"old-depth","camera_pose_world":[0,0,0],"camera_intrinsics":[1,1,1]}
    store.program_update(evidence_index=rows)
    req["joint_evidence_refs"].append("original:front")
    joint=decision(store.state,req,"sufficient",resolved_knowledge_refs=["f0:front"],
                   traversable_space_assessment=dimension("original:front"))
    with pytest.raises(ValueError,match="measured RGB-D"):
        validate_room(joint,req,store.state)


@pytest.mark.parametrize("reasons,cognition,required",[
    (["TASK_START"],True,False),
    (["AGENT_OBSERVATION_PAUSE"],True,False),
    (["EXPLORATION_ARRIVAL"],True,True),
    (["PERIODIC_COGNITION"],True,False),
    (["NEW_LANDMARK_CANDIDATE"],True,False),
    (["APPROACH_PORTAL"],True,False),
    (["ROOM_ENTERED"],False,True),
    (["OBSERVATION_COMPLETED"],True,True),
    (["KNOWLEDGE_GAP"],False,True),
    (["NAVIGATION_REPLAN"],False,False),
    (["GEOMETRY_CONFLICT"],True,False),
    (["MAP_OBSERVATION_CONFLICT"],True,False),
    (["NATIVE_ROUTE_FAILURE"],True,False),
    (["GOAL_MEASURED_CHANGE"],True,False),
    (["PERCEPTION_RESULT"],True,False),
    (["ROOM_SELECTED_VIEW"],True,True),
    (["ROOM_GAP_REASSESSMENT"],True,True),
    (["MAPPING_LOOP_RECOVERY"],True,False),
    (["GEOMETRY_CONFLICT","ROOM_ENTERED"],True,True),
])
def test_room_assessment_required_by_native_event(tmp_path,reasons,cognition,required):
    from cognitive_vln.mapping.room_exploration import room_assessment_required
    from cognitive_vln.mapping.agent_prompts import build_joint_prompt
    store,req=fixture(tmp_path)
    req["cognition_event"]={"reasons":reasons,"requires_joint_cognition":cognition}
    assert room_assessment_required(req) is required
    joint=decision(store.state,req)
    missing=joint.model_copy(update={"room_exploration":None})
    if required:
        with pytest.raises(ValueError,match="room_exploration required"):
            validate_room(missing,req,store.state)
        validate_room(joint,req,store.state)
        assert "both assessments are mandatory" in build_joint_prompt(req)
    else:
        validate_room(missing,req,store.state)
    disabled={**req,"room_exploration_policy":{"room_sufficiency":False}}
    assert not room_assessment_required(disabled)
    validate_room(missing,disabled,store.state)


@pytest.mark.parametrize("phase,reasons,final_recovery,required",[
    ("TASK",["TASK_START"],False,False),
    ("POST_TASK",["TASK_START","MAP_OBSERVATION_CONFLICT"],False,False),
    ("POST_TASK",["TASK_START","ROOM_GAP_REASSESSMENT"],False,True),
    ("POST_TASK",["ROOM_GAP_REASSESSMENT"],True,False),
])
def test_room_assessment_uses_actual_collector_phase_and_event_type(phase,reasons,final_recovery,required):
    from cognitive_vln.mapping.room_exploration import room_assessment_required
    req={"phase":phase,"geometry_repair_only_on_final_recovery":final_recovery,
         "cognition_event":{"type":reasons[0],"reasons":reasons,"requires_joint_cognition":True}}
    assert room_assessment_required(req) is required

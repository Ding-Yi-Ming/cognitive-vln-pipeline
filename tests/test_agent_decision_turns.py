"""Exercise model-facing turns through the real journal, validation and execution adapter."""
from concurrent.futures import Future
from types import SimpleNamespace

import pytest
from PIL import Image

from cognitive_vln.mapping.decision_reply import apply_correction, validation_feedback
from cognitive_vln.mapping.map_agent import MapAgent
from cognitive_vln.mapping.map_agent_models import MappingReply, MapAgentPhase
from cognitive_vln.mapping.teacher_mapping import validate_action

NAV = {"operation":"EXECUTE_TASK_WAYPOINT","target_id":"P1","purpose":"reach door","reason":"open path"}
REF = "f:front"


class Script:
    def __init__(self,*responses):
        self.responses=iter(responses)
        self.calls=[]

    def request_settings(self,request):
        return {"model":"fixture"}

    def json_request(self,prompt,request,images):
        self.calls.append(request)
        return next(self.responses)


@pytest.fixture
def turn(tmp_path):
    config={"scene":"test","mapping_agent":{"max_joint_decisions_per_task":2}}
    agent=MapAgent.open(tmp_path,config,"sensor")
    image=tmp_path/"front.png"
    Image.new("RGB",(4,4)).save(image)
    agent.store.register_evidence({REF:{"ref":REF,"frame_id":"f","rgb_sha256":"rgb",
        "depth_sha256":"depth","camera_pose_world":[0,0,0],"camera_intrinsics":[1,1,1]}})
    request={"task":"t","seq":1,"frame":"f","phase":"TASK","views":["front"],
             "navigation_targets":[{"id":"P1","known_path_distance_m":1.}],
             "cognition_event":{"reasons":["ROOM_SELECTED_VIEW"],"requires_joint_cognition":True}}
    def decide(script,**changes):
        return agent.decide(script,{**request,**changes},[image],supplement_enabled=False)
    return agent,decide


def test_invalid_portal_is_corrected_without_losing_navigation_or_charging_twice(turn):
    agent,decide=turn
    scene={"region_action":"create_candidate","perspective":"camera_inside_candidate",
           "region_category":"kitchen","evidence_refs":[REF]}
    portal={"opening_description":"white door","region_proposal_indices":[0,2],"evidence_refs":[REF]}
    reply={"navigation":NAV,"scene_understanding":scene,"task_progress":{"remaining":["reach door"]},
           "region_updates":[{"region_category":"hall","evidence_refs":[REF]},
                             {"region_category":"bathroom","status":"uncertain","evidence_refs":[REF]}],
           "portal_proposals":[portal],"landmark_discovery":[{"proposed_category":"sink","evidence_refs":[REF]}]}
    script=Script(reply,{"portal_proposals":[{**portal,"region_proposal_indices":[0]}]}, {"navigation":NAV})
    assert decide(script)["navigate_to"]=="P1"
    first,retry=script.calls
    assert "portal_proposals.0.region_proposal_indices.1" in retry["validation_feedback"]
    assert "Allowed indices [0]" in retry["validation_feedback"]
    assert retry["previous_invalid_response"]==reply
    assert first["operation_catalog"]==retry["operation_catalog"]
    assert first["remaining_decisions"]==retry["remaining_decisions"]==2
    assert "required" not in retry["action_schema"]
    row=agent.store.state["joint_decisions"]["t:1"]
    assert row["landmark_discovery"][0]["proposed_category"]=="sink"
    assert row["portal_proposals"][0]["region_proposal_indices"]==[0]
    assert agent.model_requests==2
    assert decide(script,seq=2)["navigate_to"]=="P1"
    assert script.calls[-1]["task_progress"]["remaining"]==["reach door"]
    assert script.calls[-1]["remaining_decisions"]==1
    assert not agent.decision_budget_available({"task":"t"})
    agent.transition(MapAgentPhase.GLOBAL_COVERAGE)
    assert agent.decision_budget_available({"task":"t"})


def test_boundary_union_and_room_identity_are_checked_before_commit(turn):
    agent,decide=turn
    schema=MappingReply.model_json_schema()
    assert schema["required"]==["navigation"]
    assert "room_id" not in schema["$defs"]["RoomAssessment"]["properties"]
    assert set(schema["$defs"]["BoundaryStatus"]["properties"])=={"op","id"}
    bad={"navigation":NAV,"boundary_edits":[{"op":"confirm","id":"B4_1","ref":REF}]}
    script=Script(bad,{"omit_fields":["boundary_edits"]})
    assert decide(script)["navigate_to"]=="P1"
    assert "boundary_edits.0.ref" in script.calls[1]["validation_feedback"]
    assert agent.store.state["joint_decisions"]["t:1"]["boundary_edits"]==[]
    with pytest.raises(ValueError) as error:
        MappingReply.model_validate({"navigation":NAV,"room_exploration":{"room_id":"@r2"}})
    assert "room_exploration.room_id" in validation_feedback(error.value)
    for bad_edit in ({"op":"add","id":"wrong"},{"op":"update","ref":REF},{"op":"remove","id":"B","points":[]}):
        with pytest.raises(ValueError):
            MappingReply.model_validate({"navigation":NAV,"boundary_edits":[bad_edit]})


def test_invalid_correction_cannot_bypass_motion_checks_or_commit_partial_records(turn):
    agent,decide=turn
    bad={"navigation":dict(NAV,target_id="P999"),"landmark_discovery":[{"proposed_category":"sink","evidence_refs":[REF]}]}
    result=decide(Script(bad,{"navigation":dict(NAV,target_id="motion:+0:99")}))
    assert "_invalid_agent_action" in result
    assert agent.model_requests==2
    assert not agent.store.state["joint_decisions"]
    assert not agent.store.state["working_landmarks"]
    assert agent.remaining_decisions({"task":"t"})==2
    for patch in ({"omit_fields":["navigation"]},{"omit_fields":["missing"]},{},
                  {"omit_fields":["landmark_discovery"],"landmark_discovery":[]}):
        with pytest.raises(ValueError):
            apply_correction(bad,patch)


@pytest.mark.parametrize("report_first", [True, False])
def test_global_repair_and_hazards_require_separate_turns(turn, report_first):
    agent,decide=turn
    agent.transition(MapAgentPhase.GLOBAL_COVERAGE)
    row={"id":"R1","kind":"contradicted_rgbd_wall","evidence_refs":[REF]}
    repair={"operation":"REQUEST_SURVEY","target_id":"repair:R1",
            "purpose":"check the wall","reason":"contradictory measured floor"}
    marks=[{"category":"glass","view":"front","polygon":[[0,0],[1,0],[1,1]]}]
    mixed={"navigation":dict(repair,observations={"hazards":marks}),"decision_summary":"wall by glass"}
    report={"operation":"UPDATE_MAP","purpose":"record glass","reason":"floor-reaching panel",
            "observations":{"hazards":marks}}
    script=Script(mixed,{"navigation":report if report_first else repair})
    result=decide(script,phase="POST_TASK",exploration_scope="global_completion",
                  navigation_targets=[],geometry_repair_candidates=[row])
    first,retry=script.calls
    assert "navigation.observations.hazards" in retry["validation_feedback"]
    assert retry["action_schema"]["required"]==["navigation"]
    assert retry["previous_invalid_response"]==mixed
    rule,=first["action_schema"]["$defs"]["AgentAction"]["allOf"]
    assert rule["if"]["properties"]["target_id"]["enum"]==["repair:R1"]
    assert rule["then"]["properties"]["observations"]["properties"]["hazards"]["maxItems"]==0
    assert agent.store.state["joint_decisions"]["t:1"]["decision_summary"]=="wall by glass"
    if report_first:
        assert result["tool"]=="UPDATE_MAP" and result["hazards"]==marks
        assert "geometry_repair" not in result
    else:
        assert result["geometry_repair"]=={"target_id":"R1","evidence_refs":[REF],"reason":repair["reason"]}
        assert "hazards" not in result


def test_hazard_only_update_is_a_measured_map_edit(turn):
    agent,decide=turn
    mark={"category":"glass","view":"front","polygon":[[0,0],[1,0],[1,1]]}
    nav={"operation":"UPDATE_MAP","purpose":"record panel","reason":"floor-reaching glass"}
    script=Script({"navigation":nav},{"navigation":dict(nav,observations={"hazards":[mark]})})
    assert decide(script)["hazards"]==[mark]
    assert "UPDATE_MAP needs" in script.calls[1]["validation_feedback"]
    with pytest.raises(ValueError,match="hazard category and view"):
        validate_action({"tool":"UPDATE_MAP","hazards":[dict(mark,view="unseen")]},
                        {"phase":"TASK","views":["front"]})


def test_stationary_tool_turn_waits_and_exposes_outcome(turn):
    agent,decide=turn
    def submit(req,task,key):
        future=Future()
        future.set_result(({"status":"observed","views":[{"status":"admitted","ref":REF,
                           "category_status":{"chair":"complete"}}]},None))
        return future
    agent.online_perception=SimpleNamespace(disabled=False,cfg={},submit=submit)
    tool={"tool":"sam","frame_refs":[REF],"requested_categories":["chair"],"reason":"inspect chair"}
    nav={"operation":"REQUEST_PERCEPTION","purpose":"inspect","reason":"resolve occlusion"}
    script=Script({"navigation":nav,"perception_requests":[tool]},{"navigation":NAV})
    assert decide(script)=={"tool":"REQUEST_PERCEPTION","reason":"resolve occlusion"}
    assert agent.store.state["joint_decisions"]["t:1"]["perception_status"]=="completed"
    assert decide(script,seq=2)["navigate_to"]=="P1"
    result,=script.calls[-1]["recent_perception_results"]
    assert result["tool"]=="sam" and result["views"][0]["category_status"]=={"chair":"complete"}
    with pytest.raises(ValueError):
        validate_action({"tool":"REQUEST_PERCEPTION","navigate_to":"P1"},{"phase":"TASK","views":[],"perception_available":True})


def test_no_disabled_or_empty_stationary_tool_turn(turn):
    agent,decide=turn
    nav={"operation":"REQUEST_PERCEPTION","purpose":"inspect","reason":"resolve occlusion"}
    script=Script({"navigation":nav},{"navigation":NAV})
    assert decide(script)["navigate_to"]=="P1"
    assert "REQUEST_PERCEPTION" not in {x["operation"] for x in script.calls[0]["operation_catalog"]}
    agent.online_perception=SimpleNamespace(disabled=False,cfg={})
    script=Script({"navigation":nav},{"navigation":NAV})
    assert decide(script,seq=2)["navigate_to"]=="P1"
    assert "nonempty perception_requests" in script.calls[-1]["validation_feedback"]


def test_task_detour_needs_explicit_intent_but_no_fabricated_room_assessment(turn):
    agent,decide=turn
    target={"id":"F2","frontier_id":"g","known_path_distance_m":1.5}
    script=Script({"navigation":dict(NAV,target_id="F2")},
                  {"observation_request":{"target_id":"F2","expected_knowledge":"inspect unseen branch"}})
    assert decide(script,navigation_targets=[target],local_frontier_candidates=[{"id":"g"}])["navigate_to"]=="F2"
    assert "observation_request" in script.calls[1]["validation_feedback"]
    row=agent.store.state["joint_decisions"]["t:1"]
    assert row["room_exploration"] is None
    assert row["observation_status"]=="requested"


def test_choose_which_opening_to_survey_when_two_are_visible(turn):
    agent,decide=turn
    agent.transition(MapAgentPhase.GLOBAL_COVERAGE)
    goals=[{"id":k,"goal_id":"g"+k,"map_label":label} for k,label in (("a","F1"),("b","F2"))]
    routes=[{"id":g["id"],"at_approach":True,"survey_available":True} for g in goals]
    script=Script({"navigation":{"operation":"REQUEST_SURVEY","target_id":"survey:F2",
                                 "purpose":"inspect side door","reason":"unseen corridor beyond it"}})
    result=decide(script,phase="POST_TASK",exploration_scope="global_completion",
                  survey_available=True,exploration_registry_revision="live",
                  navigation_targets=[],frontier_catalog=goals,known_frontier_routes=routes)
    assert {c["id"] for c in script.calls[0]["coverage_candidates"]}=={"survey:F1","survey:F2"}
    assert result["survey"] and result["frontier_id"]=="b" and result["goal_id"]=="gb"


def test_navigation_only_keeps_current_room_assessment(turn):
    agent,decide=turn
    dim={"status":"uncertain","reason":"wall blocks view","evidence_refs":[REF]}
    room={"room_understanding":"hallway","exploration_status":"continue",
          "sufficiency_reason":"need another view","evidence_refs":[REF],
          "object_visibility_assessment":dim,"traversable_space_assessment":dim}
    script=Script({"navigation":NAV,"room_exploration":room},{"navigation":NAV})
    assert decide(script)["navigate_to"]=="P1"
    rid=agent.store.state["active_room"]
    before=agent.store.state["room_knowledge"][rid]
    assert decide(script,seq=2)["navigate_to"]=="P1"
    after=agent.store.state["room_knowledge"][rid]
    for field in ("status","phase","last_assessed_revision","object_visibility_assessment"):
        assert before[field]==after[field]


def test_point_requires_a_live_route_and_exact_reachable_cell():
    import numpy as np
    from cognitive_vln.mapping.frontier import known_routes
    from cognitive_vln.mapping.geometry import Floor
    from cognitive_vln.mapping.map_point import map_projection, point_target
    nav=np.ones((10,10),dtype=bool)
    nav[:,4]=False
    layer=Floor(3,0.,.1,(-5,-8),nav,~nav,nav.astype(float),nav)
    p=layer.xyz((5,8))
    graph=known_routes([layer],p)
    projection=map_projection(3,(-7,-10),10,(140,168),(75,105))
    def pick(z,allowed=True):
        return point_target(projection,[75/140,(25+z*10)/168],[layer],graph,p,[0,0,-1],lambda *_:allowed)
    assert pick(5)["position"]==layer.xyz((5,5))
    for z in (2,4,8,12):
        with pytest.raises(ValueError,match="navigation.map_point"):
            pick(z)
    with pytest.raises(ValueError,match="safe first step"):
        pick(5,False)
    # The live hazard mask is independent of the cached path
    layer.hazard[5,5]=True
    with pytest.raises(ValueError,match="connected measured route"):
        pick(5)


def test_map_point_to_recall_to_map_update_without_extra_motion(tmp_path,monkeypatch):
    from cognitive_vln.io import read_json
    from cognitive_vln.mapping import manual
    from test_waypoint_navigation import Sim,points

    cfg=read_json("configs/main.json")
    cfg["mapping_tasks"]=1
    cfg["mapping"]["route_survey"]["enabled"]=False
    cfg["mapping"]["robot_clearance_m"]=.1
    sim=Sim([.55,0,2.55])
    sim.obs["mapping_clouds"]=[{"source":"ground_depth","origin":[.55,.6,2.55],"points":points(0,11,0,30)}]
    task={"id":"t","start":[.55,0,2.55],"rotation":[0,0,0,1],"instruction":"Inspect the room."}
    calls=[]

    class Teacher:
        def __init__(self,*args):pass
        def request_settings(self,request):return {"model":"fixture"}
        def json_request(self,prompt,ctx,images):
            assert "validation_feedback" not in ctx,ctx.get("validation_feedback")
            nav={"purpose":"inspect opening","reason":"the object may be visible closer"}
            if ctx["phase"]=="TASK":
                return {"navigation":dict(nav,operation="STOP")}
            calls.append(ctx)
            if len(calls)==1:
                assert "NAVIGATE_TO_MAP_POINT" in ctx["action_schema"]["$defs"]["AgentAction"]["properties"]["operation"]["enum"]
                view=ctx["map_selection"]
                u,v=view["robot_uv"]
                # Move along the observed corridor to an unlabeled cell.
                uv=[u,v-10*view["pixels_per_cell"]/view["height"]]
                return {"navigation":dict(nav,operation="NAVIGATE_TO_MAP_POINT",map_point=uv,
                                          expected_evidence=["view of the side table"]),
                        "unresolved_questions":["is there a lamp?"]}
            if len(calls)==2:
                assert ctx["recent_intentions"][-1]["unresolved_questions"]==["is there a lamp?"]
                assert ctx["last_action_feedback"]["motion"]["arrived"]
                ref=next(iter(ctx["memory_views"]))
                return {"navigation":dict(nav,operation="RECALL_VIEW",target_id=ref)}
            if len(calls)==3:
                assert ctx["recall_result"]=="attached"
                assert ctx["recall_view"] in ctx["joint_evidence_refs"]
                return {"navigation":dict(nav,operation="UPDATE_MAP"),
                        "decision_summary":"Keep the object unresolved pending a new angle."}
            assert ctx["recent_intentions"][-1]["decision_summary"].startswith("Keep")
            return {"navigation":dict(nav,operation="BLOCKED",reason="no additional view in this simulation")}

    monkeypatch.setattr(manual,"Habitat",lambda *a,**kw:sim)
    monkeypatch.setattr(manual,"scene",lambda cfg:SimpleNamespace(path="test",identity=lambda:{"scene":"test"}))
    monkeypatch.setattr(manual,"select",lambda cfg:{"mapping":[task],"evaluation":[]})
    monkeypatch.setattr(manual,"MappingTeacher",Teacher)
    args=SimpleNamespace(output=tmp_path,resume=False,revisit=None,teacher="gpt",teacher_max_calls=None,max_decisions=6,no_detector=True)
    manual.collect(args,cfg)
    traces=manual.read_traces(tmp_path/"teacher_trajectories.jsonl")
    manual.validate_task_traces(traces,1)
    travel,recall,update,end=traces[0]["decisions"][1:]
    assert travel["choice"]["navigate_to"]=="map_point"
    assert travel["motion"]["moves"]>0 and travel["motion"]["arrived"]
    assert recall["step_index"]==update["step_index"]==end["step_index"]
    assert recall["motion"]["actions"]==update["motion"]["actions"]==0
    assert len(calls)==4


def test_global_inspection_without_frontier_still_requires_an_offered_view(turn):
    agent,decide=turn
    agent.transition(MapAgentPhase.GLOBAL_COVERAGE)
    nav={"operation":"REQUEST_SURVEY","purpose":"inspect object","reason":"compare two angles"}
    script=Script({"navigation":dict(nav,target_id="scan:+90")},{"navigation":dict(nav,target_id="scan:+30")})
    result=decide(script,phase="POST_TASK",exploration_scope="global_completion",
                  exploration_registry_revision="live",map_selection={"layer":0},scan_yaws=[30],navigation_targets=[])
    assert result["yaw"]==30 and result["steps"]==0
    assert result["observation_purpose"]=="INSPECT_CURRENT_VIEW"
    assert "navigation.operation" in script.calls[-1]["validation_feedback"]


def test_retract_only_verified_historical_visit_and_preserve_rgb(turn,tmp_path):
    agent,decide=turn
    row=agent.store.state["evidence_index"][REF]
    agent.store.register_evidence({"f:left":dict(row,ref="f:left"),"g:front":dict(row,ref="g:front",frame_id="g")})
    scene=dict(region_action="create_candidate",region_category="kitchen",
               perspective="camera_inside_candidate",evidence_refs=[REF,"f:left"])
    decide(Script(dict(navigation=NAV,scene_understanding=scene)))
    rid,=agent.store.state["working_regions"]
    def reply(ref):
        return dict(navigation=NAV,map_updates=[dict(operation="withdraw_inside_visit",target_id="@r1",
                    evidence_refs=[ref],reason="The camera was on the other side of the opening.")])
    script=Script(reply("g:front"),reply(REF))
    current=tmp_path/"current.png"
    Image.new("RGB",(4,4),"white").save(current)
    request={"task":"t","seq":2,"frame":"g","phase":"TASK","views":["front"],
             "navigation_targets":[{"id":"P1","known_path_distance_m":1.}],
             "retrieved_evidence_refs":["g:front",REF],
             "retrieved_history_images":[dict(ref=REF,image_index_1based=2,reason="requested_view")]}
    agent.decide(script,request,[current,tmp_path/"front.png"],supplement_enabled=False)
    assert "verified past inside view" in script.calls[1]["validation_feedback"]
    room=agent.store.state["working_regions"][rid]
    assert room["inside_evidence_refs"]==[]
    assert set(room["identity_evidence_refs"])==set(room["evidence_refs"])=={REF,"f:left"}
    assert room["observation_status"]=="visible_candidate"


@pytest.mark.parametrize("phase",["TASK","POST_TASK"])
def test_online_plan_edits_ride_existing_decision_without_extra_request(turn,phase):
    import numpy as np
    from cognitive_vln.mapping.geometry import Floor
    from cognitive_vln.mapping.map_point import map_projection
    from cognitive_vln.mapping.semantic_cuts import components
    agent,_=turn
    if phase=="POST_TASK":
        agent.transition(MapAgentPhase.GLOBAL_COVERAGE)
    nav=np.ones((10,10),bool)
    floor=Floor(0,0.,.2,(0,0),nav,~nav,nav.astype(float),nav)
    request={"task":"t","phase":phase,"frame":"f","seq":1,"views":["front"],
             "exploration_scope":"global_completion" if phase=="POST_TASK" else "task_integrated",
             "observed_map":"grid-001.jpg","map_selection":map_projection(0,(0,0),8,(80,108),(2,2))}
    action=dict(operation="FINISH_PARTIAL" if phase=="POST_TASK" else "UPDATE_MAP",
                reason="two rooms share this area",purpose="separate kitchen")
    script=Script(dict(navigation=action,map_boundary_edits=[dict(op="add",kind="functional",
                    points=[[.5,0],[.5,80/108]])]))
    choice=agent.decide(script,request,[],supplement_enabled=False,map_floor=floor)
    assert len(script.calls)==1
    assert choice.get("partial") if phase=="POST_TASK" else choice["tool"]=="UPDATE_MAP"
    cuts=agent.store.state["semantic_cuts"]
    assert len(components(floor,set(map(tuple,np.argwhere(nav))),cuts)[0])==2
    assert next(iter(cuts.values()))["ref"]=="grid-001.jpg"

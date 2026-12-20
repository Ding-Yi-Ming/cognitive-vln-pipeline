"""Synthetic V2 regression: no scene coordinate/count constants in production."""
import numpy as np
from cognitive_vln.mapping.geometry import Floor
from cognitive_vln.mapping.exploration_goals import (
    visible_potential,build_observation_goals,dispatch_rows,project_prompt_context,select_scope)
from cognitive_vln.mapping.frontier import FrontierHistory

def floor(ident=0,origin=(0,0)):
    free=np.zeros((12,12),dtype=bool);free[1:6,1:11]=True
    occupied=np.zeros_like(free)
    return Floor(ident,0.,.1,origin,free,occupied,np.ones_like(free,dtype=float),free.copy())

def row(f,z=4,kind="unconfirmed_open_boundary",targets=None):
    x=5; origin=f.origin
    point=lambda a,b:[int(a+origin[0]),int(b+origin[1])]
    target=targets if targets is not None else [point(6,z)]
    return {"floor_id":f.id,"frontier_position":f.xyz((x,z)),"approach_position":f.xyz((4,z)),
            "approach_positions":[f.xyz((4,z))],"classification":kind,"boundary_xz_cells":[point(x,z)],
            "boundary_cells":1,"local_evidence_signature":"signature","expected_gain_cells":len(target),
            "unknown_interface_cells":[point(x,z)],"unknown_target_cells":target,
            "conflict_interface_cells":[],"connectivity_review_gain":0,"conflict_resolution_gain":0}

def test_ray_blocks_wall_and_only_first_unknown():
    f=floor()
    assert visible_potential(f,(4,4),(6,4))
    assert not visible_potential(f,(4,4),(7,4))
    f.occupied[5,4]=True
    assert not visible_potential(f,(4,4),(6,4))

def test_mixed_boundary_and_separate_floors_single_dispatch():
    f=floor();other=floor(1)
    mixed=row(f,kind="contradictory_passage")
    mixed["conflict_interface_cells"]=mixed["boundary_xz_cells"]
    mixed["conflict_resolution_gain"]=1
    rows=[mixed,row(other)]
    audit=build_observation_goals(rows,[f,other],{})
    assert audit["raw_frontier_count"]==audit["primary_goal_count"]==2
    assert {"OPEN_UNKNOWN","CONNECTIVITY_REVIEW"}==set(next(g for g in audit["observation_goals"] if g["floor_id"]==0)["kind_flags"])
    audit["actionable_frontiers"]=rows
    assert all(r.get("goal_id") for r in dispatch_rows(audit))
    assert dispatch_rows(audit)!=rows

def test_unknown_behind_wall_retained_as_diagnostic():
    f=floor();f.occupied[5,4]=True
    result=build_observation_goals([row(f)], [f], {})
    assert result["raw_frontier_count"]==1 and not result["dispatch_frontiers"]
    assert result["coverage_claim"]=="partial_unresolved"
    assert result["suppression_audit"][0]["admission_reason"]=="requires_sensor_validation"

def test_scope_deferral_and_prompt_projection():
    f=floor()
    a=build_observation_goals([row(f,3),row(f,9)],[f],{})
    assert a["primary_goal_count"]==2
    goals=a["observation_goals"]
    yes,no=select_scope(goals,"local",path_costs={goals[0]["goal_id"]:1,goals[1]["goal_id"]:5},budget_m=2)
    assert len(yes)==len(no)==1
    assert len(select_scope(goals,"global")[0])==2
    rows=[{"id":"g1"},{"id":"g2"}]
    context={"frontier_catalog":rows,"local_frontier_candidates":rows[:1],"current_connected_actionable_frontiers":rows}
    projected=project_prompt_context(context)
    assert "frontier_catalog" not in projected
    assert "local_frontier_candidates" not in projected
    assert "current_connected_actionable_frontiers" not in projected
    assert projected["observation_candidates"]==[]
    assert "local_frontier_candidates" in context

def test_fused_changes_without_selected_id_and_resume_idempotence():
    f=floor()
    history=FrontierHistory()
    rows=history.update([row(f)])
    assert not history.record_fused_changes([f],"f0","TASK")
    f.free[6,4]=True
    receipts=history.record_fused_changes([f],"f1","TASK")
    assert receipts[0]["frontier_id"]==rows[0]["id"]
    assert not receipts[0]["camera_attribution_verified"]
    restored=FrontierHistory(history.state())
    assert not restored.record_fused_changes([f],"f2","POST_TASK")


def test_active_registry_rejects_unbound_global_and_stale_revision():
    import pytest
    from cognitive_vln.mapping.exploration_goals import goal_binding
    req={"exploration_registry_revision":"rev","phase":"POST_TASK",
         "frontier_catalog":[{"id":"f","goal_id":"g","goal_revision":"r1","kind_flags":["OPEN_UNKNOWN"]}],
         "known_frontier_routes":[{"id":"f","at_approach":False,"next_action":{"yaw":0,"steps":1}}],
         "navigation_targets":[{"id":"F1","frontier_id":"f"},{"id":"P1"}]}
    assert goal_binding(req,{"navigate_to":"F1"})["goal_revision"]=="r1"
    assert goal_binding(req,{"yaw":0,"steps":1})["goal_id"]=="g"
    with pytest.raises(ValueError,match="revision"):
        goal_binding(req,{"navigate_to":"F1","goal_revision":"old"})
    with pytest.raises(ValueError,match="admitted goal"):
        goal_binding(req,{"navigate_to":"P1"})
    with pytest.raises(ValueError,match="requires an admitted"):
        goal_binding(req,{"yaw":30,"steps":1})
    assert goal_binding({**req,"phase":"TASK"},{"navigate_to":"P1"})=={"navigate_to":"P1"}
    assert goal_binding({**req,"mapping_loop_recovery":{"stage":"review"}},{"yaw":30,"steps":1})["observation_purpose"]=="SAFETY_RECOVERY"

def test_active_goal_arrival_is_not_inspection_failure():
    f=floor()
    audit=build_observation_goals([row(f)],[f],{})
    history=FrontierHistory(max_no_gain_attempts=2)
    rows=history.update(audit["dispatch_frontiers"])
    ident=rows[0]["id"]
    for i in range(3):
        history.record(ident,"f"+str(i),f.xyz((4,4)),0,"arrived")
    assert not history.update(audit["dispatch_frontiers"])[0]["exploration_suspended"]
    for i in range(2):
        history.record(ident,"obs"+str(i),f.xyz((4,4)),0,"view_inspected")
    assert history.update(audit["dispatch_frontiers"])[0]["exploration_suspended"]

def test_zero_schedulable_goals_is_not_complete():
    from cognitive_vln.mapping.coverage import geometry_completion_reasons
    a={"components":1,"active_cells":10,"observed_free_beyond_path_cells":5,
       "unattached_visited_cells":0,"actionable_frontier_groups":1,
       "pending_high_value_geometry_count":0,"unresolved_sensor_limited_count":1}
    assert "unresolved sensor-limited or diagnostic boundaries" in geometry_completion_reasons(a)


def test_operation_catalog_active_filters_global_motion_bypass():
    from cognitive_vln.mapping.map_agent_tools import operation_catalog,public_catalog
    from cognitive_vln.mapping.map_agent_models import MapAgentPhase
    req={"phase":"POST_TASK","exploration_registry_revision":"rev",
         "frontier_catalog":[{"id":"f","goal_id":"g","goal_revision":"r1","kind_flags":["OPEN_UNKNOWN"]}],
         "known_frontier_routes":[{"id":"f","at_approach":False,"next_action":{"yaw":0,"steps":1},"viewpoint_id":"v1"}],
         "navigation_targets":[{"id":"F1","frontier_id":"f"},{"id":"P1"}],
         "max_forward_steps_by_yaw":{"+0":2,"+30":1},"survey_available":True,"scan_yaws":[30]}
    rows=public_catalog(operation_catalog(req,MapAgentPhase.GLOBAL_COVERAGE))
    ids={r["target_id"] for r in rows}
    assert "F1" in ids and "motion:+0:1" in ids
    assert "P1" not in ids and "motion:+0:2" not in ids and "motion:+30:1" not in ids
    assert "survey" not in ids and "scan:+30" not in ids
    assert next(r for r in rows if r["target_id"]=="F1")["viewpoint_id"]=="v1"

def test_local_deferred_goal_not_offered_but_task_waypoint_survives():
    from cognitive_vln.mapping.map_agent_tools import operation_catalog
    from cognitive_vln.mapping.map_agent_models import MapAgentPhase
    req={"phase":"TASK","exploration_registry_revision":"rev",
         "frontier_catalog":[{"id":"f","goal_id":"g","goal_revision":"r1"}],"local_frontier_candidates":[],
         "known_frontier_routes":[{"id":"f","at_approach":False}],
         "navigation_targets":[{"id":"F1","frontier_id":"f"},{"id":"P1"}]}
    rows=operation_catalog(req,MapAgentPhase.EXPLORE_TASK)
    assert ("EXECUTE_TASK_WAYPOINT","F1") not in rows
    assert ("EXECUTE_TASK_WAYPOINT","P1") in rows


def test_camera_receipt_requires_valid_native_return_not_arrival_or_ray():
    f=floor()
    h=FrontierHistory()
    rows=h.update([row(f)])
    receipt={"floor_id":f.id,"sampled_valid_depth_fraction":.05,"ground_returns":{(6,4)}}
    assert not h.record_camera_observation("f1","front",{},receipt,"TASK")
    receipt={"floor_id":f.id,"sampled_valid_depth_fraction":.9,"ray_cells":{(6,4)}}
    result=h.record_camera_observation("f2","front",{},receipt,"TASK")[0]
    assert not result["camera_attribution_verified"] and not result["actual_covered_target_cells"]
    receipt={"floor_id":f.id,"sampled_valid_depth_fraction":.9,"ground_returns":{(6,4)}}
    result=h.record_camera_observation("f3","front",{"position":[0,0,0]},receipt,"TASK")[0]
    assert result["frontier_id"]==rows[0]["id"] and result["camera_attribution_verified"]
    assert result["actual_covered_target_cells"]==[[6,4]] and not result["geometry_resolution_verified"]
    restored=FrontierHistory(h.state())
    assert not restored.record_camera_observation("f3","front",{},receipt,"POST_TASK")
    assert not restored.record_camera_observation("f4","front",{},dict(receipt,floor_id=99),"POST_TASK")


def test_camera_receipt_round_trips_native_fusion_cells():
    import json
    from cognitive_vln.mapping.geometry import Fusion
    fusion=Fusion()
    receipt=fusion.observe_points([[.65,0,.45],[.65,.6,.55],[.65,-.5,.65]],
                                  [0,1,0],[0,0,0],source="rgbd",capture_receipt=True)
    receipt["sampled_valid_depth_fraction"]=1.
    h=FrontierHistory()
    targets=[[6,4],[6,5],[6,6],[3,2]]
    h.update([row(floor(),targets=targets)])
    record=h.record_camera_observation("f1","front",{},receipt,"TASK")[0]
    assert record["actual_covered_target_cells"]==targets[:3]
    assert record["measured_return_cells"]["ray_cells"]==[[3,2]]
    restored=FrontierHistory(json.loads(json.dumps(h.state(),allow_nan=False)))
    assert not restored.record_camera_observation("f1","front",{},receipt,"TASK")


def test_obsolete_dual_track_configuration_rejected():
    import pytest
    from cognitive_vln.mapping.exploration_goals import policy
    with pytest.raises(ValueError,match="obsolete"):
        policy({"exploration_goals":{"mode":"shadow"}})
    with pytest.raises(KeyError):
        dispatch_rows({"actionable_frontiers":[{"id":"raw"}]})

def test_mixed_and_unknown_duplicate_keep_conflict_and_alias():
    f=floor()
    a=row(f,4);b=row(f,5,targets=[[6,4]])
    b["boundary_xz_cells"]=[[5,4],[5,5]]
    b["unknown_interface_cells"]=[[5,4]]
    b["conflict_interface_cells"]=[[5,5]];b["conflict_resolution_gain"]=1
    # Use identical safe viewpoint and direction, but distinct boundary IDs.
    b["approach_position"]=a["approach_position"];b["approach_positions"]=a["approach_positions"]
    b["frontier_position"]=a["frontier_position"]
    result=build_observation_goals([a,b],[f],{})
    assert result["raw_frontier_count"]==2 and result["primary_goal_count"]==1
    assert result["alternate_viewpoint_count"]==1
    assert set(result["observation_goals"][0]["kind_flags"])=={"OPEN_UNKNOWN","CONNECTIVITY_REVIEW"}
    assert result["dispatch_frontiers"][0]["conflict_interface_cells"]==[[5,5]]

def test_approved_route_is_not_interrupted_by_time_or_distance():
    from cognitive_vln.mapping.event_detector import EventDetector
    d=EventDetector()
    assert d.detect(task="t",position=[0,0,0],heading=0,now=0).requires_joint_cognition
    assert not d.due(position=[8,0,0],heading=0,now=60,approved_route=True)
    assert not d.detect(task="t",position=[8,0,0],heading=0,now=60,approved_route=True).requires_joint_cognition
    assert d.due(position=[8,0,0],heading=0,now=60,approved_route=True,signals=[("GOAL_MEASURED_CHANGE","r1")])
    assert d.detect(task="t",position=[8,0,0],heading=0,now=60,approved_route=True,signals=[("GOAL_MEASURED_CHANGE","r1")]).requires_joint_cognition

def test_approved_route_continues_until_evidence_requires_a_new_decision(tmp_path):
    from cognitive_vln.mapping.map_agent import MapAgent
    agent=MapAgent.open(tmp_path,{"scene":"test"},"sensor")
    class Teacher:
        def request_settings(self,request):return {}
        def json_request(self,prompt,request,images):
            assert request["approved_navigation_target_id"]=="p"
            return {"navigation":{"operation":"EXECUTE_TASK_WAYPOINT","target_id":"q",
                                  "purpose":"change course","reason":"the next doorway is visible"}}
    req={"phase":"TASK","seq":1,"task":"t","frame":"f","views":["front"],"exploration_registry_revision":"r1",
         "navigation_targets":[{"id":"p"},{"id":"q"}],"approved_navigation_target_id":"p",
         "cognition_event":{"requires_joint_cognition":False,"navigation_replan_required":False}}
    assert agent.decide(None,req,[],supplement_enabled=False)["navigate_to"]=="p"
    assert agent.model_requests==0
    req["cognition_event"]["requires_joint_cognition"]=True
    assert agent.decide(Teacher(),req,[],supplement_enabled=False)["navigate_to"]=="q"
    assert agent.model_requests==1


def test_incremental_coverage_matches_full_and_invalidates_changed_layer():
    from cognitive_vln.mapping.geometry import Fusion
    from cognitive_vln.mapping.coverage import assess
    fusion=Fusion(radius=.1,margin=0)
    start=[.25,0,.25]
    for y in (0.,2.4):
        fusion.observe_points(np.array([[x*.1+.05,y,z*.1+.05]
                                        for x in range(8) for z in range(8)]),
                              [.25,y+.6,.25],[.25,y,.25],raycast=False)
        fusion.visit([.25,y,.25])
    settings={"robot_clearance_m":.1,"cell_m":.1}
    def run(incremental=True):
        floors=fusion.finalize(incremental=True)
        result,audit,observed=assess(floors,start,settings,fusion=fusion,
                                    search_elevation=False,incremental=incremental)
        return result,audit,observed
    def compare(a,b):
        assert a[2]==b[2]
        assert {k:v for k,v in a[1].items() if k!="coverage_cache_stats"}=={k:v for k,v in b[1].items() if k!="coverage_cache_stats"}
        for x,y in zip(a[0],b[0]):
            assert np.array_equal(x.nav,y.nav)
            assert x.links==y.links and x.cross_links==y.cross_links
    initial=run();cached=run()
    assert cached[1]["coverage_cache_stats"]["audit_hits"]==2
    compare(initial,cached);compare(cached,run(False))
    fusion.visit([.35,0,.25])
    changed=run()
    assert changed[1]["coverage_cache_stats"]["candidate_rebuilds"]==1
    assert changed[1]["coverage_cache_stats"]["candidate_hits"]==1
    compare(changed,run(False))


def test_rank_records_filters_before_ranking_and_never_refills():
    from cognitive_vln.mapping.evidence_retriever import rank_records
    state={"active_room":"r","room_knowledge":{"r":{"region_id":"a"}},
           "working_regions":{"a":{"adjacent_region_ids":["b","z"]}},
           "portals":{"ab":{"binding_status":"bound","connections":["a","b"]}},
           "evidence_index":{"f0:front":{"frame_id":"f0","rgb_sha256":"hash"}},
           "working_landmarks":{"old":{"region_id":"a","region_binding_status":"established","evidence_refs":["f0:front"]},
                                "adjacent":{"region_id":"b","region_binding_status":"established","proposed_category":"sofa"},
                                "recent":{"region_id":"z","region_binding_status":"established","proposed_category":"sofa"},
                                "irrelevant":{"region_id":"a","region_binding_status":"established","proposed_category":"clock"}}}
    request={"frame":"f0","instruction":"Find the sofa"}
    assert [k for k,_ in rank_records(state,"working_landmarks",["f0:front"],40,request)]==["old","adjacent"]


def test_token_ledger_reports_measured_percentiles_and_wait():
    from cognitive_vln.mapping.token_ledger import summarize
    rows=[{"event":"request","request_id":"a","images":[],"purpose":"joint_cognition",
           "phase":"TASK","trigger_reasons":["NEW_TASK"]},
          {"event":"transport","request_id":"a","status":"ok",
           "usage":{"input_tokens":100,"output_tokens":20}},
          {"event":"request_end","request_id":"a","elapsed_seconds":2.5}]
    report=summarize(rows)
    assert report["input_tokens_per_measured_request_p50"]==100
    assert report["input_tokens_per_measured_request_p90"]==100
    assert report["logical_wait_seconds"]==2.5
    assert report["tokens_by_trigger_nonexclusive"]["NEW_TASK"]["input_tokens"]==100

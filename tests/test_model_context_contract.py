"""Regression for the reduced model-facing action and gap contract."""
from copy import deepcopy
from cognitive_vln.mapping.model_context import model_operations,project_prompt_context,operation_keys
from cognitive_vln.mapping.map_agent_tools import operation_catalog,public_catalog
from cognitive_vln.mapping.map_agent_models import MapAgentPhase


def test_missing_candidate_scores_keep_all_guarded_motion():
    req={"phase":"TASK","navigation_targets":[{"id":"P1"}],
         "max_forward_steps_by_yaw":{"+0":3,"+30":2,"-30":2,"+180":1},
         "mapping_context":{"candidates":[{"yaw":0,"steps":1,"frontier_distance_reduction_cells":None,
                                           "frontier_gain_estimate":None}]}}
    rows=public_catalog(operation_catalog(req,MapAgentPhase.EXPLORE_TASK))
    snapshot=deepcopy(req)
    context={**req,"operation_catalog":rows}
    projected=project_prompt_context(context)
    assert ("EXECUTE_TASK_WAYPOINT","P1") in operation_keys(projected)
    assert operation_keys(projected)==operation_keys(context)
    assert req==snapshot
    req["navigation_targets"]=[]
    rows=public_catalog(operation_catalog(req,MapAgentPhase.EXPLORE_TASK))
    visible=model_operations(rows,req)
    moves=[r for r in visible if str(r["target_id"]).startswith("motion:")]
    assert len(moves)==8
    assert len({r["target_id"].split(":")[1] for r in moves})==4
    assert all(r in rows for r in moves)


def test_global_candidates_include_admitted_waypoints_and_steps():
    rows=[{"operation":"NAVIGATE_TO_VIEWPOINT","target_id":"F2","frontier_id":"f2"},
          {"operation":"NAVIGATE_TO_VIEWPOINT","target_id":"motion:+0:1","frontier_id":"f1"}]
    req={"phase":"POST_TASK","navigation_targets":[{"id":"F2","frontier_id":"f2"}],"mapping_context":{}}
    assert model_operations(rows,req)==rows
    view=project_prompt_context({**req,"operation_catalog":rows})
    assert {x["id"] for x in view["coverage_candidates"]}=={"F2","motion:+0:1"}
    recovery={**req,"mapping_loop_recovery":{"stage":"gpt_review"}}
    assert model_operations(rows,recovery)==rows


def test_repair_verdict_depends_on_selected_operation_and_kind():
    import pytest
    from cognitive_vln.mapping.agent_prompts import build_joint_prompt
    from cognitive_vln.mapping.geometry_repair import WATER_REVIEW
    from cognitive_vln.mapping.map_agent_tools import execution_choice

    req={"phase":"TASK","views":["front"],"navigation_targets":[{"id":"P1"}],
         "geometry_repair_candidates":[
            {"id":"wall","kind":"contradicted_rgbd_wall","evidence_refs":["f:front"]},
            {"id":"pool","kind":WATER_REVIEW,"evidence_refs":["f:front"]}]}
    prompt=build_joint_prompt(req)
    assert "REQUEST_SURVEY" in prompt and f"{WATER_REVIEW} requires observations.repair_verdict" in prompt
    phase=MapAgentPhase.EXPLORE_TASK
    waypoint={"operation":"EXECUTE_TASK_WAYPOINT","target_id":"P1",
              "purpose":"follow aisle","reason":"opening in front"}
    survey=dict(waypoint,operation="REQUEST_SURVEY")
    wall=dict(survey,target_id="repair:wall")
    water=dict(survey,target_id="repair:pool")
    verdict={"repair_verdict":"uncertain"}
    assert execution_choice(waypoint,req,phase)["navigate_to"]=="P1"
    assert "verdict" not in execution_choice(wall,req,phase)["geometry_repair"]
    for action in (waypoint,wall):
        with pytest.raises(ValueError,match="verdict"):
            execution_choice(dict(action,observations=verdict),req,phase)
    with pytest.raises(ValueError,match="verdict"):
        execution_choice(water,req,phase)
    assert execution_choice(dict(water,observations=verdict),req,phase)["geometry_repair"]["verdict"]=="uncertain"


def test_portal_sides_require_region_keys_even_when_room_candidate_exists():
    import pytest
    from cognitive_vln.mapping.agent_prompts import build_joint_prompt
    from cognitive_vln.mapping.decision_scope import validate_visible_decision
    from cognitive_vln.mapping.map_agent_models import JointMappingDecision

    ctx={"room_context":{"room_candidate_id":"@room1"},"working_regions":{"@r1":{}},"region_identity_index":{"@ri1":{}}}
    assert "offered region IDs for candidate_region_ids" in build_joint_prompt(ctx)
    def proposal(sides):
        return JointMappingDecision.model_validate({
            "navigation":{"operation":"STOP","reason":"at table","purpose":"finish"},
            "task_progress":{},"decision_summary":"at table",
            "portal_proposals":[{"opening_description":"doorway","candidate_region_ids":sides,
                                 "evidence_refs":["f:front"]}]})
    validate_visible_decision(proposal([]),ctx)
    validate_visible_decision(proposal(["@r1"]),ctx)
    validate_visible_decision(proposal(["@ri1"]),ctx)
    with pytest.raises(ValueError,match="not offered"):
        validate_visible_decision(proposal(["@room1"]),ctx)


def test_task_active_mapping_offers_bounded_unseen_targets_without_existing_gap():
    from cognitive_vln.mapping.model_context import semantic_observation_targets,model_operations
    from cognitive_vln.mapping.agent_prompts import build_joint_prompt
    targets=[{"id":f"v{i}","frontier_id":f"f{i}","known_path_distance_m":1.+i*.1} for i in range(6)]
    frontiers=[{"id":f"f{i}","gain_unknown":i+1} for i in range(6)]
    rows=[{"operation":"EXECUTE_TASK_WAYPOINT","target_id":t["id"],"frontier_id":t["frontier_id"]} for t in targets]
    req={"phase":"TASK","remaining_observation_budget":3,"cognition_event":{"requires_joint_cognition":True,"reasons":["TASK_START"]},
         "room_context":{"room_viewpoint_candidates":[{"id":t["id"]} for t in targets]},
         "navigation_targets":targets,"local_frontier_candidates":frontiers,"frontier_catalog":frontiers,
         "operation_catalog":rows,"open_knowledge_gaps":{}}
    selected=semantic_observation_targets(req)
    assert set(selected)=={t["id"] for t in targets}
    assert {r["target_id"] for r in model_operations(rows,req)}==set(selected)
    prompt=build_joint_prompt(req)
    assert "Unseen space itself is a valid new gap" in prompt and "resume the original task" in prompt
    assert semantic_observation_targets({**req,"remaining_observation_budget":0})=={}
    assert semantic_observation_targets({**req,"phase":"POST_TASK"})=={}
    assert semantic_observation_targets({**req,"room_exploration_policy":{"active_observation":False}})=={}


def test_recall_compaction_preserves_targets_poses_and_native_context():
    rows={f"f1:{view}":dict(view=view,task="t",position=[1.,2.,3.]) for view in ("left","right","back","front")}
    ctx=dict(phase="TASK",memory_views=rows,operation_catalog=[
        dict(operation="RECALL_VIEW",target_id=ref) for ref in rows])
    old=deepcopy(ctx)
    result=project_prompt_context(ctx)
    assert ctx==old
    assert len(result["operation_catalog"])==1 and operation_keys(result)==operation_keys(ctx)
    assert len(result["memory_poses"])==1
    for ref,i in result["memory_views"].items():
        assert dict(result["memory_poses"][i],view=ref.split(":")[1])==rows[ref]


def test_codex_cli_records_completed_turns_and_counts_cached_tokens():
    from cognitive_vln.codex_reviewer import completed_usage
    from cognitive_vln.mapping.token_ledger import _usage
    usage=completed_usage(['log', '{"type":"turn.started"}',
        '{"type":"turn.completed","usage":{"input_tokens":51,"cached_input_tokens":30,"output_tokens":7}}',
        '{"type":"turn.completed","usage":{"input_tokens":28,"cached_input_tokens":20,"output_tokens":3}}'])
    assert _usage({"usage":usage})==dict(input_tokens=79,cache_read_tokens=50,output_tokens=10)
    assert not completed_usage(["log"])

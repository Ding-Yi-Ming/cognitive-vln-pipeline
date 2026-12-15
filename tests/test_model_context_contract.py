"""Regression for the reduced model-facing action and gap contract."""
from copy import deepcopy
from cognitive_vln.mapping.model_context import model_operations,project_prompt_context,operation_keys
from cognitive_vln.mapping.map_agent_tools import operation_catalog,public_catalog
from cognitive_vln.mapping.map_agent_models import MapAgentPhase


def test_missing_candidate_scores_and_hidden_motion():
    req={"phase":"TASK","navigation_targets":[{"id":"P1"}],
         "max_forward_steps_by_yaw":{"+0":3,"+30":2,"-30":2,"+180":1},
         "mapping_context":{"candidates":[{"yaw":0,"steps":1,"frontier_distance_reduction_cells":None,
                                           "frontier_gain_estimate":None}]}}
    rows=public_catalog(operation_catalog(req,MapAgentPhase.EXPLORE_TASK))
    snapshot=deepcopy(req)
    context={**req,"operation_catalog":rows}
    projected=project_prompt_context(context)
    assert ("EXECUTE_TASK_WAYPOINT","P1") in operation_keys(projected)
    assert not any(str(r["target_id"]).startswith("motion:") for r in projected["operation_catalog"])
    assert req==snapshot
    # No known high-level route: native prescreen exposes at most three
    # distinct directions without changing the underlying safety catalogue.
    req["navigation_targets"]=[]
    rows=public_catalog(operation_catalog(req,MapAgentPhase.EXPLORE_TASK))
    visible=model_operations(rows,req)
    moves=[r for r in visible if str(r["target_id"]).startswith("motion:")]
    assert len(moves)==3
    assert len({r["target_id"].split(":")[1] for r in moves})==3
    assert all(r in rows for r in moves)


def test_ordinary_frontier_is_native_not_model_owned():
    rows=[{"operation":"NAVIGATE_TO_VIEWPOINT","target_id":"F2","frontier_id":"f2"},
          {"operation":"NAVIGATE_TO_VIEWPOINT","target_id":"motion:+0:1","frontier_id":"f1"}]
    req={"phase":"POST_TASK","navigation_targets":[{"id":"F2","frontier_id":"f2"}],"mapping_context":{}}
    assert model_operations(rows,req)==[]
    recovery={**req,"mapping_loop_recovery":{"stage":"gpt_review"}}
    assert model_operations(rows,recovery)==[rows[1]]

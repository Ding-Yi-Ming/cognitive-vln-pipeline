import pytest
from pydantic import ValidationError
from cognitive_vln.mapping.map_agent import MapAgent,settings,DEFAULTS
from cognitive_vln.mapping.map_agent_models import MapAgentPhase,AgentAction
from cognitive_vln.mapping.map_agent_tools import operation_catalog,execution_choice
from cognitive_vln.mapping.run import MappingRun
from cognitive_vln.mapping.map_agent import active_agent

def request():
    return {"phase":"TASK","exploration_scope":"task_integrated","views":["front"],
            "navigation_targets":[{"id":"P12"}],"max_forward_steps_by_yaw":{"+0":1},
            "scan_yaws":[15],"survey_available":True}

def action(op,target=None,**kw):
    return AgentAction(operation=op,target_id=target,purpose="test",reason="visible evidence",**kw)

def test_agent_is_always_created(tmp_path):
    agent=MapAgent.open(tmp_path,{"scene":"s"},"sensor")
    assert agent is not None and settings({})==DEFAULTS
    with pytest.raises(ValueError):settings({"mapping_agent":{"allow_gpt_geometry_edits":True}})

def test_only_offered_operation_and_no_xyz():
    req=request()
    assert execution_choice(action("EXECUTE_TASK_WAYPOINT","P12"),req,MapAgentPhase.EXPLORE_TASK)["navigate_to"]=="P12"
    with pytest.raises(ValueError):execution_choice(action("EXECUTE_TASK_WAYPOINT","invented"),req,MapAgentPhase.EXPLORE_TASK)
    with pytest.raises(ValidationError):AgentAction.model_validate({"operation":"STOP","purpose":"p","reason":"r","xyz":[0,0,0]})
    with pytest.raises(ValueError):execution_choice(action("NAVIGATE_TO_VIEWPOINT","P12"),req,MapAgentPhase.EXPLORE_TASK)

def test_single_run_context_and_phase_audit(tmp_path):
    cfg={"scene":"s"}
    with MappingRun(tmp_path,cfg,"sensor") as run:
        agent=active_agent()
        assert agent is run.agent
        assert not hasattr(MapAgentPhase,"LOCAL_INSPECT")
        agent.transition(MapAgentPhase.GLOBAL_COVERAGE)
        assert agent.phase==MapAgentPhase.GLOBAL_COVERAGE
    assert active_agent() is None
    assert (tmp_path/"agent"/"phase_transitions.jsonl").exists()

def test_exhausted_catalog_cannot_move():
    req={**request(),"action_budget_exhausted":True}
    assert all(op in {"STOP","BLOCKED"} for op,_ in operation_catalog(req,MapAgentPhase.EXPLORE_TASK))

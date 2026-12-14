import pytest
from cognitive_vln.mapping.map_agent import MapAgent,settings,compatible_config,DEFAULTS
from cognitive_vln.mapping.map_agent_models import MapAgentPhase,legacy_phase
from cognitive_vln.mapping.map_agent_tools import legacy_action_adapter

def test_legacy_phases_and_disabled_default(tmp_path):
    assert MapAgent.open(tmp_path,{},"sensor","scene") is None
    assert legacy_phase({"phase":"TASK"})==MapAgentPhase.EXPLORE_TASK
    assert legacy_phase({"phase":"POST_TASK","exploration_scope":"local_region"})==MapAgentPhase.LOCAL_INSPECT
    assert legacy_phase({"phase":"POST_TASK","exploration_scope":"global_completion"})==MapAgentPhase.GLOBAL_COVERAGE
    raw={"navigate_to":"P12"}
    assert legacy_action_adapter(raw,{}) is raw
    with pytest.raises(ValueError):settings({"map_agent":{"allow_gpt_geometry_edits":True}})
    assert compatible_config({"map_agent":DEFAULTS,"review":{"camera_pose_evidence":False}})=={"review":{}}

def test_agent_phase_audit(tmp_path):
    cfg={"scene":"s","map_agent":{"enabled":True}}
    agent=MapAgent.open(tmp_path,cfg,"sensor")
    agent.transition(MapAgentPhase.LOCAL_INSPECT)
    agent.transition(MapAgentPhase.GLOBAL_COVERAGE)
    assert agent.phase==MapAgentPhase.GLOBAL_COVERAGE
    assert (tmp_path/"agent"/"phase_transitions.jsonl").exists()

import pytest
from pydantic import ValidationError
from cognitive_vln.mapping.event_detector import EventDetector
from cognitive_vln.mapping.map_agent_models import JointMappingDecision, MapAgentPhase


def event(detector, position=(0,0,0), heading=0, now=0, task="t", **kwargs):
    return detector.detect(task=task, position=position, heading=heading, now=now, **kwargs)


def test_event_motion_threshold_and_signal_deduplication():
    d=EventDetector()
    assert event(d).event_type=="TASK_START"
    assert not event(d, position=(.25,0,0), now=1).requires_joint_cognition
    assert d.due(position=(2,0,0),heading=0,now=2)
    assert event(d, position=(2,0,0), now=2).event_type=="PERIODIC_COGNITION"
    assert event(d, position=(2,0,0), now=3, signals=[("APPROACH_PORTAL","p")]).requires_joint_cognition
    assert not event(d, position=(2,0,0), now=4, signals=[("APPROACH_PORTAL","p")]).requires_joint_cognition
    assert event(d, position=(2,0,0), now=5, task="next").event_type=="TASK_START"


def test_event_heading_wrap_and_replan():
    d=EventDetector()
    event(d, heading=350)
    assert not event(d, heading=5, now=1).requires_joint_cognition
    assert not event(d, heading=50, now=2).requires_joint_cognition
    replan=event(d, heading=50, now=3, needs_navigation=True)
    assert replan.event_type=="NAVIGATION_REPLAN" and not replan.requires_joint_cognition
    assert event(d, heading=50, now=4, signals=[("NEW_LANDMARK_CANDIDATE","x")]).requires_joint_cognition


def decision():
    return {"navigation":{"operation":"STOP","purpose":"task","reason":"observed goal"},
            "task_progress":{"possible_goal":True},"decision_summary":"goal observed",
            "scene_understanding":{"region_category":"bedroom","perspective":"visible_only","evidence_refs":["f1:front"]}}


def test_joint_proposals_remain_unverified():
    parsed=JointMappingDecision.model_validate(decision())
    assert parsed.scene_understanding.status=="candidate"
    assert parsed.scene_understanding.perspective=="visible_only"
    assert not hasattr(MapAgentPhase,"LOCAL_INSPECT")
    raw=decision();raw["scene_understanding"]["status"]="confirmed"
    with pytest.raises(ValidationError):JointMappingDecision.model_validate(raw)


def test_joint_rejects_coordinates_and_missing_evidence():
    raw=decision();raw["navigation"]["xyz"]=[0,0,0]
    with pytest.raises(ValidationError):JointMappingDecision.model_validate(raw)
    raw=decision();raw["scene_understanding"]["evidence_refs"]=[]
    with pytest.raises(ValidationError):JointMappingDecision.model_validate(raw)

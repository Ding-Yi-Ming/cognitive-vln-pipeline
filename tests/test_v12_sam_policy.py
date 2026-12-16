"""V1.2 scripted GPT contract tests; these are not live-model quality tests."""
from types import SimpleNamespace
from copy import deepcopy
import pytest
from pydantic import ValidationError
from cognitive_vln.mapping.agent_prompts import JOINT_PROMPT
from cognitive_vln.mapping.map_agent import MapAgent
from cognitive_vln.mapping.map_agent_models import JointMappingDecision, LandmarkCandidate, MapAgentPhase
from cognitive_vln.mapping.map_agent_tools import validate_joint
from cognitive_vln.mapping.online_perception import OnlinePerception
from cognitive_vln.mapping.processing_ledger import ProcessingLedger
from cognitive_vln.semantic.candidate_resolver import resolve_candidates
from cognitive_vln.semantic.map_knowledge_state import MapKnowledgeState

def landmark(category, requested, visibility="clear", ref="f0:front"):
    return dict(proposed_category=category, visual_description=category, importance="high",
                navigation_role="spatial_anchor", reason="scripted visual assessment",
                visibility=visibility, confidence=.9, requested_detection=requested, evidence_refs=[ref])

def decision(landmarks=(), requests=()):
    return JointMappingDecision.model_validate(dict(
        navigation=dict(operation="STOP",purpose="complete task",reason="observed goal"),
        task_progress={},decision_summary="scripted visual assessment",
        landmark_discovery=list(landmarks),perception_requests=list(requests)))

def evidence(ref):
    return dict(ref=ref,frame_id=ref.split(":")[0],rgb_sha256="rgb:"+ref,
                depth_sha256="depth:"+ref,camera_pose_world=[0,0,0],
                camera_intrinsics=[1,1,1])

class Service:
    cfg={}
    def __init__(self):
        self.calls=[]
    def submit(self,request,task,key):
        from concurrent.futures import Future
        f=Future();f.set_result(self.execute(request,task,key));return f
    def execute(self, request, task, key):
        classes=OnlinePerception._classes(self,request)
        self.calls.append((request["frame_refs"][0], classes))
        return dict(status="observed", task=task, decision=key, request=request, views=[]),None

def execute(joint):
    service=Service()
    state=dict(revision=0,evidence_index={r:evidence(r) for r in ("f0:front","f1:front")},
               perception_results=[],joint_decisions={"t:1":{}},working_landmarks={},room_knowledge={})
    store=SimpleNamespace(state=state)
    def apply_event(**kwargs):
        state.update(kwargs["updates"])
        state["revision"]+=1
    store.apply_event=apply_event
    agent=object.__new__(MapAgent)
    agent.online_perception=service;agent.room_policy={"online_perception":True};agent.store=store
    agent._perception_jobs={};agent._perception_queue_limit=8
    agent.execute_joint_perception(joint,{"task":"t","seq":1})
    agent.drain_perception(wait=True)
    return service.calls,state

@pytest.mark.parametrize("category,requested,visibility,expected",[
    ("sofa",True,"clear","sofa"),             # S01
    ("television",True,"clear","television"), # S02
    ("table",True,"clear","table"),           # S03
    ("chair",True,"clear","chair"),
    ("decoration",False,"clear",None),       # S04
    ("wall",True,"clear",None),              # S05 even an erroneous request is filtered
    ("floor",True,"clear",None),             # S06
    ("unknown",False,"occluded",None),       # S07
    ("sofa",True,"partial","sofa"),          # S08
    ("sofa",False,"clear",None),             # S09 existing sufficient mask, GPT declines
    ("sofa",True,"clear","sofa"),            # S10 improved new viewpoint
])
def test_scripted_candidate_routes_only_requested_supported_categories(category,requested,visibility,expected):
    ref="f1:front" if visibility=="clear" and category=="sofa" and requested else "f0:front"
    joint=decision([landmark(category,requested,visibility,ref)])
    calls,state=execute(joint)
    if expected:
        assert len(calls)==1 and calls[0][0]==ref and expected in calls[0][1]
    else:
        assert not calls
    assert joint.landmark_discovery[0].status=="candidate"

def test_direct_requests_merge_same_photo_and_normalize_aliases():
    request=dict(tool="sam",frame_refs=["f0:front"],requested_categories=["couch","tv","wall"],
                 reason="major visible landmarks")
    joint=decision([landmark("sofa",True),landmark("chair",True),landmark("table",False)], [request])
    calls,_=execute(joint)
    assert len(calls)==1
    classes=calls[0][1]
    assert {"sofa","television","chair"}<=set(classes)
    assert "wall" not in classes and "table" not in classes and classes.count("sofa")==1

def test_discovery_without_detection_not_promoted_to_verified_instance(tmp_path):
    store=MapKnowledgeState(tmp_path,"scene",{},"test")
    store.register_evidence({"f0:front":evidence("f0:front")})
    joint=decision([landmark("sofa",False)])
    result=resolve_candidates(store.state,"t:1",joint.model_dump(mode="json"))
    row=next(iter(result["working_landmarks"].values()))
    assert row["detection_status"]=="not_requested"
    assert row["canonical_entity_id"] is None
    assert row["geometry_status"]=="pending"

def test_registered_landmarks_can_form_only_tentative_relations(tmp_path):
    from cognitive_vln.semantic.instance_lineage import resolve_online_relations
    state=MapKnowledgeState(tmp_path,"scene",{},"test").snapshot()
    ref="f0:front"
    state["evidence_index"][ref]=evidence(ref)
    proposed=decision([landmark("sofa",False),landmark("lamp",False)])
    state.update(resolve_candidates(state,"t:1",proposed.model_dump(mode="json")))
    a,b=state["working_landmarks"]
    req={"task":"t","frame":"f0","phase":"TASK","views":["front"],"joint_evidence_refs":[ref]}
    relation={"subject_id":a,"relation":"near","object_id":b,"evidence_refs":[ref]}
    raw=decision().model_dump(mode="json")
    raw["spatial_relations"]=[relation]
    proposal=dict(target_id=a,operation="add_semantic_evidence",reason="visible",evidence_refs=[ref])
    raw["map_updates"]=[proposal]
    validate_joint(raw,req,state,MapAgentPhase.EXPLORE_TASK)
    state.update(resolve_candidates(state,"t:2",JointMappingDecision.model_validate(raw).model_dump(mode="json")))
    result=resolve_online_relations(state,{},{},{})
    assert next(iter(result.values()))["status"]=="unresolved"
    assert not state["entities"] and not state["geometry"]
    with pytest.raises(ValueError,match="unregistered spatial relation"):
        validate_joint({**raw,"spatial_relations":[{**relation,"subject_id":"invented"}]},
                       req,state,MapAgentPhase.EXPLORE_TASK)
    with pytest.raises(ValueError,match="unknown proposal target"):
        validate_joint({**raw,"map_updates":[{**proposal,"target_id":"invented"}]},
                       req,state,MapAgentPhase.EXPLORE_TASK)
    with pytest.raises(ValueError,match="unknown landmark entity candidate"):
        validate_joint({**raw,"landmark_discovery":[{**landmark("sofa",False),"candidate_entity_ids":[a]}]},
                       req,state,MapAgentPhase.EXPLORE_TASK)

def test_requested_candidate_requires_actual_offered_reference(tmp_path):
    store=MapKnowledgeState(tmp_path,"scene",{},"test")
    store.register_evidence({"f0:front":evidence("f0:front")})
    req={"task":"t","frame":"f0","phase":"TASK","views":["front"],
         "joint_evidence_refs":["f0:front"],"available_perception_tools":["sam"]}
    joint=decision([landmark("sofa",True,ref="invented")])
    with pytest.raises(ValueError,match="offered measured RGB evidence"):
        validate_joint(joint,req,store.state,MapAgentPhase.EXPLORE_TASK)
    raw=landmark("sofa",True)
    raw["evidence_refs"]=[]
    with pytest.raises(ValidationError):
        LandmarkCandidate.model_validate(raw)

def test_existing_mask_reused_new_view_can_supply_independent_mask(tmp_path):
    ledger=ProcessingLedger(tmp_path)
    calls=[]
    def detect(categories):
        calls.append(categories)
        return {"detections":[{"category":"sofa","polygon":[[0,0],[1,0],[1,1]]}]}
    for ref in ("f0:front","f1:front"):
        image=tmp_path/(ref.split(":")[0]+".jpg")
        image.write_bytes(ref.encode())
        eid,aid=ledger.register(ref,{"source":"measured_capture","depth_sha256":"depth:"+ref},image)
        ledger.detect(eid,aid,"detector",["sofa"],"online",detect)
        ledger.detect(eid,aid,"detector",["sofa"],"online",detect)
    assert calls==[["sofa"],["sofa"]]
    assert len(ledger.raw_masks())==2

def test_prompt_preserves_selectivity_and_native_geometry_boundary():
    from cognitive_vln.mapping.agent_prompts import build_joint_prompt
    prompt=build_joint_prompt({"cognition_event":{"requires_joint_cognition":True}})
    for fragment in ("ALL clearly recognizable independent objects",
                     "Exclude generic walls/floor/ceiling, unrecognizable fragments and guessed objects",
                     "never request the whole vocabulary",
                     "A SAM mask alone is not a verified 3D object",
                     "Sufficient requires both",
                     "unknown is not traversable",
                     "Historical RGB aids recognition, not physical clearance",
                     "operation_catalog"):
        assert fragment in prompt
    ordinary=build_joint_prompt({"cognition_event":{"requires_joint_cognition":False}})
    assert "Request SAM only" not in ordinary
    assert "Native owns ordinary frontier selection" in ordinary


def test_async_semantic_result_is_nonblocking_and_stale_is_not_committed():
    from concurrent.futures import Future
    service=Service();future=Future()
    service.submit=lambda *args:future
    state=dict(revision=0,evidence_index={"f0:front":evidence("f0:front")},
               perception_results=[],joint_decisions={"t:1":{"task":"t"}},working_landmarks={},room_knowledge={})
    store=SimpleNamespace(state=state)
    def apply_event(**kw):
        state.update(kw["updates"]);state["revision"]+=1
    store.apply_event=apply_event
    agent=object.__new__(MapAgent)
    agent.online_perception=service;agent.store=store;agent.room_policy={"online_perception":True}
    agent._perception_jobs={};agent._perception_queue_limit=1
    agent.execute_joint_perception(decision([landmark("sofa",True)]),{"task":"t","seq":1})
    assert not future.done() and state["joint_decisions"]["t:1"]["perception_status"]=="pending_queued"
    state["evidence_index"]["f0:front"]["rgb_sha256"]="changed"
    future.set_result(({"status":"observed","views":[]}, {"old":{"signature":"old"}}))
    agent.drain_perception()
    assert state["perception_results"][0]["status"]=="stale" and "online_instances" not in state
    assert state["joint_decisions"]["t:1"]["perception_status"]=="partial_or_unresolved"

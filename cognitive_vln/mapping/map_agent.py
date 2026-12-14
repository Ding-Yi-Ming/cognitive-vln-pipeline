"""Single compatibility orchestrator around the original safe mapping tools.

No extra model calls, actions, target IDs, or budgets are introduced here.
New planning and active observation are intentionally not enabled yet.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from hashlib import sha256
from math import isfinite
from pathlib import Path
from uuid import uuid4
import fcntl

from .map_agent_models import MapAgentPhase,legacy_phase
from .map_agent_tools import legacy_action_adapter
from ..semantic.map_knowledge_state import MapKnowledgeState,append_event,atomic_json,utc
from ..semantic.evidence_registry import evidence_registry

_ACTIVE=ContextVar("mapping_agent",default=None)
PROTOCOL="unified_map_agent_compatibility_v1"
DEFAULTS={"enabled":False,"mode":"compatibility","state_version":1,"shared_state":True,
          "unified_region_portal":False,"knowledge_acquisition":False,
          "max_agent_decisions":120,"max_additional_observations":40,"max_review_calls":12,
          "max_local_inspections_per_task":4,"require_camera_pose_for_region_evidence":True,
          "require_multi_pose_portal_evidence":True,"portal_position_tolerance_m":.35,
          "allow_gpt_geometry_edits":False,"allow_gpt_topology_edits":False}

def settings(config):
    result={**DEFAULTS,**config.get("map_agent",{})}
    if set(result)!=set(DEFAULTS):raise ValueError("unknown map_agent option")
    for key,default in DEFAULTS.items():
        if type(default) is bool and type(result[key]) is not bool:raise ValueError("invalid boolean "+key)
        if key.startswith("max_") and (type(result[key]) is not int or result[key]<0):
            raise ValueError("invalid budget "+key)
    t=result["portal_position_tolerance_m"]
    if type(t) not in (int,float) or not isfinite(t) or t<=0:raise ValueError("invalid portal tolerance")
    if result["allow_gpt_geometry_edits"] or result["allow_gpt_topology_edits"]:
        raise ValueError("GPT geometry/topology edits are forbidden")
    if result["mode"]!="compatibility" or result["state_version"]!=1:
        raise ValueError("unsupported map_agent mode/state version")
    if result["enabled"] and not result["shared_state"]:raise ValueError("agent requires shared state")
    if result["knowledge_acquisition"]:
        raise ValueError("active acquisition backend not yet validated")
    if result["unified_region_portal"] and (not result["enabled"] or
            not result["require_camera_pose_for_region_evidence"] or
            not result["require_multi_pose_portal_evidence"]):
        raise ValueError("joint spatial mode requires enabled agent and strict camera/portal evidence")
    return result

def compatible_config(config):
    """An absent disabled feature equals its explicit default in legacy captures."""
    result=deepcopy(config)
    if result.get("map_agent")==DEFAULTS:result.pop("map_agent")
    review=result.get("review",{})
    if review.get("camera_pose_evidence") is False:review.pop("camera_pose_evidence")
    portal=result.get("portal_review")
    if portal=={"verify_threshold_pixels":False,"position_tolerance_m":.35}:
        result.pop("portal_review")
    return result

def agent_dir(stage_root):
    path=Path(stage_root).resolve()
    return (path.parent if path.name in {"capture","geometry","geometry_current","map"} else path)/"agent"

def active_agent():
    return _ACTIVE.get()

@contextmanager
def agent_context(agent):
    token=_ACTIVE.set(agent)
    try:yield
    finally:_ACTIVE.reset(token)

def _selected(row,keys):
    return {k:row[k] for k in keys if k in row}

class MapAgent:
    def __init__(self,state_store,config):
        self.store=state_store;self.config=config

    @classmethod
    def open(cls,stage_root,config,sensor_protocol,scene_id=None):
        opts=settings(config)
        if not opts["enabled"]:return None
        store=MapKnowledgeState(agent_dir(stage_root),scene_id or config["scene"],config,sensor_protocol)
        return cls(store,opts)

    @property
    def phase(self):
        return MapAgentPhase(self.store.state["phase"])

    def transition(self,phase):
        phase=MapAgentPhase(phase)
        if self.phase==MapAgentPhase.DONE and phase!=self.phase:
            raise ValueError("cannot resume a completed agent")
        self.store.program_update(phase=phase.value)
        return self.phase

    def observe(self,frame):
        refs=evidence_registry({frame["id"]:frame})
        current={**self.store.state["evidence_index"],**refs}
        self.store.program_update(evidence_index=current)

    def sync_capture(self,frames,coverage,task_ids):
        refs=evidence_registry({f["id"]:f for f in frames})
        self.store.program_update(evidence_index=refs,
            coverage=_selected(coverage,("ready","coverage_status","actionable_frontier_groups","new_observed_cells")),
            budgets={"fixed_task_ids":list(task_ids),"policy":"legacy_budget_authority"})

    def sync_map(self,data,phase=None):
        semantic=data["semantic"]
        entities={k:_selected(v,("category","status","semantic_status","region","evidence_refs",
                                 "review_evidence","gpt_object_review","source")) for k,v in semantic.get("entities",{}).items()}
        regions={k:_selected(v,("category","status","floor","features","label_evidence","evidence_refs","scope"))
                 for k,v in semantic.get("regions",{}).items()}
        portals={k:_selected(v,("connections","description","photo_confirmation","binding_status","motion",
                                "portal_consistency","evidence_refs","geometry_edges"))
                 for k,v in {**semantic.get("portal_discoveries",{}),**semantic.get("portals",{})}.items()}
        approaches={k:[_selected(t,("node","kind","status","approach_quality","evidence_ref"))
                       for t in v.get("targets",[])] for k,v in semantic.get("entities",{}).items()}
        from ..semantic.knowledge_gap import detect_knowledge_gaps,gap_report
        evidence={**self.store.state["evidence_index"],**evidence_registry(data.get("frames",{}))}
        gaps=detect_knowledge_gaps(data,evidence)
        updates={"regions":regions,"entities":entities,"portals":portals,"approaches":approaches,
                 "knowledge_gaps":gaps,"evidence_index":evidence,
                 "pending_reviews":[k for k,v in entities.items() if v.get("status") not in
                                    {"confirmed","corrected","gpt_observed","rejected"}]}
        if phase is not None:updates["phase"]=MapAgentPhase(phase).value
        self.store.program_update(**updates)
        if phase in {MapAgentPhase.KNOWLEDGE_AUDIT,MapAgentPhase.FREEZE}:
            atomic_json(self.store.root/"knowledge_gaps.json",gap_report(gaps))

    def decide(self,teacher,request,images,*,supplement_enabled):
        from .teacher_mapping import mapping_decision
        self.transition(legacy_phase(request))
        with agent_context(self):
            raw=mapping_decision(teacher,request,images,supplement_enabled=supplement_enabled)
        return legacy_action_adapter(raw,request)

    def run_spatial(self,data,capture,traces,config,dest):
        from ..semantic.spatial_understanding import run_spatial_understanding,SpatialRepairRequired
        repair=None
        for attempt in range(1,config["review"]["max_calls_total"]+1):
            try:
                with agent_context(self):
                    return run_spatial_understanding(data,capture,traces,config,dest,repair=repair,attempt=attempt)
            except SpatialRepairRequired as error:
                repair={"reason":str(error),"previous_response":error.response,
                        "instruction":"Regenerate region tree and all portals together"}
                self.audit({"event":"spatial_repair_required","attempt":attempt,"reason":str(error)})
        self.transition(MapAgentPhase.BLOCKED)
        raise SpatialRepairRequired("joint spatial repair budget exhausted; no final map",response=repair)

    def audit(self,row):
        with (self.store.root/"decisions.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            append_event(self.store.root/"decisions.jsonl",{"timestamp":utc(),
                "phase":self.phase.value,"state_revision":self.store.state["revision"],**row})

    def record_validated(self,request,choice,source):
        self.audit({"event":"validated_legacy_action","seq":request.get("seq"),"task":request.get("task"),
                    "robot_pose_ref":request.get("frame"),"decision_source":source,"choice":choice})

    def audit_request(self,teacher,system,context,images,call):
        from ..io import file_digest
        request_id=uuid4().hex
        refs=set()
        def walk(value):
            if isinstance(value,str):
                if value in self.store.state["evidence_index"]:refs.add(value)
            elif isinstance(value,dict):
                for k,v in value.items():walk(k);walk(v)
            elif isinstance(value,(list,tuple)):
                for v in value:walk(v)
        walk(context)
        frame=context.get("frame")
        if isinstance(frame,str):
            refs.update(f"{frame}:{v}" for v in context.get("views",[])
                        if f"{frame}:{v}" in self.store.state["evidence_index"])
        row={"event":"gpt_request","request_id":request_id,
             "request_hash":teacher.request_hash(system,context,images),
             "prompt_hash":sha256(system.encode()).hexdigest(),
             "model":teacher.request_settings(context)["model"],
             "input_evidence_refs":sorted(refs),"legacy_phase":context.get("phase"),
             "image_manifest":[{"path":str(p),"sha256":file_digest(p)} for p in images],
             "allowed_actions":{k:context[k] for k in ("navigation_targets","frontier_catalog","scan_yaws",
                                 "max_forward_steps_by_yaw") if k in context}}
        self.audit(row)
        try:result=call()
        except Exception as error:
            self.audit({"event":"gpt_response","request_id":request_id,"result":"error","error_type":type(error).__name__})
            raise
        self.audit({"event":"gpt_response","request_id":request_id,"result":"received_unvalidated","response":result})
        return result

    @contextmanager
    def stage(self,phase):
        self.transition(phase)
        try:
            with agent_context(self):yield
        except Exception:
            self.transition(MapAgentPhase.BLOCKED)
            raise

    def apply_patch(self,patch):
        return self.store.apply_patch(patch)

    def summarize(self):
        return self.store.summarize()

    def finish(self):
        self.transition(MapAgentPhase.DONE)
        atomic_json(self.store.root/"audit_summary.json",self.summarize())

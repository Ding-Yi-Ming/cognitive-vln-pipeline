"""Mapping control plane using formal AgentAction operations and guarded tools."""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from hashlib import sha256
from math import isfinite
from pathlib import Path
from uuid import uuid4
import fcntl

from .map_agent_models import MapAgentPhase,AgentAction
from .map_agent_tools import operation_catalog,public_catalog,execution_choice
from .agent_prompts import ACTION_PROMPT
from ..semantic.map_knowledge_state import MapKnowledgeState,append_event,atomic_json,utc
from ..semantic.evidence_registry import evidence_registry

_ACTIVE=ContextVar("mapping_agent",default=None)
PROTOCOL="unified_map_agent_operations_v2"
DEFAULTS={"max_total_decisions":550,"max_additional_observations":40,"max_review_calls":12,
          "max_local_inspections_per_task":4,"max_global_observations":40,"max_retries_per_decision":1}

def settings(config):
    result={**DEFAULTS,**config.get("mapping_agent",{})}
    if set(result)!=set(DEFAULTS):raise ValueError("unknown mapping_agent option")
    if any(type(v) is not int or v<0 for v in result.values()):
        raise ValueError("mapping agent budgets must be nonnegative integers")
    return result

def capture_config_identity(config):
    """Only explicitly allowed continuation budgets may vary on a resumed run."""
    result=deepcopy(config)
    mapping=result.get("mapping",{})
    mapping.get("post_task_exploration",{}).pop("final_global_max_actions",None)
    mapping.pop("gpt_exploration",None)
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
        store=MapKnowledgeState(agent_dir(stage_root),scene_id or config["scene"],capture_config_identity(config),sensor_protocol)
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

    def observe(self,frame,root=None):
        refs=evidence_registry({frame["id"]:frame},root=root)
        self.store.register_evidence(refs)

    def record_execution(self,request,result,frames,root):
        refs=evidence_registry({f["id"]:f for f in frames},root=root)
        self.store.register_evidence(refs)
        row={"seq":request.get("seq"),"task":request.get("task"),"phase":self.phase.value,
             "result":deepcopy(result),"evidence_refs":sorted(refs)}
        # Motion is recorded as executed by the native guard, never a GPT assertion.
        self.store.apply_event(event_id=uuid4().hex,base_revision=self.store.state["revision"],
            source="capture_executor",operation="motion_result",evidence_refs=sorted(refs),
            reason="native executor returned",updates={"observation_history":self.store.state["observation_history"]+[row]})

    def run_tool(self,operation,call):
        ident=uuid4().hex
        def record(status,error=None):
            row={"tool_id":ident,"operation":operation,"status":status}
            if error is not None:row["error"]=type(error).__name__
            self.store.apply_event(event_id=uuid4().hex,base_revision=self.store.state["revision"],
                source="mapping_controller",operation=operation,evidence_refs=[],
                reason="tool lifecycle",updates={"tool_history":self.store.state["tool_history"]+[row]})
        record("started")
        try:result=call()
        except Exception as error:
            record("failed",error);raise
        record("completed")
        return result

    def sync_capture(self,frames,coverage,task_ids,root=None):
        refs=evidence_registry({f["id"]:f for f in frames},root=root)
        self.store.register_evidence(refs)
        self.store.program_update(coverage=_selected(coverage,("ready","coverage_status","actionable_frontier_groups","new_observed_cells")),
            tasks={"fixed_task_ids":list(task_ids),"executed_task_ids":list(coverage.get("task_ids",[]))},
            budgets={**self.store.state["budgets"],"fixed_task_ids":list(task_ids),"policy":"guarded_executor"})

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
        from ..semantic.camera_region_binding import bind_camera_views
        from .geometry import Floor
        evidence=bind_camera_views(data.get("frames",{}),[Floor.load(row) for row in data["floor_maps"]],
            semantic.get("regions",{}),data["geometry"]["nodes"],root=data.get("capture_root"))
        # Keep historical provenance separate from measured current camera ownership.
        evidence={**self.store.state["evidence_index"],**evidence}
        gaps=detect_knowledge_gaps(data,evidence)
        updates={"regions":regions,"entities":entities,"portals":portals,"approaches":approaches,
                 "geometry":{"floor_maps":data["floor_maps"],"graph":data["geometry"]},
                 "knowledge_gaps":gaps,"evidence_index":evidence,
                 "pending_reviews":[k for k,v in entities.items() if v.get("status") not in
                                    {"confirmed","corrected","gpt_observed","rejected"}]}
        if phase is not None:updates["phase"]=MapAgentPhase(phase).value
        self.store.apply_event(event_id=uuid4().hex,base_revision=self.store.state["revision"],
            source="semantic_validator",operation="sync_validated_map",evidence_refs=[],
            reason="validated tool output",updates=updates)
        if phase in {MapAgentPhase.KNOWLEDGE_AUDIT,MapAgentPhase.FREEZE}:
            atomic_json(self.store.root/"knowledge_gaps.json",gap_report(gaps))
            from .knowledge_acquisition import inspection_plans
            # Anchor the diagnostic only to the latest measured robot pose.
            # Nearest graph station is not a proof of a live route to that station.
            frames=list(data.get("frames",{}).values())
            nodes=data["geometry"]["nodes"]
            last=next((f.get("pose",{}).get("position") for f in reversed(frames)
                       if f.get("pose",{}).get("position") is not None),None)
            plans={};start=None
            if last is not None and nodes:
                from math import dist
                start=min(nodes,key=lambda n:dist(nodes[n]["position"],last))
                if dist(nodes[start]["position"],last)<=.25:
                    plans=inspection_plans(data["geometry"],gaps,start)
                else:start=None
            atomic_json(self.store.root/"knowledge_observation_plans.json",
                        {"start_node":start,"active_observation":False,"plans":plans})

    def decide_next_operation(self,teacher,request,images,*,supplement_enabled):
        from .teacher_mapping import is_mapping_supplement
        from ..pipeline.teacher import TeacherError
        from pydantic import ValidationError
        catalog=operation_catalog(request,self.phase)
        state=self.store.state
        gaps={k:v for k,v in state["knowledge_gaps"].items() if v.get("status") not in {"resolved","rejected"}}
        context={**request,"agent_phase":self.phase.value,"state_revision":state["revision"],
                 "knowledge_summary":self.summarize(),"open_knowledge_gaps":dict(list(gaps.items())[:12]),
                 "operation_catalog":public_catalog(catalog),"action_schema":AgentAction.model_json_schema()}
        def ask(context):
            budgets=dict(self.store.state["budgets"])
            used=budgets.get("agent_decisions",0)
            if used>=self.config["max_total_decisions"]:
                self.audit({"event":"agent_budget_exhausted","decisions":used})
                raise TeacherError("mapping Agent decision budget exhausted")
            budgets["agent_decisions"]=used+1
            self.store.program_update(budgets=budgets)
            with agent_context(self):
                raw=teacher.json_request(ACTION_PROMPT,{**context,"state_revision":self.store.state["revision"]},images)
            try:
                action=AgentAction.model_validate(raw)
                execution_choice(action,request,self.phase,known_gaps=gaps)
            except (ValidationError,ValueError,TypeError,KeyError) as error:
                self.audit({"event":"agent_action_rejected","response":raw,"reason":str(error)})
                return None,{"_invalid_agent_action":raw,"_validation_error":str(error)[:1000]}
            self.audit({"event":"agent_action_accepted","action":action.model_dump(mode="json")})
            return action,None
        action,error=ask(context)
        if error:return None,error
        if (supplement_enabled and self.phase==MapAgentPhase.EXPLORE_TASK and
                not is_mapping_supplement(request) and action.operation=="REQUEST_SURVEY"):
            action,error=ask({**context,"mapping_supplement":True,
                "previous_operation":action.model_dump(mode="json"),
                "supplement_instruction":"Review the need for this observation using the same allowed operations."})
            if error:return None,error
        return action,None

    def decide(self,teacher,request,images,*,supplement_enabled):
        """Dispatch only schema-validated actions to the existing guarded executor."""
        action,error=self.decide_next_operation(teacher,request,images,supplement_enabled=supplement_enabled)
        if error:return error
        return execution_choice(action,request,self.phase,known_gaps=self.store.state["knowledge_gaps"])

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
        self.audit({"event":"validated_tool_action","seq":request.get("seq"),"task":request.get("task"),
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
             "input_evidence_refs":sorted(refs),"capture_phase":context.get("phase"),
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

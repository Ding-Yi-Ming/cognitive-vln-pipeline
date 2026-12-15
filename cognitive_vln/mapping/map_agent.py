"""Mapping control plane using formal AgentAction operations and guarded tools."""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from hashlib import sha256
from math import isfinite
from pathlib import Path
from uuid import uuid4
import fcntl

from .map_agent_models import (AgentAction,MapAgentPhase,JointMappingDecision,InformationBatch,
                               parse_information_response)
from .map_agent_tools import operation_catalog,public_catalog,execution_choice,validate_joint
from .agent_prompts import JOINT_PROMPT
from .model_context import (project_prompt_context,operation_keys,MODEL_CONTEXT_VERSION,
                            build_initial_decision_context,build_final_decision_context,SUPPLEMENT_VERSION)
from ..semantic.map_knowledge_state import MapKnowledgeState,append_event,atomic_json,utc
from ..semantic.evidence_registry import evidence_registry

_ACTIVE=ContextVar("mapping_agent",default=None)
PROTOCOL="task_integrated_joint_mapping_v4"
DEFAULTS={"max_total_decisions":550,"max_additional_observations":40,"max_review_calls":12,
          "max_joint_decisions_per_task":12,"max_observation_subtasks_per_task":3,
          "max_global_observations":40,"max_retries_per_decision":1,"max_observation_detour_m":4}

def settings(config):
    result={**DEFAULTS,**config.get("mapping_agent",{})}
    if set(result)!=set(DEFAULTS):raise ValueError("unknown mapping_agent option")
    if any(type(v) is not int or v<0 for v in result.values()):
        raise ValueError("mapping agent budgets must be nonnegative integers")
    return result

ROOM_POLICY_DEFAULTS={"landmark_discovery":True,"room_sufficiency":True,"active_observation":True,"online_perception":True}

def room_policy(config):
    result={**ROOM_POLICY_DEFAULTS,**config.get("room_exploration",{})}
    if set(result)!=set(ROOM_POLICY_DEFAULTS) or any(type(v) is not bool for v in result.values()):
        raise ValueError("invalid room exploration policy")
    if result["active_observation"] and not result["room_sufficiency"]:
        raise ValueError("active room observation requires room sufficiency")
    if result["room_sufficiency"] and not result["landmark_discovery"]:
        raise ValueError("room sufficiency requires landmark discovery")
    return result

def agent_dir(stage_root):
    path=Path(stage_root).resolve()
    return (path.parent if path.name in {"capture","geometry","map"} else path)/"agent"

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
    def __init__(self,state_store,config,room_options=None):
        self.store=state_store;self.config=config
        self.room_policy=room_policy({"room_exploration":room_options or {}})
        self.online_perception=None
        self._perception_jobs={}
        self._perception_queue_limit=8
        from .token_ledger import TokenLedger
        self.token_ledger=TokenLedger(self.store.root)
        from .processing_ledger import ProcessingLedger
        self.processing_ledger=ProcessingLedger(self.store.root)

    @classmethod
    def open(cls,stage_root,config,sensor_protocol,scene_id=None):
        opts=settings(config)
        store=MapKnowledgeState(agent_dir(stage_root),scene_id or config["scene"],config,sensor_protocol)
        return cls(store,opts,room_policy(config))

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
        prior_refs=set(self.store.state["evidence_index"])
        independent_ids={f["id"] for f in frames if not f.get("geometry_reused_from")}
        known_evidence_ids={v.get("evidence_id",k) for k,v in self.store.state["evidence_index"].items()}
        new_visual=sorted(k for k,v in refs.items() if k not in prior_refs and v.get("evidence_id",k) not in known_evidence_ids and v.get("frame_id") in independent_ids and v.get("rgb_sha256") and v.get("depth_sha256") and v.get("camera_pose_world"))
        self.store.register_evidence(refs)
        row={"seq":request.get("seq"),"task":request.get("task"),"phase":self.phase.value,
             "result":deepcopy(result),"evidence_refs":sorted(refs),
             "independent_measured_rgbd_refs":new_visual}
        # Motion is recorded as executed by the native guard, never a GPT assertion.
        self.store.apply_event(event_id=uuid4().hex,base_revision=self.store.state["revision"],
            source="capture_executor",operation="motion_result",evidence_refs=sorted(refs),
            reason="native executor returned",updates={"observation_history":self.store.state["observation_history"]+[row]})
        state=self.store.state;key=f"{request.get('task')}:{request.get('seq')}"
        if state["joint_decisions"].get(key,{}).get("observation_request"):
            decisions=deepcopy(state["joint_decisions"])
            decisions[key]["observation_status"]="new_evidence_unverified" if new_visual and not result.get("failure") else "unresolved"
            decisions[key]["observation_result_refs"]=new_visual
            gaps=deepcopy(state["knowledge_gaps"])
            target=decisions[key]["navigation"].get("target_knowledge_gap")
            if target in gaps:
                gaps[target]["last_observation_status"]=decisions[key]["observation_status"]
                if new_visual:gaps[target]["observation_evidence_refs"]=sorted(set(gaps[target].get("observation_evidence_refs",[]))|set(new_visual))
            self.store.apply_event(event_id=uuid4().hex,base_revision=state["revision"],source="perception_executor",
                operation="observation_result",evidence_refs=sorted(refs),reason="guarded observation executed; semantic verification remains separate",updates={"joint_decisions":decisions,"knowledge_gaps":gaps})
            room=(decisions[key].get("room_exploration") or {}).get("room_id") or self.store.state.get("active_room")
            from .room_exploration import record_observation
            record_observation(self.store,room,new_visual,result,target)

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
        gaps={**{k:v for k,v in self.store.state["knowledge_gaps"].items() if k.startswith("online:")},**detect_knowledge_gaps(data,evidence)}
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

    def decision_budget_available(self,request):
        budgets=self.store.state["budgets"]
        if budgets.get("agent_decisions",0)>=self.config["max_total_decisions"]:return False
        return (self.phase!=MapAgentPhase.EXPLORE_TASK or budgets.get("task_joint_decisions",{}).get(request["task"],0)<self.config["max_joint_decisions_per_task"])

    def joint_decide(self,teacher,request,images,*,supplement_enabled=False,information_native=None):
        from ..pipeline.teacher import TeacherError
        from pydantic import ValidationError
        catalog=operation_catalog(request,self.phase)
        state=self.store.state
        gaps={k:v for k,v in state["knowledge_gaps"].items() if v.get("status") not in {"resolved","rejected"}}
        survey_frames=set((request.get("route_survey") or {}).get("frames",{}).values())
        refs=sorted(k for k,v in state["evidence_index"].items() if (v.get("frame_id")==request.get("frame") or (v.get("frame_id") in survey_frames and v.get("view")=="front")) and v.get("rgb_sha256"))
        if "retrieved_evidence_refs" in request:
            refs=[ref for ref in request["retrieved_evidence_refs"] if ref in state["evidence_index"] and state["evidence_index"][ref].get("rgb_sha256")]
        from .evidence_retriever import cognition_fingerprint,request_fingerprint
        replay_id=request_fingerprint(request,state,refs,images,teacher.request_settings(request),JOINT_PROMPT)
        decision_key=f"{request['task']}:{request['seq']}"
        previous=state["joint_decisions"].get(decision_key,{})
        cognition_id=cognition_fingerprint(request,state,refs,images,teacher.request_settings(request),JOINT_PROMPT)
        cached=self.processing_ledger.stage("cognition",cognition_id)
        obs_used=sum(v.get("task")==request["task"] and v.get("observation_request") is not None for v in state["joint_decisions"].values())
        available=["sam","entity_review","spatial_understanding","portal_verification"] if self.room_policy["online_perception"] and self.online_perception is not None and not self.online_perception.disabled else []
        request={**request,"joint_evidence_refs":refs,"available_perception_tools":available,
                 "remaining_observation_budget":max(0,self.config["max_observation_subtasks_per_task"]-obs_used) if self.room_policy["active_observation"] else 0,
                 "room_exploration_policy":dict(self.room_policy),
                 "max_observation_detour_m":self.config["max_observation_detour_m"]}
        from .room_exploration import room_context
        request["room_context"]=room_context(state,request,refs) if self.room_policy["room_sufficiency"] else {}
        # Prefer records from the observed room and evidence over arbitrary
        # insertion order; identities and durable history remain in the store.
        from .evidence_retriever import rank_records
        def relevant_rows(section,limit):
            return rank_records(state,section,refs,limit)
        context={**request,"cognition_task_id":cognition_id,"agent_phase":self.phase.value,"state_revision":state["revision"],
                 "input_evidence_ids":[state["evidence_index"][r].get("evidence_id",r) for r in refs],
                 "knowledge_summary":self.summarize(),"open_knowledge_gaps":dict([(k,v) for k,v in relevant_rows("knowledge_gaps",len(state["knowledge_gaps"])) if k in gaps][:12]),
                 "operation_catalog":public_catalog(catalog),"action_schema":JointMappingDecision.model_json_schema(),
                 "known_semantic_ids":{k:list(state[k])[-40:] for k in ("regions","entities","portals","joint_candidates","online_instances")},
                 "recent_online_instances":{k:_selected(v,("category","status","association_status","evidence_refs")) for k,v in relevant_rows("online_instances",24)},
                 "recent_region_candidates":{k:_selected(v,("region_category","features","evidence_refs")) for k,v in relevant_rows("joint_candidates",24) if v.get("kind")=="region_candidate"},
                 "working_regions":{k:_selected(v,("category","features","semantic_status","observation_status","representative_evidence_refs","adjacent_region_ids")) for k,v in relevant_rows("working_regions",40)},
                 "working_portals":{k:_selected(v,("description","candidate_region_ids","semantic_status","evidence_refs")) for k,v in relevant_rows("working_portals",30)},
                 "working_relations":{k:_selected(v,("subject_id","relation","object_id","evidence_refs")) for k,v in relevant_rows("working_relations",30)},
                 "working_landmarks":{k:_selected(v,("visual_description","proposed_category","detector_category","navigation_role","region_id","candidate_entity_ids","visual_attributes","importance","visibility","confidence","semantic_status","evidence_refs","detection_status","detection_tasks")) for k,v in relevant_rows("working_landmarks",40)},
                 "available_perception_tools":available}
        from .information_retriever import InformationRetriever
        # The capture directory is passed by the native collector. Standalone
        # tests use the directory containing their registered input image.
        capture_root=Path(images[0]).parent if images else self.store.root.parent/"capture"
        retriever=InformationRetriever(state,request,capture_root,native=information_native,initial_images=images)
        prior_progress=[v.get("task_progress") for v in state["joint_decisions"].values()
                        if v.get("task")==request["task"] and v.get("task_progress") is not None]
        def initial_context():
            return build_initial_decision_context(context,retriever.index,prior_progress[-1] if prior_progress else None)
        self.last_information_rounds=0
        def ask(context):
            # An exact replay of a journaled decision is not a fresh cognition
            # event merely because its own commit advanced semantic revision.
            if previous.get("request_fingerprint")==replay_id and previous.get("validated_action"):
                if previous.get("observation_request") and previous.get("observation_status")!="requested":
                    return None,{"_invalid_agent_action":True,"_validation_error":"observation already executed; request reassessment with new evidence"}
                try:
                    prior=JointMappingDecision.model_validate({k:v for k,v in previous.items() if k in JointMappingDecision.model_fields})
                    action=AgentAction.model_validate(previous["validated_action"])
                    execution_choice(action,request,self.phase,known_gaps=self.store.state["knowledge_gaps"])
                except (ValueError,KeyError,TypeError):
                    return None,{"_invalid_agent_action":True,"_validation_error":"previous decision is no longer safe; request a new decision"}
                # Durable per-request receipts make interrupted perception
                # resumable without calling GPT for the same event again.
                if previous.get("perception_status")=="pending_not_executed":
                    self.execute_joint_perception(prior,request)
                self.processing_ledger.record_stage("cognition",previous["cognition_task_id"],"completed",
                    {"decision_key":decision_key,"joint":prior.model_dump(mode="json"),"action":action.model_dump(mode="json"),
                     "request_fingerprint":replay_id,"recovered":True})
                self.audit({"event":"cognition_reused","decision_key":decision_key,"cognition_task_id":previous["cognition_task_id"]})
                return action,None
            if cached and cached.get("status")=="completed" and cached.get("information_blocked") and cached.get("request_fingerprint")==replay_id:
                action=AgentAction.model_validate(cached["action"])
                execution_choice(action,request,self.phase,known_gaps=gaps)
                return action,None
            if cached and cached.get("status")=="completed" and cached.get("decision_key") in self.store.state["joint_decisions"]:
                # Reuse only a decision without side-effecting perception or
                # observation requests; never repeat a physical subtask on cache hit.
                try:
                    prior=JointMappingDecision.model_validate(cached["joint"])
                    if not prior.observation_request:
                        # Validated semantic proposals and perception requests
                        # are already journaled; never run their tools twice.
                        action=AgentAction.model_validate(cached["action"])
                        if (action.operation,action.target_id) not in operation_keys(initial_context()):
                            raise ValueError("cached action no longer in model view")
                        execution_choice(action,request,self.phase,known_gaps=gaps)
                        self.audit({"event":"cognition_reused","cognition_task_id":cognition_id,"decision_key":cached["decision_key"]})
                        return action,None
                except (ValueError,KeyError,TypeError):pass
            budgets=dict(self.store.state["budgets"])
            used=budgets.get("agent_decisions",0)
            if not self.decision_budget_available(request):
                self.audit({"event":"agent_budget_exhausted","decisions":used})
                raise TeacherError("mapping Agent decision budget exhausted")
            budgets["agent_decisions"]=used+1
            if self.phase==MapAgentPhase.EXPLORE_TASK:
                counts=dict(budgets.get("task_joint_decisions",{}));counts[request["task"]]=counts.get(request["task"],0)+1
                budgets["task_joint_decisions"]=counts
            self.store.program_update(budgets=budgets)
            info={"task":request["task"],"purpose":"joint_cognition" if request.get("cognition_event",{}).get("requires_joint_cognition",True) else "navigation_replan","event":request.get("cognition_event"),"input_evidence_ids":context["input_evidence_ids"],"input_revision":state["revision"],"model":teacher.request_settings(request),"prompt_hash":sha256(JOINT_PROMPT.encode()).hexdigest()}
            self.processing_ledger.record_stage("cognition",cognition_id,"running",info)
            from time import perf_counter
            from ..io import write_json
            from .token_ledger import model_request_metrics,context_metrics
            start=perf_counter()
            information_stats={"event":"information_decision","decision_id":replay_id,
                               "cognition_task_id":cognition_id,"task":request["task"],
                               "decision_sequence":request["seq"],"correction":bool(request.get("validation_feedback")),
                               "information_request_count":0,"information_request_types":[],
                               "retrieval_hit_count":0,"retrieval_missing_count":0,"duplicate_request_count":0,
                               "supplement_rounds":0,"image_reuse_count":0,"new_image_count":0,
                               "decision_sufficient_first_pass":False,"decision_sufficient_after_supplement":False}
            initial=initial_context()
            model_context=initial
            raw=None
            information_archive=self.store.root/"information_requests"/(replay_id+".json")
            # The budget update itself advances store revision. Retrieval must
            # bind to this post-budget snapshot; all subsequent work is read-only.
            retriever.revision=self.store.state["revision"]
            expected_revision=retriever.revision
            def current_snapshot():
                if self.store.state["revision"]!=expected_revision or (
                        information_native is not None and information_native.registry_revision!=request.get("exploration_registry_revision")):
                    raise ValueError("information snapshot changed; stale evidence cannot authorize a decision")
            def send(model_context,attachments,round_name):
                current_snapshot()
                archive=self.store.root/"model_requests"/(uuid4().hex+".json")
                write_json(archive,{"context_version":MODEL_CONTEXT_VERSION,"information_round":round_name,
                    "request_full":context,"model_context":model_context,"model_operations":model_context["operation_catalog"],
                    "native_target_bindings":{r["target_id"]:{k:r[k] for k in ("frontier_id","goal_id","goal_revision","viewpoint_id") if k in r}
                        for r in context["operation_catalog"] if r.get("target_id") is not None}})
                info.update(context_version=MODEL_CONTEXT_VERSION,full_request_path=str(archive),
                             full_context_chars=len(__import__("json").dumps(context,ensure_ascii=False)),
                             model_context_chars=len(__import__("json").dumps(model_context,ensure_ascii=False,separators=(",",":"))),
                             information_round=round_name)
                self.processing_ledger.record_stage("cognition",cognition_id,"running",info)
                with agent_context(self),model_request_metrics({**context_metrics(context,model_context),
                        "decision_id":replay_id,"cognition_task_id":cognition_id,"information_round":round_name,
                        "initial_context_version":MODEL_CONTEXT_VERSION,"supplement_version":SUPPLEMENT_VERSION if round_name=="final" else None}):
                    response=teacher.json_request(JOINT_PROMPT,model_context,attachments)
                current_snapshot()
                return response
            def record_information(outcome):
                information_stats["outcome"]=outcome
                information_stats["decision_total_latency"]=perf_counter()-start
                self.token_ledger.append(information_stats)
            def block_information(reason):
                action=AgentAction(operation="BLOCKED",purpose="unresolved information",reason=reason)
                execution_choice(action,request,self.phase,known_gaps=gaps)
                self.processing_ledger.record_stage("cognition",cognition_id,"completed",
                    {**info,"information_blocked":True,"request_fingerprint":replay_id,
                     "action":action.model_dump(mode="json")})
                record_information("blocked_information")
                self.audit({"event":"information_decision_blocked","reason":reason,"decision_id":replay_id})
                return action,None
            try:
                raw=send(initial,images,"initial")
                parsed=parse_information_response(raw)
                if isinstance(parsed,InformationBatch):
                    requests=parsed.information_requests
                    information_stats.update(information_request_count=len(requests),
                        information_request_types=[r.type for r in requests])
                    retrieve_started=perf_counter()
                    bundle=retriever.resolve(requests)
                    current_snapshot()
                    # Persist only program-resolved references and full native
                    # records, not arbitrary model file names. Path objects are
                    # serialized locally only and never appear in the prompt.
                    write_json(information_archive,{"decision_id":replay_id,
                        "requests":[r.model_dump(mode="json") for r in requests],
                        "bundle":{**bundle,"images":{k:{**v,"path":str(v["path"])} for k,v in bundle["images"].items()}}})
                    information_stats.update(retrieval_hit_count=sum(r["resolved_status"] in {"resolved","already_available"} for r in bundle["results"]),
                        retrieval_missing_count=sum(r["resolved_status"] not in {"resolved","already_available"} for r in bundle["results"]),
                        duplicate_request_count=bundle["duplicate_request_count"],
                        information_request_latency=perf_counter()-retrieve_started)
                    # Provider reserve is still authoritative (including retry
                    # attempts). The collector additionally supplies its
                    # remaining global logical request allowance.
                    if request.get("information_supplement_budget",1)<=0 or (
                            callable(getattr(teacher,"information_budget_available",None)) and not teacher.information_budget_available()):
                        return block_information("No information supplement budget remains; keep missing evidence unresolved.")
                    final_images,final_refs,metadata=retriever.final_attachments(bundle,initial)
                    from ..io import file_digest
                    old_hashes={file_digest(p) for p in images};new_hashes={file_digest(p) for p in final_images}
                    information_stats.update(supplement_rounds=1,image_reuse_count=len(old_hashes&new_hashes),
                                             new_image_count=len(new_hashes-old_hashes))
                    self.last_information_rounds=1
                    model_context=build_final_decision_context(initial,requests,bundle,final_refs,metadata)
                    raw=send(model_context,final_images,"final")
                    parsed=parse_information_response(raw)
                    if isinstance(parsed,InformationBatch):
                        return block_information("Evidence remains insufficient after the one permitted information supplement.")
                    # Only currently supplied physical evidence refs are
                    # authorized for final proposals and perception requests.
                    request["joint_evidence_refs"]=final_refs
                    current_snapshot()
                    information_stats["decision_sufficient_after_supplement"]=True
                else:
                    information_stats["decision_sufficient_first_pass"]=True
            except (ValidationError,ValueError,TypeError,KeyError) as error:
                # Invalid information-only messages cannot trigger a fresh
                # series of supplements through the ordinary action retry.
                if self.last_information_rounds or isinstance(raw,dict) and raw.get("information_status")=="need_more":
                    return block_information("Invalid or stale information response: "+str(error)[:700])
                record_information("invalid_initial")
                self.processing_ledger.record_stage("cognition",cognition_id,"failed",{**info,"error":str(error)[:500]})
                self.audit({"event":"agent_action_rejected","response":raw,"reason":str(error)})
                return None,{"_invalid_agent_action":raw,"_validation_error":str(error)[:1000]}
            except TeacherError as error:
                if self.last_information_rounds and "budget exhausted" in str(error):
                    return block_information("Provider call budget exhausted during information supplement.")
                record_information("transport_error")
                self.processing_ledger.record_stage("cognition",cognition_id,"failed",{**info,"error":str(error)[:500]})
                raise
            except Exception as error:
                record_information("error")
                self.processing_ledger.record_stage("cognition",cognition_id,"failed",{**info,"error":str(error)[:500]})
                raise
            try:
                joint=parsed
                from .room_exploration import bind_new_gap
                joint=bind_new_gap(joint,self.store.state)
                if (joint.navigation.operation,joint.navigation.target_id) not in operation_keys(model_context):
                    raise ValueError("operation or target ID was not offered in the model view")
                if joint.room_exploration:
                    room=joint.room_exploration
                    joint=joint.model_copy(update={"landmark_discovery":list({x.model_dump_json():x for x in [*joint.landmark_discovery,*room.important_landmarks]}.values()),
                        "perception_requests":list({x.model_dump_json():x for x in [*joint.perception_requests,*room.perception_requests]}.values())})
                # A geometry alias shown for semantic inspection must be
                # explicitly tied to a new/existing gap and a real observation.
                semantic_ids={r["id"] for r in model_context.get("observation_candidates",[])}
                if joint.navigation.target_id in semantic_ids and not (
                        joint.observation_request and joint.navigation.target_knowledge_gap):
                    raise ValueError("semantic observation target requires an evidence-bound knowledge gap")
                visible_targets={r.get("target_id") for r in model_context["operation_catalog"]}
                if any(r.requested_viewpoint is not None and r.requested_viewpoint not in visible_targets
                       for r in joint.landmark_discovery):
                    raise ValueError("landmark requested an unoffered model viewpoint")
                validate_joint(joint,request,self.store.state,self.phase)
                action=joint.navigation
                # Preserve task-time semantic observations in the normal trace
                # so the final full-map tool can re-evaluate them against images.
                scene=joint.scene_understanding
                if scene and scene.region_category and scene.perspective=="camera_inside_candidate" and not action.observations.room:
                    action=action.model_copy(update={"observations":action.observations.model_copy(update={"room":scene.region_category,"room_features":scene.features})})
                    from .room_exploration import proposed_gaps
                    execution_choice(action,request,self.phase,known_gaps=proposed_gaps(self.store.state,joint.room_exploration))
            except (ValidationError,ValueError,TypeError,KeyError) as error:
                if self.last_information_rounds:
                    return block_information("Final information decision failed native validation: "+str(error)[:700])
                record_information("invalid_action")
                self.processing_ledger.record_stage("cognition",cognition_id,"failed",{**info,"error":str(error)[:500]})
                self.audit({"event":"agent_action_rejected","response":raw,"reason":str(error)})
                return None,{"_invalid_agent_action":raw,"_validation_error":str(error)[:1000]}
            self.commit_joint_proposals(joint,request,cognition_task_id=cognition_id,request_fingerprint=replay_id,validated_action=action)
            record_information("validated" if action.operation!="BLOCKED" else "validated_blocked")
            receipt={**info,"decision_key":f"{request['task']}:{request['seq']}","joint":joint.model_dump(mode="json"),"action":action.model_dump(mode="json")}
            self.processing_ledger.record_stage("cognition",cognition_id,"validated",receipt)
            self.execute_joint_perception(joint,request)
            self.processing_ledger.record_stage("cognition",cognition_id,"completed",receipt)
            self.audit({"event":"agent_action_accepted","action":action.model_dump(mode="json")})
            return action,None
        action,error=ask(context)
        if error:return None,error
        return action,None

    def commit_joint_proposals(self,joint,request,*,cognition_task_id=None,request_fingerprint=None,validated_action=None):
        """Commit validated proposals only, never inferred geometry or instance identity."""
        state=self.store.state
        key=f"{request['task']}:{request['seq']}"
        row=joint.model_dump(mode="json")
        row.update(task=request["task"],frame=request["frame"],phase=self.phase.value,
                   perception_status="pending_not_executed" if joint.perception_requests or any(x.requested_detection for x in joint.landmark_discovery) else "not_requested",
                   observation_status="requested" if joint.observation_request else "not_requested")
        if cognition_task_id is not None:
            row.update(cognition_task_id=cognition_task_id,request_fingerprint=request_fingerprint,validated_action=validated_action.model_dump(mode="json"))
        candidates=deepcopy(state["joint_candidates"])
        refs=set()
        if joint.scene_understanding:
            proposal=joint.scene_understanding.model_dump(mode="json")
            refs.update(proposal["evidence_refs"])
            candidates[key+":scene"]={**proposal,"kind":"region_candidate"}
        for group in ("region_updates","landmark_discovery","entity_associations","spatial_relations","portal_proposals","map_updates"):
            for index,proposal in enumerate(row[group]):
                refs.update(proposal["evidence_refs"])
                candidates[f"{key}:{group}:{index}"]={**proposal,"kind":group}
        for proposal in row["perception_requests"]:refs.update(proposal["frame_refs"])
        from ..semantic.candidate_resolver import resolve_candidates
        working=resolve_candidates(state,key,row)
        from .room_exploration import apply_room
        if self.room_policy["room_sufficiency"]:working.update(apply_room(state,working,joint,request,key))
        if joint.room_exploration:
            refs.update(joint.room_exploration.evidence_refs)
            refs.update(joint.room_exploration.object_visibility_assessment.evidence_refs)
            refs.update(joint.room_exploration.traversable_space_assessment.evidence_refs)
            for gap in joint.room_exploration.unresolved_knowledge:refs.update(gap.evidence_refs)
        self.store.apply_event(event_id=uuid4().hex,base_revision=state["revision"],
            source="joint_validator",operation="joint_proposals",evidence_refs=sorted(refs),
            reason="validated proposals; semantic/geometry verification still required",
            updates={**working,"joint_candidates":candidates,"joint_decisions":{**state["joint_decisions"],key:row}})

    def execute_joint_perception(self,joint,request):
        service=self.online_perception
        if service is None or not self.room_policy["online_perception"]:return
        state=self.store.state
        key=f"{request['task']}:{request['seq']}"
        requests=[x.model_dump(mode="json") for x in joint.perception_requests]
        from .landmark_discovery import normalize_detection_category
        from .object_vocabulary import CORE_OBJECTS
        covered={(ref,normalize_detection_category(c)) for req in requests if req["tool"]=="sam" for ref in req["frame_refs"] for c in req["requested_categories"]}
        for landmark in joint.landmark_discovery:
            if not landmark.requested_detection:continue
            category=normalize_detection_category(landmark.proposed_category)
            refs=[ref for ref in landmark.evidence_refs if all(state["evidence_index"][ref].get(k) for k in ("depth_sha256","camera_pose_world","camera_intrinsics")) and (ref,category) not in covered]
            if category and refs:
                requests.append({"tool":"sam","frame_refs":refs,"vocabulary_tier":"core" if category in CORE_OBJECTS else "extended","requested_categories":[category],"target_entity_ids":[],"reason":landmark.reason})
                covered.update((ref,category) for ref in refs)
        # Aggregate requested categories for each photo before applying the
        # request budget, rather than consuming a separate budget per object.
        sam_by_ref={}
        for req in requests:
            if req["tool"]!="sam":continue
            for ref in req["frame_refs"]:
                row=sam_by_ref.setdefault(ref,{**req,"frame_refs":[ref],"requested_categories":[],"vocabulary_tier":"full"})
                row["requested_categories"]=list(dict.fromkeys([*row["requested_categories"],*req["requested_categories"]]))
        requests=[*sam_by_ref.values(),*(req for req in requests if req["tool"]!="sam")]
        if not requests:return
        from .processing_ledger import identity
        state=self.store.state
        decision=state["joint_decisions"][key]
        if not decision.get("perception_plan"):
            plan=[]
            for req in requests:
                plan.append({"request_id":identity([key,req]),"request":req,
                             "dependency":self.perception_dependency(req,state),
                             "input_revision":state["revision"],
                             "event_id":decision.get("cognition_task_id"),
                             "goal_id":request.get("goal_id"),"goal_revision":request.get("exploration_registry_revision"),
                             "prompt_hash":sha256(JOINT_PROMPT.encode()).hexdigest()})
            decisions={**state["joint_decisions"],key:{**decision,"perception_plan":plan,"perception_status":"pending_queued"}}
            self.store.apply_event(event_id=uuid4().hex,base_revision=state["revision"],source="perception_executor",
                operation="queue_perception",evidence_refs=[],reason="durable bounded semantic work plan",
                updates={"joint_decisions":decisions})
        self.drain_perception()

    @staticmethod
    def perception_dependency(req,state):
        """Fingerprint only evidence and explicit semantic targets, not global revision."""
        from .processing_ledger import identity
        evidence=state["evidence_index"]
        rows=[(ref,_selected(evidence.get(ref,{}),("evidence_id","rgb_sha256","depth_sha256","camera_pose_world","camera_intrinsics"))) for ref in req["frame_refs"]]
        targets=[]
        for field,section in (("target_entity_ids","online_instances"),("target_region_ids","working_regions"),("target_portal_ids","working_portals")):
            for ident in req.get(field,[]):
                value=state.get(section,{}).get(ident)
                targets.append((section,ident,value))
        return identity([rows,targets])

    def _commit_perception_result(self,key,job,result,rows):
        state=self.store.state
        req=job["request"]
        task=state["joint_decisions"][key].get("task") or key.rsplit(":",1)[0]
        if any(x.get("request_id")==job["request_id"] for x in state["perception_results"]):return
        if job["dependency"]!=self.perception_dependency(req,state):
            result={**result,"status":"stale","reason":"evidence or requested target changed; raw artifacts retained","views":[]}
            rows=None
        result={**result,"task":task,"decision":key,"request":req,"request_id":job["request_id"],
                "input_revision":job["input_revision"],"event_id":job.get("event_id"),
                "goal_id":job.get("goal_id"),"goal_revision":job.get("goal_revision"),
                "prompt_hash":job["prompt_hash"],"commit_revision":state["revision"]+1}
        updates={"perception_results":state["perception_results"]+[result]}
        if rows is not None:
            # Jobs execute serially; never lose a confirmed label if the exact
            # native instance signature survived the later fusion result.
            for pid,row in rows.items():
                old=state.get("online_instances",{}).get(pid,{})
                if old.get("signature")==row.get("signature") and old.get("review_status")=="confirmed_by_review" and row.get("review_status")!="confirmed_by_review":
                    row.update(category=old["category"],review_status=old["review_status"],requires_independent_review=False)
            updates["online_instances"]=rows
            history=dict(state.get("online_instance_history",{}))
            for pid,row in rows.items():history[pid+":"+row["signature"]]=dict(row,provisional_id=pid)
            updates["online_instance_history"]=history
        if req["tool"]=="sam" and result["status"]!="stale":
            from .room_exploration import update_landmark_detection
            updates.update(update_landmark_detection(state,result))
        self.store.apply_event(event_id=uuid4().hex,base_revision=state["revision"],source="perception_executor",
            operation="task_time_perception",evidence_refs=req["frame_refs"],reason="validated asynchronous tool result",
            updates=updates)
        state=self.store.state
        decision=state["joint_decisions"][key]
        by_id={x.get("request_id"):x["status"] for x in state["perception_results"]}
        outcomes=[by_id[p["request_id"]] for p in decision["perception_plan"] if p["request_id"] in by_id]
        if len(outcomes)==len(decision["perception_plan"]):
            decisions={**state["joint_decisions"],key:{**decision,"perception_outcomes":outcomes,
                "perception_status":"completed" if all(x in {"observed","reviewed"} for x in outcomes) else "partial_or_unresolved"}}
            self.store.apply_event(event_id=uuid4().hex,base_revision=state["revision"],source="perception_executor",
                operation="joint_perception_outcome",evidence_refs=[],reason="all durable perception requests accounted for",
                updates={"joint_decisions":decisions})

    def drain_perception(self,*,wait=False,committed_refs=None):
        """Poll on the capture thread; only explicit finalization may wait."""
        from time import perf_counter
        service=self.online_perception
        if service is None or not self.room_policy["online_perception"]:return
        while True:
            # Preserve submission order, even if multiple results are already ready.
            for ident,(key,job,future,started) in list(self._perception_jobs.items()):
                if not future.done() and not wait:break
                try:result,rows=future.result()
                except Exception as error:
                    result={"status":"failed","views":[],"error":type(error).__name__,"reason":str(error)[:300]};rows=None
                self._commit_perception_result(key,job,{**result,"queue_to_commit_seconds":perf_counter()-started},rows)
                del self._perception_jobs[ident]
            state=self.store.state
            done={x.get("request_id") for x in state["perception_results"]}
            count={}
            for row in state["perception_results"]:
                k=(row.get("task"),row.get("request",{}).get("tool"))
                count[k]=count.get(k,0)+1
            for key,job,_,_ in self._perception_jobs.values():
                k=(state["joint_decisions"][key].get("task") or key.rsplit(":",1)[0],job["request"]["tool"])
                count[k]=count.get(k,0)+1
            pending=False
            for key,decision in list(state["joint_decisions"].items()):
                task=decision.get("task") or key.rsplit(":",1)[0]
                for job in decision.get("perception_plan",[]):
                    ident=job["request_id"];req=job["request"]
                    if ident in done or ident in self._perception_jobs:continue
                    pending=True
                    if committed_refs is not None and not set(req["frame_refs"])<=committed_refs:
                        self._commit_perception_result(key,job,{"status":"stale","views":[],"reason":"frame not in durable capture"},None);continue
                    if len(self._perception_jobs)>=self._perception_queue_limit:continue
                    tool=req["tool"];used=count.get((task,tool),0)
                    limit=service.cfg.get("perception",{}).get("max_sam_requests_per_task",5) if tool=="sam" else service.cfg.get("perception",{}).get("max_review_requests_per_task",3) if tool=="entity_review" else None
                    if limit is not None and used>=limit:
                        self._commit_perception_result(key,job,{"status":"budget_exhausted","views":[]},None);continue
                    if job["dependency"]!=self.perception_dependency(req,self.store.state):
                        self._commit_perception_result(key,job,{"status":"stale","views":[]},None);continue
                    started=perf_counter()
                    future=service.submit(req,task,key)
                    self._perception_jobs[ident]=(key,job,future,started)
                    count[(task,tool)]=used+1
            if not wait or (not self._perception_jobs and not pending):return

    def native_continuation(self,request):
        """Reuse a still-offered approved destination; never pick a new high-level goal."""
        event=request.get("cognition_event",{})
        target=request.get("approved_navigation_target_id")
        if not target or event.get("requires_joint_cognition",True) or event.get("navigation_replan_required",True):return None
        if request.get("action_budget_exhausted") or request.get("mapping_loop_recovery"):return None
        op="EXECUTE_TASK_WAYPOINT" if self.phase==MapAgentPhase.EXPLORE_TASK else "NAVIGATE_TO_VIEWPOINT"
        from .teacher_mapping import validate_action
        offered=operation_catalog(request,self.phase).get((op,target))
        if offered is None:return None
        return validate_action({**offered["choice"],"reason":"continue previously approved guarded subgoal"},request)

    def decide(self,teacher,request,images,*,supplement_enabled,information_native=None):
        """Dispatch native continuation before allocating a GPT decision budget."""
        self.last_information_rounds=0
        self.drain_perception()
        native=self.native_continuation(request)
        if native is not None:
            self.audit({"event":"gpt_decision_skipped","reason":"approved_native_continuation","task":request.get("task"),"target_id":native.get("navigate_to")})
            return native
        action,error=self.joint_decide(teacher,request,images,supplement_enabled=supplement_enabled,information_native=information_native)
        if error:return error
        return execution_choice(action,request,self.phase,known_gaps=self.store.state["knowledge_gaps"])

    def run_spatial(self,data,capture,traces,config,dest):
        from ..semantic.online_spatial import consolidate_online_spatial
        # No whole-scene GPT fallback in the task-integrated protocol.
        return consolidate_online_spatial(data,capture,traces,config,dest,self.store.snapshot())

    def audit(self,row):
        with (self.store.root/"decisions.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            append_event(self.store.root/"decisions.jsonl",{"timestamp":utc(),
                "phase":self.phase.value,"state_revision":self.store.state["revision"],**row})

    def record_validated(self,request,choice,source):
        self.audit({"event":"validated_tool_action","seq":request.get("seq"),"task":request.get("task"),
                    "robot_pose_ref":request.get("frame"),"decision_source":source,"choice":choice})

    def audit_request(self,teacher,system,context,images,call,*,aliases=()):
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
             "allowed_actions":{k:context[k] for k in ("navigation_targets","observation_candidates","operation_catalog") if k in context}}
        self.audit(row)
        try:
            with self.token_ledger.track(request_id,teacher,system,context,images,list(aliases),self.store.state["revision"]):
                result=call()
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
        atomic_json(self.store.root/"token_audit.json",self.token_ledger.summary())

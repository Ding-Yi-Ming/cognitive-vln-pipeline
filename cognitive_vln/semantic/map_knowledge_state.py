"""Mapping working memory: durable revisions, evidence-bound patches and replay.

Only trusted Python tools register IDs and geometry-derived state. GPT patches
can annotate existing IDs but cannot mutate navigation or geometry truth.
"""
import fcntl
import hashlib
import json
import os
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from uuid import uuid4
from ..run_identity import code_revision, recorded_revision

PHASES={"explore_task","global_coverage","spatial_understanding",
        "entity_review","approach_generation","knowledge_audit","targeted_observation","freeze","done","blocked"}
SECTIONS={"phase","coverage","regions","entities","portals","approaches",
          "knowledge_gaps","pending_reviews","evidence_index","budgets","last_update",
          "geometry","tasks","tool_history","observation_history","frozen_map","area_bindings","semantic_cuts","joint_candidates","joint_decisions","online_instances","perception_results","working_regions","working_portals","working_relations","working_entity_assessments","online_instance_history","working_landmarks","processing_manifest","room_knowledge","active_room"}
OPERATIONS={
    "update_entity_review":("entities",{"status","reason"}),
    "add_region_semantics":("regions",{"category","features","status"}),
    "update_portal_evidence":("portals",{"description","photo_confirmation"}),
    "resolve_knowledge_gap":("knowledge_gaps",{"status","reason"}),
    "request_observation":("knowledge_gaps",{"status","reason"}),
    "mark_blocked":("knowledge_gaps",{"status","reason"}),
}

def utc():
    return datetime.now(timezone.utc).isoformat()

def encoded(value):
    return json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(",",":"))

def digest(value):
    return hashlib.sha256(encoded(value).encode()).hexdigest()

def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=None
    try:
        with NamedTemporaryFile(mode="w",encoding="utf-8",dir=path.parent,delete=False) as stream:
            temporary=Path(stream.name)
            stream.write(encoded(value)+"\n");stream.flush();os.fsync(stream.fileno())
        os.replace(temporary,path)
        fd=os.open(path.parent,os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)
    finally:
        if temporary is not None and temporary.exists():temporary.unlink()

def append_event(path,row):
    with Path(path).open("a",encoding="utf-8") as stream:
        stream.write(encoded(row)+"\n");stream.flush();os.fsync(stream.fileno())

class MapKnowledgeState:
    def __init__(self,root,scene_id,config,sensor_protocol):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
        self.path=self.root/"knowledge_state.json"
        self.events=self.root/"knowledge_state_events.jsonl"
        self.lock=self.root/"knowledge_state.lock"
        self.identity={"scene_id":scene_id,"config_sha256":digest(config),
                       "sensor_protocol":sensor_protocol,"state_schema_version":7,
                       "map_schema_version":7}
        with self.lock.open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not self.events.exists():
                if self.path.exists():raise ValueError("knowledge state journal missing")
                initial={**self.identity,"code_revision":code_revision(),"run_id":uuid4().hex,"revision":0,
                         "phase":"explore_task","coverage":{},"regions":{},"entities":{},
                         "portals":{},"approaches":{},"knowledge_gaps":{},"pending_reviews":[],
                         "evidence_index":{},"budgets":{},"last_update":{},
                         "geometry":{},"tasks":{},"tool_history":[],"observation_history":[],
                         "frozen_map":None,"area_bindings":{},"semantic_cuts":{},"joint_candidates":{},"joint_decisions":{},"online_instances":{},"perception_results":[],"working_regions":{},"working_portals":{},"working_relations":{},"working_entity_assessments":{},"online_instance_history":{},"working_landmarks":{},"processing_manifest":{},"room_knowledge":{},"active_room":None}
                append_event(self.events,{"kind":"genesis","state":initial})
            self.state,self.ids=self._replay()
            self._remember_journal()
            self._checkpoint_revision=self.state["revision"]
            self._checkpoint_time=perf_counter()
            self.performance={"full_replays":1,"tail_replays":0,"tail_events":0,"journal_bytes_written":0,
                              "journal_seconds":0.,"refresh_seconds":0.,"checkpoint_seconds":0.,"checkpoints":0}
            atomic_json(self.path,self.state)

    @staticmethod
    def _delta(state,updates):
        """Encode changed top-level rows only; keep exact replacement semantics."""
        replacements={};delta={}
        for section,value in updates.items():
            old=state[section]
            if isinstance(old,dict) and isinstance(value,dict):
                changed={k:v for k,v in value.items() if k not in old or old[k]!=v}
                removed=sorted(set(old)-set(value))
                delta[section]={"kind":"mapping","set":changed,"remove":removed}
            elif isinstance(old,list) and isinstance(value,list) and len(value)>=len(old) and all(a==b for a,b in zip(old,value)):
                delta[section]={"kind":"append","base_length":len(old),"items":value[len(old):]}
            else:replacements[section]=value
        return replacements,delta

    @staticmethod
    def _apply_row(state,ids,event):
        updates=event.get("updates",{});delta=event.get("delta",{})
        if (event.get("kind")!="update" or event["base_revision"]!=state["revision"]
                or event["revision"]!=state["revision"]+1 or event["patch_id"] in ids
                or not isinstance(updates,dict) or not isinstance(delta,dict)
                or (set(updates)|set(delta))-SECTIONS or set(updates)&set(delta)):
            raise ValueError("invalid knowledge journal revision")
        # Validate all patches before changing any section. Copy only the
        # changed table container, never historical row payloads.
        changes=dict(updates)
        for section,patch in delta.items():
            old=state[section]
            if patch.get("kind")=="mapping" and isinstance(old,dict):
                added=patch.get("set");removed=patch.get("remove")
                if not isinstance(added,dict) or not isinstance(removed,list) or len(set(removed))!=len(removed) or not set(removed)<=old.keys() or set(removed)&added.keys():
                    raise ValueError("invalid knowledge mapping delta")
                current=dict(old)
                for key in removed:del current[key]
                current.update(added);changes[section]=current
            elif patch.get("kind")=="append" and isinstance(old,list) and patch.get("base_length")==len(old) and isinstance(patch.get("items"),list):
                changes[section]=old+patch["items"]
            else:raise ValueError("invalid knowledge delta")
        state.update(changes);state["revision"]=event["revision"]
        ids[event["patch_id"]]=event["fingerprint"]

    def _journal_stat(self):
        s=self.events.stat()
        return s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns

    def _remember_journal(self):
        self._journal_signature=self._journal_stat()
        self._journal_offset=self._journal_signature[2]

    def _consume(self,stream,state,ids):
        """Stream complete durable records; repair only a torn final line."""
        while True:
            offset=stream.tell();line=stream.readline()
            if not line:break
            if not line.endswith(b"\n"):
                stream.seek(offset);stream.truncate();stream.flush();os.fsync(stream.fileno())
                break
            self._apply_row(state,ids,json.loads(line))

    def _replay(self):
        # Full verification at startup/replacement; legacy complete-section
        # journals and new row-delta journals are both supported.
        with self.events.open("r+b") as stream:
            line=stream.readline()
            if not line or not line.endswith(b"\n"):raise ValueError("incomplete knowledge genesis")
            first=json.loads(line)
            if first.get("kind")!="genesis":raise ValueError("invalid knowledge genesis")
            state=first["state"]
            recorded_revision(state)
            if any(state.get(k)!=v for k,v in self.identity.items()) or not SECTIONS<=state.keys():
                raise ValueError("knowledge state scene/config/protocol changed; start a new run")
            ids={}
            self._consume(stream,state,ids)
        if self.path.exists():
            snapshot=json.loads(self.path.read_text(encoding="utf-8"))
            if (snapshot.get("run_id")!=state["run_id"] or snapshot.get("revision",-1)>state["revision"]
                    or (snapshot["revision"]==state["revision"] and snapshot!=state)):
                raise ValueError("knowledge snapshot/journal mismatch")
        return state,ids

    def _refresh_locked(self):
        """Caller holds the writer flock. Normal single-writer updates are O(1)
        with respect to journal length; another writer requires only its tail.
        """
        started=perf_counter()
        try:
            current=self._journal_stat()
            if current==self._journal_signature:return
            old=self._journal_signature
            if current[:2]==old[:2] and current[2]>self._journal_offset:
                # Work on shallow containers; _apply_row replaces changed
                # sections. A malformed tail cannot partially publish state.
                state=dict(self.state);ids=dict(self.ids)
                with self.events.open("r+b") as stream:
                    stream.seek(self._journal_offset)
                    self._consume(stream,state,ids)
                self.performance["tail_replays"]+=1
                self.performance["tail_events"]+=state["revision"]-self.state["revision"]
                self.state,self.ids=state,ids
            else:
                self.state,self.ids=self._replay()
                self.performance["full_replays"]+=1
            self._remember_journal()
        finally:self.performance["refresh_seconds"]+=perf_counter()-started

    def _checkpoint_locked(self,force=False):
        # Journal is the durable source of truth. Bound redundant full JSON
        # writes; explicit task/final checkpoints always publish latest state.
        revision=self.state["revision"]
        if not force and self.state["phase"]!="done" and revision-self._checkpoint_revision<16 and perf_counter()-self._checkpoint_time<30:return
        started=perf_counter()
        atomic_json(self.path,self.state)
        self._checkpoint_revision=revision;self._checkpoint_time=perf_counter()
        self.performance["checkpoints"]+=1
        self.performance["checkpoint_seconds"]+=perf_counter()-started

    def checkpoint(self):
        with self.lock.open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            self._refresh_locked()
            self._checkpoint_locked(force=True)
            atomic_json(self.root/"knowledge_state_performance.json",self.performance)
            return self.state["revision"]

    def _commit(self,patch_id,fingerprint,updates,source,operation,metadata=None,*,prepared=None):
        revision=self.state["revision"]+1
        replacements,delta=self._delta(self.state,updates) if prepared is None else prepared
        row={"kind":"update","patch_id":patch_id,"fingerprint":fingerprint,
             "source":source,"operation":operation,"base_revision":revision-1,
             "revision":revision,"updates":replacements,"created_at":utc()}
        if delta:row["delta"]=delta
        if metadata is not None:row["metadata"]=metadata
        old_phase=self.state["phase"]
        # Serialize once, before durable append. Keep only the changed rows
        # detached from caller-owned containers. Journal fsync precedes publish.
        payload=encoded(row)+"\n"
        started=perf_counter()
        with self.events.open("ab") as stream:
            data=payload.encode("utf-8");stream.write(data);stream.flush();os.fsync(stream.fileno())
        self.performance["journal_bytes_written"]+=len(data)
        self.performance["journal_seconds"]+=perf_counter()-started
        # Publish a new root so readers holding the prior revision do not
        # observe a partly updated map. Changed rows are copied, not history.
        state=dict(self.state)
        self._apply_row(state,self.ids,deepcopy(row))
        self.state=state
        self._remember_journal()
        self._checkpoint_locked()
        append_event(self.root/"patches.jsonl",{"patch_id":patch_id,"revision":revision,
                     "source":source,"operation":operation,"status":"accepted",
                     "sections":sorted(updates)})
        if old_phase!=self.state["phase"]:
            append_event(self.root/"phase_transitions.jsonl",{"revision":revision,
                         "from":old_phase,"to":self.state["phase"],"created_at":utc()})
        return revision

    def program_update(self,**updates):
        """Trusted program-only synchronization; no GPT response may call this."""
        if set(updates)-SECTIONS or ("phase" in updates and updates["phase"] not in PHASES):
            raise ValueError("invalid knowledge section or phase")
        with self.lock.open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            self._refresh_locked()
            changes={k:v for k,v in updates.items() if self.state[k]!=v}
            if self.state["phase"]=="done" and changes:raise ValueError("frozen run cannot change")
            if not changes:return self.state["revision"]
            return self._commit(uuid4().hex,digest(changes),changes,"program","sync")

    def apply_event(self, *, event_id, base_revision, source, operation, evidence_refs, reason, updates):
        """Trusted executor boundary. This is NOT an API for model JSON."""
        allowed={
            "capture_executor":{"tasks","coverage","observation_history","evidence_index"},
            "evidence_registry":{"evidence_index"},
            "semantic_validator":{"regions","entities","portals","approaches","geometry","knowledge_gaps","pending_reviews","evidence_index","phase","room_knowledge"},
            "mapping_controller":{"tool_history","budgets","phase","processing_manifest"},
            "joint_validator":{"area_bindings","semantic_cuts","joint_candidates","joint_decisions","working_regions","working_portals","working_relations","working_entity_assessments","knowledge_gaps","working_landmarks","room_knowledge","active_room","online_instances","tasks"},
            "perception_executor":{"online_instances","perception_results","joint_decisions","online_instance_history","knowledge_gaps","working_landmarks","room_knowledge"},
            "freeze_validator":{"frozen_map","phase"},
        }
        envelope={"event_id":event_id,"base_revision":base_revision,"source":source,
                  "operation":operation,"evidence_refs":evidence_refs,"reason":reason,"updates":updates}
        with self.lock.open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            self._refresh_locked()
            try:
                if not isinstance(event_id,str) or not event_id:raise ValueError("invalid event ID")
                fingerprint=digest(envelope)
                if event_id in self.ids:
                    if self.ids[event_id]!=fingerprint:raise ValueError("event ID conflict")
                    return self.state["revision"]
                if type(base_revision) is not int or base_revision!=self.state["revision"]:
                    raise ValueError("stale tool event")
                if source not in allowed or not isinstance(updates,dict) or not updates or set(updates)-allowed[source]:
                    raise ValueError("invalid tool authority")
                if not isinstance(operation,str) or not operation or not isinstance(reason,str) or not reason.strip():
                    raise ValueError("missing tool operation/reason")
                if not isinstance(evidence_refs,list) or any(not isinstance(v,str) or v not in self.state["evidence_index"] and v not in updates.get("evidence_index",{}) for v in evidence_refs):
                    raise ValueError("unknown tool evidence")
                if "phase" in updates and updates["phase"] not in PHASES:raise ValueError("invalid phase")
                if self.state["phase"]=="done":raise ValueError("frozen run cannot change")
                changes={k:v for k,v in updates.items() if self.state[k]!=v}
                # Retain accepted no-op events for idempotence and provenance.
                return self._commit(event_id,fingerprint,changes,source,operation,
                                    {"evidence_refs":evidence_refs,"reason":reason})
            except (ValueError,TypeError,KeyError) as error:
                append_event(self.root/"patches.jsonl",{"patch_id":event_id if isinstance(event_id,str) else None,
                             "revision":self.state["revision"],"status":"rejected","reason":str(error)})
                raise

    def apply_perception_delta(self,*,event_id,base_revision,operation,evidence_refs,reason,row_updates,results):
        """Executor-only row upserts and result appends; no full-table hash."""
        if not isinstance(row_updates,dict) or set(row_updates)-{"working_landmarks","room_knowledge","joint_decisions"}:
            raise ValueError("invalid perception delta authority")
        if not all(isinstance(v,dict) and all(isinstance(k,str) for k in v) for v in row_updates.values()) or not isinstance(results,list):
            raise ValueError("invalid perception delta payload")
        if not isinstance(event_id,str) or not event_id or not isinstance(operation,str) or not operation or not isinstance(reason,str) or not reason.strip():
            raise ValueError("invalid perception delta metadata")
        fingerprint=digest({"protocol":"perception_delta_v1","event_id":event_id,"base_revision":base_revision,
                            "operation":operation,"reason":reason,"evidence_refs":evidence_refs,
                            "row_updates":row_updates,"results":results})
        with self.lock.open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            self._refresh_locked()
            if event_id in self.ids:
                if self.ids[event_id]!=fingerprint:raise ValueError("event ID conflict")
                return self.state["revision"]
            if type(base_revision) is not int or base_revision!=self.state["revision"]:raise ValueError("stale tool event")
            if self.state["phase"]=="done":raise ValueError("frozen run cannot change")
            if not isinstance(evidence_refs,list) or any(not isinstance(r,str) or r not in self.state["evidence_index"] for r in evidence_refs):
                raise ValueError("unknown tool evidence")
            delta={k:{"kind":"mapping","set":{i:v for i,v in rows.items() if self.state[k].get(i)!=v},"remove":[]}
                   for k,rows in row_updates.items()}
            if results:delta["perception_results"]={"kind":"append","base_length":len(self.state["perception_results"]),"items":results}
            return self._commit(event_id,fingerprint,delta,"perception_executor",operation,
                                {"evidence_refs":evidence_refs,"reason":reason},prepared=({},delta))

    def apply_semantic_delta(self,*,event_id,base_revision,operation,evidence_refs,reason,updates):
        """Trusted joint validator: hash only actual changed rows and scalars."""
        allowed={"area_bindings","semantic_cuts","joint_candidates","joint_decisions","working_regions","working_portals",
                 "working_relations","working_entity_assessments","knowledge_gaps",
                 "working_landmarks","room_knowledge","active_room","online_instances","tasks"}
        if not isinstance(updates,dict) or not updates or set(updates)-allowed:
            raise ValueError("invalid semantic delta authority")
        if not isinstance(event_id,str) or not event_id or not isinstance(operation,str) or not operation or not isinstance(reason,str) or not reason.strip():
            raise ValueError("invalid semantic delta metadata")
        with self.lock.open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            self._refresh_locked()
            if event_id in self.ids:raise ValueError("event ID conflict")
            if type(base_revision) is not int or base_revision!=self.state["revision"]:raise ValueError("stale tool event")
            if self.state["phase"]=="done":raise ValueError("frozen run cannot change")
            if not isinstance(evidence_refs,list) or any(not isinstance(r,str) or r not in self.state["evidence_index"] for r in evidence_refs):
                raise ValueError("unknown tool evidence")
            replacements,delta=self._delta(self.state,updates)
            fingerprint=digest({"protocol":"semantic_delta_v1","event_id":event_id,"base_revision":base_revision,
                "operation":operation,"reason":reason,"evidence_refs":evidence_refs,"updates":replacements,"delta":delta})
            return self._commit(event_id,fingerprint,updates,"joint_validator",operation,
                {"evidence_refs":evidence_refs,"reason":reason},prepared=(replacements,delta))

    def snapshot(self):
        return deepcopy(self.state)

    def register_evidence(self,rows):
        if not isinstance(rows,dict) or any(not isinstance(row,dict) or row.get("ref")!=ref for ref,row in rows.items()):
            raise ValueError("invalid evidence registry")
        current={**self.state["evidence_index"],**rows}
        if current==self.state["evidence_index"]:return self.state["revision"]
        return self.apply_event(event_id=uuid4().hex,base_revision=self.state["revision"],
            source="evidence_registry",operation="register_evidence",evidence_refs=list(rows),
            reason="captured sensor or archived evidence",updates={"evidence_index":current})

    def apply_patch(self,patch):
        """Reject stale or fabricated GPT updates, with durable rejection audit."""
        with self.lock.open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            self._refresh_locked()
            try:
                required={"patch_id","base_revision","source","operation","target_id",
                          "evidence_refs","payload","reason","created_at"}
                if not isinstance(patch,dict) or set(patch)!=required:raise ValueError("invalid patch schema")
                pid=patch["patch_id"]; fingerprint=digest(patch)
                if not isinstance(pid,str) or not pid:raise ValueError("invalid patch ID")
                if pid in self.ids:
                    if self.ids[pid]!=fingerprint:raise ValueError("patch ID conflict")
                    return self.state["revision"]
                if type(patch["base_revision"]) is not int or patch["base_revision"]!=self.state["revision"]:
                    raise ValueError("stale patch revision")
                if self.state["phase"]=="done":raise ValueError("frozen run cannot change")
                if patch["source"]!="gpt_map_agent" or patch["operation"] not in OPERATIONS:
                    raise ValueError("forbidden source or operation")
                if not isinstance(patch["reason"],str) or not patch["reason"].strip():
                    raise ValueError("patch requires a reason")
                section,allowed=OPERATIONS[patch["operation"]]
                target=patch["target_id"];refs=patch["evidence_refs"];payload=patch["payload"]
                if not isinstance(target,str) or target not in self.state[section]:
                    raise ValueError("unknown target ID")
                if not isinstance(refs,list) or not refs or any(not isinstance(r,str) or r not in self.state["evidence_index"] for r in refs):
                    raise ValueError("unknown or missing evidence")
                if not isinstance(payload,dict) or not payload or set(payload)-allowed:
                    raise ValueError("forbidden payload field")
                for key,value in payload.items():
                    if key=="features":
                        if not isinstance(value,list) or len(value)>3 or any(not isinstance(x,str) for x in value):
                            raise ValueError("invalid features")
                    elif not isinstance(value,str):raise ValueError("invalid semantic value")
                if payload.get("status") not in {None,"confirmed","rejected","uncertain","unknown","resolved","blocked","pending","requested"}:
                    raise ValueError("invalid semantic status")
                if payload.get("photo_confirmation") not in {None,"confirmed","insufficient","unknown"}:
                    raise ValueError("invalid photo verdict")
                values=deepcopy(self.state[section])
                # Inferred proposals are separate from canonical tool-validated values.
                values[target]["agent_proposal"]={"payload":deepcopy(payload),"evidence_refs":refs,
                                                   "status":"inferred","reason":patch["reason"]}
                return self._commit(pid,fingerprint,{section:values},"gpt_map_agent",patch["operation"])
            except (ValueError,TypeError,KeyError) as error:
                append_event(self.root/"patches.jsonl",{"patch_id":patch.get("patch_id") if isinstance(patch,dict) else None,
                             "revision":self.state["revision"],"status":"rejected","reason":str(error)})
                raise

    def summarize(self):
        return {"run_id":self.state["run_id"],"revision":self.state["revision"],"phase":self.state["phase"],
                **{k:len(self.state[k]) for k in ("regions","entities","portals","approaches","knowledge_gaps","evidence_index")}}

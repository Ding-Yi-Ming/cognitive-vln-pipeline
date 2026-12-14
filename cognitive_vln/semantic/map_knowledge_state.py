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
from uuid import uuid4

PHASES={"explore_task","global_coverage","spatial_understanding",
        "entity_review","approach_generation","knowledge_audit","targeted_observation","freeze","done","blocked"}
SECTIONS={"phase","coverage","regions","entities","portals","approaches",
          "knowledge_gaps","pending_reviews","evidence_index","budgets","last_update",
          "geometry","tasks","tool_history","observation_history","frozen_map","joint_candidates","joint_decisions","online_instances","perception_results","working_regions","working_portals","working_relations","working_entity_assessments","online_instance_history","working_landmarks","processing_manifest","room_knowledge","active_room"}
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
                initial={**self.identity,"run_id":uuid4().hex,"revision":0,
                         "phase":"explore_task","coverage":{},"regions":{},"entities":{},
                         "portals":{},"approaches":{},"knowledge_gaps":{},"pending_reviews":[],
                         "evidence_index":{},"budgets":{},"last_update":{},
                         "geometry":{},"tasks":{},"tool_history":[],"observation_history":[],
                         "frozen_map":None,"joint_candidates":{},"joint_decisions":{},"online_instances":{},"perception_results":[],"working_regions":{},"working_portals":{},"working_relations":{},"working_entity_assessments":{},"online_instance_history":{},"working_landmarks":{},"processing_manifest":{},"room_knowledge":{},"active_room":None}
                append_event(self.events,{"kind":"genesis","state":initial})
            self.state,self.ids=self._replay()
            atomic_json(self.path,self.state)

    def _replay(self):
        # A crash can leave an incomplete final line. The snapshot is only
        # published after a durable journal append; never discard a committed event.
        raw=self.events.read_bytes()
        if not raw.endswith(b"\n"):
            end=raw.rfind(b"\n")+1
            if not end:raise ValueError("incomplete knowledge genesis")
            with self.events.open("r+b") as stream:
                stream.truncate(end);stream.flush();os.fsync(stream.fileno())
            raw=raw[:end]
        lines=raw.splitlines()
        if not lines:raise ValueError("empty knowledge journal")
        first=json.loads(lines[0])
        if first.get("kind")!="genesis":raise ValueError("invalid knowledge genesis")
        state=first["state"]
        if state.get("state_schema_version") not in {6,7} or any(state.get(k)!=v for k,v in self.identity.items() if k!="state_schema_version"):
            raise ValueError("knowledge state scene/config/protocol changed")
        ids={}
        for line in lines[1:]:
            event=json.loads(line)
            if (event.get("kind")!="update" or event["base_revision"]!=state["revision"]
                    or event["revision"]!=state["revision"]+1 or event["patch_id"] in ids
                    or set(event["updates"])-SECTIONS):
                raise ValueError("invalid knowledge journal revision")
            state.update(event["updates"]);state["revision"]=event["revision"]
            ids[event["patch_id"]]=event["fingerprint"]
        def migrate(row):
            if row.get("state_schema_version")==6:
                row={**row,"state_schema_version":7,"working_landmarks":row.get("working_landmarks",{}),"processing_manifest":row.get("processing_manifest",{})}
            return {**row,"room_knowledge":row.get("room_knowledge",{}),"active_room":row.get("active_room")}
        state=migrate(state)
        if self.path.exists():
            snapshot=migrate(json.loads(self.path.read_text(encoding="utf-8")))
            if (snapshot.get("run_id")!=state["run_id"] or snapshot.get("revision",-1)>state["revision"]
                    or (snapshot["revision"]==state["revision"] and snapshot!=state)):
                raise ValueError("knowledge snapshot/journal mismatch")
        return state,ids

    def _commit(self,patch_id,fingerprint,updates,source,operation,metadata=None):
        revision=self.state["revision"]+1
        row={"kind":"update","patch_id":patch_id,"fingerprint":fingerprint,
             "source":source,"operation":operation,"base_revision":revision-1,
             "revision":revision,"updates":updates,"created_at":utc()}
        if metadata is not None:row["metadata"]=metadata
        old_phase=self.state["phase"]
        # Validate JSON before making any durable mutation.
        encoded(row)
        append_event(self.events,row)
        self.state.update(deepcopy(updates));self.state["revision"]=revision
        self.ids[patch_id]=fingerprint
        atomic_json(self.path,self.state)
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
            self.state,self.ids=self._replay()
            changes={k:v for k,v in updates.items() if self.state[k]!=v}
            if self.state["phase"]=="done" and changes:raise ValueError("frozen run cannot change")
            if not changes:return self.state["revision"]
            return self._commit(uuid4().hex,digest(changes),changes,"program","sync")

    def apply_event(self, *, event_id, base_revision, source, operation, evidence_refs, reason, updates):
        """Trusted executor boundary. This is NOT an API for model JSON."""
        allowed={
            "capture_executor":{"tasks","coverage","observation_history","evidence_index"},
            "evidence_registry":{"evidence_index"},
            "semantic_validator":{"regions","entities","portals","approaches","geometry","knowledge_gaps","pending_reviews","evidence_index","phase"},
            "mapping_controller":{"tool_history","budgets","phase","processing_manifest"},
            "joint_validator":{"joint_candidates","joint_decisions","working_regions","working_portals","working_relations","working_entity_assessments","knowledge_gaps","working_landmarks","room_knowledge","active_room"},
            "perception_executor":{"online_instances","perception_results","joint_decisions","online_instance_history","knowledge_gaps","working_landmarks","room_knowledge"},
            "freeze_validator":{"frozen_map","phase"},
        }
        envelope={"event_id":event_id,"base_revision":base_revision,"source":source,
                  "operation":operation,"evidence_refs":evidence_refs,"reason":reason,"updates":updates}
        with self.lock.open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            self.state,self.ids=self._replay()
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
            self.state,self.ids=self._replay()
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

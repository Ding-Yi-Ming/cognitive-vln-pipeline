"""Run-scoped SQLite evidence, detection, review and fusion ledger.

Successful empty detections are terminal. Raw model outputs and raw-mask
records commit in the same transaction as category coverage. Fusion can fail
independently: replay reads raw detections, never a provisional cluster.
"""
from contextlib import contextmanager
from pathlib import Path
from time import time,perf_counter
from hashlib import sha256
import sqlite3,json,fcntl
from ..semantic.raw_mask_store import encode,identity,raw_records,validate_raw_record

DONE={"completed","completed_empty"}
PROTOCOL="processing_ledger_v6"

def file_hash(path):
    h=sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1048576),b""):h.update(block)
    return h.hexdigest()

def evidence_id(ref,source="measured_capture"):
    return identity([PROTOCOL,source,ref])

def sensor_record(source,rgb_path,depth_path,rgb_sha256,depth_sha256,camera):
    return {"source":source or "measured_capture","rgb_path":rgb_path,"depth_path":depth_path,
            "rgb_sha256":rgb_sha256,"depth_sha256":depth_sha256,"camera":{k:camera[k] for k in ("position","rotation_xyzw","fx","fy","cx","cy","width","height")}}

def detector_identity(meta,parameters):
    # Every preprocessing/model parameter except the prompt list is part of
    # compatibility; changing any of these creates a new detection namespace.
    return identity([PROTOCOL,meta,{k:v for k,v in parameters.items() if k not in {"image","classes"}}])

def snapshot_processing_ledger(source_root,target_root):
    """Copy a consistent SQLite snapshot, including WAL data, without editing capture."""
    source=Path(source_root).resolve()/"processing.sqlite3"
    target=Path(target_root).resolve()/"processing.sqlite3"
    if source==target or not source.is_file() or target.exists():return False
    target.parent.mkdir(parents=True,exist_ok=True)
    temporary=target.with_suffix(".sqlite3.import")
    if temporary.exists():temporary.unlink()
    try:
        src=sqlite3.connect(source.as_uri()+"?mode=ro",uri=True,timeout=60)
        dst=sqlite3.connect(temporary,timeout=60)
        try:src.backup(dst)
        finally:
            dst.close()
            src.close()
        temporary.replace(target)
    finally:
        if temporary.exists():temporary.unlink()
    return True


class ProcessingLedger:
    def __init__(self,root):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
        self.path=self.root/"processing.sqlite3"
        with self.connect() as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS evidence(id TEXT PRIMARY KEY, ref TEXT NOT NULL, record TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS artifacts(id TEXT PRIMARY KEY, evidence TEXT NOT NULL, sha TEXT NOT NULL, path TEXT NOT NULL, record TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS detection(id TEXT PRIMARY KEY, evidence TEXT NOT NULL, artifact TEXT NOT NULL, detector TEXT NOT NULL, category TEXT NOT NULL, status TEXT NOT NULL, batch TEXT, attempts INTEGER NOT NULL DEFAULT 0, error TEXT, updated REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS batches(id TEXT PRIMARY KEY, evidence TEXT NOT NULL, artifact TEXT NOT NULL, detector TEXT NOT NULL, categories TEXT NOT NULL, source TEXT NOT NULL, response TEXT NOT NULL, seconds REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS online_photo_tasks(id TEXT PRIMARY KEY, evidence TEXT NOT NULL, artifact TEXT NOT NULL, detector TEXT NOT NULL, category TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS online_photo_evidence ON online_photo_tasks(evidence);
            CREATE INDEX IF NOT EXISTS online_photo_replay_group ON online_photo_tasks(evidence,artifact,detector);
            CREATE TABLE IF NOT EXISTS photo_task_migrations(event_seq INTEGER PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS masks(id TEXT PRIMARY KEY, batch TEXT NOT NULL, record TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS batches_replay_group ON batches(evidence,artifact,detector);
            CREATE INDEX IF NOT EXISTS masks_by_batch ON masks(batch);
            CREATE TABLE IF NOT EXISTS reviews(id TEXT PRIMARY KEY, status TEXT NOT NULL, record TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS cognition(id TEXT PRIMARY KEY, status TEXT NOT NULL, record TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS fusion(id TEXT PRIMARY KEY, status TEXT NOT NULL, record TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, record TEXT NOT NULL);
            """)
            # Migrate historical online requests without inventing completion.
            # Old start events lack artifact/model IDs; only unambiguous matches
            # may be recovered. An ambiguous legacy run requires explicit repair.
            for row in db.execute("SELECT seq,record FROM events WHERE kind='detection_started' AND seq NOT IN (SELECT event_seq FROM photo_task_migrations)").fetchall():
                event=json.loads(row["record"])
                if event.get("source")!="online" or event.get("photo_tasks_v1"):continue
                for category in event["categories"]:
                    matches=db.execute("SELECT id,evidence,artifact,detector,category FROM detection WHERE evidence=? AND category=?",
                                       (event["evidence"],category)).fetchall()
                    if len(matches)!=1:
                        raise ValueError("ambiguous historical online detection; use a fresh capture ledger")
                    db.execute("INSERT OR IGNORE INTO online_photo_tasks VALUES(?,?,?,?,?)",tuple(matches[0]))
                db.execute("INSERT OR IGNORE INTO photo_task_migrations VALUES(?)",(row["seq"],))
    @contextmanager
    def connect(self):
        db=sqlite3.connect(self.path,timeout=60)
        db.row_factory=sqlite3.Row
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=FULL")
            with db:yield db
        finally:db.close()
    @contextmanager
    def lock(self):
        with (self.root/"processing.lock").open("a") as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            yield
    def event(self,db,kind,record):
        db.execute("INSERT INTO events(kind,record) VALUES(?,?)",(kind,encode(record)))
    def register(self,ref,record,image,*,stage=None):
        """Logical capture identity is separate from detector RGB bytes."""
        source=record.get("source") or "measured_capture"
        eid=evidence_id(ref,source)
        sha=file_hash(image)
        aid=identity([eid,sha])
        payload={**record,"ref":ref,"evidence_id":eid}
        with self.connect() as db:
            existing=db.execute("SELECT record FROM evidence WHERE id=?",(eid,)).fetchone()
            if existing and json.loads(existing["record"])!=payload:
                raise ValueError("immutable detection evidence changed: "+ref)
            db.execute("INSERT OR IGNORE INTO evidence VALUES(?,?,?)",(eid,ref,encode(payload)))
            db.execute("INSERT OR IGNORE INTO artifacts VALUES(?,?,?,?,?)",(aid,eid,sha,str(Path(image).resolve()),encode({"derived_artifact_of":eid,"sha256":sha})))
            if stage=="online":self.event(db,"online_evidence_requested",{"evidence":eid,"ref":ref})
        return eid,aid
    def online_evidence_refs(self):
        with self.connect() as db:
            return {json.loads(row["record"])["ref"] for row in db.execute("SELECT record FROM events WHERE kind='online_evidence_requested'")}
    def online_requested_categories(self,eid):
        with self.connect() as db:
            categories=set()
            for row in db.execute("SELECT record FROM events WHERE kind='detection_started'"):
                event=json.loads(row["record"])
                if event.get("evidence")==eid and event.get("source")=="online":categories.update(event.get("categories",[]))
            return sorted(categories)
    def photo_requests(self,eid):
        """Durable actual online requests, including empty and failed tasks."""
        with self.connect() as db:
            return [dict(r) for r in db.execute(
                "SELECT t.*,COALESCE(d.status,'pending') AS status FROM online_photo_tasks t LEFT JOIN detection d ON d.id=t.id WHERE t.evidence=? ORDER BY t.rowid",(eid,))]
    def photo_status(self,eid):
        # A transactional projection of persistent requested tasks. A completed
        # photo becomes visible atomically with its final batch/masks commit.
        rows=self.photo_requests(eid)
        if not rows:return "not_processed"
        statuses={r["status"] for r in rows}
        if statuses<=DONE:return "online_completed"
        if statuses & {"running","pending"}:return "online_processing"
        if statuses & DONE:return "online_partial"
        return "online_failed"
    def offline_categories(self,eid,aid,did,full_categories):
        """Photo lock precedes category scheduling; recover only original tasks."""
        rows=self.photo_requests(eid)
        if not rows:return list(dict.fromkeys(full_categories))
        if all(r["status"] in DONE for r in rows):return []
        if any((r["artifact"],r["detector"])!=(aid,did) for r in rows):
            raise ValueError("incompatible online recovery artifact/model; refusing duplicate SAM")
        return [r["category"] for r in rows if r["status"] not in DONE]
    def evidence_records(self):
        with self.connect() as db:return [json.loads(r["record"]) for r in db.execute("SELECT record FROM evidence ORDER BY rowid")]
    def replay_inputs(self,source=None):
        """Each committed observation/artifact/model group, ordered by first detection."""
        with self.connect() as db:
            sql="SELECT b.evidence,b.artifact,b.detector,e.record,a.path,a.sha,MIN(b.rowid) AS first,MAX(b.rowid) AS last,COUNT(*) AS batch_count,GROUP_CONCAT(b.id) AS batch_ids FROM batches b JOIN evidence e ON b.evidence=e.id JOIN artifacts a ON b.artifact=a.id"
            args=()
            if source=="online":
                sql+=" WHERE b.source='online' OR EXISTS(SELECT 1 FROM online_photo_tasks t WHERE t.evidence=b.evidence AND t.artifact=b.artifact AND t.detector=b.detector)"
            elif source is not None:sql+=" WHERE b.source=?";args=(source,)
            sql+=" GROUP BY b.evidence,b.artifact,b.detector ORDER BY first"
            return [{**dict(row),"record":json.loads(row["record"])} for row in db.execute(sql,args)]
    def unreplayed_inputs(self,admitted,source=None):
        """Return durable native detector groups not yet admitted by the global pass."""
        return [row for row in self.replay_inputs(source)
                if (row["evidence"],row["artifact"],row["detector"]) not in admitted]
    def successful_artifacts(self,eid,detector):
        with self.connect() as db:
            return [dict(r) for r in db.execute("SELECT DISTINCT a.* FROM artifacts a JOIN detection d ON a.id=d.artifact WHERE d.evidence=? AND d.detector=? AND d.status IN ('completed','completed_empty') ORDER BY a.rowid",(eid,detector))]
    def _task_id(self,eid,aid,did,category):
        return identity([eid,aid,did,category])
    def status(self,eid,aid,did,category):
        with self.connect() as db:
            row=db.execute("SELECT * FROM detection WHERE id=?",(self._task_id(eid,aid,did,category),)).fetchone()
            return dict(row) if row else {"status":"pending","attempts":0}
    def statuses(self,eid,aid,did,categories):
        """Read category statuses in one connection and bounded SQL batches."""
        categories=list(dict.fromkeys(categories))
        if not categories:return {}
        ids={self._task_id(eid,aid,did,c):c for c in categories}
        result={c:{"status":"pending","attempts":0} for c in categories}
        keys=list(ids)
        with self.connect() as db:
            for offset in range(0,len(keys),900):
                chunk=keys[offset:offset+900]
                sql="SELECT * FROM detection WHERE id IN ("+",".join("?" for _ in chunk)+")"
                for row in db.execute(sql,chunk):
                    result[ids[row["id"]]]=dict(row)
        return result
    def missing(self,eid,aid,did,categories):
        return [c for c,row in self.statuses(eid,aid,did,categories).items() if row["status"] not in DONE]
    def responses(self,eid,aid,did):
        with self.connect() as db:
            return [json.loads(r["response"]) for r in db.execute("SELECT response FROM batches WHERE evidence=? AND artifact=? AND detector=? ORDER BY rowid",(eid,aid,did))]
    def raw_masks(self):
        with self.connect() as db:
            return [json.loads(r["record"]) for r in db.execute("SELECT record FROM masks ORDER BY rowid")]
    def detect(self,eid,aid,did,categories,source,invoke):
        """invoke(missing_classes) must return a successful native SAM response."""
        with self.lock():
            categories=list(dict.fromkeys(categories))
            if source=="offline" and self.photo_requests(eid):
                if self.photo_status(eid)=="online_completed":
                    return [],self.responses(eid,aid,did)
                raise ValueError("incomplete online photo requires explicit recovery")
            if source=="online":
                with self.connect() as db:
                    for c in categories:
                        db.execute("INSERT OR IGNORE INTO online_photo_tasks VALUES(?,?,?,?,?)",
                                   (self._task_id(eid,aid,did,c),eid,aid,did,c))
            missing=self.missing(eid,aid,did,categories)
            if not missing:return [],self.responses(eid,aid,did)
            now=time()
            with self.connect() as db:
                for c in missing:
                    tid=self._task_id(eid,aid,did,c)
                    db.execute("INSERT INTO detection VALUES(?,?,?,?,?,'running',NULL,1,NULL,?) ON CONFLICT(id) DO UPDATE SET status='running',attempts=attempts+1,error=NULL,updated=excluded.updated",(tid,eid,aid,did,c,now))
                self.event(db,"detection_started",{"evidence":eid,"categories":missing,"source":source,"photo_tasks_v1":True})
            started=perf_counter()
            try:
                response=invoke(missing)
                if not isinstance(response,dict) or not isinstance(response.get("detections"),list) or response.get("error") or response.get("status") in {"failed","partial","error"}:
                    raise ValueError("incomplete detector response")
                from math import isfinite
                for field in ("detections","max_detections_excluded","same_mask_suppressed"):
                    rows=response.get(field,[])
                    if not isinstance(rows,list):raise ValueError("invalid detector mask collection")
                    for row in rows:
                        if not isinstance(row,dict) or not isinstance(row.get("proposal_hint",row.get("category")),str):
                            raise ValueError("invalid detector category record")
                        polygon=row.get("polygon")
                        if not isinstance(polygon,list) or len(polygon)<3 or any(
                                not isinstance(p,list) or len(p)!=2 or any(
                                    not isinstance(v,(float,int)) or not isfinite(v) or not 0<=v<=1 for v in p) for p in polygon):
                            raise ValueError("invalid normalized detector mask")
                # Include suppressed candidates in coverage accounting; the
                # raw detector result remains immutable even after rejection.
                batch_id=identity([eid,aid,did,missing,response])
                records=raw_records(eid,aid,did,batch_id,response,source)
                present={x["category"] for x in records}
                for row in records:
                    for field in ("proposal_alternatives","alternative_categories"):
                        present.update(a.get("category") for a in row["mask"].get(field,[]) if isinstance(a,dict))
                failed=set(response.get("failed_categories",[]))
                if failed-set(missing):raise ValueError("detector reported failure outside requested categories")
                for row in records:
                    row["detection_task_id"]=self._task_id(eid,aid,did,row["category"])
                with self.connect() as db:
                    db.execute("INSERT OR IGNORE INTO batches VALUES(?,?,?,?,?,?,?,?)",(batch_id,eid,aid,did,encode(missing),source,encode(response),perf_counter()-started))
                    for row in records:
                        db.execute("INSERT OR IGNORE INTO masks VALUES(?,?,?)",(row["raw_mask_id"],batch_id,encode(row)))
                    for c in missing:
                        status="failed" if c in failed else "completed" if c in present else "completed_empty"
                        db.execute("UPDATE detection SET status=?,batch=?,updated=? WHERE id=?",(status,batch_id,time(),self._task_id(eid,aid,did,c)))
                    self.event(db,"detection_committed",{"batch":batch_id,"source":source,"categories":missing,"mask_count":len(records)})
            except Exception as error:
                with self.connect() as db:
                    for c in missing:
                        db.execute("UPDATE detection SET status='failed',error=?,updated=? WHERE id=?",(str(error)[:500],time(),self._task_id(eid,aid,did,c)))
                    self.event(db,"detection_failed",{"evidence":eid,"categories":missing,"source":source,"error":str(error)[:500]})
                raise
            if failed:raise RuntimeError("detector returned failed categories: "+str(sorted(failed)))
            return missing,self.responses(eid,aid,did)
    def record_stage(self,table,key,status,record):
        if table not in {"reviews","cognition","fusion"}:raise ValueError("unknown stage")
        with self.connect() as db:
            db.execute(f"INSERT INTO {table} VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET status=excluded.status,record=excluded.record",(key,status,encode(record)))
            self.event(db,table,{"id":key,"status":status,**record})
    def stage(self,table,key):
        if table not in {"reviews","cognition","fusion"}:raise ValueError("unknown stage")
        with self.connect() as db:
            r=db.execute(f"SELECT * FROM {table} WHERE id=?",(key,)).fetchone()
            return {"status":r["status"],**json.loads(r["record"])} if r else None
    def verify(self):
        """Validate relational integrity and hash the immutable input records."""
        with self.connect() as db:
            if db.execute("PRAGMA integrity_check").fetchone()[0]!="ok":raise ValueError("processing ledger integrity check failed")
            broken=db.execute("SELECT COUNT(*) FROM detection d LEFT JOIN batches b ON d.batch=b.id WHERE d.status IN ('completed','completed_empty') AND (b.id IS NULL OR b.evidence!=d.evidence OR b.artifact!=d.artifact OR b.detector!=d.detector)").fetchone()[0]
            if broken:raise ValueError("completed detection has missing or inconsistent batch")
            for row in db.execute("SELECT t.*,a.evidence AS artifact_evidence,e.id AS registered_evidence FROM online_photo_tasks t LEFT JOIN artifacts a ON a.id=t.artifact LEFT JOIN evidence e ON e.id=t.evidence"):
                if (row["registered_evidence"]!=row["evidence"] or row["artifact_evidence"]!=row["evidence"]
                        or row["id"]!=self._task_id(row["evidence"],row["artifact"],row["detector"],row["category"])):
                    raise ValueError("online photo task provenance mismatch")
            orphan=db.execute("SELECT COUNT(*) FROM masks m LEFT JOIN batches b ON m.batch=b.id WHERE b.id IS NULL").fetchone()[0]
            if orphan:raise ValueError("orphan raw mask")
            for row in db.execute("SELECT m.id,m.batch,m.record,b.evidence,b.artifact,b.detector FROM masks m JOIN batches b ON m.batch=b.id"):
                raw=json.loads(row["record"])
                if (validate_raw_record(raw)!=row["id"] or raw["detection_batch_id"]!=row["batch"]
                        or raw["evidence_id"]!=row["evidence"] or raw["artifact_id"]!=row["artifact"]
                        or raw["detector_fingerprint"]!=row["detector"]):
                    raise ValueError("raw mask provenance mismatch")
            return {t:identity([tuple(row) for row in db.execute(f"SELECT * FROM {t} ORDER BY id")]) for t in ("evidence","artifacts","detection","batches","masks","online_photo_tasks","reviews","cognition","fusion")}
    def detection_manifest(self):
        with self.connect() as db:
            return identity([tuple(r) for r in db.execute("SELECT id,status,batch FROM detection ORDER BY id")])

    def online_categories_by_evidence(self):
        result={}
        with self.connect() as db:
            for row in db.execute("SELECT evidence,category FROM online_photo_tasks ORDER BY rowid"):
                result.setdefault(row["evidence"],[]).append(row["category"])
        return result

    def summary(self):
        with self.connect() as db:
            counts={t:db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("evidence","artifacts","batches","masks","reviews","cognition","fusion")}
            photos=[r[0] for r in db.execute("SELECT DISTINCT evidence FROM online_photo_tasks")]
            counts["photo_status"]={}
            for eid in photos:
                status=self.photo_status(eid)
                counts["photo_status"][status]=counts["photo_status"].get(status,0)+1
            counts["detection_status"]={r[0]:r[1] for r in db.execute("SELECT status,COUNT(*) FROM detection GROUP BY status")}
            counts["detection_seconds"]=db.execute("SELECT COALESCE(SUM(seconds),0) FROM batches").fetchone()[0]
            counts["by_source"]={r[0]:r[1] for r in db.execute("SELECT source,COUNT(*) FROM batches GROUP BY source")}
            counts["manifest_sha256"]=identity([tuple(r) for r in db.execute("SELECT id,status,batch FROM detection ORDER BY id")])
            return counts

def combine_responses(responses,*,eid=None,aid=None,did=None):
    """Replay native masks once per observation, retaining model hint semantics."""
    result={"detections":[],"max_detections_excluded":[],"same_mask_suppressed":[]}
    seen=set()
    for response in responses:
        for flag in ("class_agnostic","hybrid_protocol"):
            if flag in response:
                if flag in result and result[flag]!=response[flag]:raise ValueError("incompatible detector responses")
                result[flag]=response[flag]
        for field in ("detections","max_detections_excluded","same_mask_suppressed"):
            for row in response.get(field,[]):
                if row.get("proposal_hint",row.get("category")) in response.get("failed_categories",[]):continue
                key=identity([field=="same_mask_suppressed",row.get("proposal_hint",row.get("category")),row.get("polygon")])
                if key not in seen:
                    if eid is not None and row.get("polygon"):
                        row={**row,"raw_mask_id":identity([eid,aid,did,row.get("proposal_hint",row.get("category")),row["polygon"]])}
                    result[field].append(row);seen.add(key)
        for field in ("raw_proposal_count","invalid_masks","low_confidence_excluded"):
            result[field]=result.get(field,0)+response.get(field,0)
    return result

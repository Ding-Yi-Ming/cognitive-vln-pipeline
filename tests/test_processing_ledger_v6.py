from cognitive_vln.mapping.processing_ledger import ProcessingLedger,detector_identity,combine_responses
import pytest

def setup(tmp_path):
    ledger=ProcessingLedger(tmp_path)
    p=tmp_path/"rgb.jpg";p.write_bytes(b"rgb")
    eid,aid=ledger.register("f1:front",{"source":"measured_capture","depth_sha256":"depth"},p)
    did=detector_identity({"weights_sha256":"weights"},{"imgsz":1008})
    return ledger,eid,aid,did

def test_category_completion_empty_retry_and_extended(tmp_path):
    l,e,a,d=setup(tmp_path);calls=[]
    def infer(c):
        calls.append(c)
        return {"detections":[{"category":"sofa","polygon":[[0,0],[1,0],[1,1]]}] if "sofa" in c else []}
    l.detect(e,a,d,["sofa","bed"],"online",infer)
    assert l.status(e,a,d,"bed")["status"]=="completed_empty"
    l.detect(e,a,d,["sofa","bed","chair"],"offline",infer)
    l.detect(e,a,d,["sofa","bed","chair","lamp"],"online",infer)
    assert calls==[["sofa","bed"],["chair"],["lamp"]]
    assert len(l.raw_masks())==1
    with pytest.raises(RuntimeError):
        l.detect(e,a,d,["table"],"online",lambda c:(_ for _ in ()).throw(RuntimeError("GPU")))
    assert l.status(e,a,d,"table")["status"]=="failed"
    l.detect(e,a,d,["table"],"offline",infer)
    assert l.status(e,a,d,"table")["attempts"]==2

def test_raw_survives_failed_fusion_and_reopen(tmp_path):
    l,e,a,d=setup(tmp_path)
    row={"category":"sofa","polygon":[[0,0],[1,0],[1,1]]}
    l.detect(e,a,d,["sofa"],"online",lambda c:{"detections":[row]})
    l.record_stage("fusion","online","failed_retryable",{"error":"injected"})
    l=ProcessingLedger(tmp_path)
    missing,responses=l.detect(e,a,d,["sofa"],"offline",lambda c:pytest.fail("must not infer"))
    assert not missing and combine_responses(responses)["detections"]==[row]
    assert l.raw_masks()[0]["mask"]==row

def test_artifact_is_not_new_evidence(tmp_path):
    l,e,a,d=setup(tmp_path)
    p=tmp_path/"rerender.jpg";p.write_bytes(b"new pixels")
    e2,a2=l.register("f1:front",{"source":"measured_capture","depth_sha256":"depth"},p)
    assert e==e2 and a!=a2
    assert l.missing(e2,a2,d,["sofa"])==["sofa"]

def test_unreplayed_raw_groups_and_integrity(tmp_path):
    l,e,a,d=setup(tmp_path)
    l.detect(e,a,d,["sofa"],"online",lambda c:{"detections":[{"category":"sofa","polygon":[[0,0],[1,0],[1,1]]}]})
    assert len(l.unreplayed_inputs(set(),"online"))==1
    assert not l.unreplayed_inputs({(e,a,d)},"online")
    assert "masks" in l.verify()
    import json
    import pytest
    with l.connect() as db:
        row=db.execute("SELECT id,record FROM masks").fetchone()
        raw=json.loads(row["record"]);raw["category"]="chair"
        db.execute("UPDATE masks SET record=? WHERE id=?",(json.dumps(raw),row["id"]))
    with pytest.raises(ValueError):l.verify()

from cognitive_vln.mapping.processing_ledger import ProcessingLedger
from cognitive_vln.semantic.landmark_mapping import full_offline_prompts
from cognitive_vln.mapping.object_vocabulary import BASE_OBJECTS
import pytest

def setup(tmp_path):
    ledger=ProcessingLedger(tmp_path)
    image=tmp_path/"rgb.jpg";image.write_bytes(b"raw rgb")
    e,a=ledger.register("f:front",{"source":"measured_capture","depth_sha256":"depth"},image)
    return ledger,e,a,"detector"

def empty(categories):
    return {"detections":[]}

def test_online_empty_locks_whole_photo_and_survives_restart(tmp_path):
    l,e,a,d=setup(tmp_path)
    assert l.photo_status(e)=="not_processed"
    assert set(BASE_OBJECTS)<=set(full_offline_prompts())
    assert len(BASE_OBJECTS)==240
    l.detect(e,a,d,["sofa"],"online",empty)
    l=ProcessingLedger(tmp_path)
    assert l.photo_status(e)=="online_completed"
    assert l.offline_categories(e,a,"different-model",full_offline_prompts())==[]
    assert l.status(e,a,d,"chair")["status"]=="pending"

def test_partial_recovery_only_failed_categories(tmp_path):
    l,e,a,d=setup(tmp_path)
    l.detect(e,a,d,["sofa"],"online",empty)
    with pytest.raises(RuntimeError):
        l.detect(e,a,d,["chair"],"online",lambda _: {"detections":[],"failed_categories":["chair"]})
    assert l.photo_status(e)=="online_partial"
    assert l.offline_categories(e,a,d,full_offline_prompts())==["chair"]
    with pytest.raises(ValueError):
        l.offline_categories(e,a,"different-model",full_offline_prompts())
    l.detect(e,a,d,["chair"],"online",empty)
    assert l.photo_status(e)=="online_completed"
    assert l.status(e,a,d,"sofa")["attempts"]==1

def test_failed_and_unprocessed_are_not_complete(tmp_path):
    l,e,a,d=setup(tmp_path)
    assert l.offline_categories(e,a,d,full_offline_prompts())==full_offline_prompts()
    with pytest.raises(RuntimeError):
        l.detect(e,a,d,["sofa"],"online",lambda _: (_ for _ in ()).throw(RuntimeError("worker")))
    assert l.photo_status(e)=="online_failed"
    assert l.offline_categories(e,a,d,full_offline_prompts())==["sofa"]

def test_ledger_enforces_photo_skip_and_explicit_recovery(tmp_path):
    l,e,a,d=setup(tmp_path)
    l.detect(e,a,d,["sofa"],"online",empty)
    assert l.detect(e,a,d,["chair"],"offline",lambda _:pytest.fail("must not invoke"))[0]==[]
    with pytest.raises(RuntimeError):
        l.detect(e,a,d,["chair"],"online",lambda _:(_ for _ in ()).throw(RuntimeError("failure")))
    with pytest.raises(ValueError,match="explicit recovery"):
        l.detect(e,a,d,["chair"],"offline",lambda _:pytest.fail("must not invoke"))
    assert l.offline_categories(e,a,d,full_offline_prompts())==["chair"]

def test_rebuild_snapshot_keeps_photo_lock(tmp_path):
    from cognitive_vln.mapping.processing_ledger import snapshot_processing_ledger
    l,e,a,d=setup(tmp_path/"source")
    l.detect(e,a,d,["sofa"],"online",empty)
    assert snapshot_processing_ledger(l.root,tmp_path/"rebuilt")
    copy=ProcessingLedger(tmp_path/"rebuilt")
    assert copy.photo_status(e)=="online_completed"
    assert copy.offline_categories(e,a,d,full_offline_prompts())==[]
    assert not snapshot_processing_ledger(l.root,copy.root)

def test_malformed_mask_does_not_lock_photo(tmp_path):
    l,e,a,d=setup(tmp_path)
    with pytest.raises(ValueError,match="invalid normalized"):
        l.detect(e,a,d,["sofa"],"online",lambda _:{"detections":[{"category":"sofa","polygon":[]}]})
    assert l.photo_status(e)=="online_failed"
    assert not l.raw_masks()

"""Equivalence checks for task-time lookup optimizations."""
from contextlib import contextmanager
from copy import deepcopy
import random

from cognitive_vln.mapping.processing_ledger import ProcessingLedger
from cognitive_vln.mapping.decision_scope import rebuild_room_memberships
from cognitive_vln.mapping.room_exploration import update_landmark_detection
from cognitive_vln.semantic.online_identity import (
    _identity_indexes, _lineage_match, _point_matches,
)

def test_identity_indexes_match_reference_search():
    rng=random.Random(173)
    poly=[[0.,0.],[1.,0.],[1.,1.],[0.,1.]]
    rows={}
    for i in range(200):
        refs=rng.sample(range(30),3)
        rows[str(i)]={"signature":str(i),"mask_observation_keys":[str(rng.randrange(100)),str(i+100)],
            "mask_evidence":{str(ref):[{"polygon":poly,"hints":["chair" if i%2 else "sofa"]}] for ref in refs}}
    refs,keys=_identity_indexes(rows)
    evidence={"alias":{"canonical_ref":"2"}}
    for i in range(200):
        row=rows[str(i)]
        for landmark in (
            {"matched_entity_id":str(i),"matched_entity_signature":str(i),"matched_entity_mask_keys":row["mask_observation_keys"]},
            {"matched_entity_id":"stale","matched_entity_signature":"old","matched_entity_mask_keys":row["mask_observation_keys"]},
            {"matched_entity_mask_keys":[str(i%100)]},
            {"matched_entity_id":str(i)},
            {"matched_entity_mask_keys":["absent"]},
        ):
            assert _lineage_match(landmark,rows,keys)==_lineage_match(landmark,rows)
        landmark={"image_points":{"alias":[.5,.5],str(i%30):[.25,.25]},
                  "detector_category":"chair" if i%2 else "unknown"}
        assert _point_matches(landmark,rows,evidence,refs)==_point_matches(landmark,rows,evidence)
    assert _point_matches({"image_points":{"absent":[.5,.5]}},rows,evidence,refs)==set()

def test_bulk_category_status_exact_and_single_connection(tmp_path,monkeypatch):
    ledger=ProcessingLedger(tmp_path)
    # Both terminal and retryable statuses, plus missing tasks.
    categories=["chair","table","sofa","missing","chair"]
    with ledger.connect() as db:
        for c,status in zip(categories,["completed","completed_empty","failed"]):
            db.execute("INSERT INTO detection VALUES(?,?,?,?,?,?,NULL,1,NULL,0)",
                       (ledger._task_id("e","a","d",c),"e","a","d",c,status))
    expected={c:ledger.status("e","a","d",c) for c in categories}
    original=ledger.connect
    calls=[]
    @contextmanager
    def counted():
        calls.append(1)
        with original() as db:yield db
    monkeypatch.setattr(ledger,"connect",counted)
    assert ledger.statuses("e","a","d",categories)==expected
    assert len(calls)==1
    assert ledger.missing("e","a","d",categories)==["sofa","missing"]
    assert len(calls)==2
    many=[str(i) for i in range(1801)]
    assert list(ledger.statuses("e","a","d",many))==many
    assert len(calls)==3
    assert ledger.statuses("e","a","d",[])=={}
    assert len(calls)==3

def test_deferred_room_rebuild_preserves_result_and_input():
    state={"revision":1,"working_landmarks":{},"room_knowledge":{
        "room":{"region_id":"r","landmarks":{"old":{"large":[1,2,3]}},
                "entity_candidates":{},"spatial_relations":{},"portals":{},
                "resume_task_subgoal":"old","facts":["retained"]}}}
    before=deepcopy(state)
    full=update_landmark_detection(state,{"views":[]})
    partial=update_landmark_detection(state,{"views":[]},rebuild_rooms=False)
    assert "room_knowledge" not in partial
    assert full=={**partial,"room_knowledge":rebuild_room_memberships({**state,**partial})}
    assert state==before
    full["room_knowledge"]["room"]["facts"].append("new")
    assert state==before

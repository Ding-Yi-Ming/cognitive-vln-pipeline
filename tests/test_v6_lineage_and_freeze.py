from cognitive_vln.semantic.instance_lineage import instance_lineage,resolve_online_relations
from cognitive_vln.mapping.processing_ledger import ProcessingLedger
import pytest

def _entity(*keys):
    return {"attributes":[{"frame":"f:front","values":{"raw_mask_id":k,"polygon":[[0,0],[1,0],[1,1]]}} for k in keys]}

def test_split_preserves_provisional_history_and_does_not_reassign_relation():
    state={"online_instances":{"p":{"signature":"v1","mask_observation_keys":["a","b"]}},
           "working_relations":{"rel":{"subject_id":"p","object_id":"room","relation":"object_region"}}}
    canonical={"one":_entity("a"),"two":_entity("b")}
    lineage=instance_lineage({},state["online_instances"],canonical)
    assert lineage["p:v1"]["status"]=="split"
    assert lineage["p:v1"]["canonical_id"] is None
    assert resolve_online_relations(state,lineage,canonical,{"room":{}})["rel"]["status"]=="unresolved"

def test_merge_candidates_are_not_exact_identity():
    current={"p1":{"signature":"v1","mask_observation_keys":["a"]},"p2":{"signature":"v1","mask_observation_keys":["b"]}}
    lineage=instance_lineage({},current,{"merged":_entity("a","b")})
    assert {row["merge_candidate"] for row in lineage.values()}=={"merged"}
    assert all(row["canonical_id"] is None for row in lineage.values())

def test_ledger_verify_rejects_completed_orphan(tmp_path):
    ledger=ProcessingLedger(tmp_path)
    assert set(ledger.verify())=={"evidence","artifacts","detection","batches","masks","online_photo_tasks","reviews","cognition","fusion"}
    with ledger.connect() as db:
        db.execute("INSERT INTO detection(id,evidence,artifact,detector,category,status,batch,updated) VALUES(?,?,?,?,?,?,?,?)",
                   ("x","e","a","d","chair","completed","missing",0))
    with pytest.raises(ValueError,match="inconsistent batch"):ledger.verify()

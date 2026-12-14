import pytest
from cognitive_vln.semantic.map_knowledge_state import MapKnowledgeState

def test_revision_replay_reject_and_idempotence(tmp_path):
    s=MapKnowledgeState(tmp_path,"scene",{},"sensor")
    assert s.program_update(entities={"e":{}},evidence_index={"f:front":{}})==1
    patch={"patch_id":"p","base_revision":1,"source":"gpt_map_agent","operation":"update_entity_review",
           "target_id":"e","evidence_refs":["f:front"],"payload":{"status":"confirmed"},
           "reason":"visual evidence","created_at":"2026-12-14"}
    assert s.apply_patch(patch)==2
    assert s.apply_patch(patch)==2
    for invalid in ({**patch,"patch_id":"stale"},
                    {**patch,"patch_id":"bad","base_revision":2,"payload":{"position":[0,0,0]}},
                    {**patch,"patch_id":"unknown","base_revision":2,"target_id":"new"},
                    {**patch,"patch_id":"badref","base_revision":2,"evidence_refs":["missing"]}):
        with pytest.raises(ValueError):s.apply_patch(invalid)
    assert s.state["entities"]["e"]["agent_proposal"]["status"]=="inferred"
    (tmp_path/"knowledge_state.json").unlink()
    replay=MapKnowledgeState(tmp_path,"scene",{},"sensor")
    assert replay.state==s.state
    with pytest.raises(ValueError):MapKnowledgeState(tmp_path,"other",{},"sensor")


def test_trusted_event_authority_and_idempotence(tmp_path):
    from cognitive_vln.semantic.map_knowledge_state import MapKnowledgeState
    import pytest
    store=MapKnowledgeState(tmp_path,"test",{},"sensor")
    row={"event_id":"capture:1","base_revision":0,"source":"capture_executor",
         "operation":"motion_result","reason":"actual move","evidence_refs":[],
         "updates":{"observation_history":[{"moves":1}]}}
    assert store.apply_event(**row)==1
    assert store.apply_event(**row)==1
    with pytest.raises(ValueError):
        store.apply_event(**{**row,"event_id":"capture:2","base_revision":1,"updates":{"geometry":{"invented":True}}})
    assert store.snapshot()["geometry"]=={}
    assert MapKnowledgeState(tmp_path,"test",{},"sensor").snapshot()["observation_history"]==[{"moves":1}]

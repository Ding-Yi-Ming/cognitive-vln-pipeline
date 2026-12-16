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

def test_delta_journal_tail_replay_checkpoint_and_exact_recovery(tmp_path):
    import json
    from cognitive_vln.semantic.map_knowledge_state import MapKnowledgeState
    a=MapKnowledgeState(tmp_path,"scene",{},"sensor")
    b=MapKnowledgeState(tmp_path,"scene",{},"sensor")
    data={str(i):{"description":"x"*500} for i in range(100)}
    a.program_update(entities=data)
    size=a.events.stat().st_size
    a.program_update(entities={**data,"new":{"description":"one"}})
    assert a.events.stat().st_size-size<1200
    assert a.performance["full_replays"]==1 and a.performance["tail_replays"]==0
    # Independent writer reads only appended events; no stale overwrite.
    b.program_update(coverage={"observed":2})
    assert b.performance["tail_replays"]==1 and b.performance["tail_events"]==2
    a.program_update(entities={"new":{"description":"changed"}})
    a.program_update(observation_history=[{"a":1}])
    a.program_update(observation_history=[{"a":1},{"a":2}])
    assert a.state["coverage"]=={"observed":2}
    assert a.performance["tail_replays"]==1
    a.checkpoint()
    assert json.loads(a.path.read_text())==a.state
    c=MapKnowledgeState(tmp_path,"scene",{},"sensor")
    assert c.snapshot()==a.snapshot() and c.ids==a.ids
    # A partial tail from an interrupted append is never applied.
    with a.events.open("ab") as stream:stream.write(b'{"kind":')
    a.program_update(coverage={"observed":3})
    assert MapKnowledgeState(tmp_path,"scene",{},"sensor").snapshot()==a.snapshot()

def test_noop_idempotence_and_stale_event_after_concurrent_update(tmp_path):
    a=MapKnowledgeState(tmp_path,"scene",{},"sensor")
    b=MapKnowledgeState(tmp_path,"scene",{},"sensor")
    event={"event_id":"capture:1","base_revision":0,"source":"capture_executor",
           "operation":"motion_result","reason":"move","evidence_refs":[],"updates":{"observation_history":[]}}
    assert a.apply_event(**event)==1
    assert b.apply_event(**event)==1
    with pytest.raises(ValueError,match="stale"):b.apply_event(**{**event,"event_id":"capture:2"})
    assert b.state==a.state

def test_perception_row_delta_replay_and_revision_isolation(tmp_path):
    s=MapKnowledgeState(tmp_path,"scene",{},"sensor")
    s.program_update(working_landmarks={"old":{"category":"sofa"}},evidence_index={"f":{}})
    old=s.state
    event=dict(event_id="p",base_revision=1,operation="task_time_perception",reason="observed",evidence_refs=["f"],
               row_updates={"working_landmarks":{"new":{"category":"chair"}}},results=[{"request_id":"r"}])
    assert s.apply_perception_delta(**event)==2
    assert s.apply_perception_delta(**event)==2
    assert old["working_landmarks"]=={"old":{"category":"sofa"}}
    assert old["perception_results"]==[]
    assert MapKnowledgeState(tmp_path,"scene",{},"sensor").snapshot()==s.snapshot()
    with pytest.raises(ValueError):s.apply_perception_delta(**{**event,"event_id":"bad","base_revision":2,"row_updates":{"geometry":{"x":{}}}})

def test_semantic_delta_hashes_only_changed_rows_and_recovers(tmp_path):
    s=MapKnowledgeState(tmp_path,"scene",{},"sensor")
    old={str(i):{"value":"x"*1000} for i in range(100)}
    s.program_update(working_landmarks=old)
    size=s.events.stat().st_size
    s.apply_semantic_delta(event_id="new",base_revision=s.state["revision"],operation="joint_proposals",
        reason="observed new object",evidence_refs=[],updates={"working_landmarks":{**old,"new":{"category":"chair"}}})
    assert s.events.stat().st_size-size<1500
    assert s.state["working_landmarks"]["new"]["category"]=="chair"
    assert MapKnowledgeState(tmp_path,"scene",{},"sensor").snapshot()==s.snapshot()

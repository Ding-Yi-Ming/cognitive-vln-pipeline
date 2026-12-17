from cognitive_vln.semantic.map_knowledge_state import MapKnowledgeState
from cognitive_vln.semantic.offline_handoff import restore_online_semantics

def test_restore_online_knowledge_without_old_map_or_config(tmp_path):
    source = MapKnowledgeState(tmp_path/"source", "scene", {"review":1}, "sensor")
    source.program_update(working_landmarks={"lm":{"category":"chair"}},
                          working_regions={"r":{"category":"bedroom"}},
                          phase="freeze", geometry={"old":True})
    source.checkpoint()
    old_bytes = source.events.read_bytes()
    dest = MapKnowledgeState(tmp_path/"destination", "scene", {"review":2}, "sensor")
    assert restore_online_semantics(source.root,dest)
    assert dest.state["working_landmarks"] == source.state["working_landmarks"]
    assert dest.state["working_regions"] == source.state["working_regions"]
    assert dest.state["geometry"] == {}
    assert dest.state["phase"] == "explore_task"
    assert dest.state["run_id"] != source.state["run_id"]
    assert source.events.read_bytes() == old_bytes

def test_restore_rejects_another_scene(tmp_path):
    import pytest
    source = MapKnowledgeState(tmp_path/"source", "a", {}, "sensor")
    dest = MapKnowledgeState(tmp_path/"destination", "b", {}, "sensor")
    with pytest.raises(ValueError, match="identity mismatch"):
        restore_online_semantics(source.root,dest)

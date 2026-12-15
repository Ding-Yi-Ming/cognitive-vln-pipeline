"""Current-version identity and strict journal recovery."""
import json
from unittest.mock import patch
import pytest
from cognitive_vln.run_identity import require_current_revision
from cognitive_vln.semantic.map_knowledge_state import MapKnowledgeState


def test_revision_required():
    assert require_current_revision({"code_revision":"current"}, "current") == "current"
    for meta in ({}, {"code_revision":"old"}):
        with pytest.raises(ValueError, match="code revision"):
            require_current_revision(meta, "current")


def test_knowledge_recovery_requires_current_revision_and_schema(tmp_path):
    config={"scene":"test"}
    state=MapKnowledgeState(tmp_path,"test",config,"current")
    state.program_update(phase="global_coverage")
    assert MapKnowledgeState(tmp_path,"test",config,"current").state["phase"]=="global_coverage"
    with patch("cognitive_vln.semantic.map_knowledge_state.code_revision",return_value="other"):
        with pytest.raises(ValueError,match="code revision"):
            MapKnowledgeState(tmp_path,"test",config,"current")
    with pytest.raises(ValueError,match="scene/config/protocol"):
        MapKnowledgeState(tmp_path,"test",{"scene":"changed"},"current")
    journal=tmp_path/"knowledge_state_events.jsonl"
    lines=journal.read_text().splitlines()
    first=json.loads(lines[0])
    first["state"]["state_schema_version"]=6
    lines[0]=json.dumps(first)
    journal.write_text("\n".join(lines)+"\n")
    with pytest.raises(ValueError,match="scene/config/protocol"):
        MapKnowledgeState(tmp_path,"test",config,"current")


def test_map_entry_rejects_legacy_capture_before_model_or_agent(tmp_path):
    from cognitive_vln import cli
    capture=tmp_path/"capture"
    capture.mkdir()
    cli.write_json(capture/"capture.json",{"code_revision":"older"})
    with patch.object(cli.manual,"main") as collect, patch.object(cli.build,"main") as build:
        with pytest.raises(ValueError,match="code revision"):
            cli.map_scene(["--output",str(tmp_path),"--resume"])
        collect.assert_not_called()
        build.assert_not_called()


def test_rebuild_entry_rejects_legacy_capture_before_processing(tmp_path):
    from cognitive_vln import cli
    capture=tmp_path/"capture"
    capture.mkdir()
    cli.write_json(capture/"capture.json",{})
    with patch.object(cli.build,"main") as build:
        with pytest.raises(ValueError,match="code revision"):
            cli.rebuild_map(["--capture",str(capture),"--output",str(tmp_path/"out")])
        build.assert_not_called()

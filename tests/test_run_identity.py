"""Cross-commit capture recovery and fixed identities for frozen artifacts."""
import json
from unittest.mock import patch
import pytest
from cognitive_vln.run_identity import capture_revisions, require_current_revision
from cognitive_vln.semantic.map_knowledge_state import MapKnowledgeState


def test_revision_required():
    assert require_current_revision({"code_revision":"current"}, "current") == "current"
    for meta in ({}, {"code_revision":"old"}):
        with pytest.raises(ValueError, match="code revision"):
            require_current_revision(meta, "current")


def test_capture_history_preserves_original_commit_and_checks_last_writer():
    assert capture_revisions({"code_revision":"old"})==["old"]
    assert capture_revisions({"code_revision":"new","code_revisions":["old","new"]})==["old","new"]
    for history in ([],["old"],["", "new"],"new"):
        with pytest.raises(ValueError,match="code revision"):
            capture_revisions({"code_revision":"new","code_revisions":history})


def test_knowledge_recovery_keeps_genesis_and_requires_matching_schema(tmp_path):
    config={"scene":"test"}
    state=MapKnowledgeState(tmp_path,"test",config,"current")
    state.program_update(phase="global_coverage")
    assert MapKnowledgeState(tmp_path,"test",config,"current").state["phase"]=="global_coverage"
    with patch("cognitive_vln.semantic.map_knowledge_state.code_revision",return_value="other"):
        assert MapKnowledgeState(tmp_path,"test",config,"current").state==state.state
    with pytest.raises(ValueError,match="scene/config/protocol"):
        MapKnowledgeState(tmp_path,"test",config,"different")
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


def test_map_entry_rejects_mismatched_policy_before_model_or_agent(tmp_path):
    from cognitive_vln import cli
    capture=tmp_path/"capture"
    capture.mkdir()
    cli.write_json(capture/"capture.json",{"code_revision":"older"})
    with patch.object(cli.manual,"main") as collect, patch.object(cli.build,"main") as build:
        with pytest.raises(ValueError,match="observation policy"):
            cli.map_scene(["--output",str(tmp_path),"--resume"])
        collect.assert_not_called()
        build.assert_not_called()


def test_continue_global_across_commits_preserves_run_options_and_skips_offline(tmp_path):
    from cognitive_vln import cli
    cfg=cli.read_json(cli.CONFIG)
    capture=tmp_path/"capture"
    capture.mkdir()
    cli.write_json(capture/"config.json",cfg)
    cli.write_json(capture/"capture.json",{"code_revision":"previous","code_revisions":["initial","previous"],
        "tasks":cfg["mapping_tasks"],"interrupted_phase":None,"exploration_policy_version":cli.POLICY_VERSION})
    options={"code_revision":"initial","teacher_max_calls":None,"no_detector":False,
             "sam31_all_views":False,"sam31_mode":None,"label_model":None}
    cli.write_json(tmp_path/"mapping_options.json",options)
    args=["--output",str(tmp_path),"--resume","--continue-global","--capture-only"]
    with patch.object(cli.manual,"main") as collect, patch.object(cli.build,"main") as build, \
         patch.object(cli.review,"main") as review:
        with pytest.raises(ValueError,match="run config differs"):
            cli.map_scene(args+["--no-detector"])
        collect.assert_not_called()
        cli.map_scene(args)
        collect.assert_called_once()
        assert collect.call_args.args[0][-2:]==["--resume","--continue-global"]
        assert cli.read_json(tmp_path/"mapping_options.json")==options
        build.assert_not_called()
        review.assert_not_called()


def test_rebuild_entry_rejects_legacy_capture_before_processing(tmp_path):
    from cognitive_vln import cli
    capture=tmp_path/"capture"
    capture.mkdir()
    cli.write_json(capture/"capture.json",{})
    with patch.object(cli.build,"main") as build:
        with pytest.raises(ValueError,match="code revision"):
            cli.rebuild_map(["--capture",str(capture),"--output",str(tmp_path/"out")])
        build.assert_not_called()

import numpy as np
from mapping_joint_fixture import JointTeacherFixture
import io
import json
import subprocess
import sys
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import URLError

import pytest

from cognitive_vln.io import read_json
from cognitive_vln.pipeline.teacher import TeacherError
from cognitive_vln.mapping import manual
from cognitive_vln.mapping.coverage import completion_status
from cognitive_vln.mapping.teacher_mapping import MappingTeacher, is_mapping_supplement
from cognitive_vln.worker import ModelWorker
from test_waypoint_navigation import Sim, points


def test_model_deadline_covers_partial_json(tmp_path):
    child = """
import sys
import time
print('{"meta": {}}', flush=True)
sys.stdin.readline()
sys.stdout.write('{"partial":')
sys.stdout.flush()
time.sleep(20)
"""
    popen = subprocess.Popen
    with patch("cognitive_vln.worker.subprocess.Popen",
               side_effect=lambda command, **options: popen([sys.executable, "-u", "-c", child], **options)):
        with ModelWorker(sys.executable, "test", "unused", tmp_path/"worker.log", timeout=.1) as worker:
            with pytest.raises(TimeoutError):
                worker.call({"view":"sample"})
            assert worker.process.poll() is not None


def test_gpt_api_retries_transient_failure_within_call_budget(tmp_path, monkeypatch):
    monkeypatch.delenv("MAP_LLM_INTERACTIVE_DIR", raising=False)
    monkeypatch.setenv("MAP_LLM_API_KEY", "offline-test")
    cfg = {"model":"test-model","timeout_s":1,"retries":1,"max_calls_total":2,"max_output_tokens":100}
    teacher = MappingTeacher("gpt", cfg, tmp_path)
    reply = {"choices":[{"message":{"content":'{"end": true}'}}]}
    with patch("cognitive_vln.mapping.teacher_mapping.urllib.request.urlopen",
               side_effect=[URLError("disconnected"),io.BytesIO(json.dumps(reply).encode())]) as request, \
         patch("cognitive_vln.mapping.teacher_mapping.sleep"):
        assert teacher.json_request("test", {}, []) == {"end":True}
        assert teacher.json_request("test", {}, []) == {"end":True}
    assert request.call_count == 2
    events = [json.loads(line) for line in teacher.ledger.read_text().splitlines()]
    assert [row["status"] for row in events if row["event"] == "response"] == ["failed","ok"]


def test_interactive_wait_recovers_from_incomplete_response(tmp_path, monkeypatch):
    inbox = tmp_path/"inbox"
    monkeypatch.setenv("MAP_LLM_INTERACTIVE_DIR",str(inbox))
    teacher = MappingTeacher("gpt", {"max_calls_total":1,"max_output_tokens":100}, tmp_path)
    response = inbox/"evidence"/"response.json"
    response.parent.mkdir(parents=True)
    response.write_text('{"end":')
    def replace(_):
        status = json.loads((tmp_path/"teacher_status.json").read_text())
        assert status["state"] == "invalid_response"
        assert Path(status["response"]) == response
        response.write_text('{"end": true}')
    with patch("cognitive_vln.mapping.teacher_mapping.sleep",side_effect=replace):
        assert teacher.interactive_response(1,"evidence","test",{},[]) == {"end":True}
    assert json.loads((tmp_path/"teacher_status.json").read_text())["state"] == "response_received"


def test_mapping_supplement_uses_sol_for_local_global_and_in_task_support(tmp_path, monkeypatch):
    monkeypatch.delenv("MAP_LLM_INTERACTIVE_DIR", raising=False)
    monkeypatch.setenv("MAP_LLM_API_KEY", "offline-test")
    cfg = read_json("configs/main.json")["teacher"]
    cfg["model"] = "gpt-6.1-terra"
    teacher = MappingTeacher("gpt", cfg, tmp_path)
    bodies = []

    def respond(request, **kwargs):
        body = json.loads(request.data)
        bodies.append(body)
        context = json.loads(body["messages"][1]["content"][0]["text"])
        choice = {"survey": True} if context.get("seq") == 2 and body["model"] == "gpt-6.1-terra" else {"end": True}
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps(choice)}}]}).encode())

    contexts = [
        {"phase": "TASK", "seq": 1, "survey_available": True},
        {"phase": "TASK", "seq": 2, "survey_available": True},
        {"phase": "TASK", "seq": 2, "mapping_supplement": True},
        {"phase": "TASK", "seq": 3, "route_survey": {"frames": {"left": "f00001"}}},
        {"phase": "TASK", "seq": 4, "mapping_loop_recovery": {"recovery_active": True}},
        {"phase": "POST_TASK", "exploration_scope": "local_region"},
        {"phase": "POST_TASK", "exploration_scope": "global_completion"},
    ]
    with patch("cognitive_vln.mapping.teacher_mapping.urllib.request.urlopen", side_effect=respond):
        for context in contexts:
            teacher.json_request("formal operation request", context, [])
        assert teacher.json_request("map review", {"phase": "review"}, []) == {"end": True}
    assert [(body["model"], body.get("reasoning_effort")) for body in bodies] == (
        [("gpt-6.1-terra", None)] * 2 + [("gpt-6.2-sol", "medium")] * 5 + [("gpt-6.1-terra", None)]
    )
    rows = [json.loads(line) for line in teacher.ledger.read_text().splitlines()]
    assert [row["model"] for row in rows if row["event"] == "attempt"] == [body["model"] for body in bodies]


def test_codex_reviewer_uses_request_model_and_effort(tmp_path, monkeypatch):
    from cognitive_vln.codex_reviewer import answer

    inbox = tmp_path / "inbox"
    monkeypatch.setenv("MAP_LLM_INTERACTIVE_DIR", str(inbox))
    cfg = read_json("configs/main.json")["teacher"]
    teacher = MappingTeacher("gpt", cfg, tmp_path)
    context = {"phase": "POST_TASK", "exploration_scope": "local_region"}
    request = inbox / "evidence" / "request.json"

    def codex(command, **kwargs):
        assert command[command.index("--model") + 1] == "gpt-6.2-sol"
        assert command[command.index("-c") + 1] == 'model_reasoning_effort="medium"'
        Path(command[command.index("-o") + 1]).write_text('{"end": true}')

    with patch("cognitive_vln.codex_reviewer.subprocess.run", side_effect=codex), \
            patch("cognitive_vln.mapping.teacher_mapping.sleep", side_effect=lambda _: answer(request)):
        assert teacher.interactive_response(1, "evidence", "test", context, []) == {"end": True}
    request_hash = teacher.request_hash("test", context, [])
    teacher.cfg = {**cfg, "mapping_supplement": {**cfg["mapping_supplement"], "reasoning_effort": "high"}}
    assert teacher.request_hash("test", context, []) != request_hash


def test_codex_reviewer_handles_pending_requests_in_parallel(tmp_path, monkeypatch):
    from cognitive_vln import codex_reviewer

    stop = tmp_path / "stop"
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    linked_inbox = tmp_path / "linked-inbox"
    linked_inbox.symlink_to(inbox, target_is_directory=True)
    for name in ("already-answered", "first", "second"):
        directory = inbox / name
        directory.mkdir()
        (directory / "request.json").write_text("{}")
    (inbox / "already-answered" / "response.json").write_text("{}")
    active = Barrier(2)
    completed = Barrier(2)
    seen = []

    def answer(path):
        assert inbox in path.parents
        seen.append(path.parent.name)
        active.wait(timeout=5)
        path.with_name("response.json").write_text("{}")
        if completed.wait(timeout=5) == 0:
            stop.touch()

    monkeypatch.setattr(codex_reviewer, "answer", answer)
    monkeypatch.setattr(sys, "argv", ["codex_reviewer", "--inbox", str(linked_inbox),
                                     "--until", str(stop), "--workers", "2"])
    codex_reviewer.main()
    assert sorted(seen) == ["first", "second"]


@pytest.mark.parametrize("interrupted_phase", ["TASK","POST_TASK"])
def test_resume_preserves_endpoint_and_task_after_teacher_failure(tmp_path, monkeypatch, interrupted_phase):
    cfg = read_json("configs/main.json")
    cfg["mapping_tasks"] = 1
    cfg["mapping"]["route_survey"]["enabled"] = False
    sim = Sim([.55,0,2.55])
    sim.obs["mapping_clouds"] = [{"source":"ground_depth","origin":[.55,.6,2.55],
                                 "points":points(0,11,0,30)}]
    requests=[]
    available=False

    class Teacher(JointTeacherFixture):
        def __init__(self,*args): pass
        def legacy_request(self,system,request,images):
            requests.append(request)
            if not available and request["phase"]==interrupted_phase:
                if sum(r["phase"]==interrupted_phase for r in requests)==1:
                    ops=[r for r in request["operation_catalog"] if r["operation"] in {"EXECUTE_TASK_WAYPOINT","NAVIGATE_TO_VIEWPOINT"}]
                    assert ops,"the model must be offered a safe moving target before timeout"
                    # This fixture tests ordinary navigation recovery, not a
                    # dedicated active-mapping observation (which has its own
                    # gap/observation contract). Choose a task movement.
                    observation_ids={v["id"] for v in request.get("observation_candidates",[])}
                    target=next(r["target_id"] for r in ops if r["target_id"] not in observation_ids)
                    if target.startswith("motion:"):
                        _,yaw,count=target.split(":")
                        return {"yaw":int(yaw),"steps":int(count)}
                    return {"navigate_to":target}
                raise TeacherError("injected GPT timeout")
            if request["phase"]=="TASK":
                return {"stop":True}
            return {"end":True,"blocked":True,"reason":"test completion"}

    tasks=[{"id":"test","start":[.55,0,2.55],"rotation":[0,0,0,1],"instruction":"Inspect the aisle."}]
    monkeypatch.setattr(manual,"Habitat",lambda *a,**k:sim)
    monkeypatch.setattr(manual,"scene",lambda config:SimpleNamespace(path="test",identity=lambda:{"scene":"test"}))
    monkeypatch.setattr(manual,"select",lambda config:{"mapping":tasks,"evaluation":[]})
    monkeypatch.setattr(manual,"MappingTeacher",Teacher)
    args=SimpleNamespace(output=tmp_path,resume=False,continue_global=False,revisit=None,
                         teacher_max_calls=None,max_decisions=None,no_detector=True)
    with pytest.raises(TeacherError, match="injected GPT timeout"):
        manual.collect(args,cfg)
    trace_path=tmp_path/"teacher_trajectories.jsonl"
    original=manual.read_traces(trace_path)[0]
    assert read_json(tmp_path/"capture.json")["interrupted_phase"]==interrupted_phase
    assert len(original["steps"])>1
    args.resume=True
    available=True
    requests.clear()
    with patch.object(manual,"replay_clouds",side_effect=AssertionError("valid checkpoint should be reused")):
        manual.collect(args,cfg)
    trace,=manual.read_traces(trace_path)
    assert requests[0]["phase"]==interrupted_phase
    if interrupted_phase=="TASK":assert requests[0]["room_context"]["active_room_id"] is not None
    assert requests[0]["pose"]["position"]==original["steps"][-1]["position"]
    # A quaternion and its negation encode the same physical rotation.
    saved_rotation=np.asarray(original["steps"][-1]["rotation_xyzw"])
    resumed_rotation=np.asarray(requests[0]["pose"]["rotation_xyzw"])
    assert np.allclose(resumed_rotation,saved_rotation,atol=1e-5) or np.allclose(resumed_rotation,-saved_rotation,atol=1e-5)
    assert trace["steps"][:len(original["steps"])]==original["steps"]
    assert read_json(tmp_path/"capture.json")["interrupted_phase"] is None
    manual.validate_task_traces([trace],1)

    # A patched agent can resume only the blocked global pass from its endpoint.
    original_revision=read_json(tmp_path/"capture.json")["code_revision"]
    args.continue_global=True
    requests.clear()
    with patch.object(manual,"code_revision",return_value="patched"), \
         patch("cognitive_vln.semantic.map_knowledge_state.code_revision",return_value="patched"):
        manual.collect(args,cfg)
    assert requests and all(r["phase"]=="POST_TASK" for r in requests)
    assert requests[0]["pose"]["position"]==trace["steps"][-1]["position"]
    resumed,=manual.read_traces(trace_path)
    assert resumed["steps"][:len(trace["steps"])]==trace["steps"]
    assert resumed["task_end_step"]==trace["task_end_step"]
    assert resumed["decisions"][len(trace["decisions"])-1]["continued_global_pass"]
    meta=read_json(tmp_path/"capture.json")
    assert meta["code_revision"]=="patched"
    assert meta["code_revisions"]==[original_revision,"patched"]
    manual.validate_task_traces([resumed],1)


def test_changed_geometry_cannot_reuse_old_completion_certificate():
    traces=[{"episode_id":"test","terminal":"teacher_stop","task_end_step":0,"steps":[{}],
             "decisions":[{"phase":"TASK","step_index":0,"choice":{"stop":True}},
                          {"phase":"POST_TASK","step_index":0,"choice":{"end":True}}],
             "post_task":{"scope":"global_completion","requested":True,"actions":0,
                          "termination":"global_complete"}}]
    old=[{"observed_evidence_digest":"old","task_ids":["test"],"ready":True}]
    audit={"observed_evidence_digest":"new","components":1,"active_cells":12,
           "observed_free_beyond_path_cells":5,"unattached_visited_cells":0,
           "actionable_frontier_groups":0}
    result=completion_status(audit,old,traces,1)
    assert not result["ready"]
    assert "missing current task-boundary evidence check" in result["stop_reasons"]

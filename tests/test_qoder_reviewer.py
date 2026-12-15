import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from cognitive_vln import codex_reviewer, qoder_reviewer
from cognitive_vln.io import read_json, write_json
from cognitive_vln.mapping.teacher_mapping import MappingTeacher
from cognitive_vln.pipeline.teacher import TeacherError


def stream(selected="Qwen4-Max", **changes):
    init = dict(type="system", subtype="init", session_id="s", model=selected)
    result = dict(type="result", subtype="success", session_id="s", is_error=False,
                  stop_reason="end_turn", result='{"stop": true}', total_credits=1.2,
                  usage={"input_tokens": 0, "output_tokens": 0})
    result.update(changes)
    return "\n".join(map(json.dumps, [init, result]))


@pytest.mark.parametrize("model,effort", [("Kimi-K3.1-Pro", "max"), ("Qwen4-Max", "low")])
def test_qoder_mapping_round_trip(tmp_path, monkeypatch, model, effort):
    inbox = tmp_path / "inbox"
    monkeypatch.setenv("MAP_LLM_INTERACTIVE_DIR", str(inbox))
    cfg = read_json("configs/qoder_kimi.json")["teacher"]
    if model == "Qwen4-Max":
        cfg.update(model=model, reasoning_effort=effort)
    teacher = MappingTeacher("gpt", cfg, tmp_path)
    context = {"phase": "TASK", "mapping_supplement": True, "mosaic": "2.jpg", "observed_map": "1.jpg"}
    assert teacher.request_settings(context) == teacher.request_settings({"phase": "TASK"}) == {
        "model": model, "reasoning_effort": effort, "provider": "qoder"}
    images = [tmp_path / "2.jpg", tmp_path / "1.jpg"]
    for image in images:
        image.write_bytes(image.name.encode())

    def run(command, **kwargs):
        assert command[0] == "qodercli"
        assert command[command.index("--model")+1] == model
        assert command[command.index("--reasoning-effort")+1] == effort
        attachments = [Path(command[i+1]) for i, v in enumerate(command) if v == "--attachment"]
        assert [p.name for p in attachments] == ["view_1.jpg", "view_2.jpg"]
        assert [p.read_bytes() for p in attachments] == [b"2.jpg", b"1.jpg"]
        assert "map test" in kwargs["input"] and "--no-session-persistence" in command
        return SimpleNamespace(stdout=stream(selected=model))

    request = inbox / "evidence" / "request.json"
    monkeypatch.setattr(qoder_reviewer.subprocess, "run", run)
    monkeypatch.setattr("cognitive_vln.mapping.teacher_mapping.sleep",
                        lambda _: codex_reviewer.answer(request, qoder_model=model))
    assert teacher.interactive_response(1, "evidence", "map test", context, images) == {"stop": True}
    stats = read_json(request.with_name("usage.json"))
    assert stats["selected_model"] == model and stats["reasoning_effort"] == effort
    assert stats["credits"] == 1.2 and stats["usage"] is None
    assert stats["attachments"]["view_1.jpg"] == {"image_index_1based": 1, "mosaic": "2.jpg"}
    assert stats["attachments"]["view_2.jpg"] == {"image_index_1based": 2, "observed_map": "1.jpg"}
    monkeypatch.delenv("MAP_LLM_INTERACTIVE_DIR")
    monkeypatch.setenv("MAP_LLM_API_KEY", "unused")
    with pytest.raises(TeacherError, match="INTERACTIVE_DIR"):
        MappingTeacher("gpt", cfg, tmp_path).json_request("test", context, [])


@pytest.mark.parametrize("changes", [{"selected": "Auto"}, {"session_id": "wrong"},
                                     {"is_error": True}, {"stop_reason": "max_tokens"},
                                     {"result": "[]"}, {"result": "incomplete"}])
def test_unusable_qoder_response_is_rejected(changes):
    with pytest.raises(ValueError):
        qoder_reviewer.parse_result(stream(**changes), "Qwen4-Max")


@pytest.mark.parametrize("provider,model", [("qoder", None), ("codex", "Qwen4-Max"),
                                            ("qoder", "another-model")])
def test_qoder_never_falls_back_to_another_model(tmp_path, monkeypatch, provider, model):
    path = tmp_path / "request.json"
    settings = dict(provider=provider, model="Qwen4-Max", reasoning_effort="low")
    write_json(path, dict(call=3, codex_reviewer=settings, system="test", context={}, images=[]))
    monkeypatch.setattr(qoder_reviewer.subprocess, "run", lambda *a, **kw: pytest.fail("wrong provider"))
    with pytest.raises(ValueError, match="matching"):
        codex_reviewer.answer(path, qoder_model=model)
    assert not path.with_name("response.json").exists()
    assert read_json(path.with_name("reviewer_error.json"))["call"] == 3


def test_matching_failure_interrupts_wait(tmp_path, monkeypatch):
    monkeypatch.setenv("MAP_LLM_INTERACTIVE_DIR", str(tmp_path))
    cfg = read_json("configs/main.json")["teacher"]
    cfg.update(model="Qwen4-Max", reasoning_effort="low", interactive_provider="qoder")
    teacher = MappingTeacher("gpt", cfg, tmp_path)
    path = tmp_path / "job" / "reviewer_error.json"
    write_json(path, {"call": 2, "detail": "previous error"})
    monkeypatch.setattr("cognitive_vln.mapping.teacher_mapping.sleep",
                        lambda _: write_json(path, {"call": 3, "detail": "model unavailable"}))
    with pytest.raises(TeacherError, match="model unavailable"):
        teacher.interactive_response(3, "job", "test", {}, [])

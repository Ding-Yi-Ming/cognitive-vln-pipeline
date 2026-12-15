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


def test_qoder_mapping_round_trip(tmp_path, monkeypatch):
    inbox = tmp_path / "inbox"
    monkeypatch.setenv("MAP_LLM_INTERACTIVE_DIR", str(inbox))
    cfg = read_json("configs/main.json")["teacher"]
    cfg.update(model="Qwen4-Max", reasoning_effort="low", interactive_provider="qoder")
    teacher = MappingTeacher("gpt", cfg, tmp_path)
    context = {"phase": "TASK", "mapping_supplement": True, "mosaic": "2.jpg", "observed_map": "1.jpg"}
    assert teacher.request_settings(context) == teacher.request_settings({"phase": "TASK"})
    images = [tmp_path / "2.jpg", tmp_path / "1.jpg"]
    for image in images:
        image.write_bytes(image.name.encode())

    def run(command, **kwargs):
        assert command[0] == "qodercli"
        assert command[command.index("--model")+1] == "Qwen4-Max"
        assert command[command.index("--reasoning-effort")+1] == "low"
        attachments = [Path(command[i+1]) for i, v in enumerate(command) if v == "--attachment"]
        assert [p.name for p in attachments] == ["view_1.jpg", "view_2.jpg"]
        assert [p.read_bytes() for p in attachments] == [b"2.jpg", b"1.jpg"]
        assert "map test" in kwargs["input"] and "--no-session-persistence" in command
        return SimpleNamespace(stdout=stream())

    request = inbox / "evidence" / "request.json"
    monkeypatch.setattr(qoder_reviewer.subprocess, "run", run)
    monkeypatch.setattr("cognitive_vln.mapping.teacher_mapping.sleep",
                        lambda _: codex_reviewer.answer(request, qoder_model="Qwen4-Max"))
    assert teacher.interactive_response(1, "evidence", "map test", context, images) == {"stop": True}
    stats = read_json(request.with_name("usage.json"))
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


def test_qoder_landmark_references_are_exact_and_auditable(tmp_path, monkeypatch):
    a, b = ("landmark_" + "abcdef" + c * 26 for c in "01")
    context = {"working_landmarks": {a: {}, b: {}}, "existing": "lm_abcdef",
               "link": a, "gap": "online:" + a}
    request = {"context": context, "call": 1, "images": [], "codex_reviewer": {
        "provider": "qoder", "model": "Qwen4-Max", "reasoning_effort": "xhigh"}}
    raw = {"navigation": {"target_id": "lm_abcdef0"},
           "landmark_discovery": [{"landmark_id": "lm_abcdef0"}, {"landmark_id": "lm_abcde"}],
           "room_exploration": {"important_landmarks": [{"landmark_id": "lm_abcdef1"}]},
           "map_updates": [{"target_id": "lm_abcdef0"}],
           "spatial_relations": [{"subject_id": "lm_abcdef1", "object_id": "lm_abcdef0"}]}

    def run(command, **kwargs):
        projected = json.loads(kwargs["input"])
        assert set(projected["working_landmarks"]) == {"lm_abcdef0", "lm_abcdef1"}
        assert projected["link"] == "lm_abcdef0" and projected["gap"] == context["gap"]
        assert command[command.index("--reasoning-effort") + 1] == "xhigh"
        return SimpleNamespace(stdout=stream(result=json.dumps(raw)))

    monkeypatch.setattr(qoder_reviewer.subprocess, "run", run)
    qoder_reviewer.answer_qoder(tmp_path / "request.json", request, json.dumps(context), "Qwen4-Max")
    assert read_json(tmp_path / "qoder_response.json") == raw
    assert read_json(tmp_path / "usage.json")["landmark_aliases"] == {"lm_abcdef0": a, "lm_abcdef1": b}
    parsed = read_json(tmp_path / "response.json")
    assert parsed["landmark_discovery"] == [{"landmark_id": a}, {"landmark_id": "lm_abcde"}]
    assert parsed["navigation"] == raw["navigation"]
    assert parsed["room_exploration"]["important_landmarks"][0]["landmark_id"] == b
    assert parsed["map_updates"][0]["target_id"] == a
    assert parsed["spatial_relations"] == [{"subject_id": b, "object_id": a}]

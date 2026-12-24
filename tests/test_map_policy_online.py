from types import SimpleNamespace

import pytest

from cognitive_vln.map_policy import rollout


def test_closed_loop_keeps_every_instruction_even_with_no_start(monkeypatch, tmp_path):
    c = {"run": str(tmp_path)}
    data = SimpleNamespace(split="val_unseen", memories={})
    rows = [
        {
            "id": str(i),
            "scene": "room",
            "trajectory": i // 3,
            "text": str(i),
            "rotation": [0, 0, 0, 1],
        }
        for i in range(1839)
    ]
    entries = {
        r["id"]: {"start": None if i == 0 else i, "scene": "room"}
        for i, r in enumerate(rows)
    }
    monkeypatch.setattr(rollout, "episodes", lambda c, s: {"room": rows})
    monkeypatch.setattr(
        rollout,
        "read",
        lambda p: {"max_moves": 117} if p.name == "budget.json" else entries,
    )
    monkeypatch.setattr(rollout, "load", lambda p: {k: (k, [0]) for k in entries})
    monkeypatch.setattr(rollout, "command_ids", lambda c, text: [1])
    monitor = rollout.ValidationRollout(c, data)
    assert len(monitor.scenes["room"]) == 1839
    assert monitor.scenes["room"][0].node is None
    with pytest.raises(ValueError, match="full val_unseen"):
        rollout.ValidationRollout(c, data, limit=106)
    with pytest.raises(ValueError, match="full val_unseen"):
        rollout.ValidationRollout(c, data, split="val_seen")
    with pytest.raises(ValueError, match="positive"):
        rollout.ValidationRollout(c, limit=0)
    assert len(rollout.ValidationRollout(c, limit=2).scenes["room"]) == 2
    rows[10] = rows[11]
    with pytest.raises(ValueError, match="roster"):
        rollout.ValidationRollout(c, data)

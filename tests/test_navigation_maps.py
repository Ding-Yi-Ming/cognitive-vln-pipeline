"""Frozen-map contract and supervision from training buildings only."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from cognitive_vln.map_policy import finish


def case(tmp_path, groups):
    (tmp_path / "data").mkdir()
    e = {
        "id": "instruction",
        "scene": "train",
        "asset": "room",
        "trajectory": 1,
        "goal": [0.0, 0.0, 0.0],
    }
    (tmp_path / "data/jobs.json").write_text(
        json.dumps(
            {"train": {"train": [e]}, "held": {"val_unseen": [dict(e, scene="held")]}}
        )
    )
    (tmp_path / "split_manifest.json").write_text(json.dumps(groups))
    return {
        "run": str(tmp_path),
        "navigation": {"success_m": 3.0},
        "data": {"memory_root": str(tmp_path / "memories")},
    }


def test_reject_supervision_from_held_out_buildings(tmp_path):
    cfg = case(tmp_path, {"train": ["train"], "val_unseen": ["train"], "test": []})
    with pytest.raises(ValueError, match="train buildings"):
        finish.build(cfg)


def test_outcomes_use_strict_surface_distance_and_training_only(tmp_path, monkeypatch):
    cfg = case(tmp_path, {"train": ["train"], "val_unseen": ["held"], "test": []})
    g = SimpleNamespace(
        links={i: {} for i in range(4)},
        xyz=np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]
        ),
    )
    monkeypatch.setattr(finish.GeometryGraph, "load", lambda c, s: g)
    monkeypatch.setattr(
        finish,
        "Surface",
        lambda c, a: SimpleNamespace(
            distance=lambda p, q: [0.0, 9.0, 2.99, 3.0][int(p[0])]
        ),
    )
    finish.build(cfg)
    files = list((tmp_path / "data/outcomes").iterdir())
    assert [p.name for p in files] == ["train.json"]
    assert json.loads(files[0].read_text()) == {"instruction": [0, 2]}

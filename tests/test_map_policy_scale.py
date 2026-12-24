from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from cognitive_vln.map_policy.config import write
from cognitive_vln.map_policy.scale_navigation import (
    heading_ok,
    review,
    semantic_layout,
)
from cognitive_vln.map_policy.teacher_data import (
    ReviewedRoutes,
    check_scale_scenes,
    demonstration_segments,
)


def test_scale_respects_training_split_and_building_identity():
    split = {"train": ["abc"], "val_unseen": ["seen"], "test": ["other"]}
    check_scale_scenes({"00799-distinct"}, split)
    for names in (
        {"00000-seen"},
        {"00001-other"},
        {"00001-abc"},
        {"00800-test"},
        {"00100-a", "00010-a"},
        {"../x"},
        set(),
    ):
        with pytest.raises(ValueError):
            check_scale_scenes(names, split)


def test_scale_semantics_respect_levels_and_doors():
    graph = SimpleNamespace(
        xyz=np.array([[0.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 8.0, 0.0]])
    )
    raw = {
        "labels": {
            "1": ("floor", 1),
            "2": ("floor", 2),
            "3": ("door frame", 2),
            "4": ("door", 1),
        },
        "boxes": {
            "1": [0, 0, 0, 3, 0.1, 3],
            "2": [0, 3, 0, 3, 0.1, 3],
            "3": [0, 4, 0, 1, 2, 0.1],
            "4": [0, 1, 0, 1, 2, 0.1],
        },
        "rooms": {"1": "kitchen", "2": "unknown room"},
    }
    result = semantic_layout(raw, graph)
    assert result["owners"] == [1, 2, -1] and result["anchors"] == {0: 1, 1: 0}
    assert result["stats"]["doors_kept"] == 2
    assert result["votes"] == {"1": "kitchen"}


def test_instruction_checks_geometry_order_and_start_orientation():
    graph = SimpleNamespace(xyz=np.array([[0.0, 0.0, -i] for i in range(4)]))
    command = "walk past the couch . stop by the kitchen table ."
    nodes = [0, 1, 2, 3]

    def near(k, i):
        return 0.0 if {"sofa": 0, "kitchen": 2, "table": 3}.get(k) == i else 8.0

    assert not review(command, 0.0, nodes, graph, near)
    assert review(command, 0.0, nodes, graph, lambda k, i: 8.0) == "goal_evidence"

    def reversed_landmarks(k, i):
        return 0.0 if {"sofa": 3, "kitchen": 2, "table": 3}.get(k) == i else 8.0

    assert review(command, 0.0, nodes, graph, reversed_landmarks) == "order"
    assert heading_ok("right", 90) and not heading_ok("left", 90)
    graph.xyz[3, 1] = 3.0
    assert review(command, 0.0, nodes, graph, near) == "floor_change"


def test_external_shards_share_training_schedule_but_not_validation(tmp_path):
    scene = "00010-hm"
    t = {
        "segment_steps": 16,
        "scale_parts": 2,
        "scale_batch_size": 2,
        "rxr_parts": 1,
        "rxr_batch_size": 3,
        "rxr_start": 1,
    }
    c = {"training": t, "run": str(tmp_path), "seed": 73}

    def batches(training, corrections):
        assert training and not corrections
        yield "base", 1
        yield "base", 2

    data = SimpleNamespace(split="train", memories={"base": None}, c=c, batches=batches)
    maps = SimpleNamespace(scale={scene})
    for name, s, count in [("scale", scene, 2), ("rxr", "base", 1)]:
        root = tmp_path / "data" / name
        root.mkdir(parents=True)
        write(
            root / "verified.json",
            {
                "seed": 73,
                "routes": count,
                "parts": count,
                "segment_steps": 16,
                "scenes": {
                    s: [
                        {"ids": [f"{name}/{s}/{i}"], "states": 8, "segments": 1}
                        for i in range(count)
                    ]
                },
            },
        )
    base = ReviewedRoutes(data)
    more = ReviewedRoutes(data, maps)
    base.batches = lambda i: iter([("base", 3)] if i == 1 else [])
    more.batches = lambda i: iter([(scene, i)] if i <= 2 else [])
    assert [Counter(k for k, *_ in base.mix(i, 2, {}, more)) for i in (1, 2, 3)] == [
        Counter(r2r=2, rxr=1, scale=1),
        Counter(r2r=2, scale=1),
        Counter(r2r=2),
    ]
    with pytest.raises(ValueError):
        demonstration_segments(
            c, scene, [("scale/00010-other/a/b", "", {}, [])], [], "scale"
        )
    data.split = "val_unseen"
    with pytest.raises(ValueError):
        ReviewedRoutes(data, maps)


def test_training_protocol_survives_json_roundtrip(tmp_path):
    from cognitive_vln.map_policy.config import config

    original = config("configs/map_point_policy_large_gru.yaml")
    write(tmp_path / "config.json", original)
    assert config(tmp_path / "config.json") == original

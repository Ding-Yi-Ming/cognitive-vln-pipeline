import math
from types import SimpleNamespace

import numpy as np
import pytest

from cognitive_vln.map_policy.augmentation import endpoints, select
from cognitive_vln.map_policy.ce_data import group_episodes
from cognitive_vln.map_policy.config import config
from cognitive_vln.map_policy.geometry_graph import Edge, GeometryGraph
from cognitive_vln.map_policy.replay import trace_route
from cognitive_vln.map_policy.targets import relative_progress


def episode(i, scene, text, goal):
    return dict(
        episode_id=i,
        trajectory_id=i,
        scene_id=scene + ".glb",
        start_position=[0, 0, 0],
        start_rotation=[0, 0, 0, 1],
        goals=[dict(position=[goal, 0, 0])],
        reference_path=[[0, 0, 0], [goal, 0, 0]],
        instruction=dict(instruction_text=text),
    )


def test_augment_deduplicates_and_excludes_unseen():
    data = [
        episode(1, "train", "go left", 3),
        episode(2, "train", " Go   LEFT ", 3),
        episode(3, "train", "Go forward", 4),
        episode(4, "unseen", "Go right", 6),
    ]
    selected = select(data, {"train"}, 2, 173)
    assert selected == select(data, {"train"}, 2, 173)
    assert len({endpoints(e) for e in selected}) == 2
    assert all(endpoints(e)[0] == "train" for e in selected)
    with pytest.raises(ValueError, match="Not enough"):
        select(data, {"train"}, 3, 1)
    for e in (episode(5, "train", "go left", 5), episode(6, "train", "stop", 3)):
        with pytest.raises(ValueError):
            select([data[0], e], {"train"}, 2, 1)


def test_envdrop_has_separate_ids_and_checks_executed_path():
    row = episode(1, "train", "walk", 1)
    gt = {"1": {"actions": [1, 0], "locations": [[0, 0, 0], [1, 0, 0]]}}
    assert group_episodes([row], gt.copy(), "train")["train"][0]["id"] == "1"
    assert group_episodes([row], gt.copy(), "envdrop")["train"][0]["id"] == "envdrop-1"
    gt["1"]["actions"] = [1, 1, 0]
    with pytest.raises(ValueError, match="action/location"):
        group_episodes([row], gt, "envdrop")


def test_progress_uses_actual_distance_and_retreats():
    assert relative_progress([8.0, 10.0, 2.0, 0.0]) == [0.0, -0.25, 0.75, 1.0]
    for values in ([0.0, 1.0], [1.0, math.inf], [1.0, math.nan]):
        with pytest.raises(ValueError):
            relative_progress(values)


def test_progress_only_labels_training_replay():
    c = dict(
        candidates=dict(radius_m=3.0, min_move_m=0.30),
        navigation=dict(success_m=3.0),
        labels=dict(
            lookahead_m=1.5,
            sample_m=0.25,
            route_corridor_m=0.6,
            equivalent_distance_m=0.55,
            turn_deg=45,
        ),
    )
    xyz = np.asarray([[float(i), 0.0, 0.0] for i in range(6)])
    graph = GeometryGraph(
        xyz, list("abcdef"), {i: (0,) for i in range(6)}, 1, c["candidates"]
    )
    for i in range(5):
        graph.add(i, i + 1, Edge([xyz[i], xyz[i + 1]], 1.0, (0,)))
    aligner = SimpleNamespace(
        attach=lambda p: 0,
        route=lambda e, s: (list(range(6)), [0, 5]),
        surface=SimpleNamespace(distance=math.dist),
    )
    e = dict(start=xyz[0], goal=xyz[5], rotation=[0.0, 0.0, 0.0, 1.0])
    a = trace_route(graph, aligner, e, c, training=True)
    b = trace_route(graph, aligner, e, c, training=False)
    assert len(a["samples"]) == len(b["samples"]) == 6
    for i, x in enumerate(a["samples"]):
        y = b["samples"][i]
        assert "progress" not in x and "progress" not in y
        assert x["label"].pop("progress") == pytest.approx(i / 5)
        assert x["label"].pop("route") == [1, 2, 4, 5]
        assert x["label"].pop("traversed") == [i >= j for j in (1, 2, 4, 5)]
        assert x["label"] == y["label"]
        assert x["start"] == y["start"] == 0
        assert x["initial_rotation"] == y["initial_rotation"] == e["rotation"]
        assert x["node"] == y["node"]


def test_progress_monitor_is_training_only():
    torch = pytest.importorskip("torch")
    from cognitive_vln.map_policy.policy import Policy
    from cognitive_vln.map_policy.train import ProgressMonitor

    cfg = config("configs/map_point_policy_large_gru.yaml")
    monitor = ProgressMonitor(512)
    assert sum(p.numel() for p in monitor.parameters()) == 513
    assert not any("progress" in key for key in Policy(cfg).state_dict())
    token = torch.zeros(3, 1, 512, requires_grad=True)
    records = [("id", {"label": {"progress": i}}) for i in (-0.25, 0.0, 0.75)]
    loss = monitor.loss(token, records)
    assert loss.item() == pytest.approx((0.25**2 + 0.75**2) / 3)
    loss.backward()
    assert token.grad.norm() > 0 and monitor.bias.grad.norm() > 0

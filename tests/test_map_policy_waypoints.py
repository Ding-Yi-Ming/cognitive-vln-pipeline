import math
from types import SimpleNamespace

import numpy as np
import pytest

from cognitive_vln.map_policy.geometry_graph import Edge, GeometryGraph
from cognitive_vln.map_policy.replay import trace_route
from cognitive_vln.map_policy.route_alignment import Aligner
from cognitive_vln.map_policy.targets import route_targets


def test_targets_follow_arclength_and_keep_later_visits():
    nodes, steps = route_targets([2, 3, 4, 3, 5], np.array([0.0, 1.0, 4.0, 6.0, 8.0]))
    assert nodes == [3, 4, 3, 5]
    assert steps == [1, 2, 3, 4]
    assert route_targets([2], np.array([0.0])) == ([2] * 4, [0] * 4)


def test_route_index_keeps_direction_and_shortest_parallel_edge():
    torch = pytest.importorskip("torch")
    from cognitive_vln.map_policy.memory_adapter import route_index

    edges = torch.tensor([[0, 0, 1, 0], [1, 1, 2, 2]])
    valid = torch.tensor([True, True, True, True, False])
    lengths = torch.tensor([2.0, 1.0, 1.0, 4.0])
    centers, costs, paths = route_index(valid, edges, lengths, 4)
    assert paths[0, centers == 2].tolist() == [[0, 1, 1, 2]]
    assert paths[2, centers == 2].tolist() == [[2] * 4]
    assert paths[0, centers == 1].tolist() == [[0, 0, 1, 1]]
    assert costs.dtype == torch.float16
    assert set(centers.tolist()) == {0, 1, 2, 3}
    assert costs[0, centers == 2].item() == 2
    assert costs[2, centers == 0].isinf().all()
    assert costs[~valid].isinf().all()
    # A small limit may still need extra centers for one-way or isolated points.
    _, few, _ = route_index(valid, edges, lengths, 1)
    assert few[valid].isfinite().any(1).all()
    isolated, table, _ = route_index(valid, edges[:, :0], lengths[:0], 1)
    assert len(isolated) == 4 and table[valid].isfinite().sum() == 4


def test_independent_center_coverage_survives_unrelated_islands():
    torch = pytest.importorskip("torch")
    from cognitive_vln.map_policy.memory_adapter import route_index

    edges = torch.tensor([[0, 1, 1, 2, 3, 4, 4, 5], [1, 0, 2, 1, 4, 3, 5, 4]])
    lengths = torch.tensor([1.0] * 4 + [3.0] * 4)
    valid = torch.ones(6, dtype=torch.bool)
    centers, costs, paths = route_index(valid, edges, lengths, 2)
    assert set(centers.tolist()) == {0, 2, 3, 5}
    for group in (torch.arange(6) < 3, torch.arange(6) >= 3):
        single, travel, routes = route_index(group, edges, lengths, 2)
        cols = group[centers]
        assert torch.equal(centers[cols], single)
        torch.testing.assert_close(costs[:, cols], travel)
        assert torch.equal(paths[:, cols], routes)
        assert costs[~group][:, cols].isinf().all()


def test_waypoints_only_label_training_replay():
    c = {
        "candidates": {"radius_m": 3.0, "min_move_m": 0.30},
        "navigation": {"success_m": 3.0, "recovery_factor": 1.5},
        "labels": {
            "anchor_alignment_m": 0.6,
            "anchor_attachment_m": 0.85,
            "corridor_m": 1.0,
            "lookahead_m": 1.5,
            "sample_m": 0.25,
            "route_corridor_m": 0.6,
            "equivalent_distance_m": 0.55,
            "turn_deg": 45,
        },
    }
    xyz = np.asarray([[float(i), 0.0, 0.0] for i in range(6)])
    graph = GeometryGraph(xyz, list("abcdef"), range(6), c["candidates"])
    for i in range(5):
        graph.add(i, i + 1, Edge([xyz[i], xyz[i + 1]], 1.0))
    aligner = Aligner(graph, SimpleNamespace(distance=math.dist), c["labels"])
    e = {
        "start": xyz[0],
        "goal": xyz[5],
        "rotation": [0.0, 0.0, 0.0, 1.0],
        "locations": xyz.tolist(),
        "anchors": xyz[[0, 5]].tolist(),
    }
    a = trace_route(graph, aligner, e, c, training=True)
    b = trace_route(graph, aligner, e, c, training=False)
    assert len(a["samples"]) == len(b["samples"]) == 6
    for i, x in enumerate(a["samples"]):
        y = b["samples"][i]
        assert "progress" not in x and "progress" not in y
        assert "progress" not in x["label"]
        assert x["label"].pop("route") == [1, 2, 4, 5]
        assert x["label"].pop("traversed") == [i >= j for j in (1, 2, 4, 5)]
        assert x["label"] == y["label"]
        assert x["start"] == y["start"] == 0
        assert x["initial_rotation"] == y["initial_rotation"] == e["rotation"]
        assert x["node"] == y["node"]


def test_center_membership_uses_only_direct_edges_and_splits_ambiguity():
    torch = pytest.importorskip("torch")
    from cognitive_vln.map_policy.memory_adapter import center_membership
    from cognitive_vln.static_map.map_index import ANCHOR, BOUNDARY, DIRECT

    directory = {
        "region_rows": torch.tensor([4, 1]),
        "node_ids": list("abcde"),
        "region_member_ptr": torch.tensor([0, 3, 5]),
        "region_member_rows": torch.tensor([0, 2, 3, 0, 3]),
        "region_member_source": torch.tensor(
            [DIRECT | ANCHOR, ANCHOR, BOUNDARY, DIRECT, DIRECT]
        ),
    }
    weights = center_membership(directory, torch.tensor([3, 0, 2]))
    torch.testing.assert_close(
        weights, torch.tensor([[0.0, 1.0], [0.5, 0.5], [0.0, 0.0]])
    )


def test_directed_route_samples_agree_with_independent_arclength():
    pytest.importorskip("torch")
    from cognitive_vln.map_policy.memory_adapter import sample_tree

    rng = np.random.default_rng(7)
    successor = np.array([-9999] + [rng.integers(n) for n in range(1, 256)])
    distances = np.zeros(len(successor))
    for i in range(1, len(distances)):
        distances[i] = distances[successor[i]] + rng.integers(1, 9) * 0.25
    found = sample_tree(distances, successor, 0)
    for start in range(len(distances)):
        nodes = [start]
        while nodes[-1]:
            nodes.append(successor[nodes[-1]])
        expected, _ = route_targets(nodes, distances[start] - distances[nodes])
        assert found[start].tolist() == expected


def test_stage_votes_preserve_endpoint_and_legal_prefix():
    torch = pytest.importorskip("torch")
    from cognitive_vln.map_policy.proposals import stage_votes
    from cognitive_vln.map_policy.waypoints import expected_advance

    costs = torch.tensor([[0.0, 3.0], [torch.inf, 0.0]])
    paths = torch.tensor([[[0, 0, 0, 0], [0, 0, 1, 1]]])
    pred = torch.tensor([[0.2, 0.8]], requires_grad=True)
    prob = stage_votes(pred.log(), paths, costs).exp()
    torch.testing.assert_close(prob[:, -1], pred)
    assert prob[0, 0, 0] > prob[0, 2, 0]
    current = torch.tensor([0])
    gain = expected_advance(costs, current, torch.tensor([[0, 1]]), prob)
    assert gain[0, 1, 0] < 0 < gain[0, 1, -1] and gain[0, 0].eq(0).all()
    gain.sum().backward()
    assert pred.grad.isfinite().all() and pred.grad.norm() > 0


def test_retention_checks_reference_stop_and_movement_separately():
    torch = pytest.importorskip("torch")
    from cognitive_vln.map_policy.losses import retention_loss

    batch = SimpleNamespace(
        inputs={"valid": torch.tensor([[True, True]] * 3 + [[False, False]])},
        targets={
            "stop": torch.tensor([False, False, False, True]),
            "reliable": torch.ones(4, dtype=torch.bool),
            "positive": torch.tensor([[True, False]] * 3 + [[False, False]]),
            "neutral": torch.zeros(4, 2, dtype=torch.bool),
            "optional_stop": torch.zeros(4, dtype=torch.bool),
        },
    )
    ref = SimpleNamespace(
        stop_logit=torch.tensor([-3.0, -3.0, 3.0, 2.0]),
        move_logits=torch.tensor(
            [[3.0, 0.0], [0.0, 3.0], [3.0, 0.0], [-torch.inf, -torch.inf]]
        ),
    )
    output = SimpleNamespace(
        stop_logit=torch.zeros(4, requires_grad=True),
        move_logits=torch.zeros(4, 2, requires_grad=True),
    )
    loss = retention_loss(output, ref, batch, None, 0.25)
    loss.backward()
    assert output.stop_logit.grad[0] > 0 > output.stop_logit.grad[3]
    # Wrong move but correct continue: preserve only the continue decision.
    assert output.stop_logit.grad[1] > 0 and output.move_logits.grad[1].eq(0).all()
    # Wrong STOP but correct conditional move: preserve only the latter.
    assert output.stop_logit.grad[2] == 0 and output.move_logits.grad[2, 0] < 0
    assert output.move_logits.grad[0, 0] < 0 and output.move_logits.grad[3].eq(0).all()

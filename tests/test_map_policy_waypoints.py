import math
from types import SimpleNamespace

import numpy as np
import pytest
from cognitive_vln.map_policy.geometry_graph import Edge, GeometryGraph
from cognitive_vln.map_policy.replay import trace_route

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


def test_distance_bias_ignores_unreachable_and_penalizes_lost_access():
    torch = pytest.importorskip("torch")
    from cognitive_vln.map_policy.waypoints import expected_advance

    travel = torch.tensor(
        [[4.0, math.inf, 1.0], [1.0, math.inf, math.inf], [2.0, math.inf, 2.0]]
    )
    current = torch.tensor([0])
    candidates = torch.tensor([[0, 1, 2]])
    prob = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.25, 0.0, 0.75]]])
    bias = expected_advance(travel, current, candidates, prob)
    torch.testing.assert_close(
        bias, torch.tensor([[[0.0, 0.0, 0.0], [3.0, 0.0, -1.5], [2.0, 0.0, -0.25]]])
    )
    assert expected_advance(travel, current, candidates[:, :0], prob).shape == (1, 0, 3)


def test_masked_heatmap_and_traversal_label_gradients():
    torch = pytest.importorskip("torch")
    from cognitive_vln.map_policy.waypoints import path_losses

    travel = torch.tensor(
        [[0.0, 2.0, math.inf], [2.0, 0.0, math.inf]], dtype=torch.float16
    )
    records = [
        (
            "route",
            {
                "t": 0,
                "label": dict(route=[0, 0, 1, 1], traversed=[True, True, False, False]),
            },
        )
    ]
    logits = torch.tensor([[[0.0, 0.0, -math.inf]] * 4], requires_grad=True)
    passed = torch.zeros(1, 4, requires_grad=True)
    location, traversal, goal = path_losses(
        dict(
            route_logits=logits,
            traversed_logits=passed,
            point_logits=logits,
            region_logits=logits,
            center_regions=torch.eye(3),
        ),
        travel,
        records,
    )
    assert traversal.item() == pytest.approx(math.log(2))
    p = 1 / (1 + math.exp(-2))
    expected = p * math.log(2 * p) + (1 - p) * math.log(2 * (1 - p))
    assert location.item() == pytest.approx(expected)
    assert goal.item() == pytest.approx(expected)
    (location + traversal + goal).backward()
    assert logits.grad.isfinite().all() and (logits.grad[..., 2] == 0).all()
    assert logits.grad[0, 0, 0] < 0 < logits.grad[0, 3, 0]
    assert passed.grad[0, 0] < 0 < passed.grad[0, 3]


def test_waypoints_only_label_training_replay():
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
    graph = GeometryGraph(xyz, list("abcdef"), range(6), c["candidates"])
    for i in range(5):
        graph.add(i, i + 1, Edge([xyz[i], xyz[i + 1]], 1.0))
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
    from cognitive_vln.static_map.map_index import DIRECT, ANCHOR, BOUNDARY

    directory = dict(
        region_rows=torch.tensor([4, 1]),
        node_ids=list("abcde"),
        region_member_ptr=torch.tensor([0, 3, 5]),
        region_member_rows=torch.tensor([0, 2, 3, 0, 3]),
        region_member_source=torch.tensor(
            [DIRECT | ANCHOR, ANCHOR, BOUNDARY, DIRECT, DIRECT]
        ),
    )
    weights = center_membership(directory, torch.tensor([3, 0, 2]))
    torch.testing.assert_close(
        weights, torch.tensor([[0.0, 1.0], [0.5, 0.5], [0.0, 0.0]])
    )


def test_empty_region_target_skips_supervision_without_nan():
    torch = pytest.importorskip("torch")
    from cognitive_vln.map_policy.waypoints import path_losses

    records = [(0, {"t": 16, "label": dict(route=[0] * 4, traversed=[False] * 4)})]
    local = torch.zeros(1, 4, 2, requires_grad=True)
    regional = torch.full((1, 4, 3), -math.inf, requires_grad=True)
    diag = dict(
        route_logits=local,
        point_logits=local,
        region_logits=regional,
        center_regions=torch.zeros(2, 3),
        traversed_logits=torch.zeros(1, 4),
    )
    loc, _, goal = path_losses(diag, torch.tensor([[0.0, math.inf]]), records)
    assert goal.item() == 0
    assert loc.item() == pytest.approx(math.log(2))
    loc.backward()
    assert regional.grad.eq(0).all() and local.grad.isfinite().all()


def test_goal_retrieval_matches_symmetric_cross_entropy_for_unique_goals():
    torch = pytest.importorskip("torch")
    from cognitive_vln.map_policy.waypoints import start_goal_loss

    scores = torch.tensor(
        [[3.0, -1.0, 1.0], [0.0, 2.0, 1.0], [1.0, 2.0, 4.0]], requires_grad=True
    )
    target = torch.arange(3)
    expected = (
        sum(torch.nn.functional.cross_entropy(x, target) for x in (scores, scores.T))
        / 2
    )
    loss = start_goal_loss(scores, torch.eye(3))
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(
        torch.autograd.grad(loss, scores)[0], torch.autograd.grad(expected, scores)[0]
    )


def test_goal_retrieval_shares_positive_mass_and_ignores_missing_centers():
    torch = pytest.importorskip("torch")
    from cognitive_vln.map_policy.waypoints import start_goal_loss

    scores = torch.tensor(
        [[0.0, 0.0, -math.inf], [0.0, 0.0, -math.inf], [-math.inf, 0.0, -math.inf]],
        requires_grad=True,
    )
    heat = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    loss = start_goal_loss(scores, heat)
    # First two routes share a goal. The third cannot reach that goal.
    assert loss.item() == pytest.approx((2 * math.log(2) + math.log(3)) / 6)
    loss.backward()
    assert scores.grad.isfinite().all()
    assert scores.grad[~scores.isfinite()].eq(0).all()
    torch.testing.assert_close(scores.grad[0], scores.grad[1])
    assert scores.grad[0, 0] < 0 and scores.grad[2, 1] < 0
    soft = torch.tensor([[0.75, 0.25, 0.0], [0.75, 0.25, 0.0], [0.0, 1.0, 0.0]])
    calibrated = soft.log().requires_grad_()
    loss = start_goal_loss(calibrated, soft)
    assert abs(loss.item()) < 1e-6
    loss.backward()
    assert calibrated.grad.abs().max() < 1e-6


def test_goal_supervision_uses_only_absolute_start_and_last_waypoint():
    torch = pytest.importorskip("torch")
    from cognitive_vln.map_policy.waypoints import path_losses

    scores = torch.zeros(3, 4, 2, requires_grad=True)
    rows = [
        (
            str(i),
            {"t": t, "label": {"route": [0, 0, 0, i % 2], "traversed": [False] * 4}},
        )
        for i, t in enumerate([0, 0, 16])
    ]
    diag = {
        "route_logits": scores,
        "point_logits": scores,
        "region_logits": scores,
        "center_regions": torch.eye(2),
        "traversed_logits": torch.zeros(3, 4),
    }
    _, _, loss = path_losses(diag, torch.tensor([[0.0, 3.0], [3.0, 0.0]]), rows)
    loss.backward()
    assert scores.grad[:, :-1].eq(0).all() and scores.grad[2].eq(0).all()
    assert scores.grad[0, -1, 0] < 0 < scores.grad[1, -1, 0]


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

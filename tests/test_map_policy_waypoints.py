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


def test_waypoints_only_label_training_replay():
    c = {
        "candidates": {"radius_m": 3.0, "min_move_m": 0.30},
        "navigation": {"success_m": 3.0},
        "labels": {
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
    aligner = SimpleNamespace(
        attach=lambda p: 0,
        route=lambda e, s: (list(range(6)), [0, 5]),
        surface=SimpleNamespace(distance=math.dist),
    )
    e = {"start": xyz[0], "goal": xyz[5], "rotation": [0.0, 0.0, 0.0, 1.0]}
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


def test_same_goal_different_walks_and_no_invented_reverse():
    torch = pytest.importorskip("torch")
    from cognitive_vln.map_policy.memory_adapter import route_index
    from cognitive_vln.map_policy.proposals import hypotheses, route_log_probs

    ids, cost, paths = route_index(
        torch.ones(4, dtype=torch.bool),
        torch.tensor([[0, 1, 0, 2], [1, 3, 2, 3]]),
        torch.tensor([2.5, 2.5, 3.0, 3.0]),
        4,
    )
    m = SimpleNamespace(
        centers=ids,
        travel=cost,
        paths=paths,
        xyz=torch.tensor(
            [[0.0, 0.0, 0.0], [2.0, 0.0, 1.0], [2.0, 0.0, -2.0], [4.0, 0.0, 0.0]]
        ),
    )
    walks, lengths, via = hypotheses(m, torch.tensor([0, 3]))
    dest = int((ids == 3).nonzero().item())
    assert lengths[0, dest] == 5 and lengths[0, 4 + dest] == 6
    assert 1 in walks[0, dest] and 2 in walks[0, dest + 4]
    assert ids[via[0, dest + 4]] == 2
    assert lengths[1].isfinite().sum() == 1
    mass = (
        route_log_probs(torch.zeros_like(lengths), lengths).exp().view(2, 2, 4).sum(1)
    )
    torch.testing.assert_close(mass[0], torch.full((4,), 0.25))
    assert mass[1, dest] == 1


def test_mixture_intervention_changes_move_with_fixed_conditionals():
    torch = pytest.importorskip("torch")
    from cognitive_vln.map_policy.policy import marginal_actions

    score = torch.tensor(
        [[[4.0, -1.0, 100.0], [-1.0, 4.0, 100.0]], [[2.0, 3.0, 4.0], [1.0, 0.0, 2.0]]],
        requires_grad=True,
    )
    mask = torch.tensor([[True, True, False], [False] * 3])
    p = torch.tensor([[0.85, 0.15], [0.2, 0.8]], requires_grad=True)
    a = marginal_actions(p.log(), score, mask)
    b = marginal_actions(p.flip(1).log(), score, mask)
    assert a[0].argmax() == 0 and b[0].argmax() == 1
    assert a[~mask].isneginf().all()
    torch.testing.assert_close(a.exp().sum(1), torch.tensor([1.0, 0.0]))
    (-a[0, 0]).backward()
    assert torch.isfinite(score.grad).all() and torch.isfinite(p.grad).all()
    assert score.grad[1].count_nonzero() == 0
    assert marginal_actions(p.log(), score[:, :, :0], mask[:, :0]).shape == (2, 0)

import math

import numpy as np
import pytest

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
    centers, costs = route_index(valid, edges, lengths, 4)
    assert costs.dtype == torch.float16
    assert set(centers.tolist()) == {0, 1, 2, 3}
    assert costs[0, centers == 2].item() == 2
    assert costs[2, centers == 0].isinf().all()
    assert costs[~valid].isinf().all()
    # A small limit may still need extra centers for one-way or isolated points.
    _, few = route_index(valid, edges, lengths, 1)
    assert few[valid].isfinite().any(1).all()
    isolated, table = route_index(valid, edges[:, :0], lengths[:0], 1)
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
            {"label": dict(route=[0, 0, 1, 1], traversed=[True, True, False, False])},
        )
    ]
    logits = torch.tensor([[[0.0, 0.0, -math.inf]] * 4], requires_grad=True)
    passed = torch.zeros(1, 4, requires_grad=True)
    location, traversal = path_losses(
        dict(route_logits=logits, traversed_logits=passed), travel, records
    )
    assert traversal.item() == pytest.approx(math.log(2))
    p = 1 / (1 + math.exp(-2))
    expected = p * math.log(2 * p) + (1 - p) * math.log(2 * (1 - p))
    assert location.item() == pytest.approx(expected)
    (location + traversal).backward()
    assert logits.grad.isfinite().all() and (logits.grad[..., 2] == 0).all()
    assert logits.grad[0, 0, 0] < 0 < logits.grad[0, 3, 0]
    assert passed.grad[0, 0] < 0 < passed.grad[0, 3]

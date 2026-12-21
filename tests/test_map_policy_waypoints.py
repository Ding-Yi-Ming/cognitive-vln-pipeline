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
    centers, costs, paths = route_index(valid, edges, lengths, 4, 6)
    assert paths[0, centers == 2].tolist() == [[0, 1, 1, 1, 2]]
    assert (paths[2, centers == 0] == -1).all()
    assert costs.dtype == torch.float16
    assert set(centers.tolist()) == {0, 1, 2, 3}
    assert costs[0, centers == 2].item() == 2
    assert costs[2, centers == 0].isinf().all()
    assert costs[~valid].isinf().all()
    # A small limit may still need extra centers for one-way or isolated points.
    _, few, _ = route_index(valid, edges, lengths, 1, 6)
    assert few[valid].isfinite().any(1).all()
    isolated, table, _ = route_index(valid, edges[:, :0], lengths[:0], 1, 6)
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
    prior = logits[:, 0].detach().clone().requires_grad_()
    location, traversal, ranking = path_losses(
        dict(route_logits=logits, traversed_logits=passed, path_logits=prior),
        travel,
        records,
    )
    assert traversal.item() == pytest.approx(math.log(2))
    p = 1 / (1 + math.exp(-2))
    expected = p * math.log(2 * p) + (1 - p) * math.log(2 * (1 - p))
    assert location.item() == pytest.approx(expected)
    assert ranking.item() == pytest.approx(expected)
    (location + traversal + ranking).backward()
    assert prior.grad.isfinite().all() and prior.grad[0, 1] < 0 < prior.grad[0, 0]
    assert prior.grad[0, 2] == 0
    assert logits.grad.isfinite().all() and (logits.grad[..., 2] == 0).all()
    assert logits.grad[0, 0, 0] < 0 < logits.grad[0, 3, 0]
    assert passed.grad[0, 0] < 0 < passed.grad[0, 3]


def test_directed_chain_uses_distance_not_hop_count():
    pytest.importorskip("torch")
    from cognitive_vln.map_policy.memory_adapter import path_samples

    # A 6m path with two long edges. At the 3m tie, take the earlier node.
    remaining = np.array([6.0, 5.85, 4.0, 2.0, 1.0, 0.0, np.inf])
    nxt = np.array([1, 2, 3, 4, 5, -9999, -9999])
    rows = path_samples(remaining, nxt, 6)
    assert rows[0].tolist() == [1, 2, 2, 3, 4]
    assert rows[5].tolist() == [5] * 5
    assert rows[6].tolist() == [-1] * 5
    distances = np.arange(129, dtype=float)[::-1]
    parent = np.arange(1, 130)
    parent[-1] = -9999
    np.testing.assert_array_equal(path_samples(distances, parent, 4)[0], [32, 64, 96])


def test_causal_path_matching_respects_word_padding_and_future_edges():
    torch = pytest.importorskip("torch")
    from cognitive_vln.map_policy.paths import MatchLayer

    torch.manual_seed(4)
    layer = MatchLayer(16, 4, 0.0).eval()
    x = torch.randn(2, 3, 7, 16)
    words = torch.randn(2, 5, 16)
    mask = torch.tensor([[True] * 4 + [False], [True] * 3 + [False] * 2])
    causal = torch.ones(7, 7, dtype=torch.bool).triu(1)
    y = layer(x, words, mask, causal)
    x[:, :, 4:] = torch.randn_like(x[:, :, 4:])
    words[~mask] = torch.randn_like(words[~mask])
    z = layer(x, words, mask, causal)
    torch.testing.assert_close(y[:, :, :4], z[:, :, :4])
    assert not torch.allclose(y[:, :, 4:], z[:, :, 4:])

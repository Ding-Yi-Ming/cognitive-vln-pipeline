import torch

from scripts.probe_map_policy_readout import Readout, features, metrics, objective


def test_readout_masks_raw_and_encoded_sources_independently():
    data = {k: torch.randn(5, 9, 768) for k in ("text", "native", "projected")}
    data["available"] = torch.ones(5, 9, dtype=torch.bool)
    data["available"][1, 3] = False
    for key, indices in {
        "rooms": [0],
        "objects": list(range(1, 9)),
        "geometry": [],
        "text": list(range(9)),
    }.items():
        expected = torch.zeros(5, 9, dtype=torch.bool)
        expected[:, indices] = True
        expected &= data["available"]
        values, mask = features(data, key)
        assert torch.equal(mask, expected)
        assert torch.equal(data["text"][mask], values[mask])
        assert not values[~mask].any()
    for name in ("native", "projected"):
        values, mask = features(data, name)
        assert torch.equal(data[name][mask], values[mask])
        assert not values[~mask].any()


def test_readout_ignores_hidden_semantics_and_unreachable_candidates():
    torch.manual_seed(7)
    model = Readout(32).eval()
    visible = torch.tensor([[True, False, True], [False, True, True]])
    x = (
        torch.randn(2, 5, 768),
        torch.zeros(2, 5, dtype=torch.bool),
        torch.randn(2, 3, 36),
        visible,
        torch.eye(3).expand(2, 3, 3),
    )
    mask = torch.zeros(3, 9, dtype=torch.bool)
    a = model(*x, torch.randn(3, 9, 768), mask, torch.randn(3, 9, 3))
    b = model(*x, torch.randn(3, 9, 768), mask, torch.randn(3, 9, 3))
    torch.testing.assert_close(a, b)
    assert a[~visible].isneginf().all()
    target = torch.rand(2, 3, 2)
    target[~visible] = torch.inf
    loss = objective(a, target)
    loss.backward()
    assert loss.isfinite() and all(
        p.grad is None or p.grad.isfinite().all() for p in model.parameters()
    )


def test_readout_metrics_use_both_strict_distance_thresholds():
    target = torch.tensor([[[2.0, 1.0], [3.0, 0.0]], [[2.0, 1.5], [1.0, 1.0]]])
    assert metrics(torch.tensor([[0.0, 1.0], [2.0, 0.0]]), target).tolist() == [
        [False, False],
        [True, False],
    ]

"""Check the training-only targets independently of the C8 simulator."""

import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from scripts.c8_route_supervision import (
    demo_localization,
    localization,
    online_localization,
    prefix_weights,
)


def demonstration(route, length):
    return SimpleNamespace(
        eid="rxr/4",
        scene="building",
        samples=[{"label": {"route": list(route)}} for _ in range(length)],
    )


def test_directed_centers_do_not_relabel_unreachable_or_boundary_targets():
    # The third center is spatially closest but unreachable from the start.
    logits = torch.tensor([[[0.0, 0.0, -math.inf]] * 3], requires_grad=True)
    distances = torch.tensor([[1.0, 2.0, 0.0], [3.0, 5.0, 0.0], [math.inf] * 3])
    loss, covered = localization(logits, distances, torch.tensor([[0, 1, 2]]), 3)
    assert covered.tolist() == [[True, False, False]]
    left = 1 / (1 + math.exp(-1.5))
    kl = left * math.log(2 * left) + (1 - left) * math.log(2 * (1 - left))
    torch.testing.assert_close(loss, torch.tensor([[kl, 0.0, 0.0]]))
    loss.sum().backward()
    torch.testing.assert_close(
        logits.grad[0, 0], torch.tensor([0.5 - left, left - 0.5, 0.0])
    )
    assert logits.grad[0, 1:].abs().sum() == 0


def test_repeated_prefixes_and_map_gaps_do_not_change_task_weight():
    demos = [demonstration([0, 1, 0, 1], 2), demonstration([1, 1, 1, 2], 1)]
    z = torch.zeros(3, 4, 2, requires_grad=True)
    dist = torch.tensor([[0.0, math.inf], [math.inf, 0.0], [4.0, 5.0]])
    costs, gaps = demo_localization(z, dist, demos, torch.tensor([0, 0, 1]), 3)
    torch.testing.assert_close(costs, torch.full((2,), math.log(2)))
    assert gaps.tolist() == [0, 1]
    costs.sum().backward()
    assert z.grad[0, 0, 0] < 0 and z.grad[0, 1, 0] > 0
    assert z.grad[2, 3].abs().sum() == 0
    torch.testing.assert_close(z.grad[:2].abs().sum(), z.grad[2:].abs().sum())
    demos[0].samples[1]["label"]["route"][1] = 0
    with pytest.raises(ValueError):
        demo_localization(z, dist, demos, torch.tensor([0, 0, 1]), 3)


def test_online_uses_expert_destination_for_all_detours_and_detaches_survival():
    demo = demonstration([0, 0, 0, 1], 1)
    lanes = [
        SimpleNamespace(
            trace=SimpleNamespace(eid=demo.eid, scene=demo.scene), slots=[1] * n
        )
        for n in (3, 1)
    ]
    stop = torch.tensor([[0.5, 1.0, 0.0], [1.0, 0.0, 0.0]], requires_grad=True)
    mask = torch.tensor([[True, True, True], [True, False, False]])
    weights = prefix_weights(stop, mask)
    torch.testing.assert_close(weights, torch.tensor([1 / 3, 1 / 6, 0.0, 1 / 2]))
    logits = torch.zeros((4, 2), requires_grad=True)
    dist = torch.tensor([[0.0, math.inf], [math.inf, 0.0]])
    loss, gap = online_localization(logits, weights, dist, demo, lanes, 3)
    assert not gap and math.isclose(loss.item(), math.log(2), rel_tol=1e-5)
    loss.backward()
    assert stop.grad is None
    torch.testing.assert_close(logits.grad[:, 1], -0.5 * weights)
    lanes[1].trace.eid = "other"
    with pytest.raises(ValueError):
        online_localization(logits, weights, dist, demo, lanes, 3)
    with pytest.raises(ValueError):
        prefix_weights(stop, torch.tensor([[True, False, True], [True, False, False]]))


@pytest.mark.parametrize("fault", ["bad_index", "nan", "empty", "bad_distance"])
def test_invalid_scores_and_indices_are_rejected(fault):
    target = torch.tensor([[0]])
    z = torch.zeros(1, 1, 2)
    d = torch.zeros(1, 2)
    if fault == "bad_index":
        target.fill_(-1)
    elif fault == "nan":
        z[0, 0, 0] = math.nan
    elif fault == "empty":
        z.fill_(-math.inf)
    elif fault == "bad_distance":
        d[0, 0] = -1.0
    with pytest.raises(ValueError):
        localization(z, d, target, 3)

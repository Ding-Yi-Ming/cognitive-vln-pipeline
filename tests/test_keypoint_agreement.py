"""Only verified descriptions of a common full itinerary share decisions."""
from math import log
from types import SimpleNamespace

import pytest
import torch

from keypoint_agreement import agreement_loss, agreement_pairs


def demo(eid="1", scene="house", route=(7, 8, 10), count=2, **pose):
    q = [0., 0., 0., 1.]
    first = dict(t=0, start=7, node=7, initial_rotation=q, rotation=q, position=[1., 0., 2.])
    return SimpleNamespace(eid=eid, scene=scene, samples=[dict(first, **pose)],
                           route=route, cost=[count])


def paired(rows):
    return agreement_pairs(rows, {r.eid: {10, 11} for r in rows}, "cpu")


def test_pairs_are_source_pure_and_preserve_input_order():
    ids = ["1", "rxr/1", "2", "rewrite/rxr/1", "rewrite/1", "rxr/2"]
    mask = paired([demo(i) for i in ids])
    assert mask.dtype == torch.bool and mask.shape == (6, 6)
    assert torch.equal(mask, mask.T) and not mask.diag().any()
    assert mask.tolist() == [[i != j and ("rxr/" in i) == ("rxr/" in j) for j in ids]
                              for i in ids]
    assert paired([]).shape == (0, 0)
    assert not paired([demo()]).any()
    assert not paired([demo(), demo(), demo("2")]).any()


@pytest.mark.parametrize("eid", [
    "geometry/room/1", "geometry/room/1/via/prefix", "envdrop_geometry/room/2",
    "scale/1", "landmarks/1", "composed/1", "gemini/1", "heldout/1",
    "rxr/", "rewrite/geometry/room/2", "rewrite/rewrite/1", "1/extra",
])
def test_generated_and_unrecognized_sources_are_not_positive_pairs(eid):
    assert not paired([demo(), demo(eid)]).any()


@pytest.mark.parametrize("change", [
    dict(scene="other"), dict(start=8), dict(node=8), dict(position=[2., 0., 1.]),
    dict(route=(7, 9, 10)), dict(route=(7, 8, 7, 8, 10)), dict(route=(7, 8, 11)),
    dict(route=(7, 8)), dict(route=(7,)), dict(count=1), dict(t=1),
    dict(initial_rotation=[0., 1., 0., 0.], rotation=[0., 1., 0., 0.]),
    dict(rotation=[0., 1., 0., 0.]), dict(position=[float("nan"), 0., 2.]),
])
def test_shared_start_or_end_is_not_enough(change):
    assert not paired([demo(), demo("2", **change)]).any()


def test_shared_route_still_needs_same_verified_stop_set():
    rows = [demo(), demo("2")]
    for sites in ({"1": {10}}, {"1": {10}, "2": {11}}, {"1": {10}, "2": {10, 11}},
                  {"1": {11}, "2": {11}}):
        assert not agreement_pairs(rows, sites, "cpu").any()
    assert agreement_pairs(rows, {"1": [10, 11], "2": [11, 10]}, "cpu")[0, 1]


def reference_js(p):
    centre = p.mean(0)
    return (p * (p.log() - centre.log())).sum(1).mean() / log(len(p))


def test_equal_weight_per_task_and_decision_including_empty_plan_class():
    mask = paired([demo("1"), demo("2"), demo("rxr/1"), demo("rxr/2"), demo("rxr/3")])
    probabilities = torch.tensor([[.7, .3], [.2, .8], [.8, .2], [.1, .9], [.3, .7]])
    goals = probabilities.log().requires_grad_()
    counts = torch.zeros(5, 3, requires_grad=True)
    result = agreement_loss(goals, counts, mask)
    expected = (reference_js(probabilities[:2]) + reference_js(probabilities[2:])) / 4
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(agreement_loss(counts, goals, mask), expected)
    result.backward()
    assert goals.grad[0, 0] > 0 and goals.grad[1, 0] < 0
    assert counts.grad.abs().max() < 1.e-7


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_masked_points_zero_gradients_and_no_cross_group_effects(dtype):
    mask = paired([demo("1"), demo("2"), demo("3"), demo("4"), demo("5"), demo("6")])
    dest = torch.tensor([[1., 3., -torch.inf], [2., -1., -torch.inf],
                         [-torch.inf]*3, [float("nan"), 1., 2.],
                         [1., float("inf"), 0.], [3., -torch.inf, 4.]],
                        dtype=dtype, requires_grad=True)
    count = torch.tensor([[0., 3.], [3., 0.]] * 3, dtype=dtype, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = agreement_loss(dest, count, mask)
    assert result.dtype == torch.float32 and 0. < result < 1.
    torch.testing.assert_close(result, agreement_loss(dest[:2, :2], count[:2], mask[:2, :2]))
    result.backward()
    for grad in (dest.grad, count.grad):
        assert grad.isfinite().all() and grad[:2].abs().sum() > 0
        assert not grad[2:].count_nonzero()
    assert not dest.grad[:, 2].count_nonzero()


def test_no_pairs_and_invalid_rows_are_exact_differentiable_zero():
    for n in (0, 1, 4):
        a = torch.full((n, 5), -torch.inf, requires_grad=True)
        b = torch.randn(n, 4, requires_grad=True)
        result = agreement_loss(a, b, torch.ones(n, n, dtype=torch.bool))
        result.backward()
        assert result.item() == 0 and not a.grad.count_nonzero() and not b.grad.count_nonzero()


def test_mask_is_a_live_input_and_extreme_logits_have_finite_gradients():
    m = torch.zeros(2, 2, dtype=torch.bool)
    x = torch.tensor([[500., -500.], [-500., 500.]], requires_grad=True)
    y = torch.tensor([[1., 0.], [0., 1.]], requires_grad=True)
    loss = agreement_loss(x, y, m)
    loss.backward()
    assert loss.item() == 0 and not x.grad.count_nonzero() and not y.grad.count_nonzero()
    m.copy_(paired([demo(), demo("2")]))
    loss = agreement_loss(x, y, m)
    loss.backward()
    assert .5 < loss < 1. and x.grad.isfinite().all() and y.grad.isfinite().all()
    assert y.grad[0, 0] > 0 and y.grad[1, 0] < 0
    assert agreement_loss(x, x, m).item() == pytest.approx(1.)
    assert agreement_loss(y[:1].expand(2, -1), y[:1].expand(2, -1), m).item() == pytest.approx(0.)


def test_wrong_shape_and_numeric_masks_fail():
    x = torch.zeros(2, 3)
    with pytest.raises(ValueError):
        agreement_loss(x, x, torch.zeros(2, 2))
    with pytest.raises(ValueError):
        agreement_loss(x, x[:1], torch.zeros(2, 2, dtype=torch.bool))

"""Training feedback must follow the same discrete executor as deployment."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import keypoint_grpo as pg
from cognitive_vln.map_policy.geometry_graph import Edge, GeometryGraph
from cognitive_vln.map_policy.rollout import Start
from cognitive_vln.map_policy.scoring import ndtw, resample
from keypoint_paths import PointIndex
from rxr_fit_pool import phase_status


def test_advantages_are_local_and_padding_and_constant_groups_are_silent():
    p = torch.randn(4, 3, requires_grad=True)
    active = torch.tensor([[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 1, 0]], dtype=torch.bool)
    loss, a = pg.group_loss(p, active, torch.tensor([[.01, .01], [0., 1.]]))
    torch.testing.assert_close(a[0], torch.zeros(2))
    assert a[1, 1] == pytest.approx(.5 / (2**-.5 + .0001))
    loss.backward()
    assert p.grad[:2].count_nonzero() == 0 and p.grad[3, 2] == 0
    assert p.grad[2].min() > 0 and p.grad[3, :2].max() < 0
    torch.testing.assert_close(p.grad[2].sum(), -p.grad[3].sum())
    with pytest.raises(ValueError):
        pg.group_loss(p, active, torch.ones(4, 1))


def test_terminal_uses_directed_coverage_turns_use_logits():
    x = torch.tensor([[2., 1.9, 1.8, -torch.inf]]*2, requires_grad=True)
    nearby = torch.eye(4)
    nearby[1, 2] = 1.
    nearby[3] = 1.
    scores = pg.point_logits(x, torch.tensor([True, False]), nearby)
    assert scores.argmax(1).tolist() == [1, 0]
    assert scores.softmax(1)[:, 3].count_nonzero() == 0
    scores.log_softmax(-1)[0, 1].backward()
    assert torch.isfinite(x.grad).all() and x.grad[0, 2] > 0 and x.grad[0, 3] == 0


def test_executor_stops_at_actual_end_checks_budget_and_keeps_edge_raster():
    xyz = np.array([[0., 0., 0.], [0., 0., -5.], [5., 0., -5.]])
    graph = GeometryGraph(xyz, ["a", "b", "c"], range(3), dict(radius_m=15., min_move_m=.3))
    for a, b in [(0, 1), (1, 2)]:
        graph.add(a, b, Edge(xyz[[a, b]].tolist(), 5.))
    index = PointIndex(graph)
    start = Start("x", 0, [0., 0., 0., 1.], None)
    ref = resample(xyz)
    assert pg.score(index, start, (1, 1, 2), 2, ref, {2}, 3.) == (True, 1., "STOP")
    result = pg.score(index, start, (2,), 1, ref, {1, 2}, 3.)
    assert result == (False, ndtw(xyz[:2], xyz, 3.), "MOVE_LIMIT")
    assert pg.score(index, start, (2,), 2, ref, {1}, 3.)[0] is False
    assert pg.score(index, start, (), 2, ref, {0}, 3.) == (True, ndtw(xyz[:1], xyz, 3.), "STOP")
    assert pg.score(index, start, None, 2, ref, {0}, 3.) == (False, 0., "INCOMPLETE")


@pytest.mark.parametrize("width", [1, 3, 13])
def test_joint_sampling_length_padding_rng_and_gradient(width):
    # The second departure cannot move even when the count head prefers GO.
    ctx = SimpleNamespace(here=torch.tensor([0, 0]), depth=torch.tensor([[0, 1, 1, 1]]*2),
                          reachable=torch.tensor([[True]*4, [True, False, False, False]]),
                          index=SimpleNamespace(rows=[3, 5, 7, 8]), keys=None,
                          remaining=torch.tensor([117, 117]))
    logits = torch.tensor([-torch.inf, 1., .7, .3], requires_grad=True)
    count = torch.tensor([[0.] + [-100.]* (width-1) + [50.]]*2, requires_grad=True)
    net = SimpleNamespace(training=False, count_logits=lambda x: count,
                          navigation=lambda state, previous, *args, **kwargs:
                              logits.expand(*previous.shape, 4))
    geom = (torch.ones((4,4), dtype=torch.bool), torch.eye(4))
    rng = torch.get_rng_state()
    plans, logp, active = pg.sample(net, ctx, geom, torch.Generator().manual_seed(43))
    assert torch.equal(torch.get_rng_state(), rng)
    assert plans[4:] == [()]*4
    assert all(len(row) == width and set(row) <= {5, 7, 8} for row in plans[:4])
    assert active[:4].all() and active[4:].sum() == 4 and logp.isfinite().all()
    (-logp.sum()).backward()
    assert logits.grad.isfinite().all() and logits.grad.norm() > 0
    assert count.grad.isfinite().all() and count.grad[1].count_nonzero() == 0


def test_feedback_has_two_real_epochs_without_losing_global_best():
    def row(i, k, groups=0):
        scores = dict(split="val_unseen", episodes=1839, success=k/1839,
                      spl=.43, ndtw=.56, counts=dict(success=k))
        return dict(tag=f"joint-{i:02d}", phase="joint", r2r=scores, training=dict(rl_batches=groups))

    rows = [row(i, 1100) for i in range(1, 4)]
    assert phase_status(rows, "joint")["stop"]
    rows.append(row(4, 1098, 3))
    assert not phase_status(rows, "joint")["stop"]
    rows.append(row(5, 1099, 2))
    status = phase_status(rows, "joint")
    assert status["best"] == "joint-01" and status["stop"]

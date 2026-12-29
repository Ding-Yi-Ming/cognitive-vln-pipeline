"""Training feedback must follow the same discrete executor as deployment."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import keypoint_grpo as pg
from cognitive_vln.map_policy.geometry_graph import Edge, GeometryGraph
from cognitive_vln.map_policy.rollout import Start
from keypoint_paths import PointIndex
from rxr_fit_pool import phase_status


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


def test_executor_rewards_the_actual_stop_and_checks_budget():
    xyz = np.array([[0., 0., 0.], [0., 0., -5.], [5., 0., -5.]])
    graph = GeometryGraph(xyz, ["a", "b", "c"], range(3), dict(radius_m=15., min_move_m=.3))
    for a, b in [(0, 1), (1, 2)]:
        graph.add(a, b, Edge(xyz[[a, b]].tolist(), 5.))
    index = PointIndex(graph)
    start = Start("x", 0, [0., 0., 0., 1.], None)
    assert pg.score(index, start, (1, 1, 2), 2, {2}) == (True, "STOP")
    result = pg.score(index, start, (2,), 1, {1, 2})
    assert result == (False, "MOVE_LIMIT")
    assert pg.score(index, start, (2,), 2, {1})[0] is False
    assert pg.score(index, start, (), 2, {0}) == (True, "STOP")
    assert pg.score(index, start, None, 2, {0}) == (False, "INCOMPLETE")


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
    plans, logp, active, terminal = pg.sample(net, ctx, geom, torch.Generator().manual_seed(43))
    assert torch.equal(torch.get_rng_state(), rng)
    assert terminal.sum(1).tolist() == [1]*4 + [0]*4
    assert not terminal[:, 0].any()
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

    rows = [row(i, 1100) for i in range(1, 7)]
    assert phase_status(rows, "joint")["stop"]
    rows.append(row(7, 1098, 3))
    assert not phase_status(rows, "joint")["stop"]
    rows.append(row(8, 1099, 2))
    status = phase_status(rows, "joint")
    assert status["best"] == "joint-01" and status["stop"]

@pytest.mark.parametrize("stop_first", [True, False])
def test_branch_at_actual_endpoint_reveal_and_exclude_other_decisions(stop_first):
    state = SimpleNamespace(here=torch.tensor([0]), depth=torch.tensor([[0, 1, 1, 1]]),
                            reachable=torch.ones((1, 4), dtype=torch.bool),
                            index=SimpleNamespace(rows=[3, 5, 7, 8]), keys=None,
                            remaining=torch.tensor([117]))
    length = torch.tensor([[-100., -100., 50.]], requires_grad=True)
    x = torch.tensor([[-torch.inf, 1., 1., 1.], [-torch.inf, 1., 1., 1.]])
    x[int(stop_first), 1] = 1.8
    x.requires_grad_()
    net = SimpleNamespace(training=False, count_logits=lambda _: length,
                          navigation=lambda _, prev, *args, **kw: x.expand(len(prev), -1, -1))
    geo = torch.ones((4,4), dtype=torch.bool), torch.eye(4)
    plans, logp, live, end = pg.sample(net, state, geo, torch.Generator().manual_seed(5),
                                       branch_endpoints=True)
    assert live.all() and end.nonzero()[:,1].tolist() == [1 if stop_first else 2]*4
    if not stop_first:
        assert len({q[0] for q in plans}) == 1
    logp.retain_grad()
    hits = torch.tensor([[True, False, True, False]])
    loss, advantage = pg.success_loss(logp, live, hits, credit=end)
    loss.backward()
    torch.testing.assert_close(logp.grad[end], -advantage.flatten()/live.sum())
    assert logp.grad[~end].count_nonzero() == 0 and logp.grad[end].count_nonzero() == 4
    assert length.grad.count_nonzero() == 0 and x.grad[0].count_nonzero() == 0

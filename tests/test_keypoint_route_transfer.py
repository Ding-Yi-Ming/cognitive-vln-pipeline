"""Invariants for extra semantic routes and on-policy diffusion corrections."""

from types import SimpleNamespace as N

import numpy as np
import pytest
import torch

import keypoint_added_routes as added
import keypoint_grpo as pg
import keypoint_plan_recovery as recovery
from cognitive_vln.map_policy.geometry_graph import Edge, GeometryGraph
from keypoint_paths import PointIndex
from keypoint_transfer_pool import targets


def graph():
    xyz = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [1, 0, 1], [4, 0, 1]], dtype=float)
    g = GeometryGraph(xyz, list("abcde"), range(len(xyz)), dict(radius_m=3, min_move_m=.1))
    for a, b in [(0, 1), (1, 2), (0, 3), (3, 2)]:
        for u, v in [(a, b), (b, a)]:
            g.add(u, v, Edge([xyz[u], xyz[v]], float(np.linalg.norm(xyz[u]-xyz[v]))))
    return PointIndex(g)


def test_signed_rewards_leave_relative_preferences_unchanged():
    y = torch.tensor([[False]*4, [True]*4, [False, True, False, False]])
    logp = torch.zeros(12, 2, requires_grad=True)
    loss, a = pg.success_loss(logp, torch.ones_like(logp, dtype=torch.bool), y)
    old = (y.float()-y.float().mean(1, keepdim=True))/(y.float().std(1, keepdim=True)+1.e-4)
    torch.testing.assert_close(a, old)
    assert a[:2].count_nonzero() == 0 and a[2, 0] < 0 < a[2, 1]
    loss.backward()
    assert logp.grad[:8].count_nonzero() == 0


def test_first_incompatible_action_is_in_reveal_order_and_budget():
    idx = graph()
    assert recovery.first_error(idx, 0, (1, 3), [1, 0], {2}, 3, [3, 2]) == (0, [2], "terminal")
    assert recovery.first_error(idx, 0, (1, 3), [0, 1], {2}, 3, [3, 2]) == (0, [3], "turn")
    # Sliding a boundary within the same physical path needs no correction.
    assert recovery.first_error(idx, 0, (1, 2), [0, 1], {2}, 3, [2, 2]) is None
    assert recovery.first_error(idx, 0, (3,), [0], {2}, 2, None) == (0, [2], "terminal")
    assert recovery.first_error(idx, 0, (3,), [0], {2}, 1, None) is None
    assert recovery.valid_stops(idx, 0, [1], 1, {1, 2, 4}) == [1]
    with pytest.raises(ValueError, match="cannot be executed"):
        recovery.first_error(idx, 0, (3,), [0], {2}, 1, [2])


def test_all_failed_has_negative_feedback_at_the_actual_reveal_only():
    raw = torch.tensor([[1., 2., 0., 4., -torch.inf]]*2, requires_grad=True)
    state = N(index=graph(), here=torch.tensor([0, 0]), destination=raw)
    batch = N(labels=None, starts=[N(node=0, eid=i) for i in (0, 1)])
    groups = [[None, N(points=(3,))]]*2
    reveals = [(torch.tensor([0, 0]), raw)]
    loss, counts, trace = recovery.correct(state, batch, groups, [0], {0: {1, 2}}, 3, reveals, True)
    assert counts == {"terminal": 1} and trace[0]["slot"] == 0
    loss.backward()
    assert raw.grad[0, 3] > 0 and (raw.grad[0, [1, 2]] < 0).all()
    assert raw.grad[1].count_nonzero() == 0 and torch.isfinite(raw.grad).all()


def test_empty_or_masked_rollouts_use_only_real_destination():
    logits = torch.zeros(2, 5, requires_grad=True)
    state = N(index=graph(), here=torch.tensor([0, 0]), destination=logits)
    batch = N(labels=None, starts=[N(node=0, eid=i) for i in (0, 1)])
    groups = [[None, N(points=())], [None, N(points=(3,))]]
    reveals = [(torch.tensor([0, 0]), torch.full_like(logits, -torch.inf))]
    loss, counts, trace = recovery.correct(state, batch, groups, [0, 1], {0: {1}, 1: {2}}, 3, reveals, True)
    assert counts == {"destination_only": 2} and not trace
    loss.backward()
    assert logits.grad[0, 1] < 0 and logits.grad[1, 2] < 0


def test_single_and_multi_are_both_retained_and_disjoint_per_cycle():
    import random

    idx = graph()
    single = targets(idx, [0, 1, 2], [2], random.Random(0))
    multi = targets(idx, [0, 3, 2], [2], random.Random(0))
    assert single["labels"] == [2] and multi["labels"] == [3, 2]
    batch = [dict(x, id=i, rotation=[0, 0, 0, 1]) for i, x in enumerate([single, multi])]
    _, (y, opts, sites) = added.collate(batch, [4, 5], "cpu")
    assert y.tolist() == [[2, -1], [3, 2]] and sites.tolist() == [[2], [2]]
    assert opts[0, 1].max() == -1
    for src, period in added.CYCLE.items():
        rows = list(range(45))
        samples = [x for e in range(1, period+1) for x in added.shard(rows.copy(), src, "s", e)]
        assert sorted(samples) == rows


def test_equal_update_count_without_dropping_a_small_building():
    groups = [("scale", s, [dict(text="a"*j, i=(s, j)) for j in range(n)])
              for s, n in [("tiny", 1), ("large", 90), ("medium", 21)]]
    schedule = added.divide(groups, 10, 1)
    assert len(schedule) == 10 and all(rows for _, _, rows in schedule)
    assert sorted(r["i"] for _, _, batch in schedule for r in batch) == sorted(
        r["i"] for _, _, rows in groups for r in rows)

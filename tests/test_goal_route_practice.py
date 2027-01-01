"""Paired decisions and the real-command reference share only a train scene."""
from types import SimpleNamespace

import pytest
import torch

from goal_route_direction import direction_objective, paired_preference, winning_action
from goal_route_practice import practice_schedule, reference_loss


def case(i, sign):
    return SimpleNamespace(eid=i, kind="paired", start=1, rotation=[0, 0, 0, 1],
                           text="Go left." if sign == -1 else "Go right.", target=sign)


def test_preference_votes_once_per_side_and_ignores_disconnected_points():
    mask = torch.tensor([[True, True, False, False], [False, False, True, False]])
    logits = torch.tensor([[1., 1., 4., -torch.inf], [1., 1., 4., -torch.inf]], requires_grad=True)
    loss = paired_preference(logits, mask)
    torch.testing.assert_close(loss, torch.log(torch.tensor([2., 2.])))
    loss.sum().backward()
    assert (logits.grad[mask] < 0).all()
    assert not logits.grad[:, 3].any()
    torch.testing.assert_close(logits.grad[0], -logits.grad[1])


def test_marginal_probability_is_not_enough_for_greedy_decisions():
    x = torch.tensor([[1., 1., 1.5, 0.]], requires_grad=True)
    use = torch.tensor([[True, True, False, False]])
    assert x.softmax(1)[use].sum() > x.softmax(1)[0, 2]
    winning_action(x, use).backward()
    assert x.grad[0, 2] > 0 and x.grad[0, 3] == 0 and (x.grad[use] < 0).all()


def test_unrelated_instructions_cannot_supply_opposite_cue():
    mask = torch.eye(2).bool()
    x = torch.zeros(2, 2)
    with pytest.raises(ValueError, match="Unmatched"):
        direction_objective(x, x, [case("a", -1), case("b", 1)], mask, 4)
    full = SimpleNamespace(kind="full")
    value, _ = direction_objective(x, x, [full, full], mask, 4)
    paired, _ = direction_objective(x, x, [case("a", -1), case("a", 1)], mask, 4)
    torch.testing.assert_close(paired-value, paired_preference(x, mask))


def test_anchor_kl_with_masked_nodes_and_horizon():
    src = torch.tensor([[1., -1., -torch.inf]])
    dest = src.clone().requires_grad_()
    length = torch.tensor([[-1., 1.]], requires_grad=True)
    loss = reference_loss((dest, length), (src, length.detach()))
    torch.testing.assert_close(loss, torch.zeros(()))
    loss = reference_loss((dest, length), (src, -length.detach()))
    assert loss > 0
    loss.backward()
    assert dest.grad.isfinite().all() and dest.grad[0, 2] == 0
    assert length.grad[0, 0] < 0


def test_practice_only_draws_real_training_ids_from_matching_scene():
    samples = {f"{s}{i}": (s, {}) for s in "ab" for i in range(7)}
    rows = {eid: [case(eid, -1), case(eid, 1)]*2 for eid in samples if eid[1] != "6"}
    rows["validation"] = [case("v", -1), case("v", 1)]*2
    plan = practice_schedule(rows, samples, 7, 5)
    assert len(plan) == 5 and plan == practice_schedule(rows, samples, 7, 5)
    assert {r["scene"] for r in plan} == {"a", "b"}
    for b in plan:
        assert len(set(b["ids"])) == len(set(b["keep"])) == 4
        assert all(i in samples and samples[i][0] == b["scene"] for i in b["ids"] + b["keep"])

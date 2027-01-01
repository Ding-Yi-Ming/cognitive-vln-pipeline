"""Paired decisions and the real-command reference share only a train scene."""
from types import SimpleNamespace

import pytest
import torch

from goal_route_direction import direction_objective, paired_preference, winning_action
from goal_route_practice import (continuation_loss, full_commands, practice_inputs,
                                 practice_schedule, reference_loss)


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
    samples = {f"{s}{i}": (s, {}) for s in "ab" for i in range(10)}
    rows = {s: {f"{s}{i}@{k}": dict(scene=s, ref_id=f"{s}{i}")
                for i in range(6) for k in range(2)} for s in "ab"}
    plan = practice_schedule(rows, samples, 7, 5)
    assert len(plan) == 5 and plan == practice_schedule(rows, samples, 7, 5)
    assert {r["scene"] for r in plan} == {"a", "b"}
    for b in plan:
        assert len(set(b["ids"])) == len(set(b["refs"])) == 6
        assert len(set(b["refs"] + b["keep"])) == 10
        assert all(i in samples and samples[i][0] == b["scene"] for i in b["refs"] + b["keep"])
        assert [rows[b["scene"]][i]["ref_id"] for i in b["ids"]] == b["refs"]
    rows["a"]["extra"] = dict(scene="a", ref_id="validation")
    with pytest.raises(ValueError, match="parent"):
        practice_schedule(rows, samples, 7, 5)


def test_adjacent_prefix_and_full_use_the_same_pose_and_different_targets():
    index = SimpleNamespace(column={5: 0, 4: 1, 7: 2}, rows=[5, 4, 7])
    part = dict(ref_id="x", scene="s", text="Walk to the chair.", start=5, rotation=[1], stops=[4])
    full = dict(text=part["text"]+" Turn left and stop.", route=[5, 4, 7], rotation=[1], stops=[7])
    args = (dict(scene="s", ids=["x@1"], refs=["x"], keep=["y"]), {"s": {"x@1": part}},
            {"x": ("s", full), "y": ("s", {})}, index)
    ids, prompts, mask = practice_inputs(*args)
    assert ids == ["x@1", "x", "y"]
    assert prompts["x@1"][1] == dict(text=part["text"], route=[5], rotation=[1])
    assert mask.tolist() == [[False, True, False], [False, False, True]]
    part["stops"].append(7)
    with pytest.raises(ValueError, match="Ambiguous"):
        practice_inputs(*args)
    part["rotation"] = [0]
    with pytest.raises(ValueError, match="Invalid"):
        practice_inputs(*args)


def test_prefix_horizon_excluded_from_kl_and_only_reachable_stops_rewarded():
    x = torch.arange(6).view(-1, 1).float().requires_grad_()
    ref, length = full_commands((x, x+1), 4)
    assert ref.flatten().tolist() == [1, 3, 4, 5]
    length.sum().backward()
    assert x.grad.flatten().tolist() == [0, 1, 0, 1, 1, 1]
    logits = torch.tensor([[0., 1., -torch.inf], [1., 0., -torch.inf]], requires_grad=True)
    valid = torch.tensor([[True, False, False], [False, True, False]])
    terms, scores = continuation_loss(logits, valid, torch.eye(3), 4)
    assert scores.argmax(1).tolist() == [1, 0]
    terms.mean().backward()
    assert torch.isfinite(logits.grad).all()
    assert (logits.grad[valid] < 0).all() and (logits.grad[:, 2] == 0).all()

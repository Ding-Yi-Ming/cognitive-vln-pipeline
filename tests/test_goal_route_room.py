"""Check that changing a room summary can teach a choice only on real training stops."""
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from goal_route_grpo import goal_credit
from goal_route_room import (contrast, departure_gaps, room_preference, room_view,
                             training_views, without_inventory)
from keypoint_grpo import MASS_TEMP


def test_drop_only_inventory_without_crossing_the_training_split():
    text = "Node type: region.\nCategory: kitchen.\nLabel: kitchen.\nFeatures: sink, shelf."
    assert without_inventory(text) == text.split("\nFeatures:")[0]
    assert without_inventory(without_inventory(text)) == without_inventory(text)
    with pytest.raises(ValueError):
        without_inventory(text.replace("region.", "object."))
    with pytest.raises(ValueError):
        without_inventory(text.replace("Features", "New field"))
    with pytest.raises(ValueError, match="training maps"):
        training_views({}, {"b": None}, {"train": ["a"], "val_unseen": ["b"]})

    @dataclass
    class Memory:
        descriptions: torch.Tensor
        regions: torch.Tensor
        xyz: torch.Tensor

    memory = Memory(torch.eye(3), torch.tensor([1]), torch.arange(3))
    viewed = room_view(memory, ([1], torch.zeros(1, 3)))
    torch.testing.assert_close(memory.descriptions, torch.eye(3))
    torch.testing.assert_close(viewed.descriptions, torch.diag(torch.tensor([1., 0., 1.])))
    assert memory.xyz is viewed.xyz
    with pytest.raises(ValueError):
        room_view(memory, ([0], torch.zeros(1, 3)))


def test_both_departure_and_execution_must_change_together():
    correct = dict(scene="home", source="r2r", start=2, departure_candidates=[0],
                   end=3, success=True, stop_gap=.6)
    miss = dict(correct, departure_candidates=[1], end=1, success=False, stop_gap=-.2)
    valid = {0, 3}
    assert contrast(correct, miss, valid) == ("protect", .6)
    assert contrast(miss, correct, valid) == ("repair", .6)
    assert contrast(miss, miss, valid) is None
    assert contrast(correct, correct, valid) is None
    assert contrast(dict(miss, end=3, success=True), correct, valid) is None
    assert contrast(miss, dict(correct, end=1, success=False), valid) is None
    for bad in (dict(correct, scene="elsewhere"), dict(correct, start=4),
                dict(correct, stop_gap=-1), dict(correct, success=False)):
        with pytest.raises(ValueError):
            contrast(miss, bad, valid)


def test_teacher_gap_uses_directed_coverage_and_all_legal_stops():
    state = SimpleNamespace(destination=torch.tensor([[0., 0., .5, 9.]]),
                            reachable=torch.tensor([[True, True, True, False]]))
    nearby = torch.eye(4)
    nearby[0, 1] = 1.
    gap, = departure_gaps(state, torch.tensor([[0, 1, -1]]), nearby)
    assert gap == pytest.approx((torch.log(torch.tensor(2.)).item()-.5)/MASS_TEMP, abs=1e-6)
    assert departure_gaps(state, torch.tensor([[0, 1, 2, -1]]), nearby) == [0.]
    with pytest.raises(ValueError):
        departure_gaps(state, torch.tensor([[3, -1]]), nearby)


def test_stop_set_can_choose_a_different_valid_winner_and_unrelated_cases_abstain():
    x = torch.tensor([[0., 2., 1., -torch.inf], [2., 1., 0., -torch.inf],
                      [3., 1., 2., -torch.inf], [1., 2., 3., -torch.inf]], requires_grad=True)
    valid = torch.tensor([[True, False, True, False]]*4)
    pairs = [("repair", .5), ("protect", 1.5), ("protect", .5), None]
    loss, counts, trace = room_preference(x, valid, pairs, audit=True)
    assert trace["rows"] == [0, 1, 2] and trace["gap"] == [-1., 1., 2.]
    assert counts["repair_updates"].sum().item() == counts["protection_updates"].sum().item() == 1
    loss.sum().backward()
    assert x.grad[0, 1] > 0 and x.grad[0, 2] < 0 and x.grad[0, 0] == 0
    assert x.grad[1, 0] < 0 and x.grad[1, 1] > 0
    assert not x.grad[:, 3].any() and not x.grad[2:].any()
    assert not room_preference(x, valid, [None]*4, audit=True)[0].any()


def test_auxiliary_uses_the_actual_policy_and_does_not_change_reward():
    x = torch.tensor([[0., 1., -torch.inf], [1., 0., -torch.inf]], requires_grad=True)
    sites = torch.tensor([[0, -1], [0, -1]])
    a, original = goal_credit(x, torch.eye(3), sites, audit=True)
    b, revised = goal_credit(x, torch.eye(3), sites, audit=True, rooms=[("repair", .1), None])
    assert b[0] > a[0] and b[1] == a[1]
    for k in ("p", "correct", "recovery", "mixed", "greedy"):
        torch.testing.assert_close(original[k], revised[k])
    delta, = torch.autograd.grad((b-a).sum(), x)
    assert delta[0, 0] < 0 < delta[0, 1] and not delta[1].any() and not delta[:, 2].any()
    with pytest.raises(ValueError, match="departure"):
        goal_credit(x, None, sites, audit=True, rooms=[None, None])

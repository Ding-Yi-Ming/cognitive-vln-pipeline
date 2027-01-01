"""The inference policy generates the state. Only a feasible final leg gets credit."""

import pytest
import torch

from goal_route_grpo import DRAWS, terminal_loss
from keypoint_plan import decision_geometry, destination_choice
from test_goal_route import make


@pytest.mark.parametrize("middle", [0, 1, 2])
def test_prefix_and_final_action_match_one_pass_inference(middle):
    model, s = make()
    model.eval()
    with torch.no_grad():
        model.navigation.count.weight.zero_()
        model.navigation.count.bias.fill_(-20)
        model.navigation.count.bias[middle] = 20
        s.remaining[1] = 0
    plans, horizons, ends = model.plan(s, trace=True)
    prefix, count = model.plan(s, intermediates_only=True)
    assert count.tolist() == [len(h) - 1 for h in horizons]
    for row, n, plan in zip(prefix, count, plans, strict=True):
        assert [int(s.index.rows[i]) for i in row[:n]] == list(plan[:n])
        assert (row[n:] == -1).all()
    assert count[1] == 0 and not plans[1]
    d = model.decision(s, torch.arange(2), prefix, count)
    nearby = decision_geometry(s.index, s.here.device, model.radius)[1]
    scores = d.goal.masked_fill(d.depth > d.left[:, None], -torch.inf)
    assert destination_choice(scores, nearby).tolist() == ends
    assert scores.requires_grad


def test_rewards_gradients_and_only_executable_expert_correction():
    # One mixed, one all good, one all bad with a reachable correction and
    # one where even the correct goal is outside the remaining edge budget.
    scores = torch.tensor([[0., 0., -torch.inf], [0., -torch.inf, -torch.inf],
                           [0., -12., -torch.inf], [0., -torch.inf, -torch.inf]],
                          requires_grad=True)
    sites = torch.tensor([[1, -1], [0, -1], [1, 2], [2, -1]])
    loss, stats, proof = terminal_loss(scores, torch.eye(3), sites,
                                       torch.Generator().manual_seed(7), audit=True)
    assert [int(stats[k]) for k in ("mixed", "all_hit", "recover", "unreachable")] == [1]*4
    assert proof["recover"] == [False, False, True, False]
    assert all(len(g) == DRAWS and 2 not in g for g in proof["picks"])
    loss.backward()
    grad = scores.grad
    assert grad.isfinite().all() and not grad[[1, 3]].count_nonzero()
    assert (grad[[0, 2], 1] < 0).all() and (grad[[0, 2], 0] > 0).all()
    assert not grad[:, 2].count_nonzero()


def test_stop_sampling_uses_covered_mass_before_reading_training_outcomes():
    # Node 0 can cover both other nodes, and wins even with a poor point logit.
    scores = torch.tensor([[-2., 0., 0.]], requires_grad=True)
    nearby = torch.eye(3)
    nearby[0] = 1
    def sample(goal):
        return terminal_loss(scores, nearby, torch.tensor([[goal]]),
                             torch.Generator().manual_seed(32), audit=True)[2]
    left, right = sample(0), sample(1)
    assert left["greedy"] == right["greedy"] == [0]
    assert left["picks"] == right["picks"]
    assert left["hits"] != right["hits"]

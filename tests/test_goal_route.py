"""The departure belief informs exactly one route and can change after arrival."""

import pytest
import torch
from keypoint_goal_route import GoalRoutePolicy
from keypoint_ordered import metric_depth
from test_keypoint_world import scene


def make():
    torch.manual_seed(17)
    cfg = {"model": {"hidden_dim": 16, "attention_heads": 4, "dropout": 0.,
                     "text_dim": 16, "interaction_rounds": 1, "language_ffn_dim": 32},
           "policy": {"edge_budget": 7}, "navigation": {"success_m": .5}}
    net = GoalRoutePolicy(cfg)
    m = scene()
    here = torch.tensor([0, 1])
    depth = metric_depth(m)[here].long()
    state = net.read_departure(m, (here, depth.float().masked_fill(depth == 255, torch.inf),
                                   depth, torch.randn(2, 3, 16), torch.ones(2, 3).bool(),
                                   torch.eye(3).repeat(2, 1, 1)))
    return net, state


def test_exact_transfer_except_critic_and_new_corrections():
    net, _ = make()
    assert not hasattr(net, "critic")
    weights = {k: x for k, x in net.state_dict().items() if k not in ("revise.weight", "halt.weight")}
    assert net.inherit({**weights, "critic.example": torch.zeros(1)}) == len(weights)
    weights.pop("condition.weight")
    with pytest.raises(ValueError, match="condition.weight"):
        net.inherit(weights)


def test_read_goal_only_from_ordered_past_and_prevent_one_way_reversal():
    net, s = make()
    net.eval()
    owner = torch.arange(2)
    start = net.decision(s, owner, owner[:, None], torch.zeros_like(owner))
    torch.testing.assert_close(start.goal, s.destination)
    torch.testing.assert_close(start.task, s.task)
    torch.testing.assert_close(start.lengths, net.count_logits(s))
    prefix = torch.tensor([[1, 2], [2, 4]])
    with torch.no_grad():
        net.revise.weight.copy_(torch.eye(16))
    a = net.decision(s, owner, prefix, torch.ones_like(owner))
    prefix[:, 1] = 6
    b = net.decision(s, owner, prefix, torch.ones_like(owner))
    for key in ("task", "goal", "lengths", "left", "here"):
        torch.testing.assert_close(getattr(a, key), getattr(b, key))
    assert a.here.tolist() == [1, 2]
    assert a.left.tolist() == [6, 6]
    assert torch.isneginf(a.goal[0, 0])
    assert not torch.allclose(a.goal[0, 1:5].softmax(0), s.destination[0, 1:5].softmax(0))


def test_no_draws_or_reranking_and_complete_leg_uses_goal():
    net, s = make()
    net.eval()
    with torch.no_grad():
        net.navigation.count.weight.zero_()
        net.navigation.count.bias.fill_(-10)
        net.navigation.count.bias[0] = 10
        s.stop.fill_(-20)
        s.destination.fill_(-10)
        s.destination[:, 4] = 10
    rng = torch.random.get_rng_state()
    plans = net.select(s, [None, None])
    assert torch.equal(rng, torch.random.get_rng_state())
    assert plans == [((5,), None), ((5,), None)]
    s.stop.fill_(30)
    assert net.plan(s) == [(), ()]


def test_single_draft_can_move_then_stop_and_cannot_leave_connected_graph():
    net, s = make()
    net.eval()
    with torch.no_grad():
        net.navigation.count.weight.zero_()
        net.navigation.count.bias.fill_(-20)
        net.navigation.count.bias[1] = 20
        s.stop.fill_(-30)
        s.remaining[1] = 0
    a = net.plan(s)
    assert a == net.plan(s) and a[0] and not a[1]
    prev = s.index.rows[0]
    spent = 0
    for target in a[0]:
        spent += len(s.index.path(prev, target))
        prev = target
    assert spent <= net.budget


def test_joint_gradients_reach_both_goal_and_route_without_future_tokens():
    net, s = make()
    y = torch.tensor([[1, 2, 4], [3, 4, -1]])
    loss, metrics, proof = net.objective(s, y, y[..., None], torch.tensor([[4], [4]]), audit=True)
    assert all(torch.isfinite(value) for value in metrics.values())
    assert proof["goal"] == [4, 4]
    loss.backward()
    for p in (net.revise.weight, net.halt.weight, net.navigation.count.weight,
              net.navigation.key.weight, net.condition.weight, net.navigation.mask,
              net.reader.spatial[0].weight):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_last_leg_does_not_force_a_detour_when_here_is_already_best():
    net, s = make()
    net.eval()
    with torch.no_grad():
        net.navigation.count.weight.zero_()
        net.navigation.count.bias.fill_(-20)
        net.navigation.count.bias[0] = 20
        s.stop.fill_(-30)
        s.destination.fill_(-20)
        s.destination[0, 0] = 20
        s.destination[1, 4] = 20
    assert net.plan(s) == [(), (5,)]


def test_soft_goal_guides_the_next_turn_before_the_terminal_slot():
    net, s = make()
    net.eval()
    owner = torch.arange(2)
    tokens = torch.full((2, 3), -1)
    lengths = torch.tensor([3, 3])
    goal = s.destination.detach().clone().requires_grad_(True)
    score = net.navigation(s, tokens, lengths, owner, keys=s.keys, goal=goal)
    grad, = torch.autograd.grad(score[0, 0, 1], goal)
    assert grad[0].abs().sum() > 0 and torch.isfinite(grad).all()
    assert grad[1].abs().sum() == 0

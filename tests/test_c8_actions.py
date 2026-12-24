"""Joint action probabilities and exact small-tree checks of online gradients."""

import itertools
import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from scripts.c8_actions import action_scores, choose, marginal_objective


def scores(stop, moves, valid=None, temp=1.0):
    if valid is None:
        valid = torch.ones_like(moves, dtype=torch.bool)
    return action_scores(
        SimpleNamespace(stop_logit=stop, move_logits=moves), valid, temp
    )


def test_joint_probabilities_and_offsets():
    moves = torch.tensor([[0.0, math.log(3), 1000.0], [2.0, 2.0, 5.0]])
    valid = torch.tensor([[True, True, False]] * 2)
    stop = torch.tensor([math.log(1 / 3)] * 2)
    z = scores(stop, moves, valid)
    got = z.softmax(1)
    torch.testing.assert_close(
        got, torch.tensor([[0.25, 0.1875, 0.5625, 0.0], [0.25, 0.375, 0.375, 0.0]])
    )
    for temp in [1.0, 1.3]:
        shifted = scores(stop, moves + torch.tensor([[10.0], [-5.0]]), valid, temp)
        torch.testing.assert_close(shifted, scores(stop, moves, valid, temp))
        torch.testing.assert_close(shifted.softmax(1)[:, 0], stop.sigmoid())


def test_same_stop_odds_compete_with_concentrated_or_ambiguous_moves():
    stop = torch.tensor([math.log(2 / 3)] * 2)
    z = scores(stop, torch.tensor([[0.0, 0.0], [0.0, 5.0]]))
    assert choose(z).tolist() == [0, 2]


@pytest.mark.parametrize("n", [0, 3])
def test_dead_end_is_a_single_action(n):
    z = scores(
        torch.tensor([-130.0]), torch.zeros(1, n), torch.zeros(1, n, dtype=torch.bool)
    )
    assert choose(z).item() == 0 and z.softmax(1)[0, 0].item() == 1


def test_padding_cannot_affect_scores_or_gradients():
    moves = torch.tensor([[2.0, -1.0, torch.nan]], requires_grad=True)
    stop = torch.zeros(1, requires_grad=True)
    z = scores(stop, moves, torch.tensor([[True, True, False]]))
    (-z.log_softmax(1)[0, 1]).backward()
    assert moves.grad[0, 0] < 0 < moves.grad[0, 1]
    assert moves.grad[0, 2] == 0 and stop.grad.item() > 0
    with pytest.raises(ValueError, match="Non-finite"):
        scores(stop, moves)


def test_exact_expectation_and_gradient_for_every_two_branch_sample_pair():
    # At the root STOP fails. A and B have different probabilities of
    # stopping successfully. Movement and stopping share a parameter here.
    param = torch.tensor(
        [-0.4, 0.15, 0.8, -1.0], dtype=torch.float64, requires_grad=True
    )
    root = param[0].sigmoid()
    move = torch.stack([param[1], param[0]]).softmax(0)
    ends = param[2:].sigmoid()
    exact = (1 - root) * (move * ends).sum()
    exact_grad = torch.autograd.grad(-exact, param, retain_graph=True)[0]
    average = 0.0
    expected_grad = torch.zeros_like(param)
    for a, b in itertools.product(range(2), repeat=2):
        pair = [a, b]
        weight = (move[a] * move[b]).detach()
        stop = torch.stack([root.expand(2), ends[pair]], 1)
        lp = torch.stack([move[pair].log(), torch.zeros_like(ends)], 1)
        reward = torch.tensor([[0.0, 1.0]] * 2)
        loss, sr, tail, kl = marginal_objective(
            stop,
            lp,
            reward,
            torch.ones_like(stop, dtype=torch.bool),
            torch.zeros_like(stop),
            0.03,
        )
        expected_grad += weight * torch.autograd.grad(loss, param, retain_graph=True)[0]
        average += weight * sr.mean()
        torch.testing.assert_close(sr + tail, (1 - root.detach()).expand(2))
        assert not kl.any()
    torch.testing.assert_close(average, exact)
    torch.testing.assert_close(expected_grad, exact_grad)


def test_reward_is_reachable_only_before_the_first_stop():
    p = torch.tensor([[0.5, 0.25, 0.5], [1.0, 0.1, 0.1]], requires_grad=True)
    logq = torch.zeros_like(p, requires_grad=True)
    reward = torch.tensor([[0.0, 1.0, 1.0], [1.0, 0.0, 0.0]])
    present = torch.tensor([[True, True, True], [True, False, False]])
    loss, value, tail, _ = marginal_objective(
        p, logq, reward, present, torch.zeros_like(p), 0.0
    )
    torch.testing.assert_close(value, torch.tensor([0.3125, 1.0]))
    torch.testing.assert_close(tail, torch.tensor([0.1875, 0.0]))
    loss.backward()
    assert p.grad[0, 0] > 0 and p.grad[0, 1] < 0 and p.grad[0, 2] < 0
    assert logq.grad[0, 0] < 0 and not logq.grad[1].any()
    assert not p.grad[1, 1:].any()


def test_no_move_preference_for_identical_returns():
    stop = torch.full((4, 3), 0.2, requires_grad=True)
    logq = torch.randn(4, 3, requires_grad=True)
    loss, *_ = marginal_objective(
        stop,
        logq,
        torch.ones_like(stop),
        torch.ones_like(stop, dtype=torch.bool),
        torch.zeros_like(stop),
        0.0,
    )
    loss.backward()
    torch.testing.assert_close(
        logq.grad, torch.zeros_like(logq.grad), atol=1e-7, rtol=0
    )


def test_invalid_history_mask_rejected():
    z = torch.zeros(2, 3)
    with pytest.raises(ValueError, match="prefix"):
        marginal_objective(
            z, z, z, torch.tensor([[True, False, True], [True, True, True]]), z, 0.0
        )


def test_rollout_cache_scope_and_dynamic_decisions():
    from unittest.mock import Mock

    from scripts.c8_actions import SamplingPolicy

    net = Mock(training=False)
    net.joint.map.return_value = ("scene", "text")
    net.joint.ground.strength = 1
    net.joint.ground.return_value = (torch.ones(1, 2), torch.ones(1, 1), {})
    net.history.return_value = (torch.ones(1, 1, 2), None)
    net.reader.return_value = (torch.zeros(1), {})
    net.plan.return_value = (
        torch.ones(1),
        torch.zeros(1, 2),
        {"route_logits": torch.ones(1, 2)},
    )
    net.joint.return_value = (torch.zeros(1, 2), torch.zeros(1))
    net.head.side_effect = lambda z, geometry, valid: (geometry, -torch.ones(1))
    x = {
        "position": torch.zeros(1, 3),
        "rotation": torch.eye(3)[None],
        "episode": torch.tensor([0]),
        "step": torch.tensor([0]),
        "words": torch.ones(1, 1, 2),
        "mask": torch.tensor([[True]]),
        "valid": torch.tensor([[True, True]]),
        "geometry": torch.tensor([[2.0, 0.0]]),
    }
    with pytest.raises(ValueError, match="rollout"):
        SamplingPolicy(net, None)
    with torch.no_grad():
        policy = SamplingPolicy(net, None)
        first = policy.score([0], x, 1)
        x["position"] = torch.ones(1, 3)
        x["geometry"] = torch.tensor([[0.0, 2.0]])
        second = policy.score([0], x, 1)
        assert first.argmax(1).item() == 1 and second.argmax(1).item() == 2
        assert net.joint.map.call_count == net.joint.ground.call_count == 1
        assert (
            net.history.call_count == net.reader.call_count == net.plan.call_count == 2
        )
        policy.score([1], x, 1)
        assert net.joint.ground.call_count == 2
        SamplingPolicy(net, None).score([0], x, 1)
        assert net.joint.map.call_count == 2 and net.joint.ground.call_count == 3
        net.training = True
        with pytest.raises(ValueError, match="gradient"):
            policy.score([0], x, 1)

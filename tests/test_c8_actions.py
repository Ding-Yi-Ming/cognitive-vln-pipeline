"""C8-J1 uses the same action space in labels, training and navigation."""

import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from scripts.c8_actions import action_loss, action_scores, action_targets, choose


def test_competing_waypoint_can_change_stop_with_the_same_stop_score():
    # Even a logit whose independent sigmoid is below .25 can be the best action.
    output = SimpleNamespace(
        stop_logit=torch.tensor([-2.0, -2.0, 4.0]),
        move_logits=torch.tensor([[-2.1, -4.0], [-1.0, -4.0], [6.0, 0.0]]),
    )
    scores = action_scores(
        output, torch.ones_like(output.move_logits, dtype=torch.bool)
    )
    assert choose(scores).tolist() == [0, 1, 1]


def test_equivalent_moves_share_their_target_probability_and_exclude_padding():
    moves = torch.tensor([[0.0, 0.0, 0.0, 10000.0]], requires_grad=True)
    stop = torch.zeros(1, requires_grad=True)
    output = SimpleNamespace(stop_logit=stop, move_logits=moves)
    valid = torch.tensor([[True, True, True, False]])
    positive = torch.tensor([[False, True, True, False]])
    scores = action_scores(output, valid)
    labels = action_targets(
        valid, positive, torch.tensor([False]), torch.tensor([True])
    )
    loss = action_loss(scores, labels, torch.ones(1))
    assert loss.item() == pytest.approx(math.log(2))
    loss.backward()
    assert stop.grad.item() > 0
    assert moves.grad[0, 0] > 0
    assert moves.grad[0, 1] == moves.grad[0, 2] < 0
    assert moves.grad[0, 3] == 0
    assert choose(scores).item() == 0


def test_only_stop_when_no_waypoints_exist():
    valid = torch.empty((2, 0), dtype=torch.bool)
    scores = action_scores(
        SimpleNamespace(
            stop_logit=torch.tensor([0.0, -1000.0]), move_logits=valid.float()
        ),
        valid,
    )
    labels = action_targets(
        valid, valid, torch.tensor([True, False]), torch.tensor([True, True])
    )
    assert choose(scores).tolist() == [0, 0]
    assert labels.tolist() == [[True], [False]]
    assert action_loss(scores, labels, torch.ones(2)) == 0


def test_uncovered_waypoint_only_supervises_continuation():
    valid = torch.tensor([[True, True, False]] * 3)
    scores = torch.zeros((3, 4), requires_grad=True)
    labels = action_targets(
        valid,
        torch.zeros_like(valid),
        torch.tensor([False, True, True]),
        torch.tensor([True, True, False]),
    )
    assert labels.tolist() == [
        [False, True, True, False],
        [True, False, False, False],
        [False] * 4,
    ]
    loss = action_loss(
        scores.masked_fill(torch.tensor([[False, False, False, True]]), -torch.inf),
        labels,
        torch.tensor([1.0, 2.0, 99.0]),
    )
    assert loss.item() == pytest.approx((math.log(1.5) + 2 * math.log(3)) / 3)
    loss.backward()
    assert scores.grad[0, 0] > 0 and scores.grad[1, 0] < 0
    assert not scores.grad[2].any()


def test_no_action_gradient_from_ignored_states():
    scores = torch.randn(2, 5, requires_grad=True)
    loss = action_loss(
        scores, torch.zeros_like(scores, dtype=torch.bool), torch.ones(2)
    )
    loss.backward()
    assert not scores.grad.any()


@pytest.mark.parametrize(("stop", "slot"), [(True, 0), (False, 1)])
def test_illegal_or_contradictory_supervision_fails(stop, slot):
    valid = torch.tensor([[True, False]])
    positive = torch.zeros_like(valid)
    positive[0, slot] = True
    with pytest.raises(ValueError, match="padded"):
        action_targets(valid, positive, torch.tensor([stop]), torch.tensor([True]))


def test_nonfinite_action_is_only_acceptable_in_padding():
    output = SimpleNamespace(
        stop_logit=torch.tensor([0.0]), move_logits=torch.tensor([[1.0, torch.nan]])
    )
    assert choose(action_scores(output, torch.tensor([[True, False]]))).item() == 1
    with pytest.raises(ValueError, match="Non-finite"):
        action_scores(output, torch.tensor([[True, True]]))

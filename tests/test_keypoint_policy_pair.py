import pytest
import torch

import keypoint_policy_pair as pair


def test_success_only_mixed_groups_with_unequal_lengths():
    logp = torch.zeros(12, 6, requires_grad=True)
    hits = torch.tensor([[True, False, True, False], [True]*4, [False]*4])
    steps = torch.arange(6)[None] < torch.tensor([1,2,4,6,1,2,3,4,5,6,1,1])[:, None]
    loss, advantages = pair.pg.success_loss(logp, steps, hits)
    loss.backward()
    assert torch.count_nonzero(advantages[1:]) == 0
    assert torch.count_nonzero(logp.grad[4:]) == 0
    assert torch.count_nonzero(logp.grad[~steps]) == 0
    # All active decisions count, even those whose group has zero advantage.
    torch.testing.assert_close(logp.grad[:4], -advantages[0,:,None] * steps[:4] / steps.sum())
    assert logp.grad[0,0] == logp.grad[2,3] < 0
    assert logp.grad[1,1] == logp.grad[3,4] > 0


def test_all_failures_do_not_push_policy():
    logp = torch.zeros((4,3), requires_grad=True)
    live = torch.ones_like(logp, dtype=torch.bool)
    new, _ = pair.pg.success_loss(logp, live, torch.zeros((1,4), dtype=torch.bool))
    logp.grad = torch.ones_like(logp)
    trial = pair.gradient_audit(logp, live, torch.zeros((1,4), dtype=torch.bool),
                                new, (logp,))
    assert trial["old_norm"] == 0
    assert trial["new_norm"] == 0
    assert trial["old_new"] is None
    assert torch.all(logp.grad==1)
    new.backward()
    assert torch.all(logp.grad==1)


def test_bad_rollout_shape_or_nonbinary_reward_rejected():
    logp = torch.zeros((4, 4))
    with pytest.raises(ValueError, match="binary"):
        pair.pg.success_loss(logp, logp.bool(), torch.ones((1, 4)))
    with pytest.raises(ValueError, match="binary"):
        pair.pg.success_loss(logp, logp.bool(), torch.ones((2, 2), dtype=torch.bool))


def test_endpoint_policy_does_not_retrain_control_or_change_parent():
    parent = torch.nn.Linear(4,3).requires_grad_(False).eval()
    arms = pair.duplicate(parent)
    assert list(arms) == ["endpoint_grpo"]
    a = arms["endpoint_grpo"]
    assert all(p.requires_grad for p in a.parameters())
    torch.testing.assert_close(parent.weight, a.weight)
    with torch.no_grad():
        a.weight.mul_(0)
    assert not torch.equal(parent.weight, a.weight)
    with pytest.raises(ValueError, match="locked"):
        pair.duplicate(parent.train())

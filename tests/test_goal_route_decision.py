"""Decision-token packing, optimizer transfer, and the per-arrival information boundary."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from goal_route_decision import DecisionProjection, pack_decision
from train_goal_route import restore_optimizer


def test_action_is_immediately_after_visible_arrivals():
    words = torch.tensor([[[1.], [2.], [3.]], [[7.], [0.], [0.]]])
    mask = torch.tensor([[True, True, True], [True, False, False]])
    history = torch.tensor([[[4.], [5.], [6.]], [[8.], [123.], [246.]]])
    x, valid, end = pack_decision(words, mask, history, torch.tensor([2, 0]), torch.tensor([[9.], [10.]]))
    assert end.tolist() == [6, 2]
    assert x[..., 0].tolist() == [[1, 2, 3, 4, 5, 6, 9], [7, 8, 10, 0, 0, 0, 0]]
    assert torch.equal(valid, x[..., 0] > 0)


class Causal(nn.Module):
    def forward(self, inputs_embeds, attention_mask, use_cache):
        assert not use_cache
        valid = inputs_embeds.masked_fill(~attention_mask[..., None], 0.)
        return SimpleNamespace(last_hidden_state=valid.cumsum(1))


def test_future_and_padded_tokens_have_no_gradient_path():
    torch.manual_seed(1)
    core = DecisionProjection(5, 8)
    words = torch.randn(2, 4, 8)
    mask = torch.arange(4)[None] < torch.tensor([[4], [2]])
    readings = torch.randn(2, 4, 5, requires_grad=True)
    history = torch.randn(2, 4, 5, requires_grad=True)
    query = torch.randn(2, 5, requires_grad=True)
    features = core.read(Causal(), words, mask, readings, history, torch.tensor([2, 0]), query)
    core.output(features).square().sum().backward()
    assert history.grad[0, :3].abs().sum(-1).min() > 0
    assert not history.grad[0, 3].any() and not history.grad[1, 1:].any()
    assert not readings.grad[1, 2:].any() and readings.grad[1, :2].abs().sum() > 0
    assert query.grad.abs().sum() > 0


def test_shared_optimizer_moments_survive_expansion():
    p, q, r = [nn.Parameter(torch.ones(2)) for _ in range(3)]
    groups = [dict(name="language", params=[p])]
    old = torch.optim.AdamW(groups)
    p.sum().backward()
    old.step()
    current = torch.optim.AdamW(groups + [dict(name="text_context", params=[q]),
                                         dict(name="decision", params=[r])])
    restore_optimizer(current, old.state_dict(), True)
    torch.testing.assert_close(old.state[p]["exp_avg"], current.state[p]["exp_avg"])
    assert q not in current.state and r not in current.state
    broken = old.state_dict()
    broken["param_groups"][0]["name"] = "other"
    with pytest.raises(ValueError, match="groups"):
        restore_optimizer(current, broken, True)

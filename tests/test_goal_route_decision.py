"""Causality, trainable map prefix and the full decision pathway."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

import goal_route_decision as decision
from goal_route_decision import FullQwenPolicy, pack_steps, teacher_points, transfer_key
from qwen_map_prefix import checkpoint_map, from_map
from test_keypoint_world import scene


def test_packed_commands_and_poses_never_include_the_terminal_label():
    y = torch.tensor([[4, 5, 6], [9, -1, -1], [3, 8, -1]])
    assert teacher_points(y).tolist() == [[4, 5], [-1, -1], [3, -1]]
    assert teacher_points(y[:, :1]).shape == (3, 0)
    words = torch.tensor([[1, 2, 3], [4, 0, 0]])[..., None]
    poses = torch.tensor([[5, 6], [7, 8]])[..., None]
    packed, ends = pack_steps(words, words[:, :, 0] > 0, poses, torch.tensor([9]))
    assert packed[:, :, 0].tolist() == [[1, 2, 3, 5, 9, 6, 9], [4, 7, 9, 8, 9, 0, 0]]
    assert ends.tolist() == [[4, 6], [2, 4]]


def test_shared_weight_mapping_discards_the_old_reader():
    assert transfer_key("tail.layers.0.a") == "qwen.layers.22.a"
    assert transfer_key("tail.layers.1.a") == "qwen.layers.23.a"
    assert transfer_key("reader.language.adapter.1.weight") == "readout.1.weight"
    assert transfer_key("reader.rounds.0.q") is None
    assert transfer_key("revise.weight") is None
    assert transfer_key("navigation.count.weight") == "navigation.count.weight"
    with pytest.raises(ValueError):
        transfer_key("tail.layers.2.a")


class TinyText(nn.Module):
    config = SimpleNamespace(hidden_size=16)

    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(32, 16)

    def forward(self, inputs_embeds, use_cache):
        assert use_cache and len(inputs_embeds) == 1
        x = inputs_embeds.cumsum(1)
        return SimpleNamespace(last_hidden_state=x, past_key_values=x[:, -1:])


def test_history_is_causal_and_training_matches_rollout(monkeypatch):
    torch.manual_seed(13)
    monkeypatch.setattr(decision, "from_map", lambda q, cache, x: x.cumsum(1) + cache)
    cfg = {"model": {"hidden_dim": 16, "attention_heads": 4, "dropout": 0.,
                     "text_dim": 16, "interaction_rounds": 1},
           "map_architecture": {"layers": 1}, "policy": {"route_slots": 7},
           "navigation": {"success_m": .5}}
    net = FullQwenPolicy(cfg, TinyText())
    m = scene()
    m.scene = "tiny"
    assert net.pose[0].in_features == 9
    encoded = net.encode(m)
    assert not any(hasattr(net, k) for k in ("reader", "lower", "tail", "intent", "revise"))
    starts = []
    for i, tokens in enumerate((torch.tensor([1, 2, 3]), torch.tensor([4]))):
        net.bank.rows[m.scene, i].append((tokens, tokens))
        starts.append(SimpleNamespace(eid=i, node=m.index.rows[i], rotation=[0., 0., 0., 1.], words=tokens))
    y = torch.tensor([[1, 2, 4], [3, 4, -1]])
    teacher = teacher_points(y)
    state = net(encoded, starts, history=teacher)
    owner = torch.arange(2)
    count = torch.ones(2).long()
    a = net.decision(state, owner, teacher, count)
    wrong = teacher.clone()
    wrong[0, 0] = 3
    with pytest.raises(ValueError):
        net.decision(state, owner, wrong, count)
    loss, _, _ = net.objective(state, y, y[..., None], torch.tensor([[4], [4]]),
                               audit=True, goal_prefix=teacher[:, :1])
    loss.backward()
    assert net.qwen.embed_tokens.weight.grad.norm() > 0 and net.action.grad.norm() > 0
    assert m.local.grad.norm() > 0
    net.eval()
    with pytest.raises(ValueError):
        net(encoded, starts, history=teacher)
    blind = net(encoded, starts)
    torch.testing.assert_close(blind.destination, state.destination)
    teacher[:, 1] = 6
    b = net.decision(blind, owner, teacher, count)
    assert a.here.tolist() == [1, 3]
    assert torch.isneginf(a.goal[:, 0]).all()
    for key in ("task", "goal", "lengths", "here"):
        torch.testing.assert_close(getattr(a, key), getattr(b, key))
    assert not torch.allclose(a.goal.softmax(1), blind.destination.softmax(1))


@pytest.mark.parametrize("recompute", [False, True])
def test_qwen_shared_map_matches_full_forward_and_backward(monkeypatch, recompute):
    hf = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    for name in ("FusedRMSNormGated", "causal_conv1d_fn", "chunk_gated_delta_rule"):
        monkeypatch.setattr(hf, name, None)
    torch.manual_seed(19)
    config = hf.Qwen3_5TextConfig(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=8,
        linear_value_head_dim=8, layer_types=["linear_attention", "full_attention"],
        rope_parameters={"rope_type": "default", "rope_theta": 10000., "mrope_section": [1, 1, 0]})
    config._attn_implementation = "sdpa"
    model = hf.Qwen3_5TextModel(config)
    prefix = torch.randn(1, 11, 32, requires_grad=True)
    suffix = torch.randn(2, 7, 32, requires_grad=True)
    full = torch.cat((prefix.expand(2, -1, -1), suffix), 1)
    reference = model(inputs_embeds=full, use_cache=False).last_hidden_state[:, 11:]
    if recompute:
        _, cache = checkpoint_map(model, prefix)
    else:
        cache = model(inputs_embeds=prefix, use_cache=True).past_key_values
    actual = from_map(model, cache, suffix)
    torch.testing.assert_close(reference, actual, atol=1.e-5, rtol=1.e-5)
    weight = torch.randn_like(reference)
    args = (prefix, suffix, *model.layers.parameters())
    a = torch.autograd.grad((weight * reference).sum(), args)
    b = torch.autograd.grad((weight * actual).sum(), args)
    for left, right in zip(a, b, strict=True):
        torch.testing.assert_close(left, right, atol=3.e-5, rtol=2.e-4)
    assert cache.get_seq_length() == 11

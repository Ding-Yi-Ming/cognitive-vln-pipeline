"""The Qwen text transfer must keep both ends of every navigation command."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from align_goal_language import sample_train
from goal_route_qwen import match_offsets, ridge, split_qwen
from keypoint_language import InstructionBank
from train_goal_route import evaluation_starts, language_update_audit, register


def test_subwords_straddling_boundaries_and_padding():
    source = torch.tensor([[0, 4], [5, 9], [9, 10]])
    new = torch.tensor([[0, 2], [2, 7], [7, 10], [10, 11], [0, 0]])
    weights, used = match_offsets(source, new)
    assert used.tolist() == [True, True, True, False, False]
    torch.testing.assert_close(weights[:3], torch.tensor([[1., 0., 0.], [.5, .5, 0.], [0., 2/3, 1/3]]))
    assert not weights[3:].any()
    with pytest.raises(ValueError):
        match_offsets(source, torch.tensor([[9, 8]]))


def test_projection_bias_and_duplicate_features():
    x = torch.tensor([[1., 1.], [2., 2.], [0., 0.], [3., 3.]])
    y = 2 * x[:, :1] + 7
    weights, bias = ridge(x, y, 1.e-4)
    torch.testing.assert_close(nn.functional.linear(x, weights, bias), y, atol=.001, rtol=0)


@pytest.mark.parametrize("boundary", [True, False])
def test_validation_uses_same_instruction_as_training(boundary):
    net = SimpleNamespace(bank=InstructionBank(), boundary_tokens=boundary)

    def tokenizer(texts, add_special_tokens, truncation):
        assert add_special_tokens == boundary and not truncation
        assert all(t == "Stop" for t in texts)
        return {"input_ids": [[101, 505, 102] if boundary else [505] for _ in texts]}

    group = [dict(id="a", rotation=[0, 0, 0, 1], text="Stop")]
    starts = evaluation_starts(net, tokenizer, "s", group, {"a": {"start": 17}})
    assert starts[0].node == 17 and starts[0].words.tolist() == [505]
    assert net.bank.lookup("s", starts[0]).tolist() == ([101, 505, 102] if boundary else [505])
    with pytest.raises(ValueError):
        register(net, tokenizer, "s", [("a", "Stop"), ("a", "Stop")])


def test_freeze_only_prefix_and_check_each_tail_layer():
    model = nn.Module()
    model.config = SimpleNamespace(hidden_size=1024)
    model.layers = nn.ModuleList(nn.Linear(3, 3) for _ in range(24))
    model.embed_tokens = nn.Embedding(4, 3)
    model.norm = nn.LayerNorm(3)
    original = list(model.layers)
    low, top = split_qwen(model)
    assert list(low.layers) + list(top.layers) == original
    assert len(low.layers) == 22 and not any(p.requires_grad for p in low.parameters())
    assert top.embed_tokens is None and all(p.requires_grad for p in top.parameters())
    before = {k: p.detach().clone() for k, p in top.named_parameters()}
    sum(p.sum() for p in top.parameters()).backward()
    torch.optim.SGD(top.parameters(), lr=.01).step()
    assert set(language_update_audit(top, before)) == {"layers.0", "layers.1", "norm"}
    top.layers[0].weight.grad = None
    with pytest.raises(ValueError, match="gradient"):
        language_update_audit(top, before)


def test_calibration_rejects_unseen_scene(tmp_path):
    (tmp_path / "graphs.json").write_text('{"splits":{"train":["a"],"val_unseen":["b"]}}')
    (tmp_path / "roster.json").write_text('[{"scene":"b","source":"r2r","ids":["e"]}]')
    with pytest.raises(ValueError, match="Non-training"):
        sample_train(tmp_path, tmp_path, 173, 1, 1)

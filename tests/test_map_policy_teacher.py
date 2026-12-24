"""Validate the instruction and path interfaces without loading production weights."""

from types import SimpleNamespace

import pytest
import torch

from cognitive_vln.map_policy.config import write
from cognitive_vln.map_policy.teacher import RouteLanguage
from cognitive_vln.map_policy.teacher_data import ReviewedRoutes


def tiny():
    torch.manual_seed(103)
    return RouteLanguage(
        {"text_dim": 16, "hidden_dim": 8, "action_dim": 4},
        {"vocab": 128, "heads": 2, "layers": 3, "join": 1, "hidden": 24},
    )


def test_commands_do_not_depend_on_route_order_padding_or_unreachable_nodes():
    model = tiny().eval()
    tokens = torch.tensor([[18, 29, 0], [35, 39, 49]])
    routes = torch.randn(2, 4, 16)
    valid = torch.tensor([[True, False, True, False], [True, True, True, True]])
    words, neutral = model(tokens, tokens.ne(0), routes, valid)
    assert not neutral.any()
    torch.nn.init.normal_(model.route_output.weight)
    full, scores = model(tokens, tokens.ne(0), routes, valid)
    assert torch.equal(words, full)
    assert not scores[~valid].any()
    assert not words[0, -1].any()
    perm = torch.tensor([1, 3, 2, 0])
    routes[~valid] = 1.0e3
    other, changed = model(tokens, tokens.ne(0), routes[:, perm], valid[:, perm])
    torch.testing.assert_close(full, other)
    torch.testing.assert_close(scores[:, perm], changed)
    smaller = tokens[:1, :2]
    text, isolated = model(
        smaller, smaller.ne(0), routes[:1, [0, 2]], valid[:1, [0, 2]]
    )
    torch.testing.assert_close(text, full[:1, :2])
    torch.testing.assert_close(isolated, scores[:1, [0, 2]])


def test_route_loss_backpropagates_to_both_paths_and_language():
    model = tiny().train()
    torch.nn.init.normal_(model.route_output.weight)
    tokens = torch.tensor([[12, 37]])
    valid = torch.tensor([[True, False, True]])
    routes = torch.randn(1, 3, 16, requires_grad=True)
    _, scores = model(tokens, tokens.ne(0), routes, valid)
    scores[0, 0].sum().backward()
    assert not routes.grad[~valid].any()
    assert routes.grad[0, 2].norm() > 0
    for p in (
        model.encoder.weight,
        model.transformer_encoder[0].qkv.weight,
        model.transformer_encoder[-1].qkv.weight,
    ):
        assert torch.isfinite(p.grad).all() and p.grad.norm() > 0


def test_reviewed_routes_are_train_only_and_each_appears_once(tmp_path):
    root = tmp_path / "data/rxr"
    root.mkdir(parents=True)
    c = {
        "run": str(tmp_path),
        "seed": 173,
        "training": {
            "rxr_start": 2,
            "rxr_parts": 3,
            "rxr_batch_size": 3,
            "segment_steps": 16,
        },
    }
    groups = [{"ids": [f"rxr/{i}"], "segments": 1, "states": 3} for i in range(3)]
    record = {
        "routes": 3,
        "parts": 3,
        "segment_steps": 16,
        "scenes": {"a": groups},
        "seed": 173,
    }
    write(root / "verified.json", record)
    data = SimpleNamespace(split="train", memories={"a": None}, c=c)
    mix = ReviewedRoutes(data)
    assert [mix.batch_count(i) for i in range(1, 7)] == [0, 1, 1, 1, 0, 0]
    assert sum(mix.counts(i)["states"] for i in range(1, 7)) == 9
    data.split = "val_unseen"
    with pytest.raises(ValueError, match="training-only"):
        ReviewedRoutes(data)
    data.split = "train"
    groups[2]["ids"] = groups[0]["ids"]
    write(root / "verified.json", record)
    with pytest.raises(ValueError, match="Repeated"):
        ReviewedRoutes(data)

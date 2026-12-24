"""Validate the instruction and path interfaces without loading production weights."""

from types import SimpleNamespace

import pytest
import torch

from cognitive_vln.map_policy.config import config, expanded_config, write
from cognitive_vln.map_policy.policy import StepDecision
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
    words, _ = model(tokens, tokens.ne(0), routes * 2, valid)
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


def test_route_loss_backpropagates_through_frozen_neobert_to_paths():
    model = tiny().train()
    tokens = torch.tensor([[12, 37]])
    valid = torch.tensor([[True, False, True]])
    routes = torch.randn(1, 3, 16, requires_grad=True)
    _, scores = model(tokens, tokens.ne(0), routes, valid)
    scores[0, 0].sum().backward()
    assert not routes.grad[~valid].any()
    assert routes.grad[0, 2].norm() > 0
    assert model.route_output.weight.grad.norm() > 0
    for key, p in model.named_parameters():
        if key.startswith(("point_norm.", "route_input.", "route_output.")):
            assert p.requires_grad
        else:
            assert not p.requires_grad and p.grad is None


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


def test_step_decision_compares_only_live_locations_and_words():
    model = tiny()
    decision = StepDecision(
        {"hidden_dim": 8, "text_dim": 16}, {"heads": 2, "hidden": 24}, 12
    ).train()
    state = torch.randn(2, 8)
    text = torch.randn(2, 4, 8, requires_grad=True)
    mask = torch.tensor([[True, True, False, False], [True] * 4])
    locations = torch.randn(2, 4, 12, requires_grad=True)
    valid = torch.tensor([[True, False, True], [False] * 3])
    args = (state, text, mask, locations, valid, model.phase)
    scores = decision(*args)
    assert scores.isfinite().all()
    scores[0, 1, 0].backward()
    assert decision.output.weight.grad.norm() > 0
    assert locations.grad[0, 3].norm() > 0 and text.grad[0, 0].norm() > 0
    assert not locations.grad[0, 2].any() and not text.grad[~mask].any()
    assert all(layer.qkv.weight.grad.norm() > 0 for layer in decision.layers)
    small = decision(
        state[:1],
        text[:1, :2],
        mask[:1, :2],
        locations[:1, [0, 3, 1]],
        valid[:1, [2, 0]],
        model.phase,
    )
    torch.testing.assert_close(small, scores[:1, [0, 3, 1]])


def test_curriculum_isolates_scale_and_matches_t1_order(tmp_path):
    import random

    from cognitive_vln.map_policy.corrections import recovery_count
    from cognitive_vln.map_policy.train import training_reference

    first = config("configs/map_point_policy_large_gru.yaml")
    second = expanded_config(first)
    t = first["training"]
    assert t["initialize"] is None and training_reference(None, None, t) is None
    assert all(c["training"]["freeze_text_backbone"] for c in (first, second))
    assert [recovery_count(30, t, i) for i in range(1, 6)] == [0, 10, 20, 30, 30]
    assert recovery_count(30, second["training"], 1) == 30
    assert first["training"]["scale_parts"] == 0
    assert first["training"]["rxr_start"] == 2
    assert second["training"]["scale_parts"] == 6
    assert second["training"]["rxr_start"] == 1
    assert second["training"]["initialize"] != first["training"]["initialize"]
    write(tmp_path / "phase2.json", second)
    assert config(tmp_path / "phase2.json") == second
    for invalid in (
        {"retention_weight": 1.0},
        {"initialize": "t1.pt"},
        {"freeze_text_backbone": False},
    ):
        write(tmp_path / "invalid.json", dict(first, training={**t, **invalid}))
        with pytest.raises(ValueError):
            config(tmp_path / "invalid.json")
    data = SimpleNamespace(batches=lambda *_: [(None, None)] * 6)
    rxr = SimpleNamespace(
        data=data,
        meta={"seed": 173},
        source="rxr",
        batch_count=lambda e: 3,
        batches=lambda e: [(None, None)] * 3,
    )
    mixed = list(ReviewedRoutes.mix(rxr, 2, 6, {}))
    assert [i for i, (s, *_) in enumerate(mixed) if s == "rxr"] == sorted(
        random.Random(171).sample(range(9), 3)
    )


@pytest.mark.parametrize("success", [1150, 1140])
def test_handoff_requires_full_replay_and_protects_the_start(tmp_path, success):
    from scripts.stage_t1_training import selected_parent

    def result(n, epoch):
        return {
            "split": "val_unseen",
            "episodes": 1839,
            "epoch": epoch,
            "counts": {"success": n},
            "success": n / 1839,
            "spl": 0.55,
            "ndtw": 0.7,
        }

    control = tmp_path / "control/rollout.json"
    replay = tmp_path / "rollouts/val_unseen/best_rollout/rollout.json"
    for path in (control, replay):
        path.parent.mkdir(parents=True)
    write(control, result(1148, 0))
    write(replay, result(success, 3))
    chosen = "best_rollout.pt" if success > 1148 else "baseline.pt"
    write(
        tmp_path / "selection.json",
        {
            "control": [1148, 0.55, 0.7],
            "trained": [success, 0.55, 0.7],
            "epoch": 3,
            "recommended": chosen,
        },
    )
    assert selected_parent(tmp_path) == tmp_path / chosen
    write(replay, result(success + 1, 3))
    with pytest.raises(ValueError, match="replay"):
        selected_parent(tmp_path)

import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from cognitive_vln.map_policy import rollout
from cognitive_vln.map_policy.joint import RouteComparison
from cognitive_vln.map_policy.online import (
    OnlineTraining,
    log_policy,
    objective,
    relative_advantages,
)
from cognitive_vln.map_policy.train_reward import outcome


def test_train_reward_does_not_count_walking_through_goal():
    assert outcome(0, 4, 8, False, 3) == [0, 0, 0]
    assert outcome(0, 4, 8, True, 3) == [1.5, 1, 0.5]
    assert outcome(3, 4, 8, True, 3)[1] == 0
    assert all(math.isfinite(x) for x in outcome(math.inf, math.inf, 4, True, 3))
    assert outcome(2, 4, 4, True, 3)[0] > outcome(2, 4, 8, True, 3)[0]


def test_online_rejects_validation_before_reading_labels():
    with pytest.raises(ValueError, match="cannot use validation"):
        OnlineTraining(None, SimpleNamespace(split="val_unseen"), 0.25)


def test_sampling_distribution_preserves_stop_and_never_moves_to_padding():
    logits = torch.tensor([[0.0, 1.0, 9.0], [3.0, 1.0, 2.0]], requires_grad=True)
    stop = torch.full((2,), math.log(1 / 3), requires_grad=True)
    valid = torch.tensor([[True, True, False], [False, False, False]])
    x = SimpleNamespace(stop_logit=stop, move_logits=logits)
    p = log_policy(x, valid, 0.25, 1)
    torch.testing.assert_close(p.exp().sum(1), torch.ones(2))
    torch.testing.assert_close(p.exp()[:, 0], torch.full((2,), 0.5))
    assert p.exp()[1, 1] == 0.5 and p.exp()[0, 1] == p.exp()[0, -1] == 0
    assert torch.isclose(p[0, 3] - p[0, 2], torch.tensor(1.0))
    (-p[0, 2] - p[1, 1]).backward()
    assert torch.isfinite(logits.grad).all() and torch.isfinite(stop.grad).all()
    assert (logits.grad[~valid] == 0).all()


def test_group_rewards_do_not_mix_instructions_or_scale_equal_paths():
    a = relative_advantages(torch.tensor([1.0, 3.0, 5.0, 5.0, -3.0, -1.0]), 2)
    torch.testing.assert_close(a, torch.tensor([-1.0, 1.0, 0.0, 0.0, -1.0, 1.0]))
    with pytest.raises(ValueError):
        relative_advantages(a, 5)
    old = torch.full((2,), -2.0)
    p = old + torch.tensor([2.0, 0.5]).log()
    loss, kl = objective(p, old, p, torch.tensor([1.0, -1.0]), 0.2, 0.01)
    torch.testing.assert_close(loss, torch.tensor([-1.2, 0.8]))
    assert (kl == 0).all()


def test_comparison_respects_permutation_masks_and_initial_parent():
    model = RouteComparison(8, 0.0).eval()
    f = torch.randn(2, 4, 40)
    gain = torch.randn(2, 4, 4)
    pending = torch.rand(2, 4)
    mask = torch.tensor([[True, True, False, True], [False] * 4])
    assert (model(f, gain, pending, mask) == 0).all()
    torch.nn.init.normal_(model.rank[-1].weight)
    original = model(f, gain, pending, mask)
    assert original.isfinite().all() and not original[~mask].any()
    perm = [3, 2, 0, 1]
    f[~mask] = 123
    torch.testing.assert_close(
        original[:, perm], model(f[:, perm], gain[:, perm], pending, mask[:, perm])
    )


def test_closed_loop_keeps_every_instruction_even_with_no_start(monkeypatch, tmp_path):
    c = {"run": str(tmp_path)}
    data = SimpleNamespace(split="val_unseen", memories={})
    rows = [
        {
            "id": str(i),
            "scene": "room",
            "trajectory": i // 3,
            "text": str(i),
            "rotation": [0, 0, 0, 1],
        }
        for i in range(1839)
    ]
    entries = {
        r["id"]: {"start": None if i == 0 else i, "scene": "room"}
        for i, r in enumerate(rows)
    }
    monkeypatch.setattr(rollout, "episodes", lambda c, s: {"room": rows})
    monkeypatch.setattr(
        rollout,
        "read",
        lambda p: {"max_moves": 117} if p.name == "budget.json" else entries,
    )
    monkeypatch.setattr(rollout, "load", lambda p: {k: (k, None) for k in entries})
    monitor = rollout.ValidationRollout(c, data)
    assert len(monitor.scenes["room"]) == 1839
    assert monitor.scenes["room"][0].node is None
    with pytest.raises(ValueError, match="full val_unseen"):
        rollout.ValidationRollout(c, data, limit=106)
    with pytest.raises(ValueError, match="full val_unseen"):
        rollout.ValidationRollout(c, data, split="val_seen")
    with pytest.raises(ValueError, match="positive"):
        rollout.ValidationRollout(c, limit=0)
    assert len(rollout.ValidationRollout(c, limit=2).scenes["room"]) == 2
    rows[10] = rows[11]
    with pytest.raises(ValueError, match="roster"):
        rollout.ValidationRollout(c, data)

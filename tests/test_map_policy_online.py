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


def test_stopping_earlier_can_succeed_when_the_observed_path_fails():
    from cognitive_vln.map_policy.train_reward import score_path

    surface = SimpleNamespace(distance=lambda pos, goal: abs(pos - goal))
    final, at_decisions = score_path(
        surface, 6, 3, 0, 10, 12, True, [(0, 0), (3, 3), (5, 5), (7, 9), (10, 12)]
    )
    assert final[1:] == [0, 0]
    assert at_decisions == [[0, 0], [0, 0], [1, 1], [1, 2 / 3], [0, 0]]
    final, at_decisions = score_path(surface, 6, 3, 0, 6, 6, False, [(0, 0)])
    assert final[1:] == [0, 0] and at_decisions == [[0, 0]]


def test_prefix_scoring_ranks_success_and_efficiency_within_an_instruction():
    from cognitive_vln.map_policy.online import prefix_losses

    stop = torch.full((3,), math.log(1 / 3), requires_grad=True)
    scores = torch.zeros((3, 2), requires_grad=True)
    output = SimpleNamespace(stop_logit=stop, diagnostics={"prefix_scores": scores})
    labels = torch.tensor([[0.0, 0.0], [1.0, 1.0], [1.0, 0.25]])
    weights = torch.full((3,), 1 / 3)
    losses = prefix_losses(output, labels, weights, 0.25)
    torch.testing.assert_close(losses[:2], torch.full((2,), math.log(2)))
    rank = torch.autograd.grad(losses[2], scores, retain_graph=True)[0]
    assert rank[1, 0] < rank[2, 0] < rank[0, 0]
    losses.sum().backward()
    assert stop.grad[0] > 0 and (stop.grad[1:] < 0).all()
    failed = prefix_losses(output, labels * 0, weights, 0.25)
    assert failed[2] == 0 and failed[:2].isfinite().all()
    assert (torch.autograd.grad(failed.sum(), stop)[0] > 0).all()


def test_balanced_online_sampling_backfills_without_reusing_instructions():
    import random
    from cognitive_vln.map_policy.online import select_starts

    entries = {i: {"length_m": v} for i, v in enumerate([7.99, 8, 12] * 9)}
    pool = [
        SimpleNamespace(
            eid=i, words=None, samples=[dict(t=0, start=0, initial_rotation=[])]
        )
        for i in entries
    ]
    rng = random.Random(0)
    settings = {"instructions_per_scene": 12}
    selected = select_starts(pool, entries, settings, rng)
    assert len({s.eid for s in selected}) == 12
    assert [sum(s.eid % 3 == i for s in selected) for i in range(3)] == [4, 4, 4]
    remaining = [s for s in pool if s.eid % 3]
    assert len({s.eid for s in select_starts(remaining, entries, settings, rng)}) == 12
    assert len(select_starts(pool[:2], entries, settings, rng)) == 2


def test_alternate_commands_are_training_only_and_pose_specific(tmp_path, monkeypatch):
    import json
    from cognitive_vln.map_policy.distillation import alternate_words

    with pytest.raises(ValueError, match="Only training"):
        alternate_words(SimpleNamespace(split="val_unseen"))
    data = tmp_path / "data"
    data.mkdir()
    group = []
    roster = {}
    for i in range(4):
        row = dict(start=1, t=0, initial_rotation=[0, i // 2, 0, 1 - i // 2])
        group.append(
            SimpleNamespace(eid=str(i), samples=[row], words=torch.tensor([i]))
        )
        roster[str(i)] = dict(scene="s", start=1, node_ids=["x", "y"])
    (data / "train-episodes.json").write_text(json.dumps(roster))
    train = SimpleNamespace(
        c={"run": str(tmp_path)}, split="train", segments={"s": group}
    )

    def wordings(c, split):
        assert split == "train"
        return {"s": [dict(id=str(i), trajectory=i // 2) for i in range(4)]}

    monkeypatch.setattr("cognitive_vln.map_policy.distillation.episodes", wordings)
    result = alternate_words(train)
    assert {k: [int(x.item()) for x in v] for k, v in result.items()} == {
        "0": [1],
        "1": [0],
        "2": [3],
        "3": [2],
    }
    group[2].samples[0]["initial_rotation"] = group[3].samples[0][
        "initial_rotation"
    ] = [0, 0, 0, 1]
    assert [int(v.item()) for v in alternate_words(train)["0"]] == [1]
    group[2].samples[0]["initial_rotation"] = [0, 1, 0, 0]
    with pytest.raises(ValueError, match="multiple human"):
        alternate_words(train)
    group[2].samples[0]["initial_rotation"] = [0, 0, 0, 1]
    roster["1"]["node_ids"] = ["x", "z", "y"]
    (data / "train-episodes.json").write_text(json.dumps(roster))
    with pytest.raises(ValueError, match="multiple human"):
        alternate_words(train)


def test_distillation_keeps_teacher_detached_and_masks_empty_moves():
    from cognitive_vln.map_policy.distillation import decision_distillation

    valid = torch.tensor([[True, False], [False, False], [True, True]])
    batch = SimpleNamespace(
        inputs={"valid": valid},
        targets={
            "stop": torch.tensor([False, True, False]),
            "positive": torch.tensor([[True, False], [False, False], [False, False]]),
        },
    )

    def policy(stop):
        return SimpleNamespace(
            stop_logit=torch.tensor(stop, requires_grad=True),
            move_logits=torch.randn(3, 2, requires_grad=True),
        )

    student = policy([1.0, -2.0, 1.0])
    teacher = policy([-5.0, 3.0, -3.0])
    loss = decision_distillation(student, teacher, batch, 0.25)
    assert loss > 0 and loss.isfinite()
    loss.backward()
    assert student.stop_logit.grad[0] > 0 and student.stop_logit.grad[1] < 0
    assert student.stop_logit.grad[2] == 0
    assert torch.isfinite(student.move_logits.grad).all()
    assert teacher.stop_logit.grad is None and teacher.move_logits.grad is None

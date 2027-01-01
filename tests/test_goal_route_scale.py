from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from goal_route_scale import approved_rows, location_loss, schedule, unambiguous, verify
from keypoint_paths import PointIndex
from train_goal_route import save_checkpoint


def example():
    return dict(scene="train", source="auto", tier="ordered", route=[0, 1, 3],
                points=[3], stops=[1, 3], row=1, rotation=[0., 1., 0., 0.], text="Find the desk.")


def test_clean_evidence_replays_only_on_its_own_directed_map():
    links = {i: {} for i in range(4)}
    for u, v in [(0, 1), (1, 3), (0, 2), (2, 1)]:
        links[u][v] = SimpleNamespace(length=1.)
    index = PointIndex(SimpleNamespace(links=links))
    bits = 1 | 8 | 16
    verify(example(), "train", "auto", bits, index)
    for changed in [dict(scene="val"), dict(source="manual"), dict(stops=[0, 3]),
                    dict(route=[0, 2, 3]), dict(rotation=[0]*4), dict(tier="weak_ordered"),
                    dict(points=[1, 3]), dict(stops=[2])]:
        with pytest.raises(ValueError):
            verify(dict(example(), **changed), "train", "auto", bits, index)
    for bad in [bits & ~1, bits & ~16, bits & ~8, bits | 32]:
        with pytest.raises(ValueError):
            verify(example(), "train", "auto", bad, index)


def test_contradictory_commands_at_same_pose_removed_together():
    r = example()
    ambiguous = dict(r, text="find THE desk!", route=[0, 2])
    other = dict(r, rotation=[0, 0, 0, 1])
    assert list(unambiguous([r, ambiguous, other])) == [other]
    assert list(unambiguous([r, dict(r, row=54)])) == [r]


def test_export_must_match_independent_roster_and_live_graph():
    choices = approved_rows([[["train", [1, 2]]], [["train", [3]]]])
    assert choices == {"train": {1, 2, 3}}
    for bad in [[], [[["train", [1]], ["other", [1]]]]]:
        with pytest.raises(ValueError):
            approved_rows(bad)
    index = SimpleNamespace(column=dict.fromkeys([0, 1, 2, 3]), path=lambda u, v: [1, 3])
    verify(example(), "train", "auto", None, index, approved=choices["train"])
    for update in ({"row": 4}, {"tier": "weak_ordered"}, {"route": [0, 2, 3]}):
        with pytest.raises(ValueError):
            verify(dict(example(), **update), "train", "auto", None, index, approved=choices["train"])


def test_extra_batches_keep_all_samples_once_without_replacing_human_steps():
    src = {"a": dict.fromkeys(range(10)), "b": {22: None}, "c": {23: None}}
    limits = {"a": 3, "b": 2, "c": 12}
    for steps in (1, 4, 10):
        result = schedule(src, limits, steps, seed=52)
        assert len(result) == steps
        assert all(0 < len(b) <= limits[k] for batch in result for k, b in batch)
        assert Counter((k, i) for batch in result for k, part in batch for i in part) == Counter(
            (k, i) for k, group in src.items() for i in group)
        assert result == schedule(src, limits, steps, seed=52)


def test_location_training_rewards_accepted_mass_and_ground_truth():
    x = torch.zeros(2, 3, requires_grad=True)
    y = torch.tensor([2, 0])
    sites = torch.tensor([[1, 2], [0, -1]])
    loss = location_loss(x, y, sites)
    loss.mean().backward()
    assert x.grad[0, 2] < x.grad[0, 1] < x.grad[0, 0]
    assert x.grad[1, 0] < 0 < x.grad[1, 1] and x.grad[1, 1] == x.grad[1, 2]


def test_checkpoint_preserves_parent_and_previous_best_across_resumes(tmp_path):
    latest = tmp_path / "latest.pt"
    best = tmp_path / "best.pt"
    parent = tmp_path / "parent.pt"
    torch.save({"epoch": 3}, parent)
    latest.hardlink_to(parent)
    best.hardlink_to(parent)
    save_checkpoint(latest, {"epoch": 4}, True)
    assert latest.samefile(best) and not latest.samefile(parent)
    save_checkpoint(latest, {"epoch": 5}, False)
    assert [torch.load(p, weights_only=True)["epoch"] for p in (parent, best, latest)] == [3, 4, 5]
    with pytest.raises(Exception):
        save_checkpoint(latest, {"epoch": lambda: 6}, True)
    assert torch.load(best, weights_only=True)["epoch"] == 4
    assert torch.load(latest, weights_only=True)["epoch"] == 5

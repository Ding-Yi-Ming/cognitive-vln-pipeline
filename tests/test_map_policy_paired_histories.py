"""Controls for matched histories and crossed instructions."""

import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cognitive_vln.map_policy import paired_histories as pairs
from cognitive_vln.map_policy.candidates import RouteState
from cognitive_vln.map_policy.dataset import Segment
from cognitive_vln.map_policy.geometry_graph import Edge, GeometryGraph


def make_data():
    xyz = np.asarray([[0, 0, 0], [1, 0, 0], [2, 0, 0], [1, 0, 1]], dtype="f")
    g = GeometryGraph(xyz, list("abcd"), range(4), {"radius_m": 3.0, "min_move_m": 0.3})
    for i in (0, 2, 3):
        g.add(i, 1, Edge([xyz[i], xyz[1]], 1.0))
        g.add(1, i, Edge([xyz[1], xyz[i]], 1.0))
    eps = []
    segments = []
    rot = [0.0, 0.0, 0.0, 1.0]
    for key, target in (("a", 2), ("b", 3), ("c", 3)):
        eps.append(
            {
                "id": key,
                "scene": "room",
                "start": [0, 0, 0],
                "rotation": rot,
                "trajectory": target,
            }
        )
        state = RouteState(g, 0, rot)
        events = [state.event]
        rows = []
        for t, u in enumerate([0, 1, target]):
            if t:
                events.append(state.advance(u))
            row = state.snapshot(t)
            row["label"] = {
                "stop": t == 2,
                "hits": {target},
                "positive": []
                if t == 2
                else [row["rows"].index(1 if not t else target)],
                "terminal": {target},
            }
            rows.append(row)
        words = torch.full((target, 3), float(ord(key)))
        segments.extend(
            [
                Segment("room", key, words, events[:2], rows[:2]),
                Segment("room", key, words, events, rows[2:]),
            ]
        )
    return SimpleNamespace(
        split="train",
        c={"run": ".", "seed": 173, "training": {"segments_per_batch": 8}},
        memories={"room": SimpleNamespace(centers=torch.tensor([2, 3, 1]))},
        segments={"room": segments},
        held={},
    ), eps


@pytest.fixture
def case(monkeypatch):
    data, eps = make_data()
    monkeypatch.setattr(pairs, "read", lambda _: {"room": {"train": eps}})
    return data, eps


def get_pair(data):
    sampler = pairs.PairSampler(data)
    sampler.start_epoch(7)
    return sampler.take("room")


def test_only_train_same_original_pose_and_unambiguous_stops(case):
    data, eps = case
    data.split = "val_unseen"
    with pytest.raises(ValueError, match="training"):
        pairs.pair_pool(data)
    data.split = "train"
    data.held = {"b"}
    with pytest.raises(ValueError, match="Held"):
        pairs.pair_pool(data)
    data.held = {}
    eps[0]["start"] = [0.1, 0, 0]
    assert not pairs.pair_pool(data)["room"]
    eps[0]["start"] = [0, 0, 0]
    data.segments["room"][1].samples[-1]["label"]["hits"].add(3)
    data.segments["room"][0].samples[0]["label"]["hits"].add(3)
    assert not pairs.pair_pool(data)["room"]


def test_one_pair_per_route_includes_whole_history_no_crossed_action_labels(case):
    data, _ = case
    state = random.getstate()
    sampler = pairs.PairSampler(data)
    sampler.start_epoch(1)
    item = sampler.take("room")
    assert sampler.expected == 1 and not sampler.queue["room"]
    assert state == random.getstate()
    assert item.branch and item.audit({})["goal_centers"] == [1, 1]
    x = item.batch.inputs
    assert x["step"].tolist() == [1, 2, 1, 2, 2, 2]
    assert x["episode"].tolist() == [0, 0, 1, 1, 2, 3]
    assert x["anchors"].tolist() == [[0, 1, 2], [0, 1, 3], [0, 1, 2], [0, 1, 3]]
    assert torch.equal(x["words"][0], x["words"][3])
    assert torch.equal(x["words"][1], x["words"][2])
    assert set(x).isdisjoint({"goals", "hits", "terminal", "label", "stop", "positive"})
    assert not item.batch.targets["positive"][4:].any()
    assert not item.batch.targets["reliable"][4:].any()
    assert all("label" not in r for _, r in item.batch.records[4:])
    x["events"][2, 0, 0] += 1
    with pytest.raises(ValueError, match="history"):
        item.audit({})


def mock_scores(item):
    return SimpleNamespace(
        move_logits=torch.zeros(item.batch.inputs["valid"].shape, requires_grad=True),
        stop_logit=torch.zeros(6, requires_grad=True),
        diagnostics={
            k: torch.zeros((6, 4, 3), requires_grad=True)
            for k in ("prior_logits", "route_logits")
        },
    )


def test_swapping_only_instruction_reverses_stop_and_goal_gradient(case):
    item = get_pair(case[0])
    out = mock_scores(item)
    stop, goal, move = pairs.comparison_losses(out, item, 0.25)
    (stop + goal + move).backward()
    assert torch.sign(out.stop_logit.grad).tolist() == [0, -1, 0, -1, 1, 1]
    # Arrival on A with B must favor B, not the physical arrival A.
    for i, goal_index in enumerate([0, 0, 1, 1, 1, 0]):
        g = out.diagnostics["route_logits"].grad[i, -1]
        assert g[goal_index] < 0 < g[1 - goal_index]
    assert not out.diagnostics["route_logits"].grad[:, :-1].any()
    assert out.diagnostics["prior_logits"].grad[0, -1, 0] < 0
    assert out.diagnostics["prior_logits"].grad[2, -1, 1] < 0
    assert not out.move_logits.grad[[1, 3, 4, 5]].any()
    for i in (0, 2):
        pos = item.batch.targets["positive"]
        assert out.move_logits.grad[i, pos[i]].item() < 0
        assert out.move_logits.grad[i, pos[2 - i]].item() > 0


def test_neutral_branch_and_absent_centers_do_not_create_false_targets(case):
    data, _ = case
    row = data.segments["room"][0].samples[1]
    row["label"]["neutral_moves"] = {3}
    item = get_pair(data)
    assert not item.branch
    item.audit({})
    out = mock_scores(item)
    item.goals.zero_()
    stop, goal, move = pairs.comparison_losses(out, item, 0.25)
    assert stop > 0 and goal == move == 0
    stop.backward()
    assert out.move_logits.grad is None


def test_unreachable_goal_is_excluded_without_touching_the_other_instruction(case):
    item = get_pair(case[0])
    out = mock_scores(item)
    for x in out.diagnostics.values():
        with torch.no_grad():
            x[:, -1, 0] = -torch.inf
    _, goal, _ = pairs.comparison_losses(out, item, 0.25)
    goal.backward()
    g = out.diagnostics["route_logits"].grad[:, -1]
    assert torch.isfinite(goal) and torch.isfinite(g).all()
    assert not g[[0, 1, 5]].any() and not g[:, 0].any()
    assert (g[[2, 3, 4], 1] < 0).all()


def test_paired_replay_keeps_the_original_batch_count_and_sampler_state(case):
    data, _ = case
    data.c["training"]["segments_per_batch"] = 1
    sampler = pairs.PairSampler(data)
    assert sampler.batches == {"room": 6}
    selected = []
    for epoch in [1, 2, 1]:
        sampler.start_epoch(epoch)
        batches = [sampler.take("room") for _ in range(6)]
        active = [i for i, x in enumerate(batches) if x]
        assert len(active) == sampler.expected == 1
        selected.append(active)
    assert selected[0] == selected[2]

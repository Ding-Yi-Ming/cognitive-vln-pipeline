"""Conventional path execution and sparse, order-preserving point supervision."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")


@pytest.fixture
def kp(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import keypoint_paths

    return keypoint_paths


def graph(n, edges):
    links = {u: {} for u in range(n)}
    xyz = np.array([[float(i), 0.0, 0.0] for i in range(n)], dtype=np.float32)
    for u, v, w in edges:
        links[u][v] = SimpleNamespace(length=w, path=[xyz[u].tolist(), xyz[v].tolist()])
    return SimpleNamespace(
        links=links,
        edge=lambda u, v: links[u][v],
        xyz=xyz,
        ids=[str(i) for i in range(n)],
    )


def test_long_hallway_and_required_turn(kp):
    g = graph(13, [(i, i + 1, 1.0) for i in range(12)] + [(0, 9, 2.0)])
    route = tuple(range(13))
    _, end, cost = kp.teaching_plan(g, route)
    assert end[0] == 8 and end[1] == 12
    assert cost[0] == 2
    assert kp.shortest_path(g, 0, 12) == ([9, 10, 11, 12], 5.0)
    # Exact equivalence, including all tied choices that save a decision.
    for i in range(12):
        for j in range(i + 1, 13):
            path, _ = kp.shortest_path(g, i, j)
            assert (path == list(route[i + 1 : j + 1])) == (j <= end[i])


def test_nonshortest_edge_replayed_and_uturn(kp):
    g = graph(4, [(0, 1, 4), (0, 2, 1), (2, 1, 1), (1, 2, 1), (2, 3, 1)])
    route, end, cost = kp.teaching_plan(g, (0, 1, 2, 3))
    assert route == (0, 2, 1, 2, 3)
    assert end == [2, 2, 4, 4] and cost[0] == 2
    with pytest.raises(ValueError):
        kp.shortest_path(g, 3, 2)
    with pytest.raises(ValueError):
        kp.shortest_path(g, 2, 2)
    with pytest.raises(ValueError):
        kp.teaching_plan(g, (3, 1))
    assert kp.teaching_plan(g, (3,)) == ((3,), [], [0])


def test_directory_preserves_reachable_unassigned_nodes(kp):
    g = graph(
        7,
        [
            (0, 1, 1),
            (1, 0, 1),
            (1, 2, 1),
            (2, 1, 1),
            (0, 3, 1),
            (3, 4, 1),
            (4, 3, 1),
            (4, 5, 1),
        ],
    )
    d = kp.RegionIndex(g, [0, 0, 0, 1, 1, -1, -1])
    assert sorted(d.rows.tolist()) == list(range(7))
    assert d.owner == [-1, 0, 1]
    for u, moves in enumerate(
        (
            {1, 2, 3, 4, 5},
            {0, 2, 3, 4, 5},
            {0, 1, 3, 4, 5},
            {4, 5},
            {3, 5},
            set(),
            set(),
        )
    ):
        components, counts = d.accessible([u])
        assert set(d.rows[components[0, d.component]]) - {u} == moves
        assert counts.sum() == len(moves) + 1


def test_region_has_no_width_limit(kp):
    n = 2631
    g = graph(n, [(i, (i + 1) % n, 1.0) for i in range(n)])
    d = kp.RegionIndex(g, [5] * n)
    assert d.owner == [5] and d.sizes.tolist() == [n]
    assert d.slots[n - 1] == (0, n - 1)


def test_boundary_labels_cover_regions_and_only_causal_history(kp):
    from keypoint_supervision import (
        Demo,
        decisions,
        inputs,
        pose,
        segment_loss,
        targets,
    )

    g = graph(4, [(0, 1, 1), (1, 2, 1), (2, 3, 1)])
    route, end, cost = kp.teaching_plan(g, tuple(range(4)))
    q = [0.0, 0.0, 0.0, 1.0]
    d = Demo(
        "a",
        "x",
        torch.randn(2, 768),
        [(np.zeros(13), u) for u in route],
        [pose(i, 0, q, i, g.xyz[i].tolist(), q) for i in route],
        route,
        end,
        cost,
    )
    seg = decisions(d, g)
    index = kp.RegionIndex(g, list(range(4)))
    memory = SimpleNamespace(index=index, ids=g.ids, xyz=torch.tensor(g.xyz))
    batch = inputs([seg], memory)
    t = targets([seg], memory)
    assert batch["step"].tolist() == [0, 3]
    assert batch["visits"].tolist() == [[1, 0, 0, 0], [1, 1, 1, 1]]
    assert batch["region_visits"].tolist() == [[1, 0, 0, 0], [1, 1, 1, 1]]
    assert t["legal"].tolist() == [[0, 1, 2]] and t["efficient"].tolist() == [[2]]
    assert t["length"].tolist() == [1, 0]
    scores = torch.zeros(6, requires_grad=True)
    loss = segment_loss(scores.log_softmax(0), t["legal"]) + segment_loss(
        scores.log_softmax(0), t["efficient"]
    )
    loss.sum().backward()
    assert scores.grad[2] < scores.grad[0] < scores.grad[3]


def test_low_level_traversal_and_budget(kp):
    from keypoint_rollout import execute

    from cognitive_vln.map_policy.rollout import initialize

    g = graph(12, [(i, i + 1, 1.0) for i in range(11)])
    start = SimpleNamespace(node=0, eid="a", rotation=[0.0, 0.0, 0.0, 1.0])
    for budget in (7, 11):
        state, r = initialize(g, start)
        events, length = execute(g, state, r, 11, budget)
        assert length == 11 and len(events) == budget and r["length_m"] == budget
        assert [u for _, u in events] == list(range(1, budget + 1))
        assert len(r["nodes"]) == len(r["path"]) == budget + 1
        if budget == 7:
            assert r["status"] == "MOVE_LIMIT"
        else:
            assert r["status"] is None
            execute(g, state, r, None, budget)
            assert r["status"] == "STOP"


def test_adaptive_search_can_take_fifth_region_or_stop_after_one(kp):
    from keypoint_search import search

    sizes = torch.tensor([64, 64, 64, 64, 1])
    m = SimpleNamespace(ids=range(257), sizes=sizes)
    y = SimpleNamespace(
        encoded=SimpleNamespace(memory=m),
        region=torch.tensor(
            [[[0.3, 0.25, 0.2, 0.15, 0.1]], [[0.01, 0.02, 0.03, 0.04, 0.9]]]
        ).log(),
        length=torch.zeros(2, 1),
        stop=torch.tensor([-1.0, -1.0]),
    )

    class Uniform:
        def points(self, y, x, src, t, region):
            lengths = sizes[region]
            group = torch.arange(len(src)).repeat_interleave(lengths)
            rows = (
                torch.arange(int(lengths.sum()))
                + (64 * region - lengths.cumsum(0) + lengths)[group]
            )
            return (
                (y.region[src, t, region] - lengths.float().log())[group],
                rows,
                lengths,
                group,
            )

    first, second = search(Uniform(), y, {})
    assert first.nodes == second.nodes == [256]
    assert first.expanded == [5] and second.expanded == [1]


def test_suffix_supervision_has_no_future_inputs(kp):
    from keypoint_supervision import inputs, pose, targets

    from cognitive_vln.map_policy.dataset import Segment

    g = graph(4, [(i, (i + 1) % 4, 1.0) for i in range(4)])
    index = kp.RegionIndex(g, [0] * 4)
    m = SimpleNamespace(ids=g.ids, index=index, xyz=torch.tensor(g.xyz))
    q = [0.0, 0.0, 0.0, 1.0]
    rows = [
        dict(
            pose(i, 0, q, i, g.xyz[i].tolist(), q),
            options=[(i + 1, True)] if i < 3 else [],
        )
        for i in range(4)
    ]
    s = Segment(
        "a", "x", torch.ones(1, 768), [(np.zeros(13), i) for i in range(4)], rows
    )
    t = targets([s], m)
    assert t["length"].tolist() == [3, 2, 1, 0]
    assert t["origin"].tolist() == [0, 0, 0, 1, 1, 2]
    assert t["horizon"].tolist() == [0, 1, 2, 0, 1, 0]
    assert t["legal"].flatten().tolist() == [1, 6, 11, 14, 19, 23]
    x = inputs([s], m)
    assert x["visits"].tolist()[1] == [1, 1, 0, 0]
    assert "options" not in x and "goal" not in x and "horizon" not in x


def test_forecast_reaches_first_decision(kp):
    from keypoint_policy import Itinerary

    torch.manual_seed(3)
    plan = Itinerary(16, 8, 2, 0.0, 7)
    captured = []

    def save(module, args, output):
        output.retain_grad()
        captured.append(output)

    plan.feedback.register_forward_hook(save)
    state = torch.randn(1, 16)
    steps, length = plan(
        state,
        torch.randn(1, 3, 16),
        torch.ones(1, 3, dtype=torch.bool),
        torch.randn(1, 2, 8),
        torch.tensor([[32, 200]]),
        torch.tensor([3]),
    )
    steps[0, 0, 0].backward()
    assert length[0, 3:].isneginf().all()
    assert captured[0].grad[0, 1:3].abs().sum() > 0
    assert captured[0].grad[0, 3:].abs().sum() == 0


def test_policy_called_only_at_keypoints(kp, monkeypatch):
    import keypoint_rollout

    g = graph(12, [(i, i + 1, 1.0) for i in range(11)])
    start = SimpleNamespace(
        node=0, eid="a", rotation=[0.0, 0.0, 0.0, 1.0], words=torch.randn(2, 768)
    )
    index = kp.RegionIndex(g, [0] * 12)
    m = SimpleNamespace(ids=g.ids, scene="a", xyz=torch.tensor(g.xyz), index=index)
    encoded = SimpleNamespace(memory=m)
    calls = []
    searches = []

    def search(graph, u, v):
        searches.append((u, v))
        return kp.shortest_path(graph, u, v)

    monkeypatch.setattr(keypoint_rollout, "shortest_path", search)

    class Net:
        training = False

        def __call__(self, enc, x, previous):
            calls.append(x["anchors"][0].tolist())
            assert (previous is None) == (len(calls) == 1)
            return SimpleNamespace(
                stop=torch.tensor([-2.0 if len(calls) == 1 else 2.0]),
                history=torch.ones(2, 1, 3),
            )

    from keypoint_search import Plan

    def choose(net, y, x):
        if len(calls) == 1:
            return [Plan([11, 11, 10, 11], [(0, 11, -1.0)], [1, 1, 1, 1])]
        return [Plan([], [], [])]

    monkeypatch.setattr(keypoint_rollout, "search", choose)
    (run,) = keypoint_rollout.navigate(Net(), encoded, g, [start], 117)
    assert run["status"] == "STOP" and run["nodes"] == g.ids
    assert calls == [[0], list(range(1, 12))]
    assert searches == [(0, 11)]
    assert run["decisions"][0]["plan"] == ["11", "10", "11"]
    assert run["decisions"][0]["raw_plan"] == ["11", "11", "10", "11"]


def test_trajectory_audit(kp, tmp_path):
    import gzip
    import json

    from keypoint_rollout import plan_statistics

    trace = tmp_path / "paths.jsonl.gz"
    move = {
        "edge_index": 0,
        "node": "a",
        "plan": ["c", "b"],
        "raw_plan": ["c", "c", "b"],
        "decision": "GO_TO",
        "selected": "c",
        "executed_edges": 2,
        "expanded_regions": [1, 2, 1],
        "first_points_scored": 2631,
    }
    stop = {
        "edge_index": 2,
        "node": "c",
        "plan": [],
        "decision": "STOP",
        "executed_edges": 0,
    }
    with gzip.open(trace, "wt") as f:
        print(
            json.dumps(
                {"nodes": ["a", "b", "c"], "decisions": [move, stop], "status": "STOP"}
            ),
            file=f,
        )
        print(
            json.dumps({"nodes": [], "decisions": [], "status": "NO_ATTACHMENT"}),
            file=f,
        )
    stats = plan_statistics([trace])
    assert stats["moves"] == 1 and stats["episodes"] == 2
    assert stats["average_horizon"] == 2 and stats["average_points"] == 2631
    assert stats["consecutive_repeat_rate"] == pytest.approx(1 / 3)

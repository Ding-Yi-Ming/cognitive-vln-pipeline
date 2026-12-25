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


def test_directed_reachability_includes_unassigned_geometry(kp):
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
    d = kp.PointIndex(g)
    assert sorted(d.rows.tolist()) == list(range(7))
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
        reachable = d.accessible([u])
        assert set(d.rows[reachable[0]]) == moves | {u}


def test_full_map_point_scoring_and_gradients(kp):
    from keypoint_policy import point_logits
    from keypoint_search import search

    n = 6699
    g = graph(n, [(i, (i + 1) % n, 1.0) for i in range(n)])
    index = kp.PointIndex(g)
    rows = torch.as_tensor(index.rows)
    assert index.column[n - 1] == n - 1
    x = torch.ones(1, 2, 1, requires_grad=True)
    keys = torch.zeros(1, n, 1)
    keys[0, -1, 0] = 1
    keys[0, 0, 0] = 2
    keys.requires_grad_()
    y = point_logits(x, keys, torch.tensor(index.accessible([0])), rows, rows[:1])
    assert y.shape == (1, 2, n)
    assert y[0, 0, 0].isneginf() and y[0, 1, 0] == 2
    assert y[0, 0].softmax(0)[-1].item() == pytest.approx(np.e / (n - 2 + np.e))
    (plan,) = search(
        SimpleNamespace(
            encoded=SimpleNamespace(memory=SimpleNamespace(rows=rows)),
            length=torch.tensor([[0.0, 1.0]]),
            stop=torch.tensor([-0.5]),
            points=y,
        )
    )
    assert plan.nodes == [n - 1, 0] and plan.scored == n - 1
    (-y[0, 0].log_softmax(0)[1]).backward()
    assert keys.grad[0, 0] == 0 and keys.grad[0, 1] < 0
    assert (keys.grad[0, 2:] > 0).all()


def test_boundary_labels_cover_points_and_only_causal_history(kp):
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
    index = kp.PointIndex(g)
    memory = SimpleNamespace(
        index=index,
        rows=torch.as_tensor(index.rows),
        ids=g.ids,
        xyz=torch.tensor(g.xyz),
    )
    batch = inputs([seg], memory)
    t = targets([seg], memory)
    assert batch["step"].tolist() == [0, 3]
    assert batch["visits"].tolist() == [[1, 0, 0, 0], [1, 1, 1, 1]]
    assert batch["accessible"].tolist() == [[True] * 4, [False, False, False, True]]
    assert t["legal"].tolist() == [[1, 2, 3]] and t["efficient"].tolist() == [[3]]
    assert t["goal"].tolist() == [3, 3]
    assert t["length"].tolist() == [1, 0]
    scores = torch.zeros(1, 6, requires_grad=True)
    loss = segment_loss(scores.log_softmax(1), t["legal"]) + segment_loss(
        scores.log_softmax(1), t["efficient"]
    )
    loss.sum().backward()
    assert scores.grad[0, 3] < scores.grad[0, 1] < scores.grad[0, 4]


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


def test_ties_unreachable_and_binary_stop(kp):
    from keypoint_policy import point_logits
    from keypoint_search import search

    # Map row ids include non-geometric gaps. The last point has a large
    # score but is not reachable from the first three positions.
    rows = torch.tensor([1, 5, 9, 30])
    valid = torch.tensor(
        [[True, True, True, False]] * 3 + [[False, False, False, True]]
    )
    logits = point_logits(
        torch.ones(4, 1, 1),
        torch.tensor([0.0, 1.0, 1.0, 99.0]).reshape(1, 4, 1),
        valid,
        rows,
        rows,
    )
    y = SimpleNamespace(
        encoded=SimpleNamespace(memory=SimpleNamespace(rows=rows)),
        points=logits,
        length=torch.zeros(4, 1),
        stop=torch.tensor([-1.0, -1.0, 0.0, -1.0]),
    )
    first, second, stopped, isolated = search(y)
    assert first.nodes == [5] and first.finalists == [(5, 1.0), (9, 1.0)]
    assert second.nodes == [9] and second.scored == 2
    assert stopped.nodes == [] and stopped.scored == 2
    assert isolated.nodes == [] and isolated.scored == 0


def test_stop_only_loss_is_finite(kp):
    from keypoint_supervision import loss, targets

    index = kp.PointIndex(graph(1, []))
    m = SimpleNamespace(index=index, xyz=torch.zeros(1, 3))
    t = targets([SimpleNamespace(samples=[{"node": 0, "options": []}])], m)
    y = SimpleNamespace(
        stop=torch.zeros(1, requires_grad=True),
        goal=torch.zeros(1, 1),
        length=torch.zeros(1, 1),
        points=torch.full((1, 1, 1), -torch.inf),
    )
    x = {"episode": torch.tensor([0]), "words": torch.ones(1, 1, 1)}
    action, goal, future, count = loss(y, x, t)
    assert action.item() == pytest.approx(np.log(2))
    assert goal.item() == future.item() == count.item() == 0
    action.sum().backward()
    assert y.stop.grad.item() < 0


def test_suffix_supervision_has_no_future_inputs(kp):
    from keypoint_supervision import inputs, pose, targets

    from cognitive_vln.map_policy.dataset import Segment

    g = graph(4, [(i, (i + 1) % 4, 1.0) for i in range(4)])
    index = kp.PointIndex(g)
    m = SimpleNamespace(
        ids=g.ids,
        index=index,
        rows=torch.as_tensor(index.rows),
        xyz=torch.tensor(g.xyz),
    )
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
    assert t["legal"].flatten().tolist() == [1, 2, 3, 2, 3, 3]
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
        torch.tensor([[True, True]]),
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
    index = kp.PointIndex(g)
    m = SimpleNamespace(
        ids=g.ids,
        scene="a",
        xyz=torch.tensor(g.xyz),
        index=index,
        rows=torch.as_tensor(index.rows),
    )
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

    def choose(y):
        if len(calls) == 1:
            return [Plan([11, 11, 10, 11], [(11, -1.0)], 11)]
        return [Plan([], [], 0)]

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


def test_only_j2_reader_history_and_semantic_map_are_transferred(kp):
    from keypoint_policy import KeypointPolicy

    modules = {
        "maps": torch.nn.Linear(2, 3),
        "semantic": torch.nn.Linear(3, 4),
        "history": torch.nn.Linear(4, 5),
        "reader": torch.nn.Linear(5, 6),
    }
    navigation = torch.nn.Linear(6, 7)
    fresh = {k: v.clone() for k, v in navigation.state_dict().items()}
    model = SimpleNamespace(**modules, navigation=navigation)
    old = {}
    for name, layer in modules.items():
        prefix = "joint.map" if name == "semantic" else name
        for key, value in layer.state_dict().items():
            old[f"{prefix}.{key}"] = torch.ones_like(value)
    for prefix in ("head.stop", "plan", "joint.ground", "navigation"):
        old[prefix + ".weight"] = torch.zeros_like(navigation.weight)
    counts = KeypointPolicy.initialize_front(model, old)
    assert sum(counts.values()) == sum(
        p.numel() for layer in modules.values() for p in layer.parameters()
    )
    assert all((p == 1).all() for layer in modules.values() for p in layer.parameters())
    for key, v in navigation.state_dict().items():
        assert torch.equal(v, fresh[key])
    del old["reader.bias"]
    with pytest.raises(RuntimeError, match="bias"):
        KeypointPolicy.initialize_front(model, old)


def test_navigation_uses_only_map_points_and_causal_state(kp):
    from keypoint_policy import Encoded, RollingNavigation

    torch.manual_seed(173)
    model = {"hidden_dim": 16, "action_dim": 8, "attention_heads": 2, "dropout": 0.0}
    nav = RollingNavigation(model, budget=5)
    # No local candidate table, region routing or old route-center features.
    m = SimpleNamespace(
        local=torch.randn(7, 16, requires_grad=True),
        rows=torch.tensor([0, 2, 5, 6]),
        xyz=torch.tensor([[float(i), 0.0, 0.0] for i in range(7)]),
    )
    x = {
        "position": torch.zeros(1, 3),
        "rotation": torch.eye(3)[None],
        "edges": torch.tensor([1]),
        "visits": torch.tensor([[1, 0, 0, 0]]),
        "accessible": torch.tensor([[True, True, False, True]]),
    }
    z = torch.randn(1, 16, requires_grad=True)
    encoded = Encoded(m, nav.key(m.local[m.rows]))
    task = (None, torch.randn(1, 3, 16), torch.ones(1, 3, dtype=torch.bool))
    y = nav(encoded, x, task, z, torch.tensor([0]), None)
    assert y.points.shape == (1, 5, 4)
    assert y.points[0, 0].isfinite().tolist() == [False, True, False, True]
    assert torch.equal(y.goal.isfinite(), x["accessible"])
    assert y.points[0, 1:, 0].isfinite().all() and y.points[0, :, 2].isneginf().all()
    assert y.length[0, 4].isneginf()
    (-y.points[0, 0].log_softmax(0)[3] + y.stop.square().sum()).backward()
    assert z.grad.abs().sum() > 0 and m.local.grad[6].abs().sum() > 0
    assert m.local.grad[5].abs().sum() == 0
    for parts in nav.groups().values():
        assert all(
            any(
                p.grad is not None and p.grad.abs().sum() > 0
                for p in layer.parameters()
            )
            for layer in parts
        )

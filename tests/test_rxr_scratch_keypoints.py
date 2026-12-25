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
    for width in (1, 2, 32):
        d = kp.Blocks(g, [0, 0, 0, 1, 1, -1, -1], width)
        assert sorted(d.rows[d.rows >= 0].tolist()) == list(range(7))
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
            allowed = d.rows[d.available([u])[0]]
            assert set(allowed.flatten()) - {-1, u} == moves


def test_boundary_labels_cover_both_blocks_and_only_causal_history(kp):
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
    blocks = kp.Blocks(g, [0] * 4, 2)
    memory = SimpleNamespace(
        blocks=blocks, rows=torch.tensor(blocks.rows), xyz=torch.tensor(g.xyz)
    )
    batch = inputs([seg], memory)
    t = targets([seg], memory)
    assert batch["step"].tolist() == [0, 3]
    assert batch["visited"].tolist() == [[0, -1, -1, -1], [0, 1, 2, 3]]
    assert batch["block_visits"].tolist() == [[1, 0, 0, 0], [1, 1, 1, 1]]
    assert t["legal"].tolist() == [[0, 2, 4]] and t["efficient"].tolist() == [[4]]
    assert t["stop"].tolist() == [0, 1]
    scores = torch.zeros(6, requires_grad=True)
    loss = segment_loss(scores.log_softmax(0), t["legal"]) + segment_loss(
        scores.log_softmax(0), t["efficient"]
    )
    loss.sum().backward()
    assert scores.grad[4] < scores.grad[0] < scores.grad[1]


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


def test_choose_scores_only_shortlisted_blocks(kp):
    from keypoint_policy import KeypointPolicy, masked_logprob

    rows = torch.arange(192).view(6, 32)
    encoded = SimpleNamespace(memory=SimpleNamespace(rows=rows))
    mask = torch.tensor([[True] * 6, [False] * 6])
    out = SimpleNamespace(
        encoded=encoded, block=masked_logprob(torch.arange(6.0).expand(2, -1), mask)
    )

    def points(y, x, query, block):
        assert block[:4].tolist() == [5, 4, 3, 2]
        return torch.arange(32.0).expand(len(query), -1).log_softmax(1)

    net = SimpleNamespace(shortlist=4, points=points)
    ids, logits, _ = KeypointPolicy.choose(net, out, {})
    assert logits[0].max() == 0 and ids[0, logits[0].argmax()] == 191
    assert logits[1].isneginf().all()
    assert logits.shape == (2, 128)


def test_policy_called_only_at_keypoints(kp, monkeypatch):
    import keypoint_rollout

    g = graph(12, [(i, i + 1, 1.0) for i in range(11)])
    start = SimpleNamespace(
        node=0, eid="a", rotation=[0.0, 0.0, 0.0, 1.0], words=torch.randn(2, 768)
    )
    blocks = kp.Blocks(g, [0] * 12, 4)
    m = SimpleNamespace(ids=g.ids, scene="a", xyz=torch.tensor(g.xyz), blocks=blocks)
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

        def choose(self, y, x):
            return (
                torch.tensor([[11 if len(calls) == 1 else 0]]),
                torch.zeros(1, 1),
                torch.tensor([[0]]),
            )

    (run,) = keypoint_rollout.navigate(Net(), encoded, g, [start], 117)
    assert run["status"] == "STOP" and run["nodes"] == g.ids
    assert calls == [[0], list(range(1, 12))]
    assert searches == [(0, 11)]

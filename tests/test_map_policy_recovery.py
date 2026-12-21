import math
import random
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from cognitive_vln.map_policy.candidates import RouteState
from cognitive_vln.map_policy.config import config
from cognitive_vln.map_policy.dataset import Dataset, Segment, collate
from cognitive_vln.map_policy.geometry_graph import Edge, GeometryGraph
from cognitive_vln.map_policy.recovery import (
    Example,
    Recovery,
    collect,
    correction,
    distances_to_goals,
)


@pytest.fixture
def world():
    # A side branch needs a two-edge return. The last node is a one-way trap.
    xyz = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 2.0],
        ]
    )
    graph = GeometryGraph(
        xyz,
        list("abcdef"),
        {i: (0,) for i in range(6)},
        1,
        dict(radius_m=3.0, min_move_m=0.3),
    )
    for u, v in [(0, 1), (1, 2), (2, 3), (0, 4), (4, 0), (4, 5)]:
        graph.add(u, v, Edge([xyz[u], xyz[v]], 1.0, (0,)))
    state = RouteState(graph, 0, [0, 0, 0, 1])
    samples = []
    for t in range(4):
        if t:
            state.advance(t)
        x = state.snapshot(t)
        x["label"] = dict(
            stop=t == 3, positive=[] if t == 3 else [x["rows"].index(t + 1)]
        )
        samples.append(x)
    ex = Example("1", torch.randn(2, 4), samples)
    return (
        graph,
        ex,
        config("configs/map_point_policy_large_gru.yaml")["training"]["recovery"],
    )


def test_correction_is_directed_and_shortens_route(world):
    g, _, cfg = world
    distances = distances_to_goals(g, [3, 3, 1])
    assert set(distances) == {1, 3}
    d = distances[3]
    assert d[4] == 4 and math.isinf(d[5])
    s = RouteState(g, 4, [0, 0, 0, 1])
    label = correction(s, d, cfg)
    assert not label["stop"] and [list(s.waypoints)[i] for i in label["positive"]] == [
        0,
        1,
    ]
    assert correction(RouteState(g, 5, s.rotation), d, cfg) is None
    assert correction(RouteState(g, 2, s.rotation), d, cfg) == dict(
        stop=True, positive=[]
    )
    assert not correction(RouteState(g, 1, s.rotation), d, dict(cfg, stop_m=2))["stop"]


def test_rollin_uses_real_edges_and_recomputes_labels(world):
    g, ex, cfg = world
    stats = Counter()
    m = SimpleNamespace(scene="example", xyz=torch.tensor(g.xyz))
    # First student action goes off route. Next action passes through the start.
    sequence = iter([(0, 4), (4, 1), (1, 2), (2, None)])

    def policy(memory, x, previous):
        assert not torch.is_grad_enabled() and "label" not in x and "goal" not in x
        at, goal = next(sequence)
        assert (previous is None) == (at == 0)
        assert x["anchors"][0, -1] == at
        scores = torch.full(x["candidates"].shape, -torch.inf)
        if goal is not None:
            scores[x["candidates"] == goal] = 0.0
        return SimpleNamespace(
            move_logits=scores,
            stop_logit=torch.tensor([100.0 if goal is None else -100.0]),
            history_state=torch.zeros(2, 1, 4),
        )

    rows = list(
        collect(
            policy,
            m,
            g,
            [ex],
            distances_to_goals(g, [3]),
            cfg,
            0.0,
            10,
            random.Random(2),
            stats,
        )
    )
    s = rows[0]
    assert [e[1] for e in s.events] == [0, 4, 0, 1, 2]
    assert [x["t"] for x in s.samples] == [0, 1, 3, 4]
    assert stats["off_prefix"] == 3 and stats["correction_stops"] == 1
    assert stats["correction_moves"] == 2 and stats["student_actions"] == 4
    assert not ex.reference[2]["label"]["stop"] and s.samples[-1]["label"]["stop"]
    batch = collate(rows, True)
    assert batch.targets["stop"].tolist() == [False, False, False, True]
    assert batch.targets["positive"].any(-1).tolist() == [True, True, True, False]
    assert not (batch.targets["positive"] & ~batch.inputs["valid"]).any()


@pytest.mark.parametrize("limit,expected", [(1, [0, 1]), (4, [0, 1, 2, 3])])
def test_teacher_follows_reference_and_respects_budget(world, limit, expected):
    g, ex, cfg = world
    stats = Counter()
    m = SimpleNamespace(scene="example", xyz=torch.tensor(g.xyz))

    def policy(memory, x, previous):
        return SimpleNamespace(
            move_logits=torch.zeros_like(x["candidates"]),
            stop_logit=torch.ones(1),
            history_state=torch.zeros(2, 1, 4),
        )

    (s,) = collect(
        policy,
        m,
        g,
        [ex],
        distances_to_goals(g, [3]),
        cfg,
        1.0,
        limit,
        random.Random(2),
        stats,
    )
    assert [x["node"] for x in s.samples] == expected
    assert stats["off_prefix"] == stats["student_actions"] == 0
    assert all(x["label"] == ex.reference[x["t"]]["label"] for x in s.samples)


def test_recovery_split_guard_and_batch_budget(world, tmp_path):
    _, ex, cfg = world
    data = Dataset.__new__(Dataset)
    data.split = "val_unseen"
    with pytest.raises(ValueError, match="training split"):
        Recovery(data)
    with pytest.raises(ValueError, match="training scenes"):
        next(data.batches(training=True, extra={"a": []}))
    data.split = "train"
    (tmp_path / "data").mkdir()
    (tmp_path / "data/budget.json").write_text('{"max_moves":117}')
    data.c = {
        "training": {"recovery": cfg, "segments_per_batch": 2},
        "run": str(tmp_path),
    }
    data.segments = {
        "a": [Segment("a", str(i), ex.words, [], ex.reference) for i in range(2)]
    }
    rollin = Recovery(data)
    assert len(rollin.examples["a"]) == 1
    assert rollin.batch_count(1) == 1 and rollin.batch_count(2) == 2
    assert rollin.sample(None, 1) == ({}, {})

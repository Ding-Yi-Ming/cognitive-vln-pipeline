import inspect
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from cognitive_vln.static_map.config import MEMORY
from cognitive_vln.map_policy.config import config
from cognitive_vln.map_policy.candidates import (
    RouteState,
    build_neighbors,
    heading_from_last_valid_segment,
)
from cognitive_vln.map_policy.dataset import Segment, collate
from cognitive_vln.map_policy.evaluate import calibrate
from cognitive_vln.map_policy.export import bundle, restore
from cognitive_vln.map_policy.geometry_graph import Edge, GeometryGraph
from cognitive_vln.map_policy.losses import losses, selection_loss
from cognitive_vln.map_policy.memory_adapter import SceneMemory
from cognitive_vln.map_policy.policy import PointHead, Policy, action
from cognitive_vln.map_policy.rollout import Start, initialize, navigate, transition
from cognitive_vln.map_policy.route_alignment import (
    Aligner,
    AlignmentError,
    ordered_match,
)
from cognitive_vln.map_policy.scoring import score
from cognitive_vln.map_policy.targets import label_next_neighbors, terminal_start
from cognitive_vln.map_policy.train import schedule


def graph():
    xyz = np.array([[0.0, 0, 0], [0.1, 0, 0], [0, 0, -4.0], [1, 0, 0]])
    g = GeometryGraph(
        xyz, ["a", "b", "c", "d"], {0: (0,), 1: (0,), 2: (1,), 3: (0,)}, 2
    )
    g.add(0, 1, Edge([xyz[0], [0.1, 0, -0.1], xyz[1]], 0.25, (0, 1, 0)))
    g.add(0, 2, Edge([xyz[0], xyz[2]], 4.0, (0, 1)))
    g.add(1, 0, Edge([xyz[1], xyz[0]], 0.1, (0,)))
    g.add(1, 3, Edge([xyz[1], xyz[3]], 0.9, (0,)))
    return g


def test_all_one_hop_and_only_one_hop():
    g = graph()
    g.add(0, 1, g.edge(0, 1))
    g.add(0, 0, Edge([], 0, ()))
    assert list(inspect.signature(build_neighbors).parameters) == [
        "graph",
        "current_node",
    ]
    assert set(build_neighbors(g, 0)) == {1, 2}
    assert build_neighbors(g, 2) == ()
    s = RouteState(g, 0, [0, 0, 0, 1])
    assert np.allclose(s.snapshot(0)["geometry"][:, 7], [0.25, 4.0])
    s.advance(1)
    assert s.distance == 0.25 and s.counts.tolist() == [2, 1]
    assert s.event[2] == (0, 1, 0) and s.node == 1
    assert s.rotation == pytest.approx([0, -1, 0, 0], abs=1.0e-6)
    assert 0 in s.snapshot(1)["rows"]
    s.advance(0)
    assert s.node_visits[0] == 2 and 1 in s.snapshot(2)["rows"]
    assert (
        heading_from_last_valid_segment([[0, 0, 0], [0, 1, 0]], s.rotation)
        == s.rotation
    )
    with pytest.raises(KeyError):
        s.advance(3)


class Surface:
    def distance(self, a, b):
        return math.dist(a, b)


def test_alignment_keeps_returns_and_respects_surface():
    g = graph()
    params = dict(anchor_attachment_m=0.85, anchor_alignment_m=0.06, corridor_m=0.5)
    align = Aligner(g, Surface(), params)
    path = g.xyz[[0, 1, 0]].tolist()
    assert align.route(dict(locations=path, anchors=path, start=path[0]), 0) == (
        [0, 1, 0],
        [0, 1, 2],
    )
    assert align.connect(0, 3, g.xyz[[0, 1, 3]]) == [0, 1, 3]

    class Barrier:
        def distance(self, a, b):
            return math.inf

    wall = Aligner(g, Barrier(), params)
    with pytest.raises(AlignmentError):
        wall.attach(path[0])
    assert not ordered_match(g.xyz[[0, 2, 0]], g.xyz[[0, 0, 2]], Surface(), 0.5)
    assert not ordered_match(path, path, Barrier(), 0.5)


def test_stop_phase_earlier_near_and_missing_answer():
    assert terminal_start([0.5, 4.0, 3.0, 2.99, 1.0, 0.0], [0, 2, 5], 3.0) == 3
    assert terminal_start([1.0, 1.0, 1.0, 0.5, 0.0], [0, 2, 4], 3.0) == 2
    with pytest.raises(AlignmentError):
        terminal_start([1.0, 0.5], [0, 1], 3.0)
    with pytest.raises(AlignmentError):
        terminal_start([4.0, 3.0], [0, 1], 3.0)
    assert label_next_neighbors([3, 1], 3, False) == [0]
    assert label_next_neighbors([3, 1], 3, True) == []
    with pytest.raises(AlignmentError):
        label_next_neighbors([1, 2], 3, False)


@pytest.fixture
def example(tmp_path):
    torch.manual_seed(173)
    cfg = dict(
        model=dict(
            hidden_dim=32,
            language_ffn_dim=128,
            interaction_rounds=3,
            ffn_dim=128,
            output_ffn_dim=64,
            attention_heads=4,
            text_dim=8,
            dropout=0.0,
            chunk=2,
            near_m=3.0,
        ),
        seed=173,
        data={"memory_root": str(tmp_path / "memories")},
        candidates={},
        labels={},
        navigation={},
        policy={},
        history=dict(event_embed_dim=256, num_layers=2, bidirectional=False),
        run=str(tmp_path),
    )
    (tmp_path / "export_manifest.json").write_text(
        json.dumps(
            dict(
                memory_format=MEMORY,
                memory_dim=32,
                epoch=1,
                checkpoint_hash="check",
                run_id="run",
                config_hash="cfg",
            )
        )
    )
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "budget.json").write_text('{"max_moves":42}')
    m = SceneMemory(
        "a",
        ["a", "b", "c", "d", "r", "s"],
        torch.randn(6, 32),
        torch.randn(2, 32),
        torch.randn(2, 32),
        torch.randn(6, 3),
        torch.tensor([0, 0, 0, 0, 2, 2]),
        torch.ones(6, dtype=torch.bool),
        torch.tensor([4, 5]),
        torch.ones(2, 4, dtype=torch.bool),
        torch.tensor([[1.0, 0], [1, 0], [0, 1], [1, 0], [1, 0], [0, 1]]),
        torch.tensor([False, False, False, False, True, False]),
        torch.zeros(6, dtype=torch.bool),
    )
    g = graph()
    state = RouteState(g, 0, [0, 0, 0, 1])
    x = state.snapshot(0)
    x["label"] = dict(positive=[1], stop=False)
    events = [state.event, state.advance(2)]
    y = state.snapshot(1)
    y["label"] = dict(positive=[], stop=True)
    return cfg, m, Segment("a", "id", torch.randn(3, 8), events, [x, y])


def test_independent_stop_padding_order_and_export(example, tmp_path):
    cfg, m, s = example
    batch = collate([s])
    assert list(inspect.signature(PointHead.forward).parameters) == [
        "self",
        "z",
        "geometry",
        "valid",
    ]
    net = Policy(cfg).eval()
    y = net(m, batch.inputs)
    assert y.map_token.shape == (2, 1, 32) and y.stop_logit.shape == (2,)
    assert y.move_logits.shape == (2, 2) and y.move_logits[1].isneginf().all()
    assert batch.targets["positive"].tolist() == [[False, True], [False, False]]
    x = batch.inputs.copy()
    x.update(geometry=x["geometry"].flip(1), valid=x["valid"].flip(1))
    other = net(m, x)
    torch.testing.assert_close(other.move_logits, y.move_logits.flip(1))
    z = net.head(
        y.map_token, torch.randn(2, 13, 12), torch.ones(2, 13, dtype=torch.bool)
    )
    torch.testing.assert_close(z[1], y.stop_logit)
    bce, move = losses(y, batch)
    (bce + move).backward()
    for mod in (
        net.reader.fuse,
        net.maps,
        *net.reader.rounds,
        net.head.score,
        net.head.stop,
        net.history,
        net.reader.language,
    ):
        assert any(p.grad is not None and p.grad.norm() > 0 for p in mod.parameters())
    assert not m.local.requires_grad
    path = tmp_path / "policy.pt"
    torch.save(bundle(net, cfg, 2, dict(threshold=0.45)), path)
    net2, saved = restore(path, cfg, "cpu")
    assert (
        saved["policy"]["stop_threshold"] == 0.45
        and saved["navigation"]["max_moves"] == 42
    )
    with pytest.raises(ValueError):
        restore(path, dict(cfg, model=dict(cfg["model"], hidden_dim=256)), "cpu")
    net2.reader.chunk = 200
    torch.testing.assert_close(
        y.move_logits, net2(m, batch.inputs).move_logits, atol=1.0e-5, rtol=1.0e-5
    )


def test_prefix_equivalence_causality_and_scene_guard(example):
    cfg, m, s = example
    net = Policy(cfg).eval()
    x = collate([s]).inputs
    a = net(m, x)
    current = dict(s.samples[1], t=0)
    b = collate([Segment(s.scene, s.eid, s.words, [s.events[1]], [current])])
    first = collate([Segment(s.scene, s.eid, s.words, s.events[:1], s.samples[:1])])
    initial = net(m, first.inputs)
    predicted = net(m, b.inputs, previous=initial.history_state)
    assert predicted.history_state.shape == (2, 1, 32)
    torch.testing.assert_close(a.history_state, predicted.history_state)
    mixed = collate(
        [Segment(s.scene, s.eid, s.words[:1], s.events[:1], s.samples[:1]), s]
    )
    result = net(m, mixed.inputs)
    short = net(
        m,
        collate(
            [Segment(s.scene, s.eid, s.words[:1], s.events[:1], s.samples[:1])]
        ).inputs,
    )
    torch.testing.assert_close(result.history_state[:, :1], short.history_state)
    torch.testing.assert_close(result.map_token[:1], short.map_token)
    torch.testing.assert_close(result.history_state[:, 1:], a.history_state)
    torch.testing.assert_close(a.map_token[1], predicted.map_token[0])
    s.samples[0]["label"]["positive"] = [0]
    s.events[-1] = s.events[0]
    torch.testing.assert_close(a.map_token[0], net(m, collate([s]).inputs).map_token[0])
    assert torch.equal(a.move_logits, net(m, x).move_logits)
    with pytest.raises(ValueError):
        collate([s, Segment("other", "id2", s.words, s.events, s.samples)])


def test_multi_positive_bce_and_continue_mask():
    logits = torch.tensor([[0.0, 0.0, 999.0], [123.0, -321.0, 1.0]])
    valid = torch.tensor([[True, True, False], [True] * 3])
    pos = torch.tensor([[True, True, False], [False] * 3])
    batch = SimpleNamespace(
        inputs=dict(valid=valid),
        targets=dict(
            stop=torch.tensor([False, True]),
            positive=pos,
            reliable=torch.tensor([True, True]),
        ),
    )
    output = SimpleNamespace(move_logits=logits, stop_logit=torch.zeros(2))
    stop, move = losses(output, batch)
    assert stop.item() == pytest.approx(math.log(2)) and move == 0.0
    assert selection_loss(logits, valid, pos, ~pos.any(-1)) is None
    with pytest.raises(ValueError):
        selection_loss(logits, valid, ~valid, pos.any(-1))
    assert calibrate([0.1, 0.3, 0.4], [False, True, True], [0.2, 0.5]) == 0.2
    assert schedule(0, 100, 5) < schedule(5, 100, 5) > schedule(99, 100, 5)


def test_limits_and_no_neighbor_are_not_stop():
    g = graph()
    for node, limit, status in [(2, 2, "NO_NEIGHBOR"), (0, 0, "MOVE_LIMIT")]:
        s, r = initialize(g, Start("id", node, [0, 0, 0, 1], None))
        choice = action(list(g.neighbors(node)), np.array([0.2, 0.1]), 0.2, 0.5)
        transition(g, s, r, *choice, limit)
        assert r["status"] == status
        assert not score(
            Surface(), dict(goal=g.xyz[node], locations=[g.xyz[node]]), r, 3.0
        )["success"]
    assert action([], np.array([]), 0.5, 0.5) == ("STOP", None)


def test_closed_loop_uses_own_route_and_only_issued_edges(example):
    cfg, m, s = example

    class Scripted:
        def __call__(self, m, x, timer, previous):
            node = int(x["anchors"][0, 0])
            assert x["events"].shape[1] == 1 and (previous is None) == (node == 0)
            return SimpleNamespace(
                move_logits=torch.tensor([[5.0, 0.0]]),
                stop_logit=torch.tensor([10.0 if node == 1 else -10.0]),
                history_state=torch.zeros((2, 1, 32)),
            )

    (result,) = navigate(
        Scripted(), m, graph(), [Start("id", 0, [0, 0, 0, 1], s.words)], 0.5, 3
    )
    assert (
        result["nodes"] == ["a", "b"]
        and result["status"] == "STOP"
        and result["length_m"] == 0.25
    )
    assert len(result["path"]) == 3


def test_large_rounds_are_distinct_and_consume_one_event_prefix(example):
    from dataclasses import replace

    _, m, s = example
    c = config("configs/map_point_policy_large_gru.yaml")
    net = Policy(c).eval()
    assert net.history.gru.num_layers == 2 and not net.history.gru.bidirectional
    assert len({id(r.language.in_proj_weight) for r in net.reader.rounds}) == 3
    m = replace(
        m,
        approach=torch.tensor([False, False, False, True, False, False]),
        local=torch.randn(6, 512),
        content=torch.randn(2, 512),
        topology=torch.randn(2, 512),
    )
    s.words = torch.randn(3, 768)
    batch = collate([s])
    calls = []
    net.history.gru.register_forward_hook(lambda *args: calls.append("gru"))

    def observe(_, args, result):
        calls.append((args[0].detach(), result[0].detach()))

    for r in net.reader.rounds:
        r.register_forward_hook(observe)
    out = net(m, batch.inputs)
    assert out.map_token.shape == (2, 1, 512) and out.history_state.shape == (2, 1, 512)
    assert len(calls) == 4 and calls[0] == "gru"
    for i in range(1, 4):
        before, after = calls[i]
        assert not torch.equal(before, after)
        if i > 1:
            torch.testing.assert_close(before, calls[i - 1][1])
    assert len(out.diagnostics["region_weights"][0]) == 2
    assert net.parameter_counts()["total"] == sum(p.numel() for p in net.parameters())
    sum(losses(out, batch)).backward()
    for name, modules in net.groups().items():
        for module in modules:
            assert all(
                p.grad is not None and p.grad.isfinite().all()
                for p in module.parameters()
            ), name
            assert any(p.grad.norm() > 0 for p in module.parameters()), name

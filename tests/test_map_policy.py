import inspect
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from cognitive_vln.map_policy.candidates import (
    RouteState,
    heading_from_last_valid_segment,
)
from cognitive_vln.map_policy.config import config
from cognitive_vln.map_policy.dataset import Segment, collate
from cognitive_vln.map_policy.evaluate import evaluate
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
from cognitive_vln.map_policy.targets import (
    ReferenceRoute,
    label_waypoints,
    terminal_start,
)
from cognitive_vln.map_policy.train import schedule
from cognitive_vln.static_map.config import MEMORY


def graph():
    xyz = np.array([[0.0, 0, 0], [0.1, 0, 0], [0, 0, -2.5], [1, 0, 0]])
    g = GeometryGraph(
        xyz,
        ["a", "b", "c", "d"],
        range(4),
        dict(radius_m=3.0, min_move_m=0.30),
    )
    g.add(0, 1, Edge([xyz[0], [0.1, 0, -0.1], xyz[1]], 0.25))
    g.add(0, 2, Edge([xyz[0], xyz[2]], 2.5))
    g.add(1, 0, Edge([xyz[1], xyz[0]], 0.1))
    g.add(1, 3, Edge([xyz[1], xyz[3]], 0.9))
    return g


def test_bounded_shortest_directed_paths_and_revisits():
    g = graph()
    g.add(0, 1, g.edge(0, 1))
    g.add(0, 0, Edge([], 0))
    g.add(0, 3, Edge([g.xyz[0], g.xyz[3]], 2.0))
    s = RouteState(g, 0, [0, 0, 0, 1])
    assert list(s.waypoints) == [3, 2] and not g.waypoints(2)
    assert s.waypoints[3].hops == (1, 3)
    assert np.allclose(s.snapshot(0)["geometry"][:, 7], [1.15, 2.5])
    assert np.allclose(s.snapshot(0)["geometry"][0, 8:11], [2**-0.5, 0, -(2**-0.5)])
    s.advance(1)
    assert s.distance == 0.25 and s.edge_visits[0, 1] == 1
    assert len(s.event) == 2 and s.node == 1
    assert s.rotation == pytest.approx([0, -1, 0, 0], abs=1.0e-6)
    assert s.waypoints[2].hops == (0, 2)
    s.advance(0)
    assert s.node_visits[0] == 2 and 1 not in s.snapshot(2)["rows"]
    assert (
        heading_from_last_valid_segment([[0, 0, 0], [0, 1, 0]], s.rotation)
        == s.rotation
    )
    g.add(3, 0, Edge([g.xyz[3], g.xyz[0]], 1.0))
    s.advance(3)
    assert 0 in s.waypoints and 2 not in s.waypoints
    with pytest.raises(KeyError):
        s.advance(2)


def line_graph():
    xyz = np.array([[0.5 * i, 0.0, 0.0] for i in range(8)])
    g = GeometryGraph(
        xyz,
        list("abcdefgh"),
        range(8),
        dict(radius_m=3.0, min_move_m=0.30),
    )
    for u in range(7):
        g.add(u, u + 1, Edge([xyz[u].tolist(), xyz[u + 1].tolist()], 0.5))
    return g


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


def test_lookahead_equivalence_corridor_and_missing_labels():
    g = line_graph()
    route = ReferenceRoute(g, list(range(8)))
    state = RouteState(g, 0, [0, 0, 0, 1])
    c = config("configs/map_point_policy_large_gru.yaml")["labels"]
    assert list(state.waypoints) == [1, 2, 3, 4, 5, 6]
    y = label_waypoints(state, Surface(), route, 0, False, c)
    assert y["teacher"] == [1.5, 0, 0]
    assert y["positive"] == [1, 2, 3]
    assert label_waypoints(state, Surface(), route, 0, True, c)["positive"] == []

    class Wall:
        def distance(self, a, b):
            return math.inf

    bad = label_waypoints(state, Wall(), route, 0, False, c)
    assert (
        not bad["stop"]
        and not bad["positive"]
        and bad["reason"] == "OUTSIDE_EQUIVALENCE"
    )
    # Shortcut reaches the teacher point, but its intermediate polyline exits the corridor.
    g.links[0][3] = Edge([[0, 0, 0], [0.75, 0, 1.0], [1.5, 0, 0]], 1.49)
    detour = label_waypoints(
        RouteState(g, 0, [0, 0, 0, 1]), Surface(), route, 0, False, c
    )
    assert detour["positive"] == [1]


def test_multi_hop_budget_counts_edges_and_keeps_partial_geometry():
    g = line_graph()
    s, r = initialize(g, Start("id", 0, [0, 0, 0, 1], None))
    events = transition(g, s, r, "GO_TO", 5, 3)
    assert [e[1] for e in events] == [1, 2, 3]
    assert r["status"] == "MOVE_LIMIT" and r["length_m"] == 1.5
    assert r["nodes"] == list("abcd") and r["path"] == g.xyz[:4].tolist()
    assert s.node == 3 and s.node_visits[2] == 1


@pytest.fixture
def example(tmp_path):
    torch.manual_seed(173)
    cfg = dict(
        model=dict(
            hidden_dim=32,
            action_dim=16,
            language_ffn_dim=128,
            interaction_rounds=3,
            ffn_dim=128,
            output_ffn_dim=64,
            attention_heads=4,
            text_dim=8,
            dropout=0.0,
            chunk=2,
        ),
        seed=173,
        data={"memory_root": str(tmp_path / "memories")},
        candidates={},
        labels={},
        navigation={"success_m": 3.0},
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
        torch.randn(6, 3),
        torch.tensor([0, 1, 0, 0, 2, 2]),
        torch.ones(6, dtype=torch.bool),
        torch.zeros(6, dtype=torch.bool),
        torch.tensor([0, 2, 3]),
        torch.tensor(
            [
                [0, 2.5, 1.15],
                [0.1, 2.6, 0.9],
                [torch.inf, 0, torch.inf],
                [torch.inf, torch.inf, 0],
                [torch.inf] * 3,
                [torch.inf] * 3,
            ]
        ),
        torch.tensor([0, 2, 3])[None, :, None].expand(6, 3, 4).clone(),
        torch.tensor([4, 5]),
        torch.randn(2, 32),
        torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]),
        torch.randn(6, 8),
        torch.zeros(6, 2),
        torch.tensor([[0, 1, 3], [1, 2, 2]]),
        torch.randn(3, 7),
        torch.tensor([0, 1, 2, 0, 0, 0]),
        torch.tensor(
            [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
        ),
        torch.tensor([[1, -1], [-1, -1], [1, -1], [-1, -1], [-1, -1], [-1, -1]]),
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
    x.update(
        geometry=x["geometry"].flip(1),
        valid=x["valid"].flip(1),
        candidates=x["candidates"].flip(1),
    )
    other = net(m, x)
    torch.testing.assert_close(other.move_logits, y.move_logits.flip(1))
    z = net.head(
        y.map_token, torch.randn(2, 13, 12), torch.ones(2, 13, dtype=torch.bool)
    )
    more = net.head(
        y.map_token, torch.randn(2, 1, 12), torch.ones(2, 1, dtype=torch.bool)
    )
    torch.testing.assert_close(z[1], more[1])
    torch.testing.assert_close(y.stop_logit, other.stop_logit)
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


def test_variable_hop_gru_increment_matches_teacher_prefix(example):
    cfg, memory, sample = example
    net = Policy(cfg).eval()
    state = RouteState(graph(), 0, [0, 0, 0, 1])
    start = state.event
    first = state.advance(1)
    second = state.advance(3)

    def run(sequences, previous=None):
        segments = [
            Segment(
                "a", str(i), sample.words, events, [state.snapshot(len(events) - 1)]
            )
            for i, events in enumerate(sequences)
        ]
        return net(memory, collate(segments).inputs, previous=previous)

    baseline = run([[start, first], [start, first, second]])
    init = run([[start], [start]])
    grouped = run([[first], [first, second]], init.history_state)
    torch.testing.assert_close(baseline.history_state, grouped.history_state)
    torch.testing.assert_close(baseline.map_token, grouped.map_token)


def test_uncovered_continue_only_trains_stop(example):
    cfg, m, s = example
    s.samples[0]["label"]["positive"] = []
    batch = collate([s])
    output = Policy(cfg).eval()(m, batch.inputs)
    stop, move = losses(output, batch)
    assert move is None
    output.stop_logit.retain_grad()
    stop.backward()
    assert output.stop_logit.grad[0] > 0 > output.stop_logit.grad[1]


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
    with pytest.raises(ValueError, match="fixed STOP"):
        evaluate(None, None, threshold=0)
    assert schedule(0, 100, 5) < schedule(5, 100, 5) > schedule(99, 100, 5)


def test_limits_and_no_waypoint_are_not_stop():
    g = graph()
    for node, limit, status in [(2, 2, "NO_WAYPOINT"), (0, 0, "MOVE_LIMIT")]:
        s, r = initialize(g, Start("id", node, [0, 0, 0, 1], None))
        choice = action(list(s.waypoints), np.array([0.2, 0.1]), 0.2, 0.5)
        transition(g, s, r, *choice, limit)
        assert r["status"] == status
        assert not score(
            Surface(), dict(goal=g.xyz[node], locations=[g.xyz[node]]), r, 3.0
        )["success"]
    assert action([], np.array([]), 0.5, 0.5) == ("STOP", None)


def test_closed_loop_uses_own_route_and_only_issued_edges(example):
    _, m, s = example

    class Scripted:
        def __call__(self, m, x, timer, previous):
            node = int(x["anchors"][0, x["step"][0]])
            assert (previous is None) == (node == 0)
            if previous is not None:
                assert x["anchors"].tolist() == [[1, 3]]
                assert x["step"].tolist() == [1]
            return SimpleNamespace(
                move_logits=torch.tensor([[5.0, 0.0]]),
                stop_logit=torch.tensor([10.0 if node == 3 else -10.0]),
                history_state=torch.zeros((2, 1, 32)),
            )

    (result,) = navigate(
        Scripted(), m, graph(), [Start("id", 0, [0, 0, 0, 1], s.words)], 0.5, 3
    )
    assert (
        result["nodes"] == ["a", "b", "d"]
        and result["status"] == "STOP"
        and result["length_m"] == 1.15
    )
    assert len(result["path"]) == 4
    assert [d["edge_index"] for d in result["decisions"]] == [0, 2]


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
        descriptions=torch.randn(6, 768),
        topology=torch.randn(2, 512),
    )
    s.words = torch.randn(3, 768)
    batch = collate([s])
    calls = []
    net.history.gru.register_forward_hook(lambda *args: calls.append("gru"))

    def observe(_, args, result):
        calls.append((args[0].detach(), result.detach()))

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
    assert out.diagnostics["read_nodes"] == len(m.ids)
    assert "region_weights" not in out.diagnostics
    assert not {"current", "visits", "passages"} & batch.inputs.keys()
    assert net.parameter_counts()["total"] == sum(p.numel() for p in net.parameters())
    sum(losses(out, batch)).backward()
    for name, modules in net.groups().items():
        for module in modules:
            assert all(
                p.grad is not None and p.grad.isfinite().all()
                for p in module.parameters()
            ), name
            assert any(p.grad.norm() > 0 for p in module.parameters()), name


def test_full_map_attention_matches_dense_softmax_and_reaches_every_node(example):
    from cognitive_vln.map_policy.reader import FullMapRead
    import math

    torch.manual_seed(67)
    read = FullMapRead(32, 4).eval()
    nodes = torch.randn(11, 32, requires_grad=True)
    q = torch.randn(3, 32)
    geo = torch.randn(3, 11, 6)
    slices = [slice(0, 2), slice(2, 7), slice(7, 11)]
    out = read(q, nodes, [(i, geo[:, i]) for i in slices])
    x = read.node_norm(nodes)
    keys = read.keys(x).view(11, 4, 8)
    values = read.values(x).view(11, 4, 8)
    pos = read.spatial(geo)
    query = read.questions(read.norm(q)).view(3, 4, 24)

    def join(t):
        return torch.cat(
            [
                t.permute(1, 0, 2)[None].expand(3, -1, -1, -1),
                pos[:, None].expand(-1, 4, -1, -1),
            ],
            -1,
        )

    weights = ((query[:, :, None] * join(keys)).sum(-1) / math.sqrt(24)).softmax(-1)
    reference = read.mix((weights[..., None] * join(values)).sum(2).flatten(1))
    torch.testing.assert_close(out, reference)
    left = torch.autograd.grad(out.sum(), nodes, retain_graph=True)[0]
    right = torch.autograd.grad(reference.sum(), nodes)[0]
    torch.testing.assert_close(left, right)
    assert (left.norm(dim=1) > 0).all()


def test_joint_policy_preserves_full_map_queries_and_independent_stop(example):
    cfg, m, s = example
    x = collate([s]).inputs
    net = Policy(cfg).eval()
    assert set(net.groups()).isdisjoint({"grounding", "paths", "progress"})
    assert set(net._modules) == {"maps", "history", "reader", "head", "plan", "joint"}
    assert {"segment_row", "goal", "route", "label", "paths"}.isdisjoint(x)
    assert m.paths.shape == (len(m.ids), len(m.centers), 4)
    assert torch.equal(m.paths[..., -1], m.centers.expand(len(m.ids), -1))
    table = m.local.clone().requires_grad_()
    from dataclasses import replace

    topology = m.topology.clone().requires_grad_()
    y = net(replace(m, local=table, topology=topology), x)
    assert y.diagnostics["read_nodes"] == len(m.ids)
    assert y.diagnostics["read_topology"] == len(m.regions)
    for grad in torch.autograd.grad(
        y.stop_logit[0] + y.move_logits[0, 0], (table, topology)
    ):
        assert grad.isfinite().all() and (grad.norm(dim=1) > 0).all()
    empty = dict(
        x,
        geometry=x["geometry"][:, :0],
        candidates=x["candidates"][:, :0],
        valid=x["valid"][:, :0],
    )
    result = net(m, empty)
    assert result.move_logits.shape == (2, 0)
    torch.testing.assert_close(result.stop_logit, y.stop_logit)


def test_region_records_share_a_query_without_changing_action_rows(example):
    from dataclasses import replace

    cfg, m, s = example
    net = Policy(cfg).eval()
    x = collate([s]).inputs
    y = net(m, x)
    # Each topology record follows its region's position across chunk boundaries.
    rev = replace(
        m,
        regions=m.regions.flip(0),
        topology=m.topology.flip(0),
        center_regions=m.center_regions.flip(1),
        members=m.members.flip(1),
    )
    swapped = net(rev, x)
    torch.testing.assert_close(y.map_token, swapped.map_token)
    torch.testing.assert_close(y.move_logits, swapped.move_logits)
    changed = net(replace(m, topology=torch.zeros_like(m.topology)), x)
    assert not torch.allclose(changed.map_token, y.map_token)
    assert not torch.allclose(changed.stop_logit, y.stop_logit)
    no_rooms = replace(
        m,
        regions=m.regions[:0],
        topology=m.topology[:0],
        center_regions=m.center_regions[:, :0],
        members=m.members[:, :0],
        kind=m.kind.clamp_max(1),
    )
    plain = net(no_rooms, x)
    assert plain.diagnostics["read_topology"] == 0
    for out in (plain, changed, y):
        assert torch.equal(out.move_logits.isfinite(), x["valid"])
        assert torch.isfinite(out.stop_logit).all()


def test_joint_optimizer_trains_graph_and_route(example):
    from cognitive_vln.map_policy.train import step

    cfg, m, s = example
    for i, sample in enumerate(s.samples):
        sample["label"].update(
            route=[0, 0, 2, 2], traversed=[True, True, bool(i), bool(i)]
        )
    net = Policy(cfg).train()
    trainer = config("configs/map_point_policy_large_gru.yaml")["training"]
    stats = step(net, m, collate([s]), torch.optim.AdamW(net.parameters()), trainer)
    assert len(stats) == 9 + len(net.groups()) + 4
    assert stats[8] > 0
    assert all(math.isfinite(x) for x in stats) and min(stats[:7]) > 0 and stats[7] == 0
    assert stats[-2:] == [1, 1]
    assert net.plan.location[-1].weight.grad.norm() > 0
    assert net.plan.traversal[-1].weight.grad.norm() > 0
    assert net.plan.region[-1].weight.grad.norm() > 0
    assert net.plan.region_gate.weight.grad.norm() > 0


def test_shuffled_candidate_ids_follow_geometry_and_positives(example, monkeypatch):
    _, _, s = example
    monkeypatch.setattr(np.random, "permutation", lambda n: np.arange(n)[::-1])
    b = collate([s], shuffle=True)
    assert b.inputs["candidates"].tolist() == [[2, 3], [-1, -1]]
    assert b.targets["positive"].tolist() == [[True, False], [False, False]]
    assert b.inputs["geometry"][0, :, 7].tolist() == pytest.approx([2.5, 1.15])


def test_waypoint_centers_are_permutation_equivariant_and_mask_unreachable(example):
    from dataclasses import replace

    c, m, s = example
    net = Policy(c).eval()
    x = collate([s]).inputs
    pred = net(m, x)
    perm = torch.tensor([2, 0, 1])
    other = net(
        replace(
            m,
            centers=m.centers[perm],
            travel=m.travel[:, perm],
            paths=m.paths[:, perm],
            center_regions=m.center_regions[perm],
        ),
        x,
    )
    torch.testing.assert_close(
        pred.diagnostics["route_logits"][:, :, perm], other.diagnostics["route_logits"]
    )
    torch.testing.assert_close(pred.stop_logit, other.stop_logit)
    torch.testing.assert_close(pred.move_logits, other.move_logits)
    isolated = net(m, dict(x, start=torch.tensor([2, 2])))
    assert isolated.diagnostics["route_logits"][:, :, [0, 2]].isneginf().all()
    assert isolated.diagnostics["region_logits"][:, :, 0].isneginf().all()
    assert isolated.diagnostics["region_logits"][:, :, 1].isfinite().all()
    assert isolated.stop_logit.isfinite().all()
    assert isolated.move_logits[x["valid"]].isfinite().all()


def test_regions_shift_between_centers_but_keep_within_region_odds(example):
    from dataclasses import replace

    c, m, s = example
    net = Policy(c).eval()
    x = collate([s]).inputs
    out = net(m, x).diagnostics
    delta = (
        out["route_logits"]
        - out["point_logits"]
        - net.joint.ground.strength * out["prior_logits"]
    )
    torch.testing.assert_close(delta[..., 0], delta[..., 2])
    assert not torch.allclose(delta[..., 0], delta[..., 1])
    blank = net(replace(m, center_regions=m.center_regions * 0), x).diagnostics
    torch.testing.assert_close(
        blank["route_logits"],
        blank["point_logits"] + net.joint.ground.strength * blank["prior_logits"],
    )
    assert blank["region_logits"].isneginf().all()


def test_physical_graph_needs_no_semantic_directory(tmp_path):
    import json

    cfg = {
        "run": str(tmp_path),
        "data": {"map_root": str(tmp_path)},
        "candidates": {"radius_m": 3.0, "min_move_m": 0.30},
    }
    folder = tmp_path / "train" / "demo"
    folder.mkdir(parents=True)
    positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    edge = {
        "from": "a",
        "to": "b",
        "path": positions,
        "length_m": 1.0,
        "status": "geometry_verified",
    }
    (folder / "map.json").write_text(
        json.dumps({"geometry": {"nodes": {"a": {}, "b": {}}, "edges": {"ab": edge}}})
    )
    (tmp_path / "data").mkdir()
    np.savez(
        tmp_path / "data" / "demo.npz",
        rows=[0, 1],
        xyz=positions,
        edge=[[0], [1]],
        length=[1.0],
        ids=["a", "b"],
    )
    g = GeometryGraph.build(cfg, "demo", False)
    s = RouteState(g, 0, [0, 0, 0, 1])
    assert list(s.waypoints) == [1]
    assert not g.waypoints(1)
    assert not set(s.snapshot(0)) & {"rooms", "counts"}
    event, node = s.advance(1)
    assert event.shape == (13,) and node == 1


def test_paired_first_moves_use_node_ids_not_candidate_order(example):
    from copy import deepcopy
    from cognitive_vln.map_policy.dataset import pair_starts
    from cognitive_vln.map_policy.losses import paired_first_moves

    _, _, first = example
    second = deepcopy(first)
    second.eid = "different"
    first.samples = first.samples[:1]
    second.samples = second.samples[:1]
    first.samples[0]["label"]["route"] = [2] * 4
    second.samples[0]["label"].update(route=[3] * 4, positive=[0])
    assert {id(s) for s in pair_starts([first, second])} == {id(first), id(second)}
    b = collate([first, second])
    good = torch.tensor([[0.0, 3.0], [3.0, 0.0]], requires_grad=True)
    expected = paired_first_moves(good, b)
    assert 0 < expected < paired_first_moves(-good, b)
    expected.backward()
    assert (good.grad[b.targets["positive"]] < 0).all()
    b.inputs["candidates"][0] = b.inputs["candidates"][0].flip(0)
    b.targets["positive"][0] = b.targets["positive"][0].flip(0)
    torch.testing.assert_close(
        paired_first_moves(torch.tensor([[3.0, 0.0], [3.0, 0.0]]), b), expected
    )
    second.samples[0]["label"]["positive"] = [1]
    assert paired_first_moves(good, collate([first, second])) == 0


def test_training_recovers_from_early_stop_and_respects_directed_edges(example):
    import random
    from collections import Counter
    from scipy.sparse.csgraph import dijkstra
    from cognitive_vln.map_policy.corrections import Rollin, reversed_arcs, collect

    _, _, seg = example
    for i, s in enumerate(seg.samples):
        s["label"].update(route=[0, 0, 2, 2], traversed=[bool(i)] * 4)
    g = graph()
    dist = dijkstra(reversed_arcs(g), indices=[0, 2], directed=True)
    assert dist[1, 0] == 2.5 and np.isinf(dist[0, 2])
    lane = Rollin(seg, RouteState(g, 0, [0, 0, 0, 1]), dist)
    stats = Counter()
    assert lane.advance(lane.state.snapshot(0), 0, True, random.Random(1), stats, 117)
    assert stats["early_stop"] == stats["continued_after_stop"] == 1
    assert lane.state.node == 2 and len(lane.history) == 2
    assert not lane.samples[0]["label"]["stop"]
    assert not lane.advance(
        lane.state.snapshot(1), 0, False, random.Random(2), stats, 117
    )
    assert lane.samples[1]["label"]["stop"]
    with pytest.raises(ValueError, match="train only"):
        collect(
            SimpleNamespace(training=False), SimpleNamespace(split="val_unseen"), 2, 0.3
        )


def test_joint_prior_is_causal_and_reaches_semantic_encoder(example):
    from dataclasses import replace

    c, m, s = example
    net = Policy(c).eval()
    x = collate([s]).inputs
    y = net(m, x)
    torch.testing.assert_close(
        y.diagnostics["prior_logits"][0], y.diagnostics["prior_logits"][1]
    )
    assert not torch.allclose(
        y.diagnostics["prior_logits"],
        net(replace(m, descriptions=m.descriptions.flip(0)), x).diagnostics[
            "prior_logits"
        ],
    )
    only_start = collate(
        [Segment(s.scene, s.eid, s.words, s.events[:1], s.samples[:1])]
    )
    single = net(m, only_start.inputs)
    torch.testing.assert_close(
        y.diagnostics["prior_logits"][:1], single.diagnostics["prior_logits"]
    )
    y.diagnostics["prior_logits"][0, :, 0].sum().backward()
    for block in (
        net.joint.map.edge,
        net.joint.map.room,
        net.joint.ground.clause,
        net.joint.ground.align,
    ):
        assert any(p.grad is not None and p.grad.norm() > 0 for p in block.parameters())


def test_repeated_stop_is_downweighted_only_in_training(example):
    _, _, s = example
    b = collate([s])
    y = SimpleNamespace(
        stop_logit=torch.tensor([-5.0, -5.0]), move_logits=torch.zeros(2, 2)
    )
    t = config("configs/map_point_policy_large_gru.yaml")["training"]
    original = losses(y, b)[0]
    torch.testing.assert_close(losses(y, b, t)[0], original)
    s.samples[1]["label"]["repeat_stop"] = True
    assert losses(y, b, t)[0] < original
    torch.testing.assert_close(losses(y, b)[0], original)


def test_world_frame_changes_preserve_relative_decision_inputs(example):
    from cognitive_vln.map_policy.augmentation import augmented_view
    from cognitive_vln.map_policy.reader import relative

    _, memory, segment = example
    x = collate([segment]).inputs
    before = relative(memory.xyz, x["position"], x["rotation"], memory.valid)[0]
    events = x["events"].clone()
    base = memory.local.clone()
    for turns in range(4):
        m, y = augmented_view(memory, x, turns, 0.0)
        torch.testing.assert_close(
            before, relative(m.xyz, y["position"], y["rotation"], m.valid)[0]
        )
        torch.testing.assert_close(
            y["initial_rotation"], y["rotation"][:1].expand_as(y["initial_rotation"])
        )
        torch.testing.assert_close(y["events"][0, :, -2:], -y["rotation"][:, [0, 2], 2])
        torch.testing.assert_close(y["events"][..., :-2], events[..., :-2])
        torch.testing.assert_close(m.link_features[:, 3:], memory.link_features[:, 3:])
        torch.testing.assert_close(
            m.link_features[:, :3].norm(dim=-1),
            memory.link_features[:, :3].norm(dim=-1),
        )
        assert y["geometry"] is x["geometry"] and y["candidates"] is x["candidates"]
        assert m.travel is memory.travel and m.links is memory.links
        torch.testing.assert_close(m.local, base)
    altered, _ = augmented_view(memory, x, 1, 0.4)
    assert not torch.equal(altered.local, base)
    torch.testing.assert_close(memory.local, base)
    torch.testing.assert_close(x["events"], events)


def test_multi_positive_smoothing_has_no_padding_mass_or_single_set_penalty():
    x = torch.tensor(
        [[10.0, 8.0, 0.0, 1000.0], [3.0, 1.0, 5.0, 1000.0]], requires_grad=True
    )
    valid = torch.tensor([[True, True, True, False]] * 2)
    pos = valid.clone()
    pos[0, 2] = False
    loss = selection_loss(x, valid, pos, torch.tensor([True, True]), smoothing=0.04)
    prob = x[0, :3].softmax(0)
    torch.testing.assert_close(
        loss, (-0.96 * prob[:2].sum().log() - 0.04 * prob[2].log()) / 2
    )
    loss.backward()
    assert x.grad.isfinite().all() and x.grad[0, 2] < 0
    assert not x.grad[:, 3].any() and not x.grad[1].any()


def test_detour_must_be_new_and_have_directed_return_path(example):
    import random
    from scipy.sparse.csgraph import dijkstra
    from cognitive_vln.map_policy.corrections import Rollin, reversed_arcs

    _, _, s = example
    g = graph()

    def lane(seen):
        return Rollin(
            s,
            RouteState(g, 0, [0, 0, 0, 1]),
            dijkstra(reversed_arcs(g), indices=[0, 2]),
            visited_by_expert=frozenset(seen),
        )

    row = s.samples[0]
    assert lane({0, 2}).detour(row, random.Random(1)) is None
    g.add(3, 0, Edge([g.xyz[3], g.xyz[0]], 1.0))
    c = lane({0, 2})
    assert row["rows"][c.detour(row, random.Random(2))] == 3
    assert lane({0, 2, 3}).detour(row, random.Random(1)) is None


def test_refinement_warm_start_then_reads_regions_and_ordered_distances(example):
    cfg, memory, sample = example
    net = Policy(cfg).eval()
    refine = net.joint.ground.refine
    cells = torch.randn(1, 3, 16)
    words = torch.randn(1, 4, 16)
    padding = torch.tensor([[False, False, False, True]])
    spatial = refine.relations(memory)
    assert torch.isneginf(spatial[:, 1, 0]).all()
    assert torch.isfinite(spatial[:, 0, 1]).all()
    first, text = refine(memory, cells, words, padding)
    assert torch.equal(first, cells) and torch.equal(text, words)
    with torch.no_grad():
        refine.residual.fill_(0.5)
    altered = words.clone()
    altered[:, 3] += 200
    y, txt = refine(memory, cells, words, padding)
    other, txt_other = refine(memory, cells, altered, padding)
    torch.testing.assert_close(y, other)
    torch.testing.assert_close(txt[:, :3], txt_other[:, :3])
    assert not torch.allclose(y, cells)
    (y.square().mean() + txt[:, :3].square().mean()).backward()
    for layer in [
        refine.members,
        refine.edges,
        refine.read_map,
        refine.read_instruction,
        refine.room_text,
    ]:
        assert any(p.grad is not None and p.grad.norm() > 0 for p in layer.parameters())


def test_refinement_preserves_causal_prefix_and_candidate_order(example):
    from copy import deepcopy

    cfg, m, s = example
    net = Policy(cfg).eval()
    with torch.no_grad():
        net.joint.ground.refine.residual.fill_(0.5)
    full = net(m, collate([s]).inputs)
    prefix = deepcopy(s)
    prefix.samples = prefix.samples[:1]
    prefix.events = prefix.events[:1]
    prefix.samples[0]["rows"].reverse()
    prefix.samples[0]["geometry"] = prefix.samples[0]["geometry"][::-1].copy()
    prefix.samples[0]["label"]["positive"] = [0]
    short = net(m, collate([prefix]).inputs)
    torch.testing.assert_close(
        full.move_logits[0], short.move_logits[0].flip(0), atol=2e-5, rtol=1e-4
    )
    torch.testing.assert_close(
        full.stop_logit[0], short.stop_logit[0], atol=2e-5, rtol=1e-4
    )
    torch.testing.assert_close(
        full.diagnostics["route_logits"][0],
        short.diagnostics["route_logits"][0],
        atol=2e-5,
        rtol=1e-4,
    )


def test_auxiliary_filter_protects_held_out_routes_and_bounds_text():
    from cognitive_vln.map_policy.auxiliary import select, route_key

    def episode(i, scene, lang="en-US"):
        a = [i, 0, 0]
        b = [i, 0, 4]
        return dict(
            episode_id=i,
            scene_id=scene + ".glb",
            start_position=a,
            start_rotation=[0, 0, 0, 1],
            goals=[dict(position=b)],
            reference_path=[a, b],
            instruction=dict(
                language=lang, instruction_text="Turn left, then walk to the bathroom."
            ),
        )

    eps = [episode(i, "a") for i in range(5)] + [
        episode(5, "b"),
        episode(6, "z"),
        episode(7, "b", "hi-IN"),
    ]
    selected, counts = select(
        eps,
        {"a": "a.glb", "b": "b.glb"},
        {route_key("a", [0, 0, 0], [0, 0, 4])},
        "rxr",
        2,
        173,
    )
    assert len(selected) == 2 and {e["scene"] for e in selected} == {"a", "b"}
    assert all(e["id"].startswith("rxr/") and e["id"] != "rxr/0" for e in selected)
    assert (
        counts["non_english"]
        == counts["outside_training"]
        == counts["held_out_pair"]
        == 1
    )
    assert counts["duplicate_template"] == 3


def test_auxiliary_decisions_are_absolute_and_include_terminal_boundary():
    import random
    from cognitive_vln.map_policy.auxiliary_replay import decision_steps

    rng = random.Random(0)
    for first in range(1, 90):
        choices = decision_steps(first, rng)
        assert {0, first - 1, first} <= choices <= set(range(first + 1))
        assert len(choices) <= 5


def test_auxiliary_sampler_keeps_human_batches_and_cools_down(example):
    from copy import deepcopy
    from cognitive_vln.map_policy.mixing import TrainingMix

    cfg, mem, s = example
    with pytest.raises(ValueError, match="training-only"):
        TrainingMix(SimpleNamespace(split="val_unseen"))
    s.samples[0]["label"]["route"] = [0, 2, 2, 2]
    mix = TrainingMix.__new__(TrainingMix)
    mix.settings = {"batch_size": 2, "epoch_parts": [1]}
    mix.data = SimpleNamespace(
        segments={"a": [s]},
        memories={"a": mem},
        c={"training": {"segments_per_batch": 8}},
        batches=lambda *args: [(mem, collate([s]))],
    )
    mix.shards = [{"source": "rxr", "scene": "a", "epochs": [{"routes": 3}]}]
    items = [deepcopy(s) for _ in range(3)]
    for i, item in enumerate(items):
        item.eid = f"rxr/{i}"
    mix.read_shard = lambda *args: items
    assert mix.batch_count(1) == 2 and mix.batch_count(2) == 0
    batches = list(mix.batches(1, {}))
    assert sorted(src for src, _, _ in batches) == ["r2r", "rxr", "rxr"]
    assert {k for _, _, batch in batches for k, _ in batch.records} == {
        "id",
        "rxr/0",
        "rxr/1",
        "rxr/2",
    }
    assert [src for src, _, _ in mix.batches(2, {})] == ["r2r"]


def test_closed_loop_replay_matches_sampled_actions_and_restores_gru(example):
    from cognitive_vln.map_policy.online import sample, replay

    cfg, memory, segment = example
    net = Policy(cfg).eval()
    net.history.gru.dropout = 0.25
    g = graph()
    g.ids = memory.ids
    starts = [Start(str(i), 0, [0, 0, 0, 1], segment.words) for i in range(8)]
    trajectories, paths = sample(net, memory, g, starts, 0.90, 1.0, 117, 4)
    assert all(p["status"] for p in paths)
    assert any(len(s.moves) > 1 for s in trajectories)
    b = collate([s.trace for s in trajectories])
    actions = torch.tensor([a for s in trajectories for a in s.moves])
    prior = torch.tensor([p for s in trajectories for p in s.logp])
    current, output = replay(net, memory, b, actions, 0.90, 1.0)
    assert output.diagnostics["prefix_scores"].shape == (len(actions), 2)
    for path, trace in zip(paths, trajectories, strict=True):
        assert len(path["decisions"]) == len(trace.moves)
        assert path["decisions"][0] == [path["path"][0], 0.0]
        for (pos, length), row in zip(
            path["decisions"], trace.trace.samples, strict=True
        ):
            assert pos == list(row["position"])
            assert length <= path["length_m"] + 1e-5
    torch.testing.assert_close(current, prior, rtol=1e-4, atol=1e-5)
    (-current.mean()).backward()
    assert not net.history.gru.training and net.history.gru.dropout == 0.25
    assert net.history.gru.weight_ih_l0.grad.norm() > 0


def test_route_scorer_uses_map_paths_and_preserves_reachable_mask(example):
    from dataclasses import replace
    from cognitive_vln.map_policy.proposals import proposal_loss

    cfg, memory, segment = example
    net = Policy(cfg).eval()
    scorer = net.joint.ground.proposals
    with torch.no_grad():
        scorer.gain.fill_(0.3)
        torch.nn.init.normal_(scorer.feedback.weight, std=0.01)
    batch = collate([segment])
    x = batch.inputs
    out = net(memory, x)
    assert out.diagnostics["proposal_logits"].shape == (1, 3)
    perm = torch.tensor([2, 0, 1])
    other = net(
        replace(
            memory,
            centers=memory.centers[perm],
            travel=memory.travel[:, perm],
            center_regions=memory.center_regions[perm],
            paths=memory.paths[:, perm],
        ),
        x,
    )
    torch.testing.assert_close(
        out.diagnostics["proposal_logits"][:, perm],
        other.diagnostics["proposal_logits"],
    )
    torch.testing.assert_close(out.stop_logit, other.stop_logit)
    torch.testing.assert_close(out.move_logits, other.move_logits)
    changed = memory.paths.clone()
    changed[0, 1, 1] = 0
    rerouted = net(replace(memory, paths=changed), x)
    assert not torch.allclose(
        out.diagnostics["proposal_logits"], rerouted.diagnostics["proposal_logits"]
    )
    single = net(memory, dict(x, start=torch.tensor([2, 2])))
    assert single.diagnostics["proposal_logits"].isfinite().tolist() == [
        [False, True, False]
    ]
    for _, row in batch.records:
        row["label"]["route"] = [0, 0, 2, 2]
    loss, _, _ = proposal_loss(out.diagnostics, memory, batch.records, 3, 0.5)
    assert torch.isfinite(loss) and loss > 0
    loss.backward()
    for layer in (
        scorer.node[1],
        scorer.words.out_proj,
        scorer.compare.linear1,
        scorer.score[-1][-1],
    ):
        assert torch.isfinite(layer.weight.grad).all() and layer.weight.grad.norm() > 0


def test_alignment_cross_view_labels_never_enter_inference(example):
    from cognitive_vln.map_policy.distillation import alignment_loss
    from cognitive_vln.map_policy.proposals import proposal_loss

    cfg, memory, segment = example
    net = Policy(cfg).eval()
    batch = collate([segment])
    inputs = batch.inputs
    for _, row in batch.records:
        row["label"]["route"] = [0, 0, 2, 2]
    student = net(memory, inputs)
    teacher = net(memory, dict(inputs, words=torch.randn_like(inputs["words"])))
    assert not torch.allclose(
        student.diagnostics["word_view"], teacher.diagnostics["word_view"]
    )
    torch.testing.assert_close(
        student.diagnostics["path_view"], teacher.diagnostics["path_view"]
    )
    _, heat, landmarks = proposal_loss(
        student.diagnostics, memory, batch.records, 3, 0.5
    )
    loss = alignment_loss(
        student.diagnostics, teacher.diagnostics, inputs, heat, landmarks
    )
    assert loss.isfinite() and loss > 0
    loss.backward()
    align = net.joint.ground.proposals.alignment
    assert align.read_path.in_proj_weight.grad.norm() > 0
    assert align.read_words.in_proj_weight.grad.norm() > 0
    for _, row in batch.records:
        row["label"]["route"] = [3, 3, 3, 3]
    alternate = net(memory, inputs)
    torch.testing.assert_close(student.move_logits, alternate.move_logits)
    torch.testing.assert_close(student.stop_logit, alternate.stop_logit)


def test_object_index_only_uses_valid_nearby_objects():
    from cognitive_vln.map_policy.memory_adapter import nearby_objects

    xyz = torch.tensor(
        [
            [0, 0, 0],
            [3, 0, 0],
            [0, 0, -1],
            [0, 2.1, 0],
            [0, 0, 4.1],
            [0, 0, 0],
            [0, 0, 0],
        ],
        dtype=torch.float32,
    )
    kind = torch.tensor([0, 1, 1, 1, 1, 2, 1])
    valid = torch.tensor([True] * 6 + [False])
    nearby = nearby_objects(xyz, kind, valid, count=3)
    assert nearby[0].tolist() == [2, 1, -1]
    assert (nearby[1:] == -1).all()
    assert (nearby_objects(xyz, kind * 0, valid) == -1).all()


def test_landmark_reader_masks_missing_items_and_reads_instruction(example):
    from dataclasses import replace
    from cognitive_vln.map_policy.landmarks import LandmarkReader
    from cognitive_vln.map_policy.proposals import path_geometry

    _, m, _ = example
    reader = LandmarkReader(32, 16, 4).eval()
    words = torch.randn(1, 4, 16)
    mask = torch.tensor([[False, False, False, True]])
    rotation = torch.eye(3)[None]
    paths = m.paths[:1]
    geometry = path_geometry(m.xyz[paths], m.xyz[:1], rotation, m.travel[:1])
    descriptions = torch.randn(6, 32)

    def run(mem, text, desc):
        return reader(mem, paths, rotation, geometry, text, mask, desc)

    bias, detail, scores = run(m, words, descriptions)
    assert not bias.any() and not detail.any()
    assert scores.shape == (1, 3, 4, 2)
    padded = words.clone()
    padded[:, -1] += 100
    torch.testing.assert_close(run(m, padded, descriptions)[2], scores)
    changed = run(m, torch.randn_like(words), descriptions)[2]
    assert not torch.allclose(changed, scores)
    edited = descriptions.clone()
    edited[1] = torch.randn(32)
    other = run(m, words, edited)[2]
    assert not torch.allclose(other[:, :2], scores[:, :2])
    torch.testing.assert_close(other[:, 2], scores[:, 2])
    empty = replace(m, nearby=torch.full_like(m.nearby, -1), members=m.members * 0)
    assert run(empty, words, descriptions)[2].isfinite().all()
    torch.testing.assert_close(
        run(empty, words, edited)[2], run(empty, words, descriptions)[2]
    )
    with torch.no_grad():
        reader.gain.fill_(1)
        reader.update.weight.normal_(std=0.1)
    a, b, _ = run(m, words, descriptions)
    assert a.norm() > 0 and b.norm() > 0


def test_landmark_object_axes_follow_initial_pose_and_segment():
    from cognitive_vln.map_policy.landmarks import landmark_geometry
    from cognitive_vln.map_policy.proposals import path_geometry

    xyz = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, -1.0], [-1.0, 0.0, -1.0]]
    )
    paths = torch.tensor([[[1, 1]]])
    objects = torch.tensor([[[[2, 3], [2, 3]]]])
    body = torch.eye(3)[None]
    geom = path_geometry(xyz[paths], xyz[:1], body, torch.ones(1, 1))
    x = landmark_geometry(xyz, paths, objects, body, geom)
    assert x[0, 0, 0, 0, 5] > 0 > x[0, 0, 0, 1, 5]
    assert not x[:, :, 1, :, -2:].any()
    turn = torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    y = landmark_geometry(xyz @ turn.T, paths, objects, turn[None], geom)
    torch.testing.assert_close(x, y)


def test_landmark_supervision_ignores_unreachable_and_ambiguous_stages(example):
    from dataclasses import replace
    from cognitive_vln.map_policy.landmarks import landmark_loss

    _, m, _ = example
    xyz = m.xyz * 0
    xyz[:, 0] = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    scores = torch.zeros(1, 5, 4, 2, requires_grad=True)
    diagnostics = {
        "proposal_paths": torch.arange(5)[None, :, None].expand(1, -1, 4),
        "proposal_logits": torch.tensor([[0.0, 0.0, 0.0, 0.0, -torch.inf]]),
        "landmark_scores": scores,
    }
    loss = landmark_loss(
        diagnostics, replace(m, xyz=xyz), torch.zeros(1, 4, dtype=torch.long)
    )
    assert loss.item() == pytest.approx(math.log(2))
    loss.backward()
    assert (scores.grad[:, :2] < 0).all() and (scores.grad[:, 3] > 0).all()
    assert not scores.grad[:, [2, 4]].any()


def test_region_reader_uses_ordered_rooms_and_ignores_padding(example):
    from dataclasses import replace

    cfg, m, sample = example
    reader = Policy(cfg).joint.ground.region_route.eval()
    x = collate([sample]).inputs
    words = torch.cat([x["words"], torch.randn(1, 1, 8)], 1)
    pad = torch.tensor([[False, False, False, True]])

    def read(mem, text):
        return reader(mem, x["start"][:1], x["initial_rotation"][:1], text, pad)

    delta, scores = read(m, words)
    assert delta.count_nonzero() == 0
    assert scores.shape == (1, 4, 3)
    words[:, -1] += 123
    torch.testing.assert_close(scores, read(m, words)[1])
    paths = m.paths.clone()
    paths[0, 0, 1] = 2
    assert not torch.allclose(scores, read(replace(m, paths=paths), words)[1])
    descriptions = m.descriptions.clone()
    descriptions[m.regions] = descriptions[m.regions.flip(0)]
    assert not torch.allclose(
        scores, read(replace(m, descriptions=descriptions), words)[1]
    )
    isolated = reader(m, torch.tensor([2]), x["initial_rotation"][:1], words, pad)
    assert isolated[1].isfinite().all(1).tolist() == [[False, True, False]]


def test_region_training_preserves_policy_and_learns_from_navigation(example):
    from cognitive_vln.map_policy.train import tune_regions, region_step
    from cognitive_vln.map_policy.region_route import region_objective

    cfg, memory, sample = example
    for s in sample.samples:
        s["label"]["route"] = [0, 0, 2, 2]
    net = Policy(cfg)
    module = tune_regions(net)
    assert module.training and not net.head.training and not net.reader.training
    original = {k: p.detach().clone() for k, p in net.named_parameters()}
    batch = collate([sample])
    before = net(memory, batch.inputs)
    settings = config("configs/map_point_policy_large_gru.yaml")["training"]
    opt = torch.optim.AdamW(module.parameters(), lr=settings["region_lr"])
    stats = region_step(net, memory, batch, opt, settings, 1.0)
    assert min(stats[2:6]) > 0
    assert module.update.weight.grad.norm() > 0
    assert module.text[-1].weight.grad.norm() > 0
    for k, p in net.named_parameters():
        if not k.startswith("joint.ground.region_route."):
            assert p.grad is None and torch.equal(p, original[k])
    after = net(memory, batch.inputs)
    assert not torch.equal(
        before.diagnostics["route_logits"], after.diagnostics["route_logits"]
    )
    assert not torch.equal(before.move_logits, after.move_logits)
    batch.records[0][1]["t"] = 1
    plan, point, region = region_objective(
        after.diagnostics, memory.travel, batch.records
    )
    assert plan > 0 and point == region == 0


def test_direct_route_ablation_removes_parameters_and_matches_neutral_heads(example):
    from scripts.ablate_map_policy import REMOVED, core_policy, inherit, update

    cfg, mem, sample = example
    full = Policy(cfg).eval()
    net = core_policy(cfg).eval()
    removed = inherit(net, full.state_dict())
    assert all(v > 0 for v in removed.values())
    assert not any(k.startswith(REMOVED) for k in net.state_dict())
    assert (
        net.parameter_counts()["total"] + sum(removed.values())
        == full.parameter_counts()["total"]
    )
    # The full policy initializes all later residuals to zero. With the same
    # retained weights both paths must therefore agree before training.
    batch = collate([sample])
    with torch.no_grad():
        original, slim = full(mem, batch.inputs), net(mem, batch.inputs)
        torch.testing.assert_close(original.move_logits, slim.move_logits)
        torch.testing.assert_close(original.stop_logit, slim.stop_logit)
        torch.testing.assert_close(
            original.diagnostics["route_logits"], slim.diagnostics["route_logits"]
        )
    assert not {"prefix_scores", "proposal_logits", "description_logits"}.intersection(
        slim.diagnostics
    )
    broken = full.state_dict()
    del broken["joint.ground.strength"]
    with pytest.raises(RuntimeError, match="Missing key"):
        inherit(net, broken)
    for j, sample_row in enumerate(sample.samples):
        sample_row["label"].update(
            route=[0, 0, 2, 2], traversed=[True, True, bool(j), bool(j)]
        )
    trainer = config("configs/map_point_policy_large_gru.yaml")["training"]
    stats = update(
        net.train(),
        mem,
        collate([sample]),
        trainer,
        torch.optim.AdamW(net.parameters()),
        1,
    )
    assert stats.isfinite().all() and stats[-1] > 0
    for group in net.groups().values():
        assert any(
            p.grad is not None and p.grad.norm() > 0
            for mod in group
            for p in mod.parameters()
        )


def test_d1_scratch_initialization_reads_no_navigation_weights(
    example, tmp_path, monkeypatch
):
    from scripts import ablate_map_policy as d1

    cfg, _, _ = example
    path = "configs/map_point_policy_large_gru.yaml"
    fresh = d1.study_config(path, tmp_path, scratch=True)
    inherited = d1.study_config(path, tmp_path)
    assert fresh["training"]["initialize"] is None
    assert inherited["training"]["initialize"].endswith("best_rollout.pt")
    assert fresh["training"]["lr"] == fresh["training"]["backbone_lr"]
    for key in (
        "data",
        "model",
        "seed",
        "labels",
        "navigation",
        "candidates",
        "history",
    ):
        assert inherited[key] == fresh[key]
    assert fresh["training"]["auxiliary"] == inherited["training"]["auxiliary"]

    def forbid(*args, **kwargs):
        pytest.fail("Unwanted checkpoint read in scratch initialization")

    monkeypatch.setattr(d1, "load", forbid)
    monkeypatch.setattr(d1, "inherit", forbid)
    monkeypatch.setattr(torch.nn.Module, "load_state_dict", forbid)
    cfg["training"] = fresh["training"]
    first, info = d1.initialize(cfg, "cpu")
    same, _ = d1.initialize(cfg, "cpu")
    other, _ = d1.initialize({**cfg, "seed": cfg["seed"] + 1}, "cpu")
    assert info["threshold"] == 0.25 and info["inherited_tensors"] == 0
    assert all(p.requires_grad for p in first.parameters())
    assert not any(k.startswith(d1.REMOVED) for k in first.state_dict())
    for k, v in first.state_dict().items():
        assert torch.equal(v, same.state_dict()[k])
    for name, group in first.groups().items():
        initial = [p for m in group for p in m.parameters()]
        alternate = [p for m in other.groups()[name] for p in m.parameters()]
        assert any(
            not torch.equal(a, b) for a, b in zip(initial, alternate, strict=True)
        ), name

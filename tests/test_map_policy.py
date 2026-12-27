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
from cognitive_vln.map_policy.policy import Policy, action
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
        {"radius_m": 3.0, "min_move_m": 0.30},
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
        {"radius_m": 3.0, "min_move_m": 0.30},
    )
    for u in range(7):
        g.add(u, u + 1, Edge([xyz[u].tolist(), xyz[u + 1].tolist()], 0.5))
    return g


class Surface:
    def distance(self, a, b):
        return math.dist(a, b)


def test_alignment_keeps_returns_and_respects_surface():
    g = graph()
    params = {
        "anchor_attachment_m": 0.85,
        "anchor_alignment_m": 0.06,
        "corridor_m": 0.5,
    }
    align = Aligner(g, Surface(), params)
    path = g.xyz[[0, 1, 0]].tolist()
    assert align.route({"locations": path, "anchors": path, "start": path[0]}, 0) == (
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
    cfg = {
        "teacher": {"vocab": 128, "layers": 2, "join": 1, "hidden": 16, "heads": 2},
        "model": {
            "hidden_dim": 32,
            "action_dim": 16,
            "language_ffn_dim": 128,
            "ffn_dim": 128,
            "output_ffn_dim": 64,
            "interaction_rounds": 3,
            "chunk": 2,
            "attention_heads": 4,
            "text_dim": 8,
            "dropout": 0.0,
        },
        "seed": 173,
        "data": {"memory_root": str(tmp_path / "memories")},
        "candidates": {},
        "labels": {},
        "navigation": {"success_m": 3.0},
        "policy": {},
        "history": {"event_embed_dim": 256, "num_layers": 2, "bidirectional": False},
        "run": str(tmp_path),
    }
    (tmp_path / "export_manifest.json").write_text(
        json.dumps(
            {
                "memory_format": MEMORY,
                "memory_dim": 32,
                "epoch": 1,
                "checkpoint_hash": "check",
                "run_id": "run",
                "config_hash": "cfg",
            }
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
    x["label"] = {"positive": [1], "stop": False}
    events = [state.event, state.advance(2)]
    y = state.snapshot(1)
    y["label"] = {"positive": [], "stop": True}
    return cfg, m, Segment("a", "id", torch.tensor([11, 14, 20]), events, [x, y])


def test_joint_map_optimizer_and_layer_audit(example):
    from cognitive_vln.map_policy.train import make_optimizer, map_updates

    cfg, _, _ = example
    model = torch.nn.ModuleDict(
        {key: torch.nn.Linear(2, 2) for key in ("local", "topology", "content")}
    )
    model["local"].bias.requires_grad_(False)
    net = Policy(cfg)
    optimizer = make_optimizer(
        net,
        SimpleNamespace(model=model),
        {
            "lr": 1e-3,
            "map_lr": 1e-5,
            "weight_decay": 0.0,
        },
    )
    nav = set(optimizer.param_groups[0]["params"])
    assert nav == {p for p in net.parameters() if p.requires_grad}
    assert net.teacher.route_input[0].weight in nav
    assert nav.isdisjoint(net.teacher.transformer_encoder.parameters())
    group = optimizer.param_groups[-1]
    assert group["lr"] == 1e-5
    assert set(group["params"]) == {p for p in model.parameters() if p.requires_grad}
    before = {k: p.detach().clone() for k, p in model.named_parameters()}
    # A scene without topology evidence can leave one group inactive.
    x = torch.ones(1, 2)
    (model["local"](x) + model["content"](x)).sum().backward()
    optimizer.step()
    updates = map_updates(model, before)
    for key in ("local", "content"):
        assert updates[key]["max_grad"] == 1.0
        assert updates[key]["max_delta"] > 0
    assert updates["topology"] == {"max_grad": 0.0, "max_delta": 0.0}
    torch.testing.assert_close(model["local"].bias, before["local.bias"])
    model["local"].bias.grad = torch.ones(2)
    with pytest.raises(ValueError, match="Frozen map layer"):
        map_updates(model, before)


def test_scratch_loads_only_the_language_backbone_into_policy(example, monkeypatch):
    from cognitive_vln.map_policy import initialization

    cfg, _, _ = example
    cfg["teacher"]["layers"] = 10
    cfg["training"] = config("configs/map_point_policy_large_gru.yaml")["training"]
    cfg["data"]["text_root"] = "mock"
    cfg["policy"]["stop_threshold"] = 0.25
    net = Policy(cfg)

    def load_language(folder):
        assert folder == "mock"
        net.teacher.encoder.weight.fill_(3)
        return {"repo": "mock"}

    monkeypatch.setattr(net.teacher, "initialize", load_language)
    monkeypatch.setattr(
        initialization, "load", lambda *_: pytest.fail("navigation checkpoint loaded")
    )
    before = {
        k: v.detach().clone() for k, v in net.named_parameters() if v.requires_grad
    }
    info = initialization.initialize(net, cfg, SimpleNamespace(source="nav2"))
    assert info["inherited_tensors"] == 0 and info["initial_rank"] is None
    assert net.teacher.encoder.weight.eq(3).all()
    assert all(torch.equal(net.get_parameter(k), v) for k, v in before.items())
    for original, new in zip(
        net.teacher.transformer_encoder[2:], net.places.decision.layers, strict=True
    ):
        assert not torch.equal(original.qkv.weight, new.qkv.weight)
        assert not original.qkv.weight.requires_grad and new.qkv.weight.requires_grad


def test_expansion_rejects_changed_neobert_weights(example, monkeypatch):
    from copy import deepcopy

    from cognitive_vln.map_policy import initialization
    from cognitive_vln.map_policy.config import CORE_RUN, VERSION

    cfg, _, _ = example
    cfg["training"] = config("configs/map_point_policy_large_gru.yaml")["training"]
    cfg["data"]["text_root"] = "mock"
    cfg["policy"]["stop_threshold"] = 0.25
    cfg["name"] = CORE_RUN
    maps = SimpleNamespace(
        model=torch.nn.Linear(3, 3), source="nav2", allowed={"a"}, valid={"b"}
    )
    net = Policy(cfg)
    state = {
        "config": deepcopy(cfg),
        "format": VERSION,
        "protocol": {},
        "maps": {
            "scenes": {"a": [], "b": []},
            "source": "nav2",
            "encoder": maps.model.state_dict(),
        },
        "epoch": 3,
        "policy": deepcopy(net.state_dict()),
        "closed_loop": {
            "split": "val_unseen",
            "episodes": 1839,
            "counts": {"success": 1000},
            "success": 1000 / 1839,
            "spl": 0.4,
            "ndtw": 0.5,
        },
    }
    monkeypatch.setattr(net.teacher, "initialize", lambda _: {})
    monkeypatch.setattr(initialization, "protocol", lambda _: {})
    monkeypatch.setattr(initialization, "file_info", lambda _: {})
    monkeypatch.setattr(initialization, "load", lambda _: state)
    cfg["training"].update(
        initialize="selected.pt", scale_parts=6, retention_weight=1.0
    )
    state["policy"]["places.score.weight"].fill_(3)
    info = initialization.initialize(net, cfg, maps)
    assert info["epoch"] == 3 and net.places.score.weight.eq(3).all()
    state["policy"]["teacher.encoder.weight"][0, 0] += 1
    with pytest.raises(ValueError, match="changed frozen NeoBERT"):
        initialization.initialize(net, cfg, maps)


def test_native_nav2_features_replace_cached_map_values(example):
    from cognitive_vln.map_policy.maps import native_memory

    _, memory, _ = example
    z = SimpleNamespace(
        node_embeddings=torch.randn_like(memory.local, requires_grad=True),
        region_content=torch.randn_like(
            memory.local[memory.regions], requires_grad=True
        ),
        region_topology=torch.randn_like(memory.topology, requires_grad=True),
    )
    mapped = native_memory(memory, z)
    assert torch.equal(mapped.local[memory.regions], z.region_content)
    assert torch.equal(mapped.topology, z.region_topology)
    (mapped.local.sum() + mapped.topology.sum()).backward()
    assert not z.node_embeddings.grad[memory.regions].any()
    assert z.region_content.grad.eq(1).all() and z.region_topology.grad.eq(1).all()


def test_independent_stop_padding_order_and_export(example, tmp_path):
    cfg, m, s = example
    batch = collate([s])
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
    torch.testing.assert_close(y.stop_logit, other.stop_logit)
    bce, move = losses(y, batch)
    (bce + move).backward()
    for mod in net.children():
        assert any(p.grad is not None and p.grad.norm() > 0 for p in mod.parameters())
    assert not m.local.requires_grad
    path = tmp_path / "policy.pt"
    maps = {
        "source": "run",
        "encoder": {"weight": torch.ones(1)},
        "scenes": {"a": (m.ids, m.regions, m.local, m.topology)},
    }
    torch.save(bundle(net, cfg, 2, {"threshold": 0.45}, maps), path)
    net2, saved = restore(path, cfg, "cpu")
    assert (
        saved["policy"]["stop_threshold"] == 0.45
        and saved["navigation"]["max_moves"] == 42
    )
    with pytest.raises(ValueError):
        restore(path, dict(cfg, model=dict(cfg["model"], hidden_dim=256)), "cpu")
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


def test_departure_cache_follows_live_lanes_and_updates_route(example):
    cfg, m, s = example
    net = Policy(cfg).eval()
    full = net(m, collate([s]).inputs)
    # The longest instruction finishes first. The streaming index for the
    # remaining arrival returns to zero even though it is not a START event.
    first = collate(
        [
            Segment("a", "long", s.words.repeat(2), s.events[:1], s.samples[:1]),
            Segment("a", s.eid, s.words, s.events[:1], s.samples[:1]),
        ]
    )
    last = collate(
        [Segment("a", s.eid, s.words, s.events[1:], [dict(s.samples[1], t=0)])]
    )
    calls = []
    net.graph.register_forward_hook(lambda *args: calls.append("graph"))
    net.routes.register_forward_hook(lambda *args: calls.append("prior"))
    net.plan.register_forward_hook(lambda *args: calls.append("update"))
    shapes = []
    net.reader.rounds[0].full_map.register_forward_pre_hook(
        lambda module, args: shapes.append(args[1].ndim)
    )
    initial = net(m, first.inputs)
    result = net(
        m,
        last.inputs,
        previous=initial.history_state[:, 1:].contiguous(),
        context=initial.context.survivors([1]),
    )
    assert calls == ["graph", "prior", "update", "update"]
    assert shapes == [2, 3]
    assert result.diagnostics["proposal_first"].tolist() == [0]
    torch.testing.assert_close(result.history_state, full.history_state)
    torch.testing.assert_close(result.map_token, full.map_token[1:])
    torch.testing.assert_close(result.stop_logit, full.stop_logit[1:])
    for name in ("prior_logits", "route_logits", "traversed_logits"):
        torch.testing.assert_close(result.diagnostics[name], full.diagnostics[name][1:])


def test_local_read_masks_padding_and_distant_objects_without_pruning_actions(example):
    cfg, m, s = example
    net = Policy(cfg).eval()
    x = collate([s]).inputs
    x["position"].zero_()
    m.xyz.zero_()
    m.xyz[1, 0] = 3.1
    nodes, chunks = net.reader.neighborhood(m, x, torch.arange(2))
    assert nodes.shape[:2] == (2, 5)
    assert chunks[0][2].tolist() == [
        [True, True, True, False, False],
        [True, False, False, False, False],
    ]
    m.xyz[1, 0] = 2.9
    assert net.reader.neighborhood(m, x, torch.arange(2))[1][0][2][0, 3]
    assert x["valid"].sum() == 2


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
        inputs={"valid": valid},
        targets={
            "stop": torch.tensor([False, True]),
            "positive": pos,
            "neutral": torch.zeros_like(pos),
            "optional_stop": torch.zeros(2, dtype=torch.bool),
            "reliable": torch.tensor([True, True]),
        },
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


@pytest.mark.parametrize("status, positions, success, entered", [
    ("STOP", [5, 2.99], True, True),
    ("STOP", [5, 3.00], False, False),
    ("STOP", [5, 3.01], False, False),
    ("STOP", [5, 2.5, 4], False, True),
    ("MOVE_LIMIT", [5, 2.5], False, True),
    ("STOP", [5, 1], False, False),
    ("NO_ATTACHMENT", [], False, False),
])
def test_success_requires_stop_strictly_within_three_navigable_meters(
    status, positions, success, entered
):
    class Detour(Surface):
        def distance(self, a, b):
            # A wall puts the point at x=1 four walking meters from the goal.
            return 4.0 if a[0] == 1 else super().distance(a, b)

    episode = {"goal": [0, 0, 0], "locations": [[5, 0, 0], [0, 0, 0]]}
    run = {"status": status, "path": [[x, 0, 0] for x in positions], "length_m": 6.0}
    result = score(Detour(), episode, run, 3.0)
    assert result["success"] == success
    assert result["entered"] == entered
    assert result["missed"] == (entered and not success)


def test_limits_and_no_waypoint_are_not_stop():
    g = graph()
    for node, limit, status in [(2, 2, "NO_WAYPOINT"), (0, 0, "MOVE_LIMIT")]:
        s, r = initialize(g, Start("id", node, [0, 0, 0, 1], None))
        choice = action(list(s.waypoints), np.array([0.2, 0.1]), 0.2, 0.5)
        transition(g, s, r, *choice, limit)
        assert r["status"] == status
        assert not score(
            Surface(), {"goal": g.xyz[node], "locations": [g.xyz[node]]}, r, 3.0
        )["success"]
    assert action([], np.array([]), 0.5, 0.5) == ("STOP", None)


def test_closed_loop_uses_own_route_and_only_issued_edges(example):
    _, m, s = example

    class Scripted:
        def __call__(self, m, x, timer, previous, context):
            node = int(x["anchors"][0, x["step"][0]])
            assert (previous is None) == (node == 0)
            assert context == (None if node == 0 else [0])
            if previous is not None:
                assert x["anchors"].tolist() == [[1, 3]]
                assert x["step"].tolist() == [1]
            return SimpleNamespace(
                move_logits=torch.tensor([[5.0, 0.0]]),
                stop_logit=torch.tensor([10.0 if node == 3 else -10.0]),
                history_state=torch.zeros((2, 1, 32)),
                context=SimpleNamespace(survivors=lambda keep: keep),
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
        pred.diagnostics["proposal_logits"][:, perm],
        other.diagnostics["proposal_logits"],
    )
    torch.testing.assert_close(pred.stop_logit, other.stop_logit)
    torch.testing.assert_close(pred.move_logits, other.move_logits)
    isolated = net(m, dict(x, start=torch.full_like(x["start"], 2)))
    assert isolated.diagnostics["proposal_logits"][:, [0, 2]].isneginf().all()
    assert isolated.stop_logit.isfinite().all()
    assert isolated.move_logits[x["valid"]].isfinite().all()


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

    from cognitive_vln.map_policy.corrections import Rollin, collect, reversed_arcs

    _, _, seg = example
    for i, s in enumerate(seg.samples):
        s["label"].update(
            route=[0, 0, 2, 2],
            traversed=[True, True, bool(i), bool(i)],
            terminal=frozenset([2]),
            hits=frozenset([2]),
        )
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


def test_neutral_and_optional_masks_follow_candidates_and_never_reach_policy(
    example, monkeypatch
):
    from cognitive_vln.map_policy.losses import decision_margin

    _, _, segment = example
    monkeypatch.setattr(np.random, "permutation", lambda n: np.arange(n)[::-1])
    label = segment.samples[0]["label"]
    label.update(positive=[0], neutral_moves=frozenset([2]), optional_stop=True)
    b = collate([segment], shuffle=True)
    assert not {"optional_stop", "neutral"} & b.inputs.keys()
    assert b.inputs["candidates"][0].tolist() == [2, 3]
    assert b.targets["neutral"].tolist() == [[True, False], [False, False]]
    assert b.targets["positive"][0].tolist() == [False, True]
    assert b.targets["optional_stop"].tolist() == [True, False]
    boundary = math.log(0.25 / 0.75)
    y = SimpleNamespace(
        stop_logit=torch.full((2,), boundary, requires_grad=True),
        move_logits=torch.tensor([[9.0, 0.0], [0.0, 0.0]], requires_grad=True),
    )
    stop, move = losses(y, b, threshold=0.25)
    torch.testing.assert_close(decision_margin(y.stop_logit, 0.25), torch.zeros(2))
    assert stop.item() == pytest.approx(math.log(2))
    assert move.item() == 0
    (stop + move).backward()
    assert y.stop_logit.grad[0] == 0 and y.stop_logit.grad[1] < 0
    assert y.move_logits.grad.eq(0).all()


def test_neutral_movement_not_a_negative_or_a_positive():
    batch = SimpleNamespace(
        inputs={"valid": torch.tensor([[True, True, True, False]])},
        targets={
            "neutral": torch.tensor([[False, True, False, False]]),
            "positive": torch.tensor([[True, False, False, False]]),
            "stop": torch.tensor([False]),
            "optional_stop": torch.tensor([True]),
            "reliable": torch.tensor([True]),
        },
    )
    y = SimpleNamespace(
        stop_logit=torch.ones(1, requires_grad=True),
        move_logits=torch.tensor([[1.0, 9.0, 0.0, -torch.inf]], requires_grad=True),
    )
    stop, move = losses(y, batch, threshold=0.25)
    (stop + move).backward()
    assert stop.item() == 0 and y.stop_logit.grad.item() == 0
    assert move.item() == pytest.approx(math.log1p(math.exp(-1)))
    assert y.move_logits.grad[0, 0] < 0 < y.move_logits.grad[0, 2]
    assert y.move_logits.grad[0, 1] == y.move_logits.grad[0, 3] == 0


def test_training_check_catches_conflicting_stop_and_held_instruction(example):
    from cognitive_vln.map_policy.dataset import supervise_trace
    from cognitive_vln.map_policy.train import check_batch

    _, _, segment = example
    supervise_trace(
        {"samples": segment.samples, "first_stop": 1},
        frozenset({segment.samples[-1]["node"]}),
    )
    batch = collate([segment])
    assert check_batch(batch, set())["states"] == 2
    with pytest.raises(ValueError, match="Training mismatch"):
        check_batch(batch, {segment.eid})
    batch.targets["optional_stop"][0] = True
    with pytest.raises(ValueError, match="Training mismatch"):
        check_batch(batch, set())


def test_world_frame_changes_preserve_relative_decision_inputs(example):
    from cognitive_vln.map_policy.augmentation import augmented_view
    from cognitive_vln.map_policy.proposals import path_geometry

    _, memory, segment = example
    x = collate([segment]).inputs
    before = path_geometry(
        memory.xyz[memory.paths[:2]], x["position"], x["rotation"], memory.travel[:2]
    )
    events = x["events"].clone()
    base = memory.local.clone()
    for turns in range(4):
        m, y = augmented_view(memory, x, turns, 0.0)
        torch.testing.assert_close(
            before,
            path_geometry(
                m.xyz[m.paths[:2]], y["position"], y["rotation"], m.travel[:2]
            ),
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


def test_auxiliary_filter_protects_held_out_routes_and_bounds_text():
    from cognitive_vln.map_policy.auxiliary import route_key, select

    def episode(i, scene, lang="en-US"):
        a = [i, 0, 0]
        b = [i, 0, 4]
        return {
            "episode_id": i,
            "scene_id": scene + ".glb",
            "start_position": a,
            "start_rotation": [0, 0, 0, 1],
            "goals": [{"position": b}],
            "reference_path": [a, b],
            "instruction": {
                "language": lang,
                "instruction_text": "Turn left, then walk to the bathroom.",
            },
        }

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

    _cfg, mem, s = example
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


def test_terminal_outcomes_never_enter_policy(example):
    from cognitive_vln.map_policy.dataset import supervise_trace
    from cognitive_vln.map_policy.losses import outcome_loss, path_supervision

    cfg, m, s = example
    for row in s.samples:
        row["label"]["route"] = [0, 0, 2, 2]
    trace = {"samples": s.samples, "events": s.events, "first_stop": 1}
    supervise_trace(trace, frozenset([2]))
    assert s.samples[-1]["label"]["terminal"] == {2}
    batch = collate([s], shuffle=True)
    assert (
        not {"terminal", "hits", "outcome", "route", "stop", "positive"}
        & batch.inputs.keys()
    )
    y = batch.targets["outcome"]
    assert y[:, 0].tolist() == [0.0, 1.0]
    assert torch.equal(y[0, 1:] == 1, batch.inputs["candidates"][0] == 2)
    assert (y[1, 1:] == -1).all()
    net = Policy(cfg).eval()
    output = net(m, batch.inputs)
    settings = config("configs/map_point_policy_large_gru.yaml")["training"]
    stop, move = losses(output, batch, settings)
    grad = torch.autograd.grad(
        move, net.routes.proposals.score[-1][-1].weight, retain_graph=True
    )[0]
    assert grad.norm() > 0
    path = path_supervision(m, output.diagnostics, batch, settings)
    outcome = outcome_loss(output.diagnostics, batch, settings)
    (stop + move + path + outcome).backward()
    trainable = [p for p in net.parameters() if p.requires_grad]
    assert all(p.grad is not None and p.grad.isfinite().all() for p in trainable)
    assert all(p.grad is None for p in net.parameters() if not p.requires_grad)
    assert net.parameter_counts()["total"] == sum(p.numel() for p in trainable)
    assert m.local.grad is None
    s.samples[0]["label"].update(hits={0}, terminal=frozenset([0]))
    second = net(m, collate([s]).inputs)
    torch.testing.assert_close(output.stop_logit, second.stop_logit)
    torch.testing.assert_close(
        output.diagnostics["proposal_logits"], second.diagnostics["proposal_logits"]
    )


def test_no_actions_and_no_region_members(example):
    from dataclasses import replace

    cfg, m, s = example
    s.samples = s.samples[1:]
    batch = collate([s])
    out = Policy(cfg).eval()(
        replace(m, members=torch.zeros_like(m.members)), batch.inputs
    )
    assert out.move_logits.shape == (1, 0)
    assert out.stop_logit.isfinite().all()
    assert out.diagnostics["outcome"].shape == (1, 1)


def test_crossing_goal_early_does_not_force_an_arrival(example):
    from cognitive_vln.map_policy.dataset import supervise_trace

    _, _, segment = example
    # Both candidates are in range. Only node 2 ends the demonstrated route.
    supervise_trace({"samples": segment.samples, "first_stop": 1}, frozenset({0, 2, 3}))
    batch = collate([segment])
    assert batch.inputs["candidates"][0].tolist() == [3, 2]
    assert batch.targets["outcome"][0].tolist() == [0, -1, 1]
    segment.samples[0]["label"]["positive"] = [0]
    assert collate([segment]).targets["outcome"][0].tolist() == [0, -1, -1]


def test_route_memory_is_anchored_and_arrivals_share_readout(example):
    cfg, m, s = example
    net = Policy(cfg).eval()
    batch = collate([s])
    y = net(m, batch.inputs)
    torch.testing.assert_close(
        y.diagnostics["prior_logits"][0], y.diagnostics["prior_logits"][1]
    )
    torch.testing.assert_close(y.stop_logit, y.diagnostics["outcome"][:, 0])
    assert y.diagnostics["proposal_logits"].shape == (1, 3)
    assert y.diagnostics["route_logits"].shape == (2, 4, 3)
    # Changing only the end of the prefix cannot change initial route hypotheses.
    s.events[-1] = s.events[0]
    z = net(m, collate([s]).inputs)
    torch.testing.assert_close(
        y.diagnostics["proposal_logits"], z.diagnostics["proposal_logits"]
    )
    torch.testing.assert_close(y.move_logits[0], z.move_logits[0])
    assert not torch.allclose(y.history_state, z.history_state)

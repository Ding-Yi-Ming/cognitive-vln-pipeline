import inspect
import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import cKDTree

torch = pytest.importorskip("torch")

from cognitive_vln.map_policy.candidates import Observed, build_candidates
from cognitive_vln.map_policy.dataset import Segment, collate
from cognitive_vln.map_policy.executor import execute, ndtw
from cognitive_vln.map_policy.export import bundle, restore
from cognitive_vln.map_policy.geometry_graph import GeometryGraph
from cognitive_vln.map_policy.losses import losses, selection_loss
from cognitive_vln.map_policy.memory_adapter import SceneMemory
from cognitive_vln.map_policy.policy import PointHead, Policy, action
from cognitive_vln.map_policy.route_alignment import Route, check_anchors
from cognitive_vln.map_policy.targets import label_candidates, region_target


@pytest.fixture
def example():
    torch.manual_seed(173)
    cfg = dict(
        model=dict(
            hidden_dim=32,
            attention_heads=4,
            text_dim=8,
            dropout=0.0,
            chunk=2,
            near_m=3.0,
        ),
        seed=173,
        data={},
        candidate={},
        labels={},
        sampling={},
    )
    m = SceneMemory(
        "a",
        ["i", "j", "k", "r", "s"],
        torch.randn(5, 256),
        torch.randn(2, 256),
        torch.randn(2, 256),
        torch.randn(5, 3),
        torch.tensor([0, 0, 1, 2, 2]),
        torch.tensor([1, 1, 0, 1, 1], dtype=torch.bool),
        torch.tensor([3, 4]),
        torch.ones(2, 4, dtype=torch.bool),
        torch.tensor([[1.0, 0], [0, 1], [0, 0], [1, 0], [0, 1]]),
        torch.tensor([False, False, False, False, True]),
        torch.zeros(5, dtype=torch.bool),
    )
    x = dict(
        t=0,
        position=[0.0, 0.0, 0.0],
        rotation=[0, 0, 0, 1],
        rows=[0, 1],
        rooms=[0],
        counts=np.array([1, 0], dtype="f"),
        geometry=np.random.randn(2, 12).astype("f"),
        label=dict(covered=True, positive=[1], stop=False, region_target=[1]),
    )
    y = dict(
        x,
        t=1,
        rows=[1],
        geometry=x["geometry"][1:],
        label=dict(covered=True, positive=[], stop=True, region_target=[0]),
    )
    s = Segment(
        "a", "id", torch.randn(3, 8), [(np.ones(18), 0), (np.zeros(18), 1)], [x, y]
    )
    return cfg, m, s


def test_bottleneck_padding_order_gradients_and_export(example, tmp_path):
    cfg, m, s = example
    b = collate([s])
    net = Policy(cfg).eval()
    assert list(inspect.signature(PointHead.forward).parameters) == [
        "self",
        "z",
        "geometry",
        "valid",
    ]
    result = net(m, b.inputs)
    assert result.map_token.shape == (2, 1, 32)
    assert b.targets["positive"].tolist() == [
        [False, True, False],
        [False, False, True],
    ]
    assert result.logits[1, 1].isneginf()
    x = b.inputs.copy()
    x.update(geometry=x["geometry"].flip(1), valid=x["valid"].flip(1))
    torch.testing.assert_close(net(m, x).logits, result.logits[:, [1, 0, 2]])
    select, _ = losses(result, b)
    select.backward()
    for mod in (
        net.reader.fuse,
        net.reader.region,
        net.reader.local,
        net.head,
        net.history,
        net.reader.language,
    ):
        assert any(p.grad is not None and p.grad.norm() > 0 for p in mod.parameters())
    assert not m.local.requires_grad
    path = tmp_path / "policy.pt"
    torch.save(bundle(net, cfg, 2, {}), path)
    net2, _ = restore(path, cfg, "cpu")
    net2.reader.chunk = 200
    torch.testing.assert_close(
        result.logits, net2(m, b.inputs).logits, atol=1e-5, rtol=1e-5
    )


def test_history_prefix_no_label_leak_and_scene_grouping(example):
    cfg, m, s = example
    net = Policy(cfg).eval()
    x = collate([s]).inputs
    first = net(m, x)
    s.samples[0]["label"]["positive"] = [0]
    s.events[-1] = (np.full(18, 10.0), -1)
    y = collate([s]).inputs
    second = net(m, y)
    torch.testing.assert_close(first.map_token[0], second.map_token[0])
    assert not torch.equal(first.map_token[1], second.map_token[1])
    assert torch.equal(first.logits, net(m, x).logits)
    state = first.history_state[0][None, None]
    stream, _ = net.history.observe(x["events"][:, 1:], x["anchors"][:, 1:], m, state)
    torch.testing.assert_close(first.history_state[1], stream[0, 0])
    s.scene = "other"
    with pytest.raises(ValueError):
        collate([s, Segment("a", "id2", s.words, s.events, s.samples)])


def test_semantic_control_and_dynamic_count(example):
    cfg, m, s = example
    b = collate([s])
    net = Policy(cfg, semantic=False).eval()
    y = net(m, b.inputs)
    m.local.zero_()
    m.content.zero_()
    m.topology.zero_()
    torch.testing.assert_close(y.logits, net(m, b.inputs).logits)
    assert net.head(
        y.map_token, torch.zeros(2, 7, 12), torch.ones(2, 7, dtype=torch.bool)
    ).shape == (2, 8)
    assert not torch.isnan(
        net.head(y.map_token, torch.zeros(2, 0, 12), torch.ones(2, 0, dtype=torch.bool))
    ).any()


def test_positive_union_and_skip():
    logits = torch.tensor([[0.0, 0.0, 999.0, 0.0], [1.0, 2.0, 3.0, 0.0]])
    valid = torch.tensor([[True, True, False, True], [True] * 4])
    pos = torch.tensor([[True, True, False, False], [False] * 4])
    assert selection_loss(logits, valid, pos, pos.any(-1)).item() == pytest.approx(
        math.log(1.5)
    )
    assert selection_loss(logits, valid, pos, ~pos.any(-1)) is None
    with pytest.raises(ValueError):
        selection_loss(logits, valid, ~valid, pos.any(-1))


class Surface:
    def path(self, a, b):
        if b[0] > 0 or b[1] > 0.3:
            return math.inf, []
        return math.dist(a, b), [list(a), list(b)]


def graph():
    g = GeometryGraph.__new__(GeometryGraph)
    g.env = Surface()
    g.xyz = np.array([[0.0, 0, -0.5], [0.1, 0, 0], [0, 0.5, 0], [0, 0, -1.0]])
    g.ids = ["p", "wall", "floor", "q"]
    g.rows = list(range(4))
    g.tree = cKDTree(g.xyz)
    g.rooms = [[0]] * 4
    g.base = [True]
    g.links = {0: [(3, 0.5)], 3: []}
    g.edges = {}
    g.cfg = dict(
        attach_max_distance_m=0.75, min_move_m=0.3, radius_m=3, surface_tolerance_m=0.15
    )
    return g


def test_surface_heading_revisit_and_terminal():
    g = graph()
    s = dict(position=[0, 0, 0], rotation_xyzw=[0, 0, 0, 1])
    obs = Observed(g)
    obs.observe(s)
    assert list(inspect.signature(build_candidates).parameters) == [
        "graph",
        "state",
        "observed",
    ]
    a = build_candidates(g, s, obs)
    assert a.node_rows == [0, 3] and a.geometry[0, 2] < 0
    turned = dict(s, rotation_xyzw=[0, 1, 0, 0], action="turn_left")
    obs.observe(turned)
    b = build_candidates(g, turned, obs)
    assert len(obs.events) == 2 and b.node_rows == a.node_rows and b.geometry[0, 2] > 0
    route = Route([s, dict(s, position=[0, 0, -1.0]), s])
    config = dict(
        lookahead_m=1.0, equivalent_distance_m=0.35, route_corridor_m=0.5, sample_m=0.25
    )
    target = label_candidates(g, a, route, 0, False, [[0]] * 3, config, "")
    assert target["positive"] == [1]
    end = label_candidates(g, a, route, 2, False, [[0]] * 3, config, "")
    assert not end["covered"] and not end["stop"]
    assert build_candidates(g, turned, obs).node_rows == a.node_rows
    assert check_anchors(g.env, route.points, route.points, 0.1) == [0, 1, 2]
    assert check_anchors(g.env, route.points[:2], route.points, 0.1) is None
    assert region_target([[0], [0], [0, 1]], 0) == [1]
    assert region_target([[0], [1], [1]], 1) == [1]
    assert action([], [], np.array([1])) == dict(status="NO_CANDIDATE")
    assert action(["p"], g.xyz, np.array([0.0, 1]))["action"] == "STOP"


def test_subgoal_cannot_stop_episode():
    env = SimpleNamespace(
        steps=[dict(position=[0, 0, 0])],
        path=Surface().path,
        forward=lambda: [0, 0, -1],
    )

    def step(name, unpack):
        assert name == "move_forward" and not unpack
        env.steps.append(dict(position=[0, 0, -0.25]))

    env.step = step
    events, status = execute(
        env,
        [0, 0, -0.45],
        dict(
            low_level_step_limit=5,
            target_reach_m=0.25,
            stalled_steps=3,
            episode_action_limit=20,
        ),
    )
    assert status == "SUBGOAL_REACHED" and events[-1]["reached"]
    assert ndtw([[0, 0, 0], [0, 0, -0.25]], [[0, 0, 0], [0, 0, -0.25]], 3) == 1

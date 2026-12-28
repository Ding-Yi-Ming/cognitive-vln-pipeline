"""Independent physical replay, split boundaries, and corrective gradients."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")


@pytest.fixture(autouse=True)
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


@pytest.fixture
def tiny():
    from cognitive_vln.map_policy.candidates import RouteState
    from keypoint_paths import PointIndex
    from keypoint_supervision import pose

    xyz = np.array([[8., 0., 1.], [0., 0., 1.], [0., 0., 0.], [1., 0., 0.], [-1., 0., 0.]])
    links = {u: {} for u in range(1, 5)}
    for u in (1, 3, 4):
        for a, b in ((2, u), (u, 2)):
            links[a][b] = SimpleNamespace(path=xyz[[a,b]].tolist(), length=1.)
    graph = SimpleNamespace(xyz=xyz, ids=list("x1234"), links=links, edge=lambda a,b: links[a][b])

    def make(eid, route, rotation):
        state = RouteState(graph, route[0], rotation)
        events, rows = [], []
        for j, u in enumerate(route):
            if j:
                state.advance(u)
            events.append(state.event)
            rows.append(pose(j, route[0], rotation, u, xyz[u].tolist(), state.rotation))
        return SimpleNamespace(scene="s", eid=eid, route=route, events=events, samples=rows,
                               words=torch.full((2, 8), float(route[-1])))

    a = make("rxr/1", (1, 2, 3), [0., 0., 0., 1.])
    b = make("rxr/2", (1, 2, 4), [0., 1., 0., 0.])
    return graph, PointIndex(graph), a, b, make


def test_different_initial_yaws_require_identical_arrival_and_true_history(tiny):
    from keypoint_alignment import history_pairs, matches
    from rxr_scratch_batches import Pool

    _, index, a, b, make = tiny
    pool = Pool({a.eid:a, b.eid:b}, {}, {}, {}, raw_starts={a.eid:(0,0,1), b.eid:(0,0,1)})
    stops = {a.eid:{3}, b.eid:{4}}
    assert matches([a,b], stops) == ([], [])
    pairs = history_pairs([a,b], [], pool, stops, index, 4)
    assert len(pairs) == 2
    assert not np.array_equal(a.events[1][0], b.events[1][0])
    for p in pairs:
        x, y = (a, b) if p.original == 0 else (b, a)
        expected = make(y.eid, x.route, y.samples[0]["rotation"])
        assert p.shared_edge and p.after == 2 and p.return_edges == 2
        assert p.alternate.words is y.words
        for real, want in zip(p.alternate.events, expected.events, strict=True):
            assert real[1] == want[1]
            np.testing.assert_array_equal(real[0], want[0])
        for real, want in zip(p.alternate.samples, expected.samples, strict=True):
            for k in ("t", "rotation", "initial_rotation", "node", "position"):
                assert real[k] == want[k]
            assert not {"label", "options"} & real.keys()
    assert not history_pairs([a,b], [], pool, stops, index, 3)
    assert not history_pairs([a,b], [], pool, {a.eid:{2,3}, b.eid:{4}}, index, 4)
    pool.raw_starts[a.eid] = (0,0,.7)
    assert not history_pairs([a,b], [], pool, stops, index, 4)
    pool.raw_starts[a.eid] = (0,0,1)
    b.samples[1]["rotation"] = b.samples[0]["rotation"]
    assert not history_pairs([a,b], [], pool, stops, index, 4)


def trace(moves=(4, None), nodes=(1,2,4), steps=(0,2)):
    return dict(epoch=3, scene="s", nodes=list(nodes), actions=list(moves), steps=list(steps),
                status="STOP")


def test_dagger_replays_real_detour_and_only_corrects_errors(tiny):
    from keypoint_dagger import replay

    graph, ix, a, _, _ = tiny
    # Compact columns 1,2 correspond to nodes 2,3. Allow both legal movements.
    seg, labels = replay(a, graph, ix, {3}, trace())
    assert [r["node"] for r in seg.samples] == [1,4]
    assert [n for _,n in seg.events] == [1,2,4]
    assert labels == {0:[1,2],1:[1,2]}
    assert all("options" not in r and "label" not in r for r in seg.samples)
    # The first short selection is correct. Only the early STOP needs correction.
    _, labels = replay(a, graph, ix, {3}, trace((2,None), (1,2), (0,1)))
    assert labels == {1:[2]}
    # Missed legal stop, then stopped too late.
    _, labels = replay(a, graph, ix, {3}, trace((3,2,None), (1,2,3,2), (0,2,3)))
    assert labels == {1:[],2:[2]}
    assert replay(a, graph, ix, {3}, trace((3,None), (1,2,3))) is None
    with pytest.raises(ValueError, match="physical"):
        replay(a, graph, ix, {3}, trace(nodes=(1,3,4)))
    with pytest.raises(ValueError, match="physical"):
        replay(a, graph, ix, {3}, trace(steps=(0,1)))
    with pytest.raises(ValueError, match="terminal"):
        replay(a, graph, ix, {3}, trace((None,4), (1,2,4)))


def test_dagger_gradients_are_local_to_corrected_decisions(tiny):
    from keypoint_dagger import correction_loss, replay

    graph, ix, a, b, _ = tiny
    base = SimpleNamespace(index=ix, rows=torch.tensor(ix.rows))
    stops = {a.eid:{3},b.eid:{4}}
    bank = {a.eid:replay(a, graph, ix, {3}, trace((2,None), (1,2), (0,1))),
            b.eid:replay(b, graph, ix, {4}, trace((4,2,None), (1,2,4,2), (0,2,3)))}
    y = SimpleNamespace(stop=torch.zeros(5, requires_grad=True),
                        points=torch.zeros(5,4,requires_grad=True), goal=torch.zeros(5,4,requires_grad=True))
    loss = correction_loss(y, [r[0] for r in bank.values()], bank, base, stops)
    loss.backward()
    assert y.stop.grad.tolist() == [0, .5, 0, -.25, .25]
    assert not torch.any(y.points.grad[[0,2,3]]) and not torch.any(y.goal.grad[[0,2]])
    assert y.points.grad[1,2] < 0 and y.points.grad[4,3] < 0
    assert y.goal.grad[1,2] < 0 and y.goal.grad[3,3] < 0 and y.goal.grad[4,3] < 0


def test_verified_movement_keeps_stop_on_failure_and_preserves_prefix(tiny):
    from keypoint_dagger import continuation, correction_loss, replay

    graph, index, a, _, _ = tiny
    base = SimpleNamespace(index=index, rows=torch.tensor(index.rows))
    stops = {a.eid: {3}}
    failed = trace((2, 4, None), (1, 2, 4), (0, 1, 2))
    failed["continuation"] = trace((2, 3, None), (1, 2, 3), (0, 1, 2))
    old = {a.eid: replay(a, graph, index, stops[a.eid], failed)}
    new = {a.eid: continuation(a, graph, index, stops[a.eid], failed)}
    seg, actions = new[a.eid]
    assert actions == {1: [index.column[3]], 2: []}
    assert [n for _, n in seg.events] == [1, 2, 3]
    assert [n for _, n in old[a.eid][0].events] == [1, 2, 4]

    def outputs():
        return SimpleNamespace(stop=torch.zeros(3, requires_grad=True),
                               points=torch.zeros(3, 4, requires_grad=True),
                               goal=torch.zeros(3, 4, requires_grad=True))

    x, y = outputs(), outputs()
    stop = correction_loss(x, [old[a.eid][0]], old, base, stops, stop_only=new)
    nav = correction_loss(y, [seg], new, base, stops, movement_only=True)
    (stop + nav).backward()
    assert x.stop.grad.tolist() == [0., .25, .25]
    assert x.points.grad is None and x.goal.grad is None and y.stop.grad is None
    assert not y.points.grad[[0, 2]].any() and not y.goal.grad[0].any()
    assert y.points.grad[1, index.column[3]] < 0 and y.goal.grad[2, index.column[3]] < 0
    failed["continuation"] = trace()
    with pytest.raises(ValueError, match="successful continuation"):
        continuation(a, graph, index, stops[a.eid], failed)


def test_verified_movement_credits_equivalent_lengths_and_skips_valid_go(tiny):
    from keypoint_dagger import continuation

    graph, index, a, _, _ = tiny
    failed = trace()
    failed["continuation"] = trace((2, 3, None), (1, 2, 3), (0, 1, 2))
    _, labels = continuation(a, graph, index, {2, 3}, failed)
    assert labels == {0: [index.column[2], index.column[3]], 2: []}
    failed = trace((2, 4, None), (1, 2, 4), (0, 1, 2))
    failed["continuation"] = trace((2, 3, None), (1, 2, 3), (0, 1, 2))
    assert continuation(a, graph, index, {2, 3}, failed) is None
    failed["continuation"]["nodes"][1] = 1
    with pytest.raises(ValueError, match="physical"):
        continuation(a, graph, index, {3}, failed)


def test_continuation_requires_ordered_navigable_visits():
    from keypoint_continuations import covers

    path = [(0., 0., 0.), (5., 0., 0.), (10., 0., 0.)]
    import math
    assert covers(path, [(1.5, 0., 0.), path[-1]], math.dist)
    assert not covers(path, [path[-1], path[0]], math.dist)
    assert not covers(path, [path[1]], lambda a, b: 5.)
    assert not covers(path, [], math.dist)


def test_dagger_replaces_learned_failures_and_preserves_other_shards(tiny, tmp_path, monkeypatch):
    import keypoint_dagger as dd
    from rxr_scratch_batches import Pool

    graph, ix, a, b, _ = tiny
    empty = lambda: Pool({}, {}, {}, {})
    core = {"r2r":empty(),"rxr":Pool({a.eid:a, b.eid:b}, {}, {}, {})}
    maps = SimpleNamespace(graphs={"s":graph}, memories={"s":SimpleNamespace(index=ix)},
                           allowed={"s"}, unseen={"other"}, auxiliary={})
    stops = {a.eid:{3}, b.eid:{4}}
    result = {}
    for epoch in range(1,5):
        for scene, ids in dd.shard(core, epoch, 173).items():
            assert scene == "s" and not result.keys() & set(ids)
            result.update(dict.fromkeys(ids,epoch))
    assert set(result) == {a.eid,b.eid}
    def run(epoch, previous):
        dest = tmp_path / str(epoch)
        dest.mkdir()
        pools = {"r2r":empty(), "rxr":empty()}
        summary = dd.aggregate(tmp_path, dest, previous, epoch, 173, None, maps, core, pools, stops,
                               sample_continuations=False)
        return dict(tag=str(epoch), training=dict(exposure=dict(dagger=summary))), pools["rxr"].corrections
    monkeypatch.setattr(dd, "shard", lambda c,e,s: {"s":[a.eid if e==1 or e==5 else b.eid]})
    monkeypatch.setattr(dd,"collect_shard",lambda *args: ({a.eid:dict(trace(),epoch=1)},Counter(collected=1)))
    prev,bank = run(1,None)
    assert list(bank) == [a.eid]
    monkeypatch.setattr(dd,"collect_shard",lambda *args: ({},Counter(collected=1,success=1)))
    prev,bank = run(2,prev)
    assert list(bank) == [a.eid]
    prev,bank = run(3,prev)
    prev,bank = run(4,prev)
    prev,bank = run(5,prev)
    assert not bank


def test_recovery_collects_greedy_errors_without_alternatives(tiny, tmp_path, monkeypatch):
    import keypoint_dagger as dd

    graph, _, demo, _, _ = tiny
    net, maps = torch.nn.Identity(), torch.nn.Identity()
    net.encode = lambda m: m
    maps.allowed, maps.unseen, maps.auxiliary = {"s"}, set(), {}
    maps.graphs, maps.memories = {"s": graph}, {"s": None}
    run = dict(episode=demo.eid, status="STOP", nodes=["1", "2"],
               decisions=[dict(edge_index=0, selected="2"), dict(edge_index=1, selected=None)])
    monkeypatch.setattr(dd, "navigate", lambda *args: [run])
    monkeypatch.setattr(dd, "alternatives", lambda *args: pytest.fail("sampled alternatives"))
    monkeypatch.setattr(dd, "verify", lambda *args: pytest.fail("started simulator"))
    failed, counts = dd.collect_shard(tmp_path, {"s": [demo.eid]}, {demo.eid: demo},
                                      net, maps, {demo.eid: {3}}, 6, False)
    assert counts == {"collected": 1} and failed[demo.eid]["nodes"] == [1, 2]
    assert net.training and maps.training


def test_no_augmented_sources_or_validation_maps_in_dagger(tiny, tmp_path):
    import keypoint_dagger as dd

    _, _, a, _, _ = tiny
    with pytest.raises(ValueError, match="original"):
        dd.shard({"r2r":SimpleNamespace(demos={"rewrite/1":a})},1,173)
    module = torch.nn.Linear(2,2)
    maps = torch.nn.Linear(2,2)
    maps.allowed, maps.unseen = {"s"}, {"s"}
    with pytest.raises(ValueError, match="map"):
        dd.collect_shard(tmp_path, {"s":[a.eid]}, {a.eid:a}, module, maps, {}, 1, False)
    assert module.training and maps.training

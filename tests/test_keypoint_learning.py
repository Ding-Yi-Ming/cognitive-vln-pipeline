"""Causal navigation, physical progress and R2R-only iteration."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")


@pytest.fixture(autouse=True)
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


def test_alternate_history_loses_original_labels_and_rejects_ambiguous_pairs():
    from keypoint_alignment import history_pairs
    from cognitive_vln.map_policy.dataset import Segment

    def make(eid, end):
        route = (0, 1, end)
        poses = [dict(t=t, node=u, initial_rotation=[0.,0.,0.,1.]) for t,u in enumerate(route)]
        d = SimpleNamespace(scene="a", eid=eid, route=route, samples=poses)
        seg = Segment("a", eid, torch.full((2,768), end), [(None,u) for u in route],
                      [dict(row, options=["private"]) for row in poses])
        return d, seg

    a, first = make("x", 2)
    b, second = make("y", 3)
    pool = SimpleNamespace(demos={"x":a,"y":b},raw_starts={"x":(0,0,0),"y":(0,0,0)})
    index = SimpleNamespace(column={2:0,3:1},tree=lambda u: ([1.,1.],),path=lambda u,v:[v])

    def build(limit=3, x=(2,), y=(3,)):
        return history_pairs([first, second], [(0,1),(0,1)], pool,
                             {"x":set(x),"y":set(y)}, index, limit)

    pair, reverse = build()
    assert pair.original == 0 and reverse.original == 1
    assert pair.after == 2 and pair.return_edges == 1
    assert pair.alternate.words is second.words and pair.alternate.eid == "y"
    assert pair.alternate.events == first.events and pair.alternate.samples == a.samples
    assert all("options" not in row for row in pair.alternate.samples)
    assert not build(limit=2) and not build(y=(2,3))
    assert [p.original for p in build(y=(1,3))] == [1]  # Already crossed the other success set.
    index.tree = lambda u: ([1., float("inf")],)
    assert [p.original for p in build()] == [1]
    pool.raw_starts["y"] = (.1,0,0)
    assert not build()


def test_paired_stop_and_goal_gradients_respect_split_and_original_pose():
    from keypoint_alignment import HistoryPair, history_loss

    items = [SimpleNamespace(eid="a", samples=[0,1,2]), SimpleNamespace(eid="b",samples=[0,1])]
    pairs = [HistoryPair(0, SimpleNamespace(eid="b",samples=[0,1,2]),1,2),
             HistoryPair(1, SimpleNamespace(eid="a",samples=[0,1]),1,2)]
    baseline = torch.zeros(5,requires_grad=True)
    y = SimpleNamespace(stop=torch.zeros(5,requires_grad=True), goal=torch.zeros(5,4,requires_grad=True))
    base = SimpleNamespace(rows=torch.tensor([2,4,5,8]),index=SimpleNamespace(column={2:0,4:1,5:2,8:3}))
    halt, area = history_loss(baseline, y, pairs, items, base, {"a":{2},"b":{4,8}})
    assert torch.allclose(area, torch.tensor([2.,4.]).log())
    (halt + area).sum().backward()
    assert torch.equal(baseline.grad, -y.stop.grad)
    assert baseline.grad.tolist() == [0,0,-.25,0,-.25]
    assert (y.goal.grad[[0,3]] == 0).all()
    assert (y.goal.grad[1:3, [1,3]] < 0).all() and (y.goal.grad[1:3,0] > 0).all()
    assert y.goal.grad[4,0] < 0 and y.goal.grad[4,1] > 0


def test_full_segment_matches_live_compaction_and_trains_both_gates():
    from keypoint_policy import Encoded, RollingNavigation

    torch.manual_seed(173)
    nav = RollingNavigation(dict(hidden_dim=16, action_dim=8, attention_heads=2, dropout=0.), 6)
    with torch.no_grad():
        nav.evidence.project.weight.normal_(std=.05)
    m = SimpleNamespace(local=torch.randn(7, 16), rows=torch.tensor([0, 2, 5, 6]),
                        xyz=torch.randn(7, 3))
    encoded = Encoded(m, nav.key(m.local[m.rows]))
    z = torch.randn(5, 16, requires_grad=True)
    ids = torch.tensor([0, 0, 1, 1, 1])
    words = torch.randn(2, 4, 16)
    current = torch.tensor([0, 2, 6, 5, 0])

    def predict(rows, episode, memory=None):
        n = len(rows)
        u = current[rows]
        pos = m.xyz[u]
        tokens = words[ids[rows]]
        x = dict(words=words[ids[rows].unique()], episode=torch.tensor(episode),
                 episode_sizes=torch.bincount(torch.as_tensor(episode)).tolist(),
                 edges=torch.tensor([0, 2, 0, 1, 4])[rows], position=pos,
                 rotation=torch.eye(3).repeat(n, 1, 1), visits=torch.ones(n, 4),
                 accessible=torch.ones(n, 4, dtype=torch.bool),
                 geodesic=(pos[:, None] - m.xyz[m.rows]).norm(dim=-1),
                 departure=torch.zeros(n, 4, dtype=torch.long),
                 predecessor=torch.zeros(n, 4, dtype=torch.long))
        return nav(encoded, x, (None, tokens, torch.ones(n, 4, dtype=torch.bool)),
                   z[rows], u, None, memory)

    full = predict(list(range(5)), ids.tolist())
    first = predict([0, 2], [0, 1])
    second = predict([1, 3], [0, 1], first.memory)
    last = predict([4], [0], second.memory.select([1]))
    for rows, y in (([0, 2], first), ([1, 3], second), ([4], last)):
        for name in ("points", "goal", "length", "stop"):
            torch.testing.assert_close(getattr(full, name)[rows], getattr(y, name))
    scores = full.scores(torch.arange(5), torch.zeros(5, dtype=torch.long))
    torch.testing.assert_close(scores, full.points)
    (-scores[-1, 1] - full.goal[-1, 1]).backward()
    assert (nav.update_plan.context.weight.grad.norm(dim=1) > 0).all()
    assert (nav.update_plan.evidence.grad.norm(dim=1) > 0).all()
    assert nav.evidence.project.weight.grad.norm() > 0
    assert nav.evidence.value.weight.grad.norm() > 0
    assert (z.grad[:2] == 0).all() and (z.grad[2:].norm(dim=1) > 0).all()


def test_consumed_or_unreachable_prior_and_no_moves():
    from keypoint_policy import PlanMemory, PlanUpdate

    layer = PlanUpdate(4)
    logits = torch.tensor([[-torch.inf, 1., 2.], [-torch.inf] * 3, [-torch.inf, 0., 0.]])
    previous = torch.tensor([[1., 0., 0.], [0., 0., 1.], [0., .2, 0.]])
    memory = PlanMemory(previous, previous)
    scores = layer.moves(logits, previous, torch.arange(3), torch.zeros(3, 2), memory)
    torch.testing.assert_close(scores[0], logits[0].log_softmax(0))
    assert scores[1].isneginf().all()
    torch.testing.assert_close(scores[2].exp(), torch.tensor([0., .55, .45]))


def test_distance_only_ranks_legal_prefix_and_yields_to_success():
    from keypoint_supervision import progress_loss

    logits = torch.zeros(5, 4, requires_grad=True)
    meters = torch.tensor([[1., 3., 6., 8.]]).repeat(5, 1)
    legal = torch.tensor([[0, 1, 2, -1]]).repeat(5, 1)
    legal[-1, 1:] = -1
    values = progress_loss(logits.log_softmax(1), meters, legal, torch.tensor([2, -1, 1, 0, 2]))
    assert values[-2:].tolist() == [0., 0.]
    values.sum().backward()
    grad = logits.grad
    assert grad[0, 0] > 0 > grad[0, 2]
    assert grad[1, 0] < 0 < grad[1, 2]
    assert grad[2, 0] > 0 > grad[2, 2]
    assert grad[:, 3].abs().max() < 1e-7
    assert not grad[3:].any()


def test_preference_success_before_decision_count():
    from keypoint_feedback import compare_moves

    won, lost = dict(success=True, moves=5), dict(success=False, moves=2)
    assert compare_moves(won, lost) == "near"
    assert compare_moves(lost, won) == "far"
    assert compare_moves(lost, dict(success=False, moves=3)) is None
    assert compare_moves(won, dict(success=True, moves=4)) == "far"
    assert compare_moves(won, won) is None


def test_fast_pass_rejects_mixed_training_and_keeps_full_r2r():
    from train_k4 import r2r_manifest, r2r_pass
    from rxr_scratch_batches import Pool

    info = r2r_manifest(dict(train=["a"], unseen=["b"], diagnostic={"r2r": [], "rxr": []},
                             languages={"r2r-en": {}, "en-US": {}}))
    assert set(info["diagnostic"]) == {"r2r"} and set(info["languages"]) == {"r2r-en"}
    pool = Pool({str(i): SimpleNamespace(scene="a") for i in range(8)},
                {str(i): None for i in range(8)},
                {j: [str(2*j), str(2*j+1)] for j in range(4)}, {})
    [(src, (ids, groups))] = r2r_pass({"r2r": pool}, 173)
    assert src == "r2r" and set(ids) == set(pool.demos)
    assert {i for g in groups for i in g} == set(pool.texts)
    with pytest.raises(ValueError, match="R2R-only"):
        r2r_pass({"r2r": pool, "rxr": pool}, 173)
    pool.texts["rxr/xyz"] = None
    with pytest.raises(ValueError, match="R2R-only"):
        r2r_pass({"r2r": pool}, 173)


def test_r2r_epoch_has_no_rxr_dependency(tmp_path, monkeypatch):
    import train_k4

    def probes(c, net, maps, pools, output):
        output.mkdir()
        metrics = {str(i): {"success": i < 512} for i in range(1024)}
        (output / "metrics.json").write_text(json.dumps({"r2r": metrics}))
        return {"r2r": {"n": 1024, "success": .5}}

    def forbidden(*args):
        pytest.fail("R2R iteration unexpectedly invoked RxR validation")

    monkeypatch.setattr(train_k4, "probes", probes)
    monkeypatch.setattr(train_k4, "plan_statistics", lambda *args: {"episodes": 1839})
    monkeypatch.setattr(train_k4.c8_rxr_validation, "validate", forbidden)
    r2r = dict(split="val_unseen", episodes=1839, counts=dict(success=736),
               success=736/1839, spl=.31, ndtw=.5)
    ev = SimpleNamespace(run=lambda *args: r2r)
    seen = SimpleNamespace(run=lambda *args: dict(split="val_seen", episodes=778, counts={}))
    model = SimpleNamespace(eval=lambda: None)
    dest = tmp_path / "r2r-01"
    dest.mkdir()
    (dest / "fit.json").write_text("{}")
    rows = []
    train_k4.evaluate_epoch(tmp_path, {}, model, model, ev, seen, {"r2r": None}, rows, dest.name)
    assert "rxr" not in rows[0] and set(rows[0]["train_probe"]) == {"r2r"}
    assert train_k4.select_r2r(rows)["best_r2r"]["r2r"] == r2r


def _demo(i, route, scene="s", yaw=0):
    return SimpleNamespace(eid=i, scene=scene, route=tuple(route),
                           samples=[dict(t=0, initial_rotation=[0, yaw, 0, 1])])


def test_point_descriptions_use_only_native_links_and_average_overlaps():
    from keypoint_policy import PointDescriptions

    labels = torch.tensor([[1., 0.], [0., 1.], [2., 0.], [0., 2.], [1., 1.], [1., 1.]])
    m = SimpleNamespace(rows=torch.tensor([4, 5]), regions=torch.tensor([2, 3]),
                        links=torch.tensor([[1, 0, 0, 1], [4, 4, 5, 5]]),
                        link_features=torch.tensor([[0.], [1.], [1.], [1.]]),
                        link_counts=torch.tensor([0, 0, 0, 0, 2, 2]),
                        members=torch.zeros(6, 2))
    m.members[4, 1] = 1
    m.members[5] = 1
    layer = PointDescriptions(2, 4)
    residual = layer(m, labels)
    assert not residual.count_nonzero()
    residual.sum().backward()
    assert all(part.abs().sum() > 0 for part in layer.weight.grad.chunk(2, dim=1))
    with torch.no_grad():
        layer.weight.copy_(torch.eye(4))
    norm = torch.nn.functional.layer_norm(labels, (2,))
    expected = torch.stack((torch.cat([norm[0], norm[3]]), torch.zeros(4)))
    torch.testing.assert_close(layer(m, labels), expected)
    m.members, m.regions = m.members[:, :0], m.regions[:0]
    m.link_features.zero_()
    assert not layer(m, labels).count_nonzero()


def test_goal_budget_preserves_unit_weight_on_short_and_long_routes():
    from keypoint_supervision import goal_by_instruction

    ids = torch.tensor([0, 1, 1, 1, 1, 2, 2])
    values = torch.arange(7, dtype=torch.float32, requires_grad=True)
    counts = ids.bincount()
    old = goal_by_instruction(values, ids, counts, 0.)
    new = goal_by_instruction(values, ids, counts, .5)
    torch.testing.assert_close(old, torch.tensor([0., 2.5, 5.5]))
    torch.testing.assert_close(new, torch.tensor([0., 1.75, 5.25]))
    new.sum().backward()
    torch.testing.assert_close(values.grad, torch.tensor([1., .625, .125, .125, .125, .75, .25]))


def test_first_goal_rank_ignores_padding_unreachable_points_and_other_valid_choices():
    from keypoint_supervision import goal_by_instruction

    scores = torch.tensor([[4., 3., 2., -torch.inf], [5., 6., 0., 1.],
                           [-torch.inf, 1., -torch.inf, -torch.inf]], requires_grad=True)
    ids = torch.tensor([0, 0, 1])
    area = torch.tensor([[2, 1, -1], [1, -1, -1]])
    result = goal_by_instruction(torch.ones(3), ids, ids.bincount(), .5,
                                 scores=scores, destinations=area)
    assert result[0].item() == pytest.approx(.75 + .25 * torch.nn.functional.softplus(torch.tensor(1.)).item())
    assert result[1].item() == pytest.approx(.75)
    result.sum().backward()
    assert torch.isfinite(scores.grad).all()
    assert scores.grad[0, 0] > 0 > scores.grad[0, 1]
    assert not scores.grad[0, 2:].count_nonzero() and not scores.grad[1:].count_nonzero()


def test_cross_heading_pairs_change_goals_only_and_require_original_start():
    from keypoint_alignment import cross_heading_goals, decision_alignment

    a, b = _demo(0, [0, 1, 2]), _demo(1, [0, 3, 4], yaw=1)
    ds = [a, b]
    starts = {0: (1., 2., 3.), 1: (1., 2., 3.)}
    stops = {0: {1, 2}, 1: {4}}
    assert not cross_heading_goals(ds, {0: {1, 2}, 1: {2, 4}}, starts)
    assert not cross_heading_goals(ds, stops, {0: starts[0]})
    assert not cross_heading_goals(ds, stops, {0: starts[0], 1: (1., 2., 3.1)})
    pairs = cross_heading_goals(ds, stops, starts)
    assert pairs == [(0, 1)]
    base = SimpleNamespace(index=SimpleNamespace(column={i:i for i in range(5)}))
    pool = SimpleNamespace(demos={0:a, 1:b})
    y = SimpleNamespace(goal=torch.zeros(2, 5, requires_grad=True),
                        points=torch.zeros(2, 5, requires_grad=True), stop=torch.zeros(2))
    x = {"departure": torch.arange(5).expand(2, -1)}
    cost, same, distinct = decision_alignment(y, x, base, ds, pool, stops, goal_only=pairs)
    assert same == distinct == []
    cost.backward()
    assert y.points.grad is None
    assert y.goal.grad[0, 1] < 0 and y.goal.grad[0, 2] < 0 < y.goal.grad[0, 4]
    assert y.goal.grad[1, 4] < 0 < y.goal.grad[1, 2]


def test_common_goal_only_supervises_clear_fork_after_shared_arrival():
    from keypoint_alignment import shared_forks

    a, b = _demo(0, [0, 1, 2, 3, 6]), _demo(1, [0, 1, 4, 5, 6], yaw=1)
    starts, stops, demos = {0: (0,), 1: (0,)}, {0: {6}, 1: {6}}, {0:a, 1:b}
    for d in (a, b):
        d.samples.append(dict(rotation=[0, 0, 0, 1]))
    assert not shared_forks(demos, stops)
    assert shared_forks(demos, stops, raw_starts=starts) == {0: [1], 1: [1]}
    assert not shared_forks(demos, {0: {1, 6}, 1: {6}}, raw_starts=starts)
    assert not shared_forks(demos, stops, raw_starts={0: (0,), 1: (1,)})
    b.route = (0, 1, 4, 3, 6)
    assert not shared_forks(demos, stops, raw_starts=starts)


def test_forks_use_only_ambiguous_starts_and_deduplicate_paraphrases():
    from keypoint_alignment import fork_prefix, shared_forks

    ds = [_demo(0, [0, 1, 2, 3, 4, 5]), _demo(1, [0, 1, 2, 3, 6]),
          _demo(2, [0, 1, 2, 3, 6]), _demo(3, [0, 1, 2, 3]), _demo(4, [0, 7]),
          _demo(5, [0, 1, 8]), _demo(6, [0, 1, 9], yaw=1)]
    stops = {0: {5}, 1: {6}, 2: {6}, 3: {3}, 4: {7}, 5: {3, 5, 6, 7}, 6: {9}}
    for d in ds:
        d.samples.extend(dict(t=i, rotation=d.samples[0]["initial_rotation"])
                         for i in range(1, len(d.route)))
    assert shared_forks({d.eid: d for d in ds}, stops) == {0: [3], 1: [3], 2: [3]}
    for d in ds[:2]:
        d.events = [(None, u) for u in d.route]
        d.samples = [dict(t=t, node=u) for t, u in enumerate(d.route)]
        d.end = [2, 3, 4, 4, 5]
        d.words = torch.ones(2, 8)
        prefix = fork_prefix(d, 3)
        assert [s["t"] for s in prefix.samples] == [0, 2, 3]
        assert prefix.events == [(None, u) for u in range(4)]
        with pytest.raises(ValueError):
            fork_prefix(d, len(d.route)-1)


def test_distinct_headings_share_only_clear_forks_after_actual_arrival():
    from keypoint_alignment import fork_prefix, matches, shared_forks

    a, b = _demo(0, [0, 1, 2, 3]), _demo(1, [0, 1, 4, 5], yaw=1)
    demos, stops = {0:a, 1:b}, {0:{3}, 1:{5}}
    for d in (a, b):
        d.samples.append(dict(t=1, rotation=[0, 0, 0, 1]))
        d.words, d.end = torch.ones(1, 8), [3, 3, 3]
        d.events = [(d.eid, u) for u in d.route]
    assert matches([a, b], stops) == ([], [])
    assert shared_forks(demos, stops) == {0:[1], 1:[1]}
    for d in (a, b):
        prefix = fork_prefix(d, 1)
        assert prefix.events == [(d.eid, 0), (d.eid, 1)]
        assert prefix.samples[0]["initial_rotation"] == [0, d.eid, 0, 1]
    assert shared_forks(demos, {0:{1, 3}, 1:{5}}) == {}
    b.route = (0, 1, 4, 2, 5)
    assert shared_forks(demos, stops) == {}
    b.route = (0, 1, 4, 5)
    b.samples[1]["rotation"] = [0, 1, 0, 1]
    assert shared_forks(demos, stops) == {}


def test_shared_fork_supervises_only_final_decision_and_equivalent_exits():
    from keypoint_alignment import fork_loss

    a, b = _demo(0, [1, 3, 5, 7]), _demo(1, [1, 3, 9])
    for d in (a, b):
        d.samples.append(dict(t=1))
    base = SimpleNamespace(index=SimpleNamespace(column={1:0, 3:1, 5:2, 7:3, 9:4}),
                           rows=torch.tensor([1, 3, 5, 7, 9]))
    x = dict(episode_sizes=[2, 2], departure=torch.tensor([[0, 1, 2, 2, 4]]*4))
    goal = torch.zeros(4, 5, requires_grad=True)
    move = torch.zeros(4, 5, requires_grad=True)
    y = SimpleNamespace(goal=goal, points=move)
    area, edge = fork_loss(y, x, [a, b], base, {0:a, 1:b}, {0:{5, 7}, 1:{9}})
    torch.testing.assert_close(area.exp(), torch.tensor([2.5, 5.]))
    torch.testing.assert_close(edge, area)
    (area + edge).sum().backward()
    for grad in (goal.grad, move.grad):
        assert grad[::2].count_nonzero() == 0
        assert (grad[1, 2:4] < 0).all() and grad[1, 4] > 0
        assert (grad[3, 2:4] > 0).all() and grad[3, 4] < 0


def test_destination_evidence_groups_physical_exits_without_pruning():
    from keypoint_policy import DestinationEvidence

    mod = DestinationEvidence(4, 2)
    keys = torch.randn(1, 5, 4)
    prob = torch.tensor([[.1, .2, .4, .3, 0.]], requires_grad=True)
    branches = torch.tensor([[0, 1, 1, 3, 0]])
    assert torch.equal(mod(keys, prob, branches), keys)
    with torch.no_grad():
        mod.project.weight[0, 0] = mod.project.weight[1, 3] = 1.
    residual = mod(keys, prob, branches) - keys
    torch.testing.assert_close(residual[:, :, 0], prob)
    torch.testing.assert_close(residual[:, :, 1], torch.tensor([[.1, .6, .6, .3, .1]]))
    residual[0, 1, 1].backward()
    torch.testing.assert_close(prob.grad, torch.tensor([[0., 1., 1., 0., 0.]]))


def test_success_set_credits_only_mapped_reachable_nodes():
    from keypoint_supervision import destination_loss

    logits = torch.tensor([[0., 1., -torch.inf, 2.]], requires_grad=True)
    value = destination_loss(logits, torch.tensor([[1, 2, 3, -1]]))
    torch.testing.assert_close(value, -logits.softmax(1)[:, 1:].sum(1).log())
    value.backward()
    assert torch.isfinite(logits.grad).all() and logits.grad[0, 2] == 0
    assert logits.grad[0, 0] > 0 and logits.grad[0, 1] < 0 and logits.grad[0, 3] < 0


def test_matching_preserves_full_pass_and_excludes_ambiguous_destinations():
    from keypoint_alignment import match_batches, matches

    ds = [_demo(0, [0, 1, 2]), _demo(1, [0, 1, 2]), _demo(2, [0, 3, 4]),
          _demo(3, [0, 1, 5]), _demo(4, [0, 3, 4], yaw=1), _demo(5, [0, 3, 4], "b")]
    stops = {0: {2, 5}, 1: {2, 5}, 2: {4}, 3: {4, 5}, 4: {4}, 5: {4}}
    assert matches(ds, stops) == ([(0, 1)], [(0, 2), (1, 2)])
    pool = SimpleNamespace(demos={d.eid: d for d in ds})
    plan = [("r2r", ([0, 1, 2], [[3, 4]])), ("r2r", ([5], [[0, 1]])),
            ("r2r", ([3, 4], [[2, 5]]))]
    actual = match_batches(pool, plan, 173)
    assert actual == match_batches(pool, plan, 173)
    assert sorted(i for _, (ids, _) in actual for i in ids) == list(range(6))
    for (name, (ids, text)), (source, (old, groups)) in zip(actual, plan, strict=True):
        assert name == source and len(ids) == len(old) and text == groups
        assert {ds[i].scene for i in ids} == {ds[i].scene for i in old}
    with pytest.raises(ValueError, match="Mixed"):
        match_batches(pool, [("rxr", plan[0][1])], 173)


def test_decision_alignment_ignores_distance_but_separates_wrong_goal_and_branch():
    from keypoint_alignment import decision_alignment

    ds = [_demo(0, [0, 1, 2]), _demo(1, [0, 1, 2]), _demo(2, [0, 3, 4])]
    stops = {0: {2}, 1: {2}, 2: {4}}
    x = dict(departure=torch.tensor([[0, 1, 1, 3, 3]]*3))
    base = SimpleNamespace(index=SimpleNamespace(column=dict(enumerate(range(5)))))
    pool = SimpleNamespace(demos={d.eid:d for d in ds})
    move = torch.tensor([[-torch.inf, 2., 0., 1., 0.], [-torch.inf, 0., 2., 1., 0.],
                         [-torch.inf, 3., 0., 0., 0.]], requires_grad=True)
    goal = torch.zeros(3, 5, requires_grad=True)
    y = SimpleNamespace(goal=goal, points=move, stop=torch.zeros(3))
    cost, pos, neg = decision_alignment(y, x, base, ds[:2], pool, stops)
    assert cost.item() == pytest.approx(0., abs=1.e-6)
    assert pos == [(0, 1)] and neg == []
    cost, _, neg = decision_alignment(y, x, base, ds, pool, stops)
    assert neg == [(0, 2), (1, 2)]
    cost.backward()
    assert torch.isfinite(move.grad).all() and torch.isfinite(goal.grad).all()
    assert move.grad[2, 3] < 0 < move.grad[2, 1]
    assert goal.grad[2, 4] < 0 < goal.grad[2, 2]


def test_recovery_uses_real_deviation_and_teaches_only_stop_inside_success_region():
    from keypoint_paths import PointIndex
    from keypoint_feedback import recovery_labels

    links = {i: {} for i in range(5)}
    for a,b in [(0,1), (1,2), (2,3), (1,4), (4,2)]:
        links[a][b] = links[b][a] = SimpleNamespace(length=1.)
    graph = SimpleNamespace(links=links)
    index = PointIndex(graph)
    lane = SimpleNamespace(d=_demo(1, [0,1,2,3]), events=[(0,u) for u in (0,1,4,2)],
                           rows=[dict(t=t, node=u) for t,u in ((0,0),(2,4),(3,2))])
    labels = recovery_labels(lane, graph, index, {2,3})
    assert labels[0][0] == index.column[1]
    assert labels[1][0] in (index.column[1], index.column[2])
    assert labels[2] == []
    lane.rows[-1]["node"] = 1
    with pytest.raises(ValueError, match="recovery state"):
        recovery_labels(lane, graph, index, {2,3})


def test_recovery_does_not_reward_stopping_on_a_demonstrated_pass_through():
    from keypoint_feedback import recovery_labels
    from keypoint_supervision import final_approach

    d = _demo(1, [0, 1, 2, 1, 3])
    valid = {1, 3}
    assert final_approach(d.route, valid) == 3
    assert final_approach((1, 3), valid) == 0
    with pytest.raises(ValueError, match="acceptable stop"):
        final_approach(d.route, {1})
    lane = SimpleNamespace(d=d, events=[(0, u) for u in d.route],
                           rows=[dict(t=t, node=1) for t in (1, 3)])
    assert recovery_labels(lane, None, None, valid) == [None, []]


@pytest.mark.parametrize("size", [2, 4, 8])
def test_group_feedback_matches_all_pair_objectives_and_gradients(size):
    import itertools
    from keypoint_feedback import advantages

    patterns = list(itertools.product((False, True), repeat=size))
    rewards = torch.tensor(patterns, dtype=torch.double)
    flat = [win for group in patterns for win in group]
    credit = torch.tensor(advantages(flat, size), dtype=torch.double).reshape_as(rewards)
    torch.testing.assert_close(credit.sum(1), torch.zeros_like(rewards[:, 0]))
    assert not credit[[0, -1]].any()
    logp = torch.linspace(-6., 0., rewards.numel(), dtype=torch.double).reshape_as(rewards)
    logp.requires_grad_()
    grouped = -(logp * credit).mean(1)
    pairs = torch.stack([
        -(logp[:, i] - logp[:, j]) * (rewards[:, i] - rewards[:, j]) / 2
        for i, j in itertools.combinations(range(size), 2)
    ]).mean(0)
    torch.testing.assert_close(grouped, pairs)
    torch.testing.assert_close(torch.autograd.grad(grouped.sum(), logp)[0],
                               torch.autograd.grad(pairs.sum(), logp)[0])


def test_rollout_credit_stays_with_its_instruction_and_requires_a_stop():
    from keypoint_feedback import advantages, group_outcomes

    def lane(eid, node, status="STOP"):
        return SimpleNamespace(d=SimpleNamespace(eid=eid), state=SimpleNamespace(node=node),
                               run={"status": status})

    ids = ["a", "b", "c", "d"]
    stops = {eid: {n} for n, eid in enumerate(ids)}
    lanes = ([lane("a", 0)] * 4 + [lane("b", 0)] * 4
             + [lane("c", 2)] * 3 + [lane("c", 2, "MOVE_LIMIT")]
             + [lane("d", 3), lane("d", 4)] * 2)
    wins, credit, counts = group_outcomes(lanes, ids, stops, 4)
    assert wins == [True] * 4 + [False] * 4 + [True] * 3 + [False] + [True, False] * 2
    assert credit == pytest.approx([0.] * 8 + [1/3] * 3 + [-1.] + [2/3, -2/3] * 2)
    assert counts == dict(groups=4, all_won=1, all_failed=1, discordant=2,
                          first_pair_discordant=1)
    for bad in (lanes[:-1], lanes[::-1]):
        with pytest.raises(ValueError):
            group_outcomes(bad, ids, stops, 4)
    with pytest.raises(ValueError):
        group_outcomes(lanes[:4] * 2, ["a", "a"], stops, 4)
    for values, size in (([], 2), ([False], 1), ([True] * 3, 2)):
        with pytest.raises(ValueError):
            advantages(values, size)


def test_pair_credit_only_for_mixed_outcomes_and_rejects_stale_logp():
    from keypoint_feedback import advantages, log_policy, paired_loss

    assert advantages([True, True, False, False, False, True]) == [0, 0, 0, 0, -1, 1]
    with pytest.raises(ValueError, match="Incomplete"):
        advantages([True])
    stop = torch.zeros(4, requires_grad=True)
    points = torch.zeros(4, 3, requires_grad=True)
    y = SimpleNamespace(stop=stop, points=points)
    actions = [-1, 0, 2, -1]
    old = log_policy(stop, points, torch.tensor(actions)).detach().tolist()
    args = ([1., -1., 0., 0.], [None, None, [], [0,1]], [0.,0.,1.,1.])
    pg, recovery, error = paired_loss(y, actions, old, *args)
    assert error == 0
    (pg+recovery).backward()
    assert stop.grad[0] < 0 and stop.grad[1] < 0 and stop.grad[2] < 0 < stop.grad[3]
    assert not points.grad[2].any() and points.grad[3,0] < 0 < points.grad[3,2]
    with pytest.raises(ValueError, match="replay"):
        paired_loss(y, actions, [0.]*4, *args)

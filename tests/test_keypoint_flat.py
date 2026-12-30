"""Checks for full instance attention and counterfactual executor branches."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import keypoint_policy as policy
from cognitive_vln.map_policy.candidates import RouteState
from cognitive_vln.map_policy.dataset import Segment
from keypoint_diffusion import NodeDiffusion, corrupt, executable, read_routes, route_labels
from keypoint_layers import FlatGraph, relations
from keypoint_model import KeypointMap, KeypointMaps
from keypoint_paths import PointIndex, shortest_path
from keypoint_policy import KeypointPolicy, PlanMemory, marginals, relative, score_pairs
from keypoint_search import search
from keypoint_supervision import inputs, pose
from keypoint_tree import ancestry, device_roads, roads


@pytest.fixture
def case():
    torch.manual_seed(12)
    xyz = np.array([[0,0,0], [1,0,0], [1,0,-1], [2,0,0], [3,0,0], [7,0,0],
                    [1,0,1], [1,0,2]], np.float32)
    edges = [(0,1), (1,2), (1,3), (3,4), (2,1), (1,0), (4,3), (3,1), (4,2)]
    graph = SimpleNamespace(links={i:{} for i in range(6)}, xyz=xyz)
    for a,b in edges:
        path = [xyz[a], xyz[b]]
        if (a,b) == (1,3):
            path.insert(1, xyz[3] + [0,0,1])
        graph.links[a][b] = SimpleNamespace(path=path, length=float(np.linalg.norm(xyz[a]-xyz[b])))
    graph.edge = lambda a,b: graph.links[a][b]
    idx = PointIndex(graph)
    links = torch.tensor(edges+[(6,2)]).T
    membership = torch.ones(8,1)
    membership[7] = 0
    features = torch.zeros(len(edges)+1,7)
    features[-1,-1] = 1
    m = KeypointMap(scene="test", ids=list(range(8)), local=None, native=None,
                    xyz=torch.tensor(xyz), kind=torch.tensor([0]*6+[1,2]), valid=torch.ones(8,dtype=torch.bool),
                    regions=torch.tensor([7]), descriptions=torch.randn(8,768), flags=torch.zeros(8,2),
                    links=links, link_features=features, link_counts=torch.bincount(links[1],minlength=8),
                    members=membership, index=idx, rows=torch.arange(6), approach=torch.zeros(8,dtype=torch.bool),
                    passages=torch.empty((2,0), dtype=torch.long))
    config = dict(model=dict(hidden_dim=32, attention_heads=4, dropout=0., text_dim=768,
                             language_ffn_dim=64, interaction_rounds=2),
                  history=dict(num_layers=2), policy=dict(edge_budget=117),
                  training=dict(initial_goal_share=.5, compare_routes=True),
                  map_architecture=dict(layers=3))
    net = KeypointPolicy(config)
    maps = KeypointMaps.__new__(KeypointMaps)
    torch.nn.Module.__init__(maps)
    maps.model = FlatGraph(config)
    maps.allowed, maps.unseen, maps.memories, maps.device = {"test"}, set(), {"test":m}, m.xyz.device
    return net,maps,m


@pytest.mark.parametrize("align", [False, True])
def test_four_way_ordered_features_keep_physical_directions_and_gradients(case, align):
    from train_route_world import bind
    from keypoint_ordered import OrderedPolicy
    from keypoint_world import AlongRoute
    from keypoint_yaw import check_view, pose_view

    _, maps, m = case
    m.link_features[:, :3] = m.xyz[m.links[1]] - m.xyz[m.links[0]]
    cfg = dict(model=dict(hidden_dim=32, attention_heads=4, dropout=0., text_dim=768,
                          language_ffn_dim=64, interaction_rounds=2),
               policy=dict(edge_budget=7), navigation=dict(success_m=3.))
    net = OrderedPolicy(cfg)
    net.map_encoder = maps.model
    if align:
        bind(SimpleNamespace(maps=maps), SimpleNamespace(module=net))
    net.navigation.refine = AlongRoute(cfg, "B")
    net.eval()
    here = torch.tensor([0, 1])
    depth = torch.tensor([[0, 1, 2, 2, 3, 255], [1, 0, 1, 1, 2, 255]])
    words = torch.randn(2, 5, 768)
    rotation = torch.eye(3).repeat(2, 1, 1)
    mask = torch.ones(2, 5).bool()
    prefix, count = torch.tensor([[1, 2], [3, 4]]), torch.tensor([2, 2])

    def read(turn, heading):
        memory = net.encode(maps(m, turns=turn)).memory
        assert memory.index is m.index and memory.rows is m.rows
        assert (memory.axes is not None) == align
        inputs = here, depth.float(), depth, words, mask, pose_view(rotation, heading)
        if turn == heading:
            check_view(m, memory, here, rotation, inputs[-1], turn)
        state = net.read_departure(memory, inputs)
        task, left, node = net.progress(state, torch.arange(2), prefix, count)
        return memory.native, memory.local, state.task, state.nodes, task, left, node

    views = []
    def capture(module, inputs, outputs):
        outputs[1].retain_grad()
        views.append(outputs[1])
    hook = maps.model.register_forward_hook(capture)
    ref = read(0, 0)
    hook.remove()
    ref[4].square().sum().backward()
    assert len(views) == 4 and all(t.grad.norm() > 0 for t in views)
    assert all(torch.equal(t.grad, views[0].grad) for t in views)
    assert net.reader.pose[0].weight.grad.norm() > 0
    with torch.no_grad():
        for k in (1, 2, 3):
            for actual, expected in zip(read(k, k), ref, strict=True):
                torch.testing.assert_close(actual, expected)
        # A real turn without moving the map must still change the observation.
        assert not torch.allclose(read(0, 1)[3], ref[3])
    net.train()
    net.encode(maps(m, turns=1))
    cached = net.map_encoder._structure[m.scene][0]
    assert cached.native is None and cached.local is None
    if align:
        # Replaying an archived policy must restore its original map coordinates.
        bind(SimpleNamespace(maps=maps), SimpleNamespace(module=SimpleNamespace(map_encoder=maps.model)))
        assert maps(m).axes is None


@pytest.mark.parametrize("degrees", [37, 90, 143, -77])
def test_building_axes_preserve_graph_and_body_coordinates(case, degrees):
    from keypoint_yaw import align_building, body_in_map, principal_axes

    _, _, m = case
    theta = torch.deg2rad(torch.tensor(float(degrees), dtype=torch.float64))
    c, s = theta.cos(), theta.sin()
    q = torch.tensor([[c, 0., -s], [0., 1., 0.], [s, 0., c]], dtype=torch.float64)
    xyz = m.xyz.double()
    links = m.link_features.double()
    links[:, :3] = xyz[m.links[1]] - xyz[m.links[0]]
    raw = replace(m, xyz=xyz, link_features=links)
    spun = replace(raw, xyz=xyz @ q,
                   link_features=torch.cat((links[:, :3] @ q, links[:, 3:]), -1))
    a, basis = align_building(raw)
    b, rotated = align_building(spun)
    assert a.index is b.index is m.index and b.rows is m.rows
    assert a.native is None and b.local is None
    assert torch.equal(a.link_features[:, 3:], b.link_features[:, 3:])
    torch.testing.assert_close(basis.det(), basis.new_tensor(1.))
    torch.testing.assert_close(a.xyz, b.xyz)
    torch.testing.assert_close(a.link_features[:, :3], b.link_features[:, :3])
    heading = torch.eye(3, dtype=torch.float64)
    r0 = body_in_map(replace(a, axes=basis), heading)
    r1 = body_in_map(replace(b, axes=rotated), q.T @ heading)
    assert r0.dtype == r1.dtype == a.xyz.dtype
    torch.testing.assert_close(r0, r1)
    torch.testing.assert_close((a.xyz - a.xyz[0]) @ r0, (b.xyz - b.xyz[0]) @ r1)
    expected = xyz - xyz[0]
    torch.testing.assert_close((b.xyz - b.xyz[0]).double() @ rotated.T @ q.T, expected,
                               atol=1e-6, rtol=1e-6)
    # Square room with repeated eigenvalues. Its anchor must rotate with the sites.
    square = xyz.new_tensor([[1,0,0], [0,0,1], [-1,0,0], [0,0,-1]])
    centered = square @ principal_axes(square)
    other = square @ q @ principal_axes(square @ q)
    torch.testing.assert_close(centered, other, atol=1e-9, rtol=0)
    # The first site is perpendicular to the long axis. Use a site that
    # actually distinguishes its two ends, even after a half-turn.
    hall = xyz.new_tensor([[0,0,1], [-8,0,0], [8,0,0], [0,0,-1]])
    canonical = hall @ principal_axes(hall)
    assert canonical[1, 0] > 0
    torch.testing.assert_close(hall @ q @ principal_axes(hall @ q), canonical, atol=1e-9, rtol=0)


def test_world_rotation_preserves_robot_and_landmark_frames(case):
    from keypoint_world import trace
    from keypoint_yaw import check_view, map_view, pose_view

    _, maps, m = case
    m.link_features[:, :3] = m.xyz[m.links[1]] - m.xyz[m.links[0]]
    before = m.link_features.clone()
    xyz = m.xyz.clone()
    here = torch.tensor([0, 1])
    rotation = torch.linalg.qr(torch.randn(2, 3, 3)).Q
    draft = torch.tensor([[1, 2], [3, 4]])
    active = torch.ones_like(draft, dtype=torch.bool)
    reference = trace(m, here, rotation, draft, active)
    for k in range(4):
        view = maps(m, turns=k)
        pose = pose_view(rotation, k)
        assert check_view(m, view, here, rotation, pose, k)["turns"] == k
        facts = trace(view, here, pose, draft, active)
        for key in ("motion", "landmarks", "offsets", "seen"):
            torch.testing.assert_close(getattr(facts, key), getattr(reference, key))
        assert view.index is m.index and view.links is m.links
        assert view.descriptions is m.descriptions
        view.local[:, 0].sum().backward()
        assert maps.model.geometry.weight.grad.abs().sum() > 0
        maps.zero_grad(set_to_none=True)
    assert torch.equal(m.xyz, xyz) and torch.equal(m.link_features, before)
    with pytest.raises(ValueError, match="Inconsistent"):
        check_view(m, map_view(m, 2), here, rotation, rotation, 2)
    with pytest.raises(ValueError, match="Unverified"):
        maps(map_view(m, 1), turns=1)


def test_stop_average_preserves_legal_mask_and_mixes_probabilities():
    from keypoint_yaw import average_stops

    legal = torch.tensor([[True, False, True, False]])
    z = torch.tensor([[3., 900., -2., -torch.inf]])
    q = torch.tensor([[-9., 200., 0., -torch.inf]])
    votes = [z, q, z, z]
    result = average_stops(votes, legal)
    assert torch.equal(result.isfinite(), legal)
    expected = (3 * z[legal].softmax(0) + q[legal].softmax(0)) / 4
    torch.testing.assert_close(result.softmax(-1)[legal], expected)
    torch.testing.assert_close(average_stops(votes[::-1], legal), result)
    with pytest.raises(ValueError):
        average_stops(votes[:3], legal)


def test_four_view_inference_is_invariant_and_preserves_diffusion_inputs(case):
    from keypoint_yaw import pose_view
    from train_route_world import DeparturePolicy

    _, maps, m = case
    cfg = dict(model=dict(hidden_dim=32, attention_heads=4, dropout=0., text_dim=768,
                          language_ffn_dim=64, interaction_rounds=2),
               policy=dict(edge_budget=117), navigation=dict(success_m=3.))
    net = DeparturePolicy(cfg)
    net.map_encoder = maps.model
    net.tail = torch.nn.Identity()
    net.average_frames = True
    net.eval()
    words = torch.randn(2, 4, 768)
    here = torch.tensor([0, 1])
    rotation = torch.eye(3).repeat(2, 1, 1)
    distance = torch.tensor([[0., 1., 2., 2., 3., torch.inf], [1., 0., 1., 1., 2., torch.inf]])
    frozen = (here, distance, distance.long(), None, torch.ones(2, 4).bool())
    def read(enc, k):
        return net(enc, [], frozen=(*frozen, pose_view(rotation, k)), words=words)
    with torch.inference_mode():
        enc = net.encode(maps(m))
        net.verify_parent = True
        base = read(enc, 0)
        assert not hasattr(enc, "orientations")
        net.verify_parent = False
        first = read(enc, 0)
        cached = enc.orientations
        assert len(cached) == 3
        read(enc, 0)
        assert enc.orientations is cached
        assert not torch.equal(base.destination, first.destination)
        for key in ("keys", "task", "stop", "rotation"):
            assert torch.equal(getattr(first, key), getattr(base, key))
        for k in (1, 2, 3):
            rotated = read(net.encode(maps(m, turns=k)), k)
            torch.testing.assert_close(first.destination, rotated.destination)
    # Online training runs in eval mode with gradients. It uses only one view.
    fresh = net.encode(maps(m, turns=1))
    state = read(fresh, 1)
    assert not hasattr(fresh, "orientations")
    state.destination[:, 0].sum().backward()
    assert net.map_encoder.geometry.weight.grad.abs().sum() > 0


def test_gemini_replay_applies_map_and_policy_gradients_once(monkeypatch):
    import keypoint_plan_train as trainer

    eid = "gemini/test/1"
    base = SimpleNamespace(scene="test")
    pool = SimpleNamespace(demos={eid: SimpleNamespace(scene=base.scene)})
    net = torch.nn.Linear(1, 1, bias=False)
    maps = torch.nn.Linear(1, 1, bias=False)
    net.budget = 117
    maps.memories, maps.allowed = {base.scene: base}, {base.scene}
    opt = torch.optim.SGD([net.weight, maps.weight], lr=.25)
    before = [layer.weight.detach().clone() for layer in (net, maps)]
    monkeypatch.setattr(trainer, "departures", lambda *args: (None,) * 4)

    def run(scene, *args):
        assert scene is base and net.weight.grad is None and maps.weight.grad is None
        net.weight.grad = torch.full_like(net.weight, .25)
        maps.weight.grad = torch.full_like(maps.weight, .5)
        metrics = torch.zeros(trainer.METRICS.index("text"))
        metrics[0] = 2.
        return metrics

    stats, _ = trainer.update(net, maps, pool, ([eid], []), opt, False,
                              stops={}, replay=SimpleNamespace(run=run))
    assert stats["loss"] == 2. and stats["text"] == 0.
    torch.testing.assert_close(net.weight, before[0] - .25 * .25)
    torch.testing.assert_close(maps.weight, before[1] - .25 * .5)


def test_cached_map_inputs_follow_edits_and_leave_learning_live(case):
    _, maps, m = case
    graph = maps.model
    initial = graph.structure(m)
    assert initial is graph.structure(m)
    expected_keys = set(graph.state_dict())
    opt = torch.optim.SGD(graph.parameters(), lr=0.01)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        encoded = maps(m)
        with torch.no_grad():
            reference = graph.eval()(m)
            assert graph.structure(m) is not initial
            graph.train()
        torch.testing.assert_close((encoded.native, encoded.local), reference)
        encoded.local[:, 0].sum().backward()
        assert graph.geometry.weight.grad.abs().max() > 0
        assert graph.edge[0].weight.grad.abs().max() > 0
        opt.step()
        assert graph.structure(m) is initial
    assert set(graph.state_dict()) == expected_keys
    m.xyz[1, 2].add_(1)
    edited = graph.structure(m)
    assert edited is not initial
    torch.testing.assert_close(edited, graph.raw_structure(m))
    other = replace(m, links=m.links.flip(0))
    assert graph.structure(other) is not edited
    torch.testing.assert_close(graph.structure(other), graph.raw_structure(other))
    with torch.inference_mode():
        assert graph.structure(other) is not graph._structure[m.scene][2]
    m.xyz.requires_grad_()
    assert graph.structure(m)[0].requires_grad


def test_layout_shared_across_views_excludes_coordinates_and_follows_edits(case):
    from keypoint_yaw import map_view
    _, maps, m = case
    graph = maps.model.train()
    layout = graph.layout(m)
    for k in range(4):
        view = map_view(m, k)
        assert graph.layout(view) is layout
        torch.testing.assert_close(graph.structure(view), graph.raw_structure(view))
    m.members[2, 0] = 0.
    assert graph.layout(m) is not layout
    torch.testing.assert_close(graph.structure(m), graph.raw_structure(m))
    other = replace(m, links=m.links.flip(0))
    assert graph.layout(m) is not graph.layout(other)


def segment(m, seq, choices, words=None):
    state = RouteState(m.index.graph, seq[0], [0.,0.,0.,1.])
    samples,events = [],[]
    for t,node in enumerate(seq):
        if t:
            state.advance(node)
        events.append(state.event)
        if t in choices:
            samples.append(pose(t,seq[0],state.initial_rotation,node,m.xyz[node].tolist(),state.rotation))
    if words is None:
        words = torch.randn(5,768)
    return Segment("test","ep",words,events,samples)


def test_ancestry_matches_executor_without_leaking_siblings(case):
    net, maps, m = case
    x = inputs([segment(m,[0,1,3,4],[0,1,3])], m)
    tree = x["tree"]
    mask = ancestry(tree, x["predecessor"],117)
    for i,start in enumerate([0,1,4]):
        t = tree["valid"].size(1)
        for col in range(5):
            expected = [] if start == col else shortest_path(m.index.graph,start,col)[0]
            assert int(tree["depth"][i,col]) == len(expected)
            assert set(mask[i,t+col,t:].nonzero().flatten().tolist()) == set(expected)
            assert torch.equal(mask[i,t+col,:t],tree["valid"][i])
        assert not mask[i,:t,t:].any()
    assert mask[0,t+2,t+1] and not mask[0,t+2,t+3]
    assert not mask[0,t+2,t+5]


def test_heading_follows_last_segment_of_bend(case):
    _,_,m = case
    x = inputs([segment(m,[0,1,3],[0,2])], m)
    t = x["tree"]["valid"].size(1)
    torch.testing.assert_close(x["tree"]["heading"][0,t+3], -x["rotation"][1,(0,2),2])
    side = relative(torch.tensor([[1.,0.],[1.,0.]]),torch.tensor([[0.,-1.],[0.,1.]]))
    torch.testing.assert_close(side, torch.tensor([[0.,1.],[0.,-1.]]))


def test_previews_and_actual_events_use_identical_history_and_order(case):
    net,maps,m=case
    net.eval()
    mem=maps(m)
    s=segment(m,[0,1,3,4],[0,3])
    x=inputs([s],m)
    h,_,_=net.history(mem,x["tree"],x["predecessor"],x["initial_rotation"],x["visits"])
    t=x["tree"]["valid"].size(1)
    for i,node in enumerate((1,3,4),1):
        torch.testing.assert_close(h[0,t+node],h[1,i],atol=2e-6,rtol=1e-5)
    # The context at the real start never depends on the demonstrated suffix.
    x2=inputs([segment(m,[0,1,2],[0,2],s.words)],m)
    a,b=(net(net.encode(mem),z) for z in (x,x2))
    for field in ("goal","points","stop"):
        torch.testing.assert_close(getattr(a,field)[0],getattr(b,field)[0],atol=1e-5,rtol=1e-5)


def test_full_segment_matches_live_compaction_and_gradients(case):
    net,maps,m=case
    net.eval()
    a=segment(m,[0,1,3,4,2],[0,2,4])
    b=segment(m,[2,1,0],[0,2])
    mem=net.encode(maps(m))
    packed=net(mem,inputs([a,b],m))
    previous=None
    for ids,starts in [([0,3],[0,0]),([1,4],[2,2]),([2],[4])]:
        segs=[segment(m,[u for _,u in s.events[:t+1]],[t],s.words)
              for t,s in zip(starts,[a,b])]
        now=net(mem,inputs(segs,m),memory=previous)
        for field in ("goal","points","stop"):
            torch.testing.assert_close(getattr(now,field),getattr(packed,field)[ids],atol=1e-5,rtol=1e-5)
        previous=now.memory.select([0] if ids==[1,4] else list(range(len(ids))))
    packed.points[2,1].backward()
    for module in (net.navigation.gate,net.navigation.path,net.navigation.query,
                   net.history,net.reader.rounds,maps.model.text,maps.model.layers):
        assert any(p.grad is not None and p.grad.norm() > 0 for p in module.parameters())


def test_marginals_and_pair_loss_match_dense_enumeration(case):
    net,maps,m=case
    x=inputs([segment(m,[0,1,2],[0,1,2])],m)
    y=net(net.encode(maps(m)),x)
    log_distance,hops,_=device_roads(m.index,m.rows.device)
    raw = torch.from_numpy(roads(m.index)[0])
    torch.testing.assert_close(log_distance, raw.masked_fill(~raw.isfinite(), 0).log1p())
    assert raw[0,5].isinf()  # The cached feature must not mutate reachability.
    z=score_pairs(y.route_key,y.goal_query,y.distance_weight,log_distance,hops,y.remaining)
    z=z+y.prior[:,None]
    torch.testing.assert_close(y.goal[:,:5], z.logsumexp(1)[:,:5])
    torch.testing.assert_close(y.points[y.remaining>=0],z.logsumexp(2)[y.remaining>=0])
    assert y.points[:,5].isneginf().all() and y.goal[:,5].isneginf().all()
    w=torch.tensor([[1,2,-1],[2,-1,-1]])
    g=torch.tensor([4,4])
    lp = y.pair_logp(torch.arange(2),w,g)
    full = z.flatten(1).log_softmax(1).view_as(z)
    original = torch.stack([full[0,1,4], full[0,2,4], full[1,2,4]])
    torch.testing.assert_close(lp[w>=0],original)
    params = (y.route_key,y.goal_query,y.distance_weight)
    for v,t in zip(torch.autograd.grad(lp[w>=0].sum(),params,retain_graph=True),
                   torch.autograd.grad(original.sum(),params),strict=True):
        torch.testing.assert_close(v,t,atol=2e-5,rtol=1e-5)


@pytest.mark.parametrize("tile,checkpointed", [(1, False), (2, True), (4, False), (99, False)])
def test_score_tiles_preserve_causal_marginals_and_all_gradients(monkeypatch, tile, checkpointed):
    # Include both mid-trajectory cuts and a fresh command in a continued tile.
    torch.manual_seed(327)
    sizes = [3, 1, 5, 2]
    count, n = sum(sizes), 6
    monkeypatch.setattr(policy, "SCORE_PAIRS", tile*n*n)
    monkeypatch.setattr(policy, "RETAIN_SCORES", 0 if checkpointed else count*n*n)
    key, query, scale, gate = params = [
        torch.randn(*shape, requires_grad=True)
        for shape in [(count, n, 4), (count, n, 4), (count, n), (count, 1)]]
    distance = torch.rand(n, n)
    hops = torch.randint(0, 4, (n, n), dtype=torch.uint8).fill_diagonal_(0)
    remaining = torch.randint(0, 5, (count, n))
    remaining[:, 0] = -1
    remaining[-1] = -1
    logits = (key @ query.transpose(1, 2) + scale[..., None] * distance)
    logits = logits.masked_fill(~(hops <= remaining[..., None]), -1.e30)
    goals, priors = [], []
    for episode in logits.split(sizes):
        for j, step in enumerate(episode):
            prior = torch.zeros(n) if j == 0 else (
                gate[len(goals)].sigmoid() * (goals[-1].softmax(0) * n).log1p())
            goals.append(step.logsumexp(0) + prior)
            priors.append(prior)
    prior = torch.stack(priors)
    points = (logits + prior[:, None]).logsumexp(2).masked_fill(remaining < 0, -torch.inf)
    expected = points, torch.stack(goals), prior
    calls = []
    score = policy.score_pairs

    def record(k, *args):
        calls.append(len(k))
        return score(k, *args)

    monkeypatch.setattr(policy, "score_pairs", record)
    actual = marginals(key, query, scale, distance, hops, remaining, gate, sizes, None)
    assert sum(calls) == count and max(calls) <= tile
    torch.testing.assert_close(actual, expected)

    def gradient(outputs):
        p, g, prior = outputs
        return torch.autograd.grad(p[remaining >= 0].sum() + g[:, 1].sum() + prior[:, 2].sum(), params)

    torch.testing.assert_close(gradient(actual), gradient(expected), atol=2.e-5, rtol=1.e-5)


def test_score_tiles_do_not_cross_live_lanes(monkeypatch):
    monkeypatch.setattr(policy, "ROLLOUT_PAIRS", 8)
    key = torch.eye(2).expand(5, -1, -1)
    scale, distance = torch.zeros(5, 2), torch.zeros(2, 2)
    gate = torch.zeros(5, 1)
    memory = PlanMemory(torch.tensor([[.2, .8], [.7, .3], [.5, .5], [.9, .1], [.1, .9]]))
    args = key, key, scale, distance, distance, torch.ones_like(scale), gate
    points, goals, prior = marginals(*args, [1]*5, memory, rollout=True)
    expected = .5 * (2 * memory.goal).log1p()
    torch.testing.assert_close(prior, expected)
    torch.testing.assert_close(goals, key.logsumexp(1) + expected)
    torch.testing.assert_close(points, (key + expected[:, None]).logsumexp(2))
    with pytest.raises(ValueError, match="active trajectories"):
        marginals(*args, [1, 2, 2], memory)


def test_wide_training_tiles_preserve_deployment_tiling(case, monkeypatch):
    net, maps, m = case
    mem = net.encode(maps(m))
    x = inputs([segment(m, [0, 1, 3, 4], [0, 1, 3])], m)
    monkeypatch.setattr(policy, "ROLLOUT_PAIRS", len(m.rows)**2)
    widths = []
    net.history.register_forward_pre_hook(lambda _module, args: widths.append(len(args[2])))
    train = net(mem, x)
    assert widths == [3]
    net.eval()
    with torch.no_grad():
        rollout = net(mem, x)
    replay = net(mem, x)
    assert widths == [3, 1, 1, 1, 3]
    for field in ("points", "goal", "stop"):
        torch.testing.assert_close(getattr(rollout, field), getattr(replay, field))
        torch.testing.assert_close(getattr(train, field), getattr(replay, field),
                                   atol=2.e-5, rtol=1.e-5)
    replay.points[2, 0].backward()
    assert net.navigation.gate.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("limit", [0, 10_000])
def test_sampled_replay_compacts_by_time_without_detaching_the_plan(case, monkeypatch, limit):
    from keypoint_feedback import replay_sampled

    net, maps, m = case
    net.eval()
    maps.eval()
    segments = [segment(m, [0, 1, 3, 4], [0, 1, 3]), segment(m, [1], [0]),
                segment(m, [2, 1, 0], [0, 2])]
    lanes = [SimpleNamespace(d=s, rows=s.samples, events=s.events) for s in segments]
    packed = net(net.encode(maps(m)), inputs(segments, m))
    monkeypatch.setattr(policy, "RETAIN_TOKENS", limit)
    replay, order = replay_sampled(net, net.encode(maps(m)), lanes)
    assert order == [(0, 0), (1, 0), (2, 0), (0, 1), (2, 1), (0, 2)]
    for field in ("stop", "points", "goal"):
        torch.testing.assert_close(getattr(replay, field), getattr(packed, field)[[0, 3, 4, 1, 5, 2]],
                                   atol=2.e-5, rtol=1.e-5)
    params = (net.navigation.gate.weight, net.navigation.query.weight, maps.model.text[1].weight)
    actual = torch.autograd.grad(replay.points[-1, 0], params)
    expected = torch.autograd.grad(packed.points[2, 0], params)
    assert all(g.norm() > 0 for g in actual)
    torch.testing.assert_close(actual, expected, atol=2.e-5, rtol=1.e-5)


def test_grouped_sampling_and_gradient_replay_call_the_same_policy(case, monkeypatch):
    from keypoint_feedback import grouped_feedback

    net, maps, m = case
    m.index.graph.ids = m.ids
    maps.graphs = {m.scene: m.index.graph}
    demo = segment(m, [0, 1, 3, 4], [0, 1, 3])
    demo.route, demo.eid = (0, 1, 3, 4), "1"
    pool = SimpleNamespace(demos={"1": demo}, feedback_rollouts=2)
    # The first lane stops at the start, the other moves once and then stops.
    draws = iter([[0., 1.], [0.]])
    monkeypatch.setattr(torch, "rand_like", lambda x: x.new_tensor(next(draws)))
    calls = []

    def observe(module, args, output):
        calls.append((module.training, output.stop.requires_grad, output.current.tolist()))

    net.register_forward_hook(observe)
    stats = grouped_feedback(net, maps, pool, ["1"], {"1": {4}}, True)
    assert calls[:2] == calls[2:] and len(calls) == 4
    assert all(not training and grad for training, grad, _ in calls)
    assert stats["replay_error"] < 1.e-5 and stats["attempts"] == 2
    assert stats["goal_states"] == stats["correct_moves"] + stats["correct_stops"] > 0
    assert net.training and maps.training
    assert maps.model.text[1].weight.grad.norm() > 0


def test_goal_can_reverse_route_preference_under_identical_feasibility():
    key=torch.eye(2)[None]
    q=torch.tensor([[[3.,0.],[0.,2.]]])
    z=score_pairs(key,q,torch.zeros(1,2),torch.zeros(2,2),torch.zeros(2,2),torch.ones(1,2))
    assert z.argmax(1).tolist()==[[0,1]]


def test_budget_excludes_only_impossible_pairs_and_allows_direct_arrival(case):
    _,_,m=case
    dist,hops,_=device_roads(m.index,m.rows.device)
    key=torch.ones(1,6,2)
    query=torch.ones_like(key)
    z=score_pairs(key,query,torch.zeros(1,6),dist,hops,
                  torch.tensor([[-1,0,1,2,3,-1]]))
    assert (z[0,0] < -1e20).all()
    assert (z[0,1] > -1e20).nonzero().flatten().tolist()==[1]
    assert (z[0,2] > -1e20).nonzero().flatten().tolist()==[1,2]
    assert z[0,3,5] < -1e20


def test_dead_end_stops_without_nan_and_cannot_reuse_prior(case):
    net,maps,m=case
    x=inputs([segment(m,[5],[0])],m)
    y=net(net.encode(maps(m)),x,PlanMemory(torch.tensor([[.2,.2,.2,.2,.2,0.]])))
    assert not search(y)[0].nodes
    assert y.points.isneginf().all() and y.memory.goal.tolist()==[[0.,0.,0.,0.,0.,1.]]
    assert torch.isfinite(y.stop).all()


def test_graph_direct_evidence_and_no_training_on_validation(case):
    _,maps,m=case
    u,v,kind,*_=relations(m)
    assert ((u==6)&(v==2)&(kind==1)).any()
    assert ((u==6)&(v==7)&(kind==4)).any()
    assert not (m.rows==6).any()
    a=maps(m)
    words=m.descriptions.clone()
    words[6]=torch.randn_like(words[6])
    changed=replace(m,descriptions=words)
    maps.memories[m.scene]=changed
    b=maps(changed)
    torch.testing.assert_close(a.native[:6],b.native[:6])
    assert not torch.equal(a.native[6],b.native[6]) and not torch.equal(a.local[2],b.local[2])
    maps.allowed.clear()
    maps.unseen.add(m.scene)
    with pytest.raises(ValueError):
        maps(changed)
    maps.eval()
    with pytest.raises(ValueError):
        maps(changed)
    with torch.no_grad():
        maps(changed)


@pytest.mark.parametrize("inside,kind", [((), "never_entered"), ((1,), "passed_between_decisions"),
                                          ((2,), "decision_in_range")])
def test_saved_route_failure_types(inside,kind):
    from keypoint_review import classify
    before = dict(scene="s",nodes=[0,2],metrics={"success":True})
    run = dict(scene="s",nodes=[0,1,2,3],status="STOP",metrics={"success":False},
               decisions=[dict(node=0,decision="GO_TO",goal_top5=[4,1,2]),
                          dict(node=2,decision="GO_TO",goal_top5=[3]),
                          dict(node=3,decision="STOP",goal_top5=[3])])
    stats,row=classify(run,before,set(inside))
    assert row["failure"]==kind and stats["lost"]==stats[kind]==1
    assert row["first_changed_physical_step"]==1 and stats["moves"]==2
    assert row["first_goal"]==("second_to_fifth" if inside else "absent")


def test_previews_never_depend_on_which_other_branches_were_evaluated(case):
    net,maps,m=case
    x=inputs([segment(m,[0],[0])],m)
    mem=maps(m)
    tree=x["tree"]
    args=x["predecessor"],x["initial_rotation"],x["visits"]
    clean=net.history(mem,tree,*args)[0]
    # Change the arrival length on the sibling branch through 3, holding the
    # map, initial pose and executed history constant.
    altered=tree["lengths"].clone()
    altered[0,1+3]+=20.
    after=net.history(mem,dict(tree,lengths=altered),*args)[0]
    torch.testing.assert_close(clean[0,[0,1+1,1+2]],after[0,[0,1+1,1+2]])
    assert not torch.equal(clean[0,1+4],after[0,1+4])


def diffusion():
    return NodeDiffusion(dict(
        model=dict(hidden_dim=32, attention_heads=4, dropout=0., interaction_rounds=2),
        policy=dict(edge_budget=117),
    ))


def test_denoising_uses_current_map_only_and_keeps_stop_and_semantic_gradients(case):
    net, maps, m = case
    net.eval()
    head = diffusion()
    desc = m.descriptions.requires_grad_()
    mem = net.encode(maps(m))
    a = segment(m, [0, 1, 3, 4], [0, 1, 3])
    b = segment(m, [2, 1, 0], [0, 2])
    x = inputs([a, b], m)
    state = read_routes(net, mem, x)
    assert state.nodes.shape == (5, 6, 32) and len(m.ids) == 8
    torch.testing.assert_close(state.stop, net(mem, x).stop, atol=1e-5, rtol=1e-5)
    other = segment(m, [0, 1, 2], [0, 2], a.words)
    alt = read_routes(net, mem, inputs([other], m))
    torch.testing.assert_close(state.nodes[0], alt.nodes[0], atol=1e-5, rtol=1e-5)
    clean = route_labels(m.index, [a, b], m.rows.device)
    assert clean.tolist() == [[1, 4], [4, -1], [-1, -1], [0, -1], [-1, -1]]
    stop_mask = torch.tensor([True, False, True, True, True])
    stop, length, denoise = head.loss(state, clean, stop_mask)
    assert stop[1] == 0 and (stop[stop_mask] > 0).all()
    assert (length[[2, 4]] == 0).all() and (denoise[[2, 4]] == 0).all()
    assert (denoise[[0, 1, 3]] > 0).all()
    (stop + length + denoise).mean().backward()
    for module in (head.key, head.query, head.count, maps.model.text, net.reader.rounds, net.history):
        assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0
                   for p in module.parameters())
    # Landmark and room participate in the read, but neither is an output column.
    assert desc.grad[6].norm() > 0 and desc.grad[7].norm() > 0


def test_diffusion_masks_never_learn_padding_and_short_routes_still_train():
    lengths = torch.arange(1, 118)
    visible = torch.arange(117) < lengths[:, None]
    clean = torch.arange(117).expand(117, -1).masked_fill(~visible, -1)
    noisy, hidden = corrupt(clean, lengths)
    assert hidden.any(1).all() and not hidden[~visible].any()
    assert (noisy[hidden] == -1).all()
    torch.testing.assert_close(noisy[~hidden], clean[~hidden])


def test_route_labels_reject_truncated_demos_and_shortcuts(case):
    _, _, m = case
    partial = segment(m, [0, 1, 3], [0, 1])
    with pytest.raises(ValueError, match="complete demonstration"):
        route_labels(m.index, [partial], "cpu")
    shortcut = segment(m, [0, 1, 2, 1, 3], [0, 4])
    with pytest.raises(ValueError, match="demonstrated path"):
        route_labels(m.index, [shortcut], "cpu")
    detour = segment(m, [0, 1, 2, 1, 3], [0, 2, 4])
    assert route_labels(m.index, [detour], "cpu").tolist() == [[2, 3], [3, -1], [-1, -1]]


def test_physical_routes_respect_directed_budget_and_noncontiguous_map_ids():
    edge = SimpleNamespace(length=1.)
    graph = SimpleNamespace(links={2: {8: edge}, 8: {2: edge, 10: edge}, 10: {}, 20: {}})
    index = PointIndex(graph)
    direct = executable(index, 2, [2], 2)
    assert direct.points == (10,) and direct.arrivals == (8, 10)
    assert executable(index, 2, [1, 2], 2).arrivals == direct.arrivals
    assert executable(index, 2, [1, 0], 2).arrivals == (8, 2)
    for columns in ([2, 1], [3], [0], [1, 1], [-1], [4], []):
        assert executable(index, 2, columns, 10) is None
    assert executable(index, 2, [2], 1) is None
    assert executable(index, 2, [1, 2], 1) is None


def test_proposal_rounds_deduplicate_paths_and_never_substitute_stop(case, monkeypatch):
    net, maps, m = case
    net.eval()
    a = segment(m, [0, 1, 3, 4], [0, 3])
    state = read_routes(net, net.encode(maps(m)), inputs([a], m))
    state = replace(state, stop=torch.tensor([-1., 1.]), remaining=torch.tensor([3, 0]))
    head = diffusion().eval()
    with torch.no_grad():
        head.count.weight.zero_()
        head.count.bias.fill_(-1000)
        head.count.bias[1] = 0
    seen = []

    def scores(state, tokens, lengths, owner, **kwargs):
        seen.append(tokens.clone())
        assert owner.tolist() == [0, 0, 0, 0]
        result = torch.full((4, 2, 6), -torch.inf)
        # The same route split two ways, one unreachable, one repeated point.
        picks = torch.tensor([[1, 4], [3, 4], [1, 5], [3, 3]])
        return result.scatter_(2, picks[..., None], 1.)

    monkeypatch.setattr(head, "forward", scores)
    move, stop = head.propose(state, draws=4, rounds=2)
    assert (seen[0] == -1).all() and ((seen[1] >= 0).sum(1) == 1).all()
    assert stop.stop and not stop.routes
    assert not move.stop and len(move.routes) == 1
    assert move.routes[0].arrivals == (1, 3, 4)
    blocked, _ = head.propose(replace(state, remaining=torch.zeros(2).long()), 4, 2)
    assert not blocked.stop and blocked.routes == ()


def make_plan_model():
    from keypoint_plan import RoutePolicy
    return RoutePolicy(dict(
        model=dict(hidden_dim=32, attention_heads=4, dropout=0., interaction_rounds=2,
                   text_dim=768, language_ffn_dim=64), policy=dict(edge_budget=117),
        navigation=dict(success_m=3.)))


def test_terminal_graph_mass_uses_directed_distances_strict_radius_and_legal_stops():
    from keypoint_plan import decision_geometry, destination_choice
    class Distances:
        def distances(self):
            return np.array([[0., 3., 4.], [5., 0., 1.], [7., 4., 0.]]), None
    _, nearby = decision_geometry(Distances(), torch.device("cpu"), 3.)
    scores = torch.tensor([[.45, .27, .28], [.7, 0., .3]]).log()
    # Only stop 1 covers both 1 and 2. Point 0 cannot cover 1 at exactly 3m.
    assert destination_choice(scores, nearby).tolist() == [1, 0]
    # An impossible stop cannot win even if it covers every destination.
    nearby[1].fill_(1.)
    assert destination_choice(scores[1:], nearby).item() == 0
    assert destination_choice(scores, torch.ones_like(nearby)).tolist() == [0, 0]


def test_waypoint_sets_preserve_both_legs_and_restrict_last_leg_to_budget():
    from keypoint_plan_train import waypoint_sets
    from keypoint_paths import teaching_plan
    g = SimpleNamespace(links={u: {} for u in [0,3,4,7,9,10]})
    for u, v in [(0,3),(3,4),(4,7),(0,7),(7,9)]:
        g.links[u][v] = SimpleNamespace(length=1.)
    route, end, cost = teaching_plan(g, (0,3,4,7))
    demo = SimpleNamespace(route=route, end=end)
    index = PointIndex(g)
    assert cost[0] == 2
    # Both 3 and 4 reproduce 0-3-4-7. Previous node 3, disconnected node 10
    # and over-budget node 9 cannot serve as the last movement.
    valid = waypoint_sets(demo, [0,1,3], index, {3,4,7,9,10}, 3)
    assert valid == [[1,2],[2,3]]
    assert waypoint_sets(demo, [0,1,3], index, {7,9}, 4) == [[1,2],[3,4]]
    with pytest.raises(ValueError, match="endpoint missing"):
        waypoint_sets(demo, [0,1,3], index, {3,4,9}, 3)


def test_plan_loss_balances_goal_and_turns_skipping_visible_slots_and_padding():
    from keypoint_plan import plan_losses
    targets = torch.tensor([[0, 1, 2], [3, -1, -1]])
    choices = torch.tensor([[[0,-1], [1,-1], [2,3]], [[3,-1], [-1,-1], [-1,-1]]])
    mask = torch.tensor([[[1,1,1],[1,0,0]], [[1,0,0],[1,0,0]]], dtype=torch.bool)
    scores = torch.zeros(4,3,4, requires_grad=True)
    exact, spatial, goal = plan_losses(scores, targets, choices, mask)
    ln2 = torch.tensor(2.).log()
    torch.testing.assert_close(exact, torch.full((2,2), 2*ln2))
    torch.testing.assert_close(spatial, ln2 * torch.tensor([[1.5, 2.], [2., 2.]]))
    torch.testing.assert_close(goal, ln2 * torch.tensor([1., 2.]))
    (exact + spatial).mean().backward()
    assert scores.grad.isfinite().all()
    assert not scores.grad[~mask.flatten(0,1)].any()
    assert scores.grad[0,2,2] < scores.grad[0,2,3] < 0 < scores.grad[0,2,0]


def test_departure_sites_include_a_valid_previous_point_but_last_action_excludes_it(case):
    from keypoint_paths import teaching_plan
    from keypoint_plan_train import departures
    from keypoint_supervision import Demo
    _, _, m = case
    route, end, cost = teaching_plan(m.index.graph, (0, 1, 2, 1, 3, 4))
    seg = segment(m, route, range(len(route)))
    demo = Demo(m.scene, seg.eid, seg.words, seg.events, seg.samples, route, end, cost, 5)
    starts, labels, choices, sites = departures([demo], m, True, {seg.eid: {2, 4}}, 117)
    assert len(starts) == 1 and starts[0].node == 0
    assert labels.tolist() == [[2, 4]]
    assert sites.tolist() == [[2, 4]]
    assert choices[0, -1].tolist() == [4]


def test_departure_set_likelihood_handles_padding_and_unreachable_columns():
    from keypoint_plan import destination_loss
    scores = torch.tensor([[0., 0., 0., -torch.inf], [0., 0., 0., 0.]], requires_grad=True)
    sites = torch.tensor([[1, 2, 3], [3, -1, -1]])
    loss = destination_loss(scores, sites)
    torch.testing.assert_close(loss, torch.tensor([1.5, 4.]).log())
    loss.sum().backward()
    assert scores.grad.isfinite().all() and scores.grad[0, 3] == 0
    assert scores.grad[0, 1] < 0 and scores.grad[0, 2] < 0 < scores.grad[0, 0]
    assert scores.grad[1, 0] > 0 > scores.grad[1, 3]


def test_destination_is_computed_before_count_and_receives_both_downstream_gradients(case):
    from cognitive_vln.map_policy.rollout import Start
    _, maps, m = case
    net = make_plan_model().eval()
    batch = [Start(str(i), i, [0., 0., 0., 1.], torch.randn(5+i, 768)) for i in [0, 1]]
    state = net(net.encode(maps(m)), batch)
    assert state.destination.shape == (2, 6)
    assert torch.isneginf(state.destination[:, 5]).all()
    assert state.destination[:, :5].isfinite().all()
    count = net.count_logits(state)
    tokens = torch.full((2, 2), -1)
    result = net.navigation(state, tokens, torch.tensor([2, 1]), torch.arange(2), keys=state.keys)
    for value in (count[:, 2].sum(), result[:, 0, 3].sum()):
        grad, = torch.autograd.grad(value, state.destination, retain_graph=True)
        assert grad.isfinite().all() and (grad.abs().sum(1) > 0).all()
        assert not grad[:, 5].any()
    with torch.no_grad():
        net.navigation.count.bias[0] += 50.
        again = net(net.encode(maps(m)), batch)
        torch.testing.assert_close(again.destination, state.destination)
        assert (net.count_logits(again)[:, 1] > count[:, 1]).all()


def test_supervised_count_updates_heads_without_rewriting_goal_or_online_gradients(case):
    from cognitive_vln.map_policy.rollout import Start
    from train_route_world import DeparturePolicy
    _, maps, m = case
    net = DeparturePolicy(dict(
        model=dict(hidden_dim=32, attention_heads=4, dropout=0., interaction_rounds=2,
                   text_dim=768, language_ffn_dim=64), policy=dict(edge_budget=117),
        navigation=dict(success_m=3.)))
    starts = [Start(str(i), i, [0., 0., 0., 1.], torch.randn(5+i, 768)) for i in (0, 1)]
    state = net(net.encode(maps(m)), starts)
    task = state.task
    stop = state.stop
    online = net.count_logits(state)
    imitation = net.supervised_count_logits(state)
    assert torch.equal(online, imitation)
    assert state.task is task and state.stop is stop
    heads = [net.empty.weight, net.navigation.count.weight]
    def derivatives(x):
        ce = torch.nn.functional.cross_entropy(x, torch.tensor([1, 3]))
        return torch.autograd.grad(ce, [*heads, state.task, state.destination],
                                   retain_graph=True, allow_unused=True)
    direct, local = derivatives(online), derivatives(imitation)
    for a, b in zip(direct[:2], local[:2], strict=True):
        assert b.norm() > 0 and torch.equal(a, b)
    assert all(g.norm() > 0 for g in direct[2:])
    assert local[2:] == (None, None)
    tokens = torch.full((2, 2), -1)
    scores = net.navigation(state, tokens, torch.tensor([2, 1]), torch.arange(2), keys=state.keys)
    assert torch.autograd.grad(scores[:, 0, 3].sum(), state.destination)[0].norm() > 0


def test_plan_trains_from_empty_and_random_masks_with_only_departure_input(case):
    from cognitive_vln.map_policy.rollout import Start
    _, maps, m = case
    model = make_plan_model()
    start = Start("a", 0, [0., 0., 0., 1.], torch.randn(5, 768))
    state = model(model.encode(maps(m)), [start])
    assert state.here.item() == 0 and state.depth[0, 4].item() == 3
    assert state.nodes.size(1) == len(m.rows)
    labels = torch.tensor([[2, 3, 4]])
    sites = torch.tensor([[3, 4]])
    loss, metrics, audit = model.objective(state, labels, labels[..., None], sites, audit=True)
    assert metrics[6].item() == 3 and 1 <= metrics[7].item() <= 3
    assert -1 in audit["masked_tokens"][0]
    assert audit["destination_sites"] == [[3, 4]]
    torch.testing.assert_close(metrics[0], metrics[1] + (metrics[2]+metrics[3]+metrics[11])/3)
    assert metrics[12].item() == int(audit["destination_prediction"][0] in (3, 4))
    loss.backward()
    for layer in (maps.model.text, model.reader.language, model.navigation.count,
                  model.navigation.key, model.navigation.query, model.navigation.mix,
                  model.intent, model.condition):
        assert any(p.grad is not None and p.grad.norm() > 0 for p in layer.parameters())


def test_padded_departure_keeps_route_losses_and_gradients(case, monkeypatch):
    import keypoint_plan
    from cognitive_vln.map_policy.rollout import Start
    from keypoint_route_graphs import fill, padded_shapes
    _, maps, m = case
    model = make_plan_model()
    starts = [Start("a", 0, [0., 0., 0., 1.], torch.randn(5, 768)),
              Start("b", 1, [0., 0., 0., 1.], torch.randn(3, 768))]
    inp = keypoint_plan.departure(m.index, starts, "cpu", 117)
    labels = torch.tensor([[2, 3, 4], [2, -1, -1]])
    sites = torch.tensor([[3, 4], [1, 2]])
    batch = (*inp, labels, labels[..., None], sites)
    assert padded_shapes(batch, words=4, slots=6, choices=4) is None
    assert padded_shapes(batch, words=9, slots=2, choices=4) is None
    assert padded_shapes(batch, words=9, slots=6, choices=1) is None
    shapes = padded_shapes(batch, words=9, slots=6, choices=4)
    buffers = tuple(t.new_full(shape, 1) for t, shape in zip(batch, shapes, strict=True))
    fill(buffers, batch)
    assert not buffers[4][:, 5:].any() and (buffers[6][:, 3:] == -1).all()
    assert (buffers[7][..., 1:] == -1).all() and (buffers[8][:, 2:] == -1).all()

    def fixed_mask(t, count):
        h = (t >= 0) & (torch.arange(t.size(1)) % 2 == 0)
        return t.masked_fill(h, -1), h

    monkeypatch.setattr(keypoint_plan, "corrupt", fixed_mask)

    def run(args):
        state = model.read_departure(maps(m), args[:6])
        loss, metrics, _ = model.objective(state, *args[6:], audit=True)
        grads = torch.autograd.grad(loss, (*model.parameters(), *maps.parameters()))
        return metrics, grads

    torch.testing.assert_close(run(buffers), run(batch), rtol=1e-4, atol=1e-5)


def test_single_departure_executes_all_legs_before_stop(case, monkeypatch):
    from cognitive_vln.map_policy.rollout import Start
    from keypoint_plan import run_plan
    from keypoint_plan_audit import verify_plan
    _, maps, m = case
    net = make_plan_model().eval()
    g = m.index.graph
    g.ids = m.ids
    events = []
    net.register_forward_hook(lambda *args: events.append("read"))
    starts = [Start(str(i), u, [0., 0., 0., 1.], torch.randn(5,768))
              for i, u in enumerate([0, None, 1])]
    def plan(context):
        assert context.here.tolist() == [0, 1]
        events.append("plan")
        return [(2, 3, 4), ()]
    monkeypatch.setattr(net, "plan", plan)
    drive, missing, stop = run_plan(net, net.encode(maps(m)), g, starts, 117)
    assert events == ["read", "plan"]
    assert drive["departure_plan"] == [m.ids[2], m.ids[3], m.ids[4]]
    assert drive["nodes"] == [m.ids[i] for i in [0,1,2,1,3,4]]
    assert drive["status"] == "STOP" and len(drive["decisions"]) == 4
    assert missing["status"] == "NO_ATTACHMENT"
    assert stop["nodes"] == [m.ids[1]] and stop["status"] == "STOP"
    drive["decisions"][1]["selected"] = m.ids[4]
    with pytest.raises(ValueError, match="deviated"):
        verify_plan(drive)


def test_one_route_denoising_freezes_confident_slots_and_never_resamples(case, monkeypatch):
    from cognitive_vln.map_policy.rollout import Start
    _, maps, m = case
    net = make_plan_model().eval()
    start = Start("a", 0, [0., 0., 0., 1.], torch.randn(5, 768))
    state = net(net.encode(maps(m)), [start])
    monkeypatch.setattr(net, "count_logits", lambda ctx: torch.tensor([[0., 0., 0., 1.]]))
    calls = []
    def scores(state, tokens, lengths, owner, **kwargs):
        calls.append(tokens.tolist()[0])
        assert len(owner) == 1
        logits = torch.zeros((1,3,6))
        logits[0, 2] = -torch.inf
        logits[0,0,2], logits[0,1,3], logits[0,2,4] = 3., 6., 12.
        return logits
    monkeypatch.setattr(net.navigation, "forward", scores)
    monkeypatch.setattr(torch, "multinomial", lambda *a, **kw: pytest.fail("unexpected extra sample"))
    assert net.plan(state) == [(2, 3, 4)]
    assert calls == [[-1,-1,-1], [-1,-1,4], [-1,3,4]]

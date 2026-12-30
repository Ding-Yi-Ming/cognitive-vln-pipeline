"""Rolling diffusion uses only confirmed movements as physical observations."""

from types import SimpleNamespace

import torch
from keypoint_comparison import ArrivalCritic
from keypoint_ordered import OrderedPolicy, conditional_counts, corrupt_suffix, metric_depth, poses
from keypoint_ordered import arrival_motion, branch_contrast, demonstrated_exits
from keypoint_paths import PointIndex
from keypoint_plan import decision_geometry
from keypoint_world import AlongRoute
from test_keypoint_world import scene


def setup():
    torch.manual_seed(17)
    cfg = {"model": {"hidden_dim": 16, "attention_heads": 4, "dropout": 0.,
                     "text_dim": 16, "interaction_rounds": 1, "language_ffn_dim": 32},
           "policy": {"edge_budget": 7}, "navigation": {"success_m": 3.}}
    model = OrderedPolicy(cfg)
    model.navigation.refine = AlongRoute(cfg, "B")
    m = scene()
    here = torch.tensor([0, 1])
    depth = metric_depth(m)[here].long()
    state = model.read_departure(m, (here, depth.float().masked_fill(depth == 255, torch.inf),
                                    depth, torch.randn(2, 3, 16), torch.ones(2, 3).bool(),
                                    torch.eye(3).repeat(2, 1, 1)))
    return model, m, state


def test_large_graph_read_keeps_all_rows_and_joint_gradients():
    net, m, state = setup()
    net.eval()
    m.local.requires_grad_(True)
    text = torch.randn(2, 3, 16, requires_grad=True)
    here = state.here
    depth = metric_depth(m)[here].long()
    args = (here, depth.float().masked_fill(depth == 255, torch.inf), depth, text,
            torch.ones(2, 3).bool(), torch.eye(3).repeat(2, 1, 1))
    def read():
        result = net.read_departure(m, args)
        loss = result.task.square().sum() + result.nodes.square().mean()
        grads = torch.autograd.grad(loss, (text, m.local, net.reader.spatial[0].weight))
        return result.task, result.nodes, result.valid, *grads
    baseline = read()
    net.reader.read_budget = 1
    for a, b in zip(baseline, read(), strict=True):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)


def test_relative_arrivals_distinguish_opposite_turns_under_world_yaw():
    from keypoint_yaw import pose_view, relative_frames

    base = torch.eye(3)[None]
    frames = torch.stack([pose_view(base, k) for k in (1, 3, 2, 0)], 1)
    ref = relative_frames(base, frames.flatten(-2))
    assert ref[0, :, 2].tolist() == [1., -1., 0., 0.]
    assert ref[0, :, 8].tolist() == [0., 0., -1., 1.]
    for degrees in (17., 37., 90., 181., 275.):
        theta = torch.deg2rad(torch.tensor(degrees))
        c, s = theta.cos(), theta.sin()
        q = torch.tensor([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
        rotated_frames = (q @ frames).flatten(-2)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            observed = relative_frames(q[None], rotated_frames)
        torch.testing.assert_close(observed, ref)
        # A real in-place turn changes relative orientation on the same route.
        assert not torch.allclose(relative_frames(q[None], frames.flatten(-2)), ref)


def test_weighted_physical_cost_is_not_minimum_hops():
    graph = SimpleNamespace(links={0: {1: SimpleNamespace(length=4.), 2: SimpleNamespace(length=1.)},
                                   1: {}, 2: {1: SimpleNamespace(length=1.)}})
    idx = PointIndex(graph)
    assert idx.distances()[1][0, 1] == 1
    idx.distances(events=True)
    assert idx.metric_depth.tolist() == [[0, 2, 1], [255, 0, 255], [255, 1, 0]]


def test_pose_is_last_edge_and_future_is_not_observed():
    net, m, s = setup()
    owner = torch.arange(2)
    # 0 -> 2 -> 3 and 2 -> 3 both arrive facing +X.
    p = torch.tensor([[2, 4], [2, 4]])
    frame, left = poses(m, s.here, s.rotation, p, s.remaining)
    assert left.tolist() == [[5, 4], [6, 5]]
    assert (-frame[:, 0].reshape(2, 3, 3)[:, :, 2]).tolist() == [[1., 0., 0.]]*2
    known = torch.ones(2, dtype=torch.long)
    a = net.progress(s, owner, p, known)
    p[:, 1] = 5
    b = net.progress(s, owner, p, known)
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert not torch.equal(a[0], s.task)
    assert not hasattr(s, "destination") and "condition.weight" not in net.state_dict()


def test_refresh_updates_each_word_only_after_moving_and_preserves_old_replay(tmp_path):
    import train_route_world as w
    model, m, s = setup()
    model.eval()
    owner = torch.arange(2)
    p = torch.tensor([[1, 2, 4], [3, 4, -1]])
    n = torch.tensor([2, 0])
    fresh, left, here = model.progress(s, owner, p, n)
    assert torch.equal(fresh[1], s.task[1])
    assert (fresh[0, 1:] != s.task[0, 1:]).any(-1).all()
    # Changing an uncommitted label cannot affect the query or current frame.
    p[:, 2] = 3
    assert torch.equal(fresh, model.progress(s, owner, p, n)[0])
    (tmp_path / "code").mkdir()
    (tmp_path / "code/keypoint_ordered.py").write_text(
        "from keypoint_ordered import OrderedPolicy as Base\nclass OrderedPolicy(Base):\n    archived = True\n")
    (tmp_path / "revision.txt").write_text("old")
    w.t.write(tmp_path / "best.json", {"training": {"revision": "old"}})
    arm = SimpleNamespace(folder=tmp_path, module=model)
    archived = w.replay_arm(tmp_path, arm)
    assert archived.module.archived and not hasattr(model, "archived")
    prior, a, b = archived.module.progress(s, owner, p, n)
    assert torch.equal(prior, fresh)
    assert torch.equal(a, left) and torch.equal(b, here)
    assert torch.equal(here, torch.tensor([2, 1]))


def test_branch_geometry_and_gradients_use_current_heading_and_individual_objects():
    model, m, s = setup()
    model.eval()
    with torch.no_grad():
        model.navigation.refine.delta[-1].weight.normal_(std=.01)
    here = torch.tensor([1, 1])
    heading = torch.tensor([[0., -1.], [0., 1.]])
    motion = arrival_motion(m, here, heading)
    assert motion[:, 2, 1].tolist() == [1., -1.]
    assert motion[:, 3, 1].tolist() == [-1., 1.]
    q = s.task.detach()
    m.index._route_observations[1][1, 0] = 1
    y = model.reread(m, q, here, heading, s.remaining)
    for grad in torch.autograd.grad(y.square().mean(), (m.native, m.local,
                                   model.navigation.refine.motion[0].weight)):
        assert torch.isfinite(grad).all() and grad.norm() > 0


def test_contrast_requires_a_different_legal_exit_and_excludes_all_success_sites():
    _, m, _ = setup()
    starts = [SimpleNamespace(node=2), SimpleNamespace(node=0)]
    data = [SimpleNamespace(scene="s", starts=starts, labels=torch.tensor([[2, 4], [1, 3]])),
            SimpleNamespace(scene="s", labels=None)]
    exits = demonstrated_exits(data, {"s": m})[id(m.index)]
    assert exits[1].tolist() == [2, 3]
    scores = torch.zeros(3, 7, requires_grad=True)
    h = torch.tensor([1, 1, 1])
    choices = torch.tensor([[2, -1], [2, 3], [2, -1]])
    stops = torch.tensor([[3], [3], [3]])
    loss, rival = branch_contrast(m, scores, h, h*4, choices, choices[:, 0], stops,
                                  torch.tensor([False, False, True]), exits)
    assert rival.tolist() == [3, -1, -1]
    loss.backward()
    assert scores.grad[0, 2] < 0 < scores.grad[0, 3]
    assert not scores.grad[1:].any()
    # Even a highly ranked non-demonstrated point on the correct branch is safe.
    single = torch.tensor([0])
    _, no_exit = branch_contrast(m, scores[:1], single, h[:1]*4, choices[:1],
                                  h[:1]*2, stops[:1], h[:1].bool())
    assert no_exit.item() == -1


def test_training_masks_and_stop_have_gradients():
    net, m, state = setup()
    y = torch.tensor([[1, 2, 4], [3, 4, -1]])
    lens = torch.tensor([3, 2])
    for _ in range(20):
        n, noisy, mask = corrupt_suffix(y, lens)
        assert mask[torch.arange(2), n].all() and mask[torch.arange(2), lens-1].all()
        assert torch.equal(noisy.masked_fill(mask, -1), y.masked_fill(mask, -1))
        assert not (mask & (torch.arange(3) < n[:, None])).any()
    loss, _, proof = net.objective(state, y, y[..., None], torch.tensor([[4], [4]]), audit=True)
    assert proof["decision"]["stop_at"] == [4, 4]
    extra, _ = net.navigation.refine.supervision(net.navigation, state, y, y[..., None], True)
    (loss + extra).backward()
    for param in [net.empty.weight, net.halt.weight, net.navigation.key.weight, net.navigation.count.weight,
                  net.reader.pose[0].weight, m.local]:
        assert param.grad.isfinite().all() and param.grad.norm() > 0


def test_grpo_and_greedy_plans_never_invoke_a_goal_read():
    net, m, state = setup()
    net.eval()
    starts = [SimpleNamespace(node=0), SimpleNamespace(node=2)]
    geo = decision_geometry(m.index, state.here.device, net.radius)
    plans, logp, actions = net.generate(state, starts, geo, 73, reinforce=True)
    assert [len(row) for row in plans] == [5, 5]
    assert actions.sum(1).tolist() == [2*len(p.points)+1 for row in plans for p in row[1:]]
    assert all(p.complete and len(p.route) <= 8 for row in plans for p in row)
    logp[actions].mean().backward()
    assert net.empty.weight.grad.isfinite().all()
    with torch.no_grad():
        groups = net.generate(state, starts, geo, None)
        assert groups == net.generate(state, starts, geo, None)
        assert net.plan(state) == [p[0].points for p in groups]
        assert net.parameter_counts()["total"] == sum(p.numel() for p in net.parameters())
    allowed = conditional_counts(torch.zeros(2, 8), torch.ones(2), torch.tensor([2, 3]),
                                 torch.tensor([0, 2]))
    assert allowed.isfinite().sum(1).tolist() == [1, 3]
    assert allowed.argmax(1).tolist() == [2, 3]


def test_arrival_comparison_only_uses_proposed_endpoints():
    critic = ArrivalCritic(dict(hidden_dim=16, attention_heads=4, dropout=0., text_dim=16), 32)
    features = torch.randn(2, 5, 16, requires_grad=True)
    values = critic.base_logits(features, torch.randn_like(features))
    assert values.shape == (2, 5)
    values.mean().backward()
    assert critic.predict[-1][-1].weight.grad.norm() > 0


def test_length_prior_recalibrates_only_stop_and_a_sink_cannot_move():
    net, _, state = setup()
    owners = torch.arange(2)
    past = torch.tensor([[1, 2], [3, 4]])
    count = torch.tensor([2, 2])
    task, left, here = net.progress(state, owners, past, count)
    updated, _ = net.distribution(state, owners, task, count, left, here)
    initial = net.count_logits(state)
    assert torch.equal(updated[:, 2:5], initial[:, 2:5])
    with torch.no_grad():
        net.halt.weight.normal_()
    revised, _ = net.distribution(state, owners, task, count, left, here)
    assert torch.equal(revised[:, 3:], updated[:, 3:])
    assert not torch.equal(revised[:, 2], updated[:, 2])
    stopped, _ = net.distribution(state, owners, task, count, left, torch.full_like(here, 6))
    assert stopped.isfinite().sum(1).tolist() == [1, 1] and stopped.argmax(1).tolist() == [2, 2]


def test_cached_grounding_and_one_slot_preserve_the_dense_pointer_and_gradients():
    model, _, state = setup()
    model.eval()
    nav = model.navigation
    with torch.no_grad():
        nav.refine.delta[-1].weight.normal_(std=.02)
        nav.refine.direction.weight.normal_(std=.02)
    owner = torch.tensor([0, 0, 1, 1])
    tokens = torch.tensor([[1, -1, 3, -1], [2, -1, -1, -1],
                           [3, -1, 5, -1], [3, -1, -1, -1]])
    length = torch.tensor([4, 3, 4, 2])
    task, _, _ = model.progress(state, owner, tokens[:, :1], torch.ones_like(owner))
    args = (state, tokens, length, owner)
    options = dict(keys=state.keys, draws=2, conditioned_task=task)
    full = nav(*args, **options)[:, 1:2]
    kv = tuple(ground.attend.kv(task) for _, ground in nav.mix)
    one = nav(*args, **options, projected_task=kv, output_slot=1)
    torch.testing.assert_close(one, full)
    for_logit = (task, state.keys, nav.mix[0][1].attend.kv.weight, nav.refine.direction.weight)
    def grads(scores):
        return torch.autograd.grad(scores.softmax(-1).square().sum(), for_logit, retain_graph=True)
    for new, old in zip(grads(one), grads(full)):
        torch.testing.assert_close(new, old)
        assert torch.isfinite(new).all() and new.norm() > 0


def test_retained_arrival_read_matches_recomputed_output_and_gradients(monkeypatch):
    from torch.utils.checkpoint import checkpoint

    model, m, state = setup()
    model.eval()
    # The fresh residual is zero by design. Exercise a trained, nonzero read.
    with torch.no_grad():
        model.navigation.refine.delta[-1].weight.normal_(std=.01)
    owner = torch.arange(2)
    prefix = torch.tensor([[1, 2], [3, 4]])
    count = torch.tensor([2, 1])
    read = model.reread
    args = (state.task, m.local, model.navigation.refine.place.weight)

    def evaluate():
        task, _, _ = model.progress(state, owner, prefix, count)
        return task, torch.autograd.grad(task.square().mean(), args, retain_graph=True)

    direct, grads = evaluate()
    monkeypatch.setattr(model, "reread", lambda *inputs: checkpoint(
        read, *inputs, use_reentrant=False, preserve_rng_state=False))
    replayed, reference = evaluate()
    torch.testing.assert_close(direct, replayed)
    for a, b in zip(grads, reference, strict=True):
        assert a.isfinite().all() and a.norm() > 0
        torch.testing.assert_close(a, b)


def test_activation_replay_reuses_discrete_draft_and_only_projects_language_once():
    model, m, state = setup()
    model.eval()
    owners = torch.arange(2)
    inputs = torch.full((2, 4), -1)
    lengths = torch.tensor([4, 3])
    geom = decision_geometry(m.index, state.here.device, model.radius)
    args = (state, owners, 1, state.task, inputs, lengths, 0,
            metric_depth(m)[state.here], state.remaining, geom[1], .9)
    calls, casts = [], []
    model.navigation.register_forward_pre_hook(lambda *_: calls.append(torch.is_grad_enabled()))
    model.navigation.mix[0][1].attend.kv.register_forward_pre_hook(lambda *_: casts.append(1))
    def evaluate(recompute):
        scores = model.denoise(*args, recompute=recompute)
        loss = scores.softmax(1).square().sum()
        return scores, torch.autograd.grad(loss, (state.task, state.keys), retain_graph=True)
    first, a = evaluate(False)
    assert calls == [False, True] and len(casts) == 1
    calls.clear()
    second, b = evaluate(True)
    assert calls == [False, True, True] and len(casts) == 2
    torch.testing.assert_close(first, second)
    for actual, expected in zip(a, b):
        torch.testing.assert_close(actual, expected)


def test_ordered_speed_update_preserves_stopping_window(tmp_path, monkeypatch):
    import train_route_world as w
    work = w.update_dir(tmp_path, 1)
    (work / "B").mkdir(parents=True)
    (tmp_path / "B").mkdir()
    (work / "revision.txt").write_text("new")
    for path in (work, tmp_path, tmp_path / "B"):
        w.t.write(path / "config.json", dict(mode=w.ORDERED, early_stop_control=739))
    w.t.write(tmp_path / "analysis-01.json", {"B": {"counts": {"success": 955}}})
    ctx = SimpleNamespace()
    row = dict(r2r=dict(counts=dict(success=955)), training=dict(revision="old"))
    arm = SimpleNamespace(rows=[row], opt=SimpleNamespace(param_groups=[]))
    calls = []
    monkeypatch.setattr(w, "check_boundary", lambda *_: None)
    monkeypatch.setattr(w.j, "restore_joint", lambda *a, **kw: calls.append(kw) or {})
    w.resume_update(tmp_path, work, 1, ctx, arm)
    assert calls == [dict(updated_objective=False)] and not hasattr(ctx, "objective_after")
    cfg = w.t.read(tmp_path / "config.json")
    assert cfg["early_stop_control"] == 739 and "objective_after" not in cfg
    w.t.write(work / "config.json", dict(mode=w.ORDERED, ordered_read=w.ARRIVAL_READ,
                                          branch_loss="training only"))
    w.resume_update(tmp_path, work, 1, ctx, arm)
    assert calls[-1] == dict(updated_objective=True)
    assert ctx.objective_after == 1 and ctx.control == 955
    cfg = w.t.read(tmp_path / "config.json")
    assert cfg["ordered_read"] == w.ARRIVAL_READ and cfg["early_stop_control"] == 955

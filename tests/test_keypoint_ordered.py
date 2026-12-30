"""Rolling diffusion uses only confirmed movements as physical observations."""

from types import SimpleNamespace

import torch
from keypoint_comparison import ArrivalCritic
from keypoint_ordered import OrderedPolicy, conditional_counts, corrupt_suffix, metric_depth, poses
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

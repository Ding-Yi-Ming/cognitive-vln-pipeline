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

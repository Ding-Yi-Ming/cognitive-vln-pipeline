"""Route hypotheses must be executable, conditional, label-free and jointly trained."""

from types import SimpleNamespace

import torch
from goal_route_hypotheses import endpoints, route_targets, walk
from goal_route_trace import capture_decisions, summarize
from keypoint_plan import decision_geometry, destination_choice
from keypoint_world import prepare_scene
from test_goal_route import make
from train_goal_route import restore_training, optimizer


def test_modes_match_direct_prior_suppress_both_directions_and_pad():
    scores = torch.tensor([[2., 1., 0., -4.], [-torch.inf, -torch.inf, 0., -torch.inf]],
                          requires_grad=True)
    near = torch.eye(4)
    near[1, 0] = 1.
    near[3, 1] = 1.
    ends, valid, prior = endpoints(scores, near)
    assert torch.equal(ends[:, 0], destination_choice(scores, near))
    assert ends[0, valid[0]].tolist() == [1, 2]
    assert valid.sum(1).tolist() == [2, 1]
    assert torch.isneginf(prior[~valid]).all()
    prior[0, 0].backward()
    assert scores.grad.isfinite().all() and scores.grad[0, 0] != 0


def test_drafts_respect_directed_forks_history_and_early_arrival():
    _, state = make()
    paths = prepare_scene(state.map_memory)[0]
    scores = torch.zeros(2, 4, len(state.index.rows))
    # From the fork at 1, column 3 cannot reach column 2.
    scores[:, :, 3] = 20
    scores[:, :, 2] = 10
    draft, lengths = walk(scores, torch.tensor([[1, -1, -1, -1], [-1]*4]),
                          torch.tensor([1, 0]), torch.tensor([4, 4]), torch.tensor([1, 1]),
                          torch.tensor([2, 4]), paths)
    assert lengths.tolist() == [2, 2]
    assert draft[:, :2].tolist() == [[1, 2], [3, 4]]


def test_no_positive_including_padding_means_no_ranking_label_or_gradient():
    scores = torch.tensor([[1., 2., -torch.inf], [3., 0., -torch.inf]], requires_grad=True)
    routes = SimpleNamespace(scores=scores, ends=torch.tensor([[1, 2, 3], [0, 1, 2]]),
                             valid=scores.isfinite(), lengths=torch.ones(2, 3).long(),
                             actions=torch.randn(2, 3, 5), horizon=torch.randn(2, 3, 7))
    nll, aux, positive = route_targets(routes, torch.tensor([[3], [1]]),
                                       torch.tensor([[3], [1]]), torch.zeros(2).long())
    assert not positive[0].any() and aux[0] == nll[0] == 0
    nll.sum().backward()
    assert not scores.grad[0].any() and scores.grad[1, 0] > 0 > scores.grad[1, 1]
    assert scores.grad.isfinite().all()


def test_joint_denoising_never_reads_future_and_reaches_shared_parameters():
    net, state = make()
    net.use_precision()
    owner = torch.arange(2)
    done = torch.tensor([0, 1])
    prefix = torch.tensor([[4, 0, 5], [2, 3, 6]])
    d = net.decision(state, owner, prefix, done)
    near = decision_geometry(state.index, 'cpu', net.radius)[1]
    a = net.routes(net, state, owner, d, prefix, done, near)
    b = net.routes(net, state, owner, d, torch.tensor([[-1], [2]]), done, near)
    torch.testing.assert_close(a.scores, b.scores)
    assert torch.equal(a.points, b.points)
    for row in range(2):
        for j in range(int(a.valid[row].sum())):
            u = int(state.here[row])
            pts = a.points[row, j, :a.lengths[row, j]].tolist()
            assert pts[-1] == a.ends[row, j] and pts[:done[row]] == prefix[row, :done[row]].tolist()
            for v in pts:
                assert state.index._route_observations[0][u, v, 3] >= 0
                u = v
    targets = torch.tensor([[1, 2, 4], [3, 4, -1]])
    loss, terms, proof = net.objective(state, targets, targets[..., None],
                                        torch.tensor([[4], [4]]), audit=True)
    assert terms["joint_coverage"] == 1 and "joint" in proof
    loss.backward()
    for p in (net.routes.support.weight, net.routes.compare.attend.query.weight,
              net.routes.align.attend.kv.weight, net.navigation.query[-1].weight,
              net.navigation.refine.object.weight, net.condition.weight):
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_new_parameters_restore_strictly_after_adam_transfer_and_drive_trace():
    net, state = make()
    opt = optimizer(net)
    assert [g["name"] for g in opt.param_groups][-2:] == ["pointer", "routes"]
    restored, state2 = make()
    other = optimizer(restored)
    restore_training(restored, other, dict(weights=net.state_dict(), optimizer=opt.state_dict()))
    assert len(other.param_groups) == 5
    net.eval()
    restored.eval()
    with capture_decisions(net) as decisions:
        plans, lengths, terminals = net.plan(state, trace=True)
    assert plans == restored.plan(state2)
    memory = state.map_memory
    memory.ids = [str(i) for i in range(len(memory.xyz))]
    runs = [dict(episode=str(i), nodes=[str(memory.index.rows[start]), str(memory.index.rows[end])],
                 policy_calls=1, departure_plan=list(map(str, plan)))
            for i, (start, end, plan) in enumerate(zip(state.here, terminals, plans, strict=True))]
    traces = summarize(memory, net.radius, runs, decisions)
    for i in range(2):
        steps = traces[str(i)]
        assert [step["length"] for step in steps] == lengths[i]
        assert all(step["posterior"] == sorted(step["posterior"], reverse=True) for step in steps)
        assert steps[-1]["walks"][0] == [runs[i]["nodes"][-1]]


def test_joint_support_can_reverse_a_direct_dispatch_and_trace_the_selected_walk():
    net, state = make()
    net.eval()
    with torch.no_grad():
        net.navigation.count.weight.zero_()
        net.navigation.count.bias.fill_(-20.)
        net.navigation.count.bias[0] = 20.
        state.destination.fill_(-torch.inf)
        state.destination[:, 2:4] = torch.tensor([2., 1.])
    seen = []

    def favor_second(module, inputs, output):
        seen.append(inputs[0].shape)
        return output.new_tensor([0., 5., 0., 0., 0.])[None, :, None].expand_as(output)

    net.routes.support.register_forward_hook(favor_second)
    with capture_decisions(net) as decisions:
        paths, horizons, stops = net.plan(state, trace=True)
    assert len(seen) == 1 and seen[0][:2] == (2, 5)
    assert paths == [(4,), (4,)] and horizons == [[1], [1]] and stops == [3, 3]
    _, _, _, (ids, prior, joint, proposals) = decisions[0]
    assert ids[:, 0].tolist() == [2, 2] and prior.argmax(1).tolist() == [0, 0]
    assert joint.argmax(1).tolist() == [1, 1] and proposals[:, 1, 0].tolist() == stops


def test_incompatible_turn_is_not_supervised_when_another_precise_stop_is_one_way():
    routes = SimpleNamespace(scores=torch.tensor([[0., 1.]]), ends=torch.tensor([[2, 3]]),
                             valid=torch.tensor([[True, True]]), lengths=torch.tensor([[2, 2]]),
                             actions=torch.tensor([[[0., -torch.inf, 1., 0.], [0., 1., 2., 3.]]]),
                             horizon=torch.zeros(1, 2, 2))
    nll, aux, positive = route_targets(routes, torch.tensor([[2]]),
                                       torch.tensor([[1, 2]]), torch.tensor([0]))
    assert nll > 0 and positive.tolist() == [[True, False]]
    torch.testing.assert_close(aux, torch.tensor([2.]).log())

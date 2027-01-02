"""The departure belief informs exactly one route and can change after arrival."""

from threading import Event
from types import SimpleNamespace

import pytest
import torch
import train_goal_route as training
from keypoint_goal_route import GoalRoutePolicy
from keypoint_ordered import metric_depth
from test_keypoint_world import scene


def make(*, radius=0.5):
    torch.manual_seed(17)
    cfg = {"model": {"hidden_dim": 16, "attention_heads": 4, "dropout": 0.,
                     "text_dim": 16, "interaction_rounds": 1, "language_ffn_dim": 32},
           "policy": {"route_slots": 7}, "navigation": {"success_m": radius}}
    net = GoalRoutePolicy(cfg)
    m = scene()
    here = torch.tensor([0, 1])
    depth = metric_depth(m)[here].long()
    state = net.read_departure(m, (here, depth.float().masked_fill(depth == 255, torch.inf),
                                   None, torch.randn(2, 3, 16), torch.ones(2, 3).bool(),
                                   torch.eye(3).repeat(2, 1, 1)))
    return net, state


def test_supervised_geometry_uses_only_static_distances_and_preserves_plan():
    from goal_route_precision import supervised_geometry
    from keypoint_plan import decision_geometry

    net, state = make()
    net.eval()
    net.use_precision()
    memory = state.map_memory
    with torch.inference_mode():
        nearby = supervised_geometry(memory, net.radius)
        assert net.plan(state) == net.plan(state, nearby=nearby)
    assert not nearby.is_inference() and not nearby.requires_grad
    assert nearby is supervised_geometry(memory, net.radius)
    torch.testing.assert_close(nearby, decision_geometry(state.index, nearby.device, net.radius)[1])
    assert not torch.equal(nearby, supervised_geometry(memory, 1.1))


def test_transfer_ignores_ranking_and_empty_plan_heads():
    net, _ = make()
    assert not hasattr(net, "critic")
    weights = net.state_dict()
    weights.pop("revise.weight")
    assert net.inherit({**weights, "critic.example": torch.zeros(1),
                        "empty.weight": torch.zeros(1, 16)}) == len(weights)
    weights.pop("condition.weight")
    with pytest.raises(ValueError, match="condition.weight"):
        net.inherit(weights)


def test_read_goal_only_from_ordered_past_and_prevent_one_way_reversal():
    net, s = make()
    net.eval()
    owner = torch.arange(2)
    start = net.decision(s, owner, owner[:, None], torch.zeros_like(owner))
    torch.testing.assert_close(start.goal, s.destination)
    torch.testing.assert_close(start.task, s.task)
    torch.testing.assert_close(start.lengths, net.count_logits(s))
    prefix = torch.tensor([[1, 2], [2, 4]])
    a = net.decision(s, owner, prefix, torch.ones_like(owner))
    prefix[:, 1] = 6
    b = net.decision(s, owner, prefix, torch.ones_like(owner))
    for key in ("task", "goal", "lengths", "here"):
        torch.testing.assert_close(getattr(a, key), getattr(b, key))
    assert a.here.tolist() == [1, 2]
    assert s.remaining is None and net.reader.pose[0].in_features == 9
    assert torch.isneginf(a.goal[0, 0])
    torch.testing.assert_close(a.goal[0, 1:5], s.destination[0, 1:5])
    assert not torch.allclose(a.task, s.task)


def test_intermediate_points_cannot_end_a_route_without_the_terminal_decision():
    net, s = make()
    net.eval()
    owner = torch.arange(2)
    # Even when the forecast now favours one point, the terminal decision
    # must compare this intermediate point with all feasible destinations.
    with torch.no_grad():
        net.navigation.count.weight.zero_()
        net.navigation.count.bias.fill_(-20)
        net.navigation.count.bias[:2] = torch.tensor([30., 20.])
    step = net.decision(s, owner, torch.tensor([[1], [2]]), torch.ones_like(owner))
    assert step.lengths.argmax(1).tolist() == [1, 1]
    assert torch.isneginf(step.lengths[:, 0]).all()
    assert step.possible().any(1).all()
    assert not step.possible()[torch.arange(2), step.here].any()


def test_complete_teacher_route_is_not_an_extra_stop_example(monkeypatch):
    net, s = make()
    targets = torch.tensor([[1, 2, 4], [3, 4, -1]])
    evaluated = []
    original = net.decision

    def capture(state, owner, prefix, done):
        evaluated.append((owner.tolist(), done.tolist(), prefix.tolist()))
        return original(state, owner, prefix, done)

    monkeypatch.setattr(net, "decision", capture)
    net.objective(s, targets, targets[..., None], torch.tensor([[4], [4]]), audit=True)
    assert evaluated == [([0, 0, 1], [1, 2, 1], [[1, -1], [1, 2], [3, -1]])]


def test_horizon_evidence_for_immediate_completion_is_shared_at_any_prefix():
    from keypoint_goal_route import update_horizon

    head = torch.nn.Linear(4, 6)
    with torch.no_grad():
        head.weight.zero_()
        head.weight[0, 0] = 1.
        head.weight[1, 1] = 1.
    start = torch.randn(2, 4)
    done = torch.tensor([1, 4])
    torch.testing.assert_close(update_horizon(head, start, start, done), head(start))
    change = torch.tensor([[2., 1., 0., 0.]]).expand_as(start)
    logits = update_horizon(head, start, start + change, done) - head(start)
    for i, j in enumerate(done.tolist()):
        torch.testing.assert_close(logits[i, j:j+2], torch.tensor([2., 1.]))


def test_teacher_reads_match_stepwise_planning_and_lengths_receive_arrival_gradients():
    net, state = make()
    net.eval()
    targets = torch.tensor([[1, 2, 4], [4, -1, -1]])
    reads, who, done, chosen = net.teacher_decisions(state, targets, targets >= 0,
                                                     torch.tensor([2, 0]))
    assert (who.tolist(), done.tolist(), chosen.tolist()) == ([0, 1, 0, 0], [0, 0, 1, 2], [3, 1])
    for n, (i, j) in enumerate(zip(who.tolist(), done.tolist())):
        d = net.decision(state, who[n:n+1], targets[i:i+1, :j], done[n:n+1])
        for name in ("task", "lengths", "goal", "here"):
            torch.testing.assert_close(getattr(reads, name)[n], getattr(d, name)[0])
    # Hold the goal revision at zero. An arrival still has a direct path
    # to the length distribution via history and instruction.
    assert net.revise.weight.count_nonzero() == 0
    grad, = torch.autograd.grad(reads.lengths[-1, 2], net.reader.pose[0].weight)
    assert grad.isfinite().all() and grad.abs().sum() > 0


def test_every_departure_and_last_dispatch_is_supervised_once():
    net, state = make()
    targets = torch.tensor([[1, 2, 4], [4, -1, -1]])
    loss, _, audit = net.objective(state, targets, targets[..., None], torch.tensor([[4], [4]]),
                                   audit=True)
    p = audit["progress"]
    assert p["remaining"] == [2, 0, 1, 0]
    assert p["here"] == [0, 1, 1, 2]
    assert all(n >= 0 for n in p["predicted"])
    loss.backward()
    assert net.navigation.count.weight.grad.isfinite().all()


def test_no_draws_or_reranking_and_complete_leg_uses_goal():
    net, s = make()
    net.eval()
    assert s.stop is None
    assert not any(k.startswith(("empty.", "halt.")) for k in net.state_dict())
    with torch.no_grad():
        net.navigation.count.weight.zero_()
        net.navigation.count.bias.fill_(-10)
        net.navigation.count.bias[0] = 10
        s.destination.fill_(-10)
        s.destination[:, 4] = 10
    rng = torch.random.get_rng_state()
    plans = net.select(s, [None, None])
    assert torch.equal(rng, torch.random.get_rng_state())
    assert plans == [((5,), None), ((5,), None)]
    s.destination.fill_(-20)
    s.destination[torch.arange(2), s.here] = 20
    assert net.plan(s) == [(), ()]


def multi_leg_state(net, state):
    """Force a distinct terminal and first turn, independent of random map features."""
    state.destination = state.destination + state.destination.new_tensor([0, 0, 0, 0, 5, 0, 0])

    def prefer_turn(module, inputs, kwargs, output):
        if kwargs.get("return_initial"):
            hidden, logits = output
            return hidden, logits + logits.new_tensor([0, 0, 10, 0, 0, 0, 0])

    net.navigation.register_forward_hook(prefer_turn, with_kwargs=True)


def test_single_draft_can_move_then_stop_and_cannot_leave_connected_graph():
    net, s = make()
    multi_leg_state(net, s)
    net.eval()
    with torch.no_grad():
        net.navigation.count.weight.zero_()
        net.navigation.count.bias.fill_(-20)
        net.navigation.count.bias[1] = 20
    a = net.plan(s)
    assert a == net.plan(s) and a[0] and a[1]
    prev = s.index.rows[0]
    spent = 0
    for target in a[0]:
        spent += len(s.index.path(prev, target))
        prev = target
    assert spent > 0 and net.budget is None


def test_joint_gradients_reach_both_goal_and_route_without_future_tokens():
    net, s = make()
    y = torch.tensor([[1, 2, 4], [3, 4, -1]])
    loss, metrics, proof = net.objective(s, y, y[..., None], torch.tensor([[4], [4]]), audit=True)
    assert all(torch.isfinite(value) for value in metrics.values())
    assert proof["goal"] == [4, 4]
    loss.backward()
    for p in (net.revise.weight, net.navigation.count.weight,
              net.navigation.key.weight, net.condition.weight, net.navigation.mask,
              net.reader.spatial[0].weight):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_fork_control_uses_only_the_confirmed_prefix():
    net, s = make()
    y = torch.tensor([[1, 2, 4], [3, 4, -1]])
    forks = [(0, dict(step=1, positive=[2], negative=[3])),
             (1, dict(step=0, positive=[3], negative=[2]))]
    loss, metrics, proof = net.objective(s, y, y[..., None], torch.tensor([[4], [4]]),
                                         audit=True, forks=forks)
    assert proof["prefix"] == [1, 1]
    assert proof["here"][0] == 1
    assert proof["fork_loss"] == float(metrics["fork"]) > 0
    loss.backward()
    assert net.navigation.key.weight.grad.isfinite().all()


def test_last_leg_does_not_force_a_detour_when_here_is_already_best():
    net, s = make()
    net.eval()
    with torch.no_grad():
        net.navigation.count.weight.zero_()
        net.navigation.count.bias.fill_(-20)
        net.navigation.count.bias[0] = 20
        s.destination.fill_(-20)
        s.destination[0, 0] = 20
        s.destination[1, 4] = 20
    assert net.plan(s) == [(), (5,)]


def test_final_leg_is_never_resubmitted_as_an_intermediate_arrival(monkeypatch):
    net, s = make()
    net.eval()
    calls = []
    original = net.decision

    def mixed_lengths(state, owner, prefix, done):
        calls.append(owner.tolist())
        result = original(state, owner, prefix, done)
        # Row 0 finishes immediately, row 1 has an intermediate decision.
        result.lengths.fill_(-torch.inf)
        result.lengths[torch.arange(len(owner)), owner] = 0.
        return result

    monkeypatch.setattr(net, "decision", mixed_lengths)
    s.destination = torch.full_like(s.destination, -20.)
    s.destination[:, 4] = 20.
    plans = net.plan(s)
    assert plans[0] == (5,)
    assert calls == [[0, 1], [1]]


def test_arrival_can_change_the_destination_among_reachable_nodes():
    net, s = make()
    net.eval()
    owner = torch.arange(2)
    with torch.no_grad():
        net.revise.weight.copy_(torch.eye(16))
    before = net.decision(s, owner, owner.new_empty((2, 0)), torch.zeros_like(owner))
    after = net.decision(s, owner, torch.tensor([[1], [2]]), torch.ones_like(owner))
    torch.testing.assert_close(before.goal, s.destination)
    assert not torch.allclose(after.goal[0, 1:5].softmax(0), s.destination[0, 1:5].softmax(0))
    assert torch.isneginf(after.goal[0, 0])


def test_replay_supplies_goal_context_without_relabeling_turns():
    net, s = make()
    y = torch.tensor([[1, 2, 4], [3, 4, -1]])
    # A different intermediate point, plus a route with no eligible prefix.
    learner = torch.tensor([[1, 3], [-1, -1]])
    torch.manual_seed(19)
    _, a, proof = net.objective(s, y, y[..., None], torch.tensor([[4], [4]]),
                                audit=True, goal_prefix=learner)
    assert proof["goal_here"] == [3, 1]
    assert proof["goal"] == [4, 4]
    torch.manual_seed(19)
    _, b, _ = net.objective(s, y, y[..., None], torch.tensor([[4], [4]]), audit=True)
    for key in ("route", "length", "events"):
        torch.testing.assert_close(a[key], b[key])


def test_prefix_training_pairs_only_same_scene_id_and_step():
    from train_goal_route import attach_prefixes
    maps = {"train": scene()}
    row = dict(source="rxr", route=[0, 2, 3, 5], labels=[1, 2, 4])
    samples = {"id": ("train", row)}
    histories = {"id": dict(scene="train", source="rxr", teacher=[1, 2], policy=[1, 3],
                            planned=3)}
    counts = attach_prefixes(maps, samples, histories, "policy")
    assert counts == dict(eligible=1, different=1)
    assert row["goal_prefix"] == [1, 3]
    attach_prefixes(maps, samples, histories, "teacher")
    assert row["goal_prefix"] == [1, 2]
    for bad in (dict(scene="other"), dict(teacher=[2, 3]), dict(policy=[1]),
                dict(policy=[1, 6]), dict(policy=[1, 3], planned=2)):
        with pytest.raises(ValueError):
            attach_prefixes(maps, samples, {"id": {**histories["id"], **bad}}, "teacher")
    with pytest.raises(ValueError):
        attach_prefixes(maps, samples, {**histories, "val_id": {}}, "policy")


def test_no_history_available_for_whole_batch_is_well_defined():
    net, s = make()
    targets = torch.tensor([[2], [4]])
    loss, _, proof = net.objective(s, targets, targets[..., None], targets,
                                   goal_prefix=targets[:, :0], audit=True)
    assert torch.isfinite(loss) and proof["goal_here"] == s.here.tolist()


def test_collection_uses_only_intermediate_points_of_both_routes():
    from collect_goal_prefixes import matched_prefix
    import random
    m = scene()
    m.scene = "train"
    metric_depth(m)
    row = dict(source="rxr", route=[0, 2, 3, 5], labels=[1, 2, 4])
    matched, spent = matched_prefix(row, [2, 4, 5], m, random.Random(0))
    assert spent == 3
    assert matched["teacher"] == [1, 2] and matched["policy"] == [1, 3]
    for plan in ([], [5]):
        matched, _ = matched_prefix(row, plan, m, random.Random(0))
        assert not matched["teacher"] and not matched["policy"]


def test_a_route_can_stop_on_the_intermediate_node_without_an_extra_edge(monkeypatch):
    net, s = make()
    net.eval()
    with torch.no_grad():
        net.navigation.count.weight.zero_()
        net.navigation.count.bias.fill_(-50.)
        net.navigation.count.bias[1] = 50.
        s.destination.fill_(-20)
        s.destination[:, 2] = 20

    def choose_node_two(state, draft, horizon, group, **kwargs):
        logits = s.destination[group, None].clone()
        logits.fill_(-20)
        logits[..., 2] = 20
        assert kwargs["return_initial"]
        x = s.nodes.new_zeros((*draft.shape, s.nodes.size(2)))
        return x, logits.expand(-1, draft.size(1), -1)

    monkeypatch.setattr(net.navigation, "forward", choose_node_two)
    assert net.plan(s) == [(3,), (3,)]


def test_language_audit_distinguishes_roundoff_from_inactive_transformers():
    from train_goal_route import language_update_audit
    tail = torch.nn.Module()
    tail.blocks = torch.nn.ModuleList([torch.nn.Linear(2, 2) for _ in range(2)])
    tail.norm = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        for p in tail.parameters():
            p.fill_(0.125)
            p.grad = torch.ones_like(p)
        tail.norm.weight.fill_(9.)
        before = {k: p.clone() for k, p in tail.named_parameters()}
        torch.optim.SGD(tail.parameters(), lr=3e-7).step()
    report = language_update_audit(tail, before)
    assert report["norm"] == dict(delta=0., gradient=1.)
    assert all(report[f"blocks.{i}"]["delta"] > 0 for i in range(2))
    with torch.no_grad():
        for k, p in tail.blocks[1].named_parameters():
            p.copy_(before["blocks.1." + k])
    with pytest.raises(ValueError, match="No language weight changed"):
        language_update_audit(tail, before)
    tail.blocks[0].weight.grad = None
    with pytest.raises(ValueError, match="Missing language gradient"):
        language_update_audit(tail, before)


def test_soft_goal_guides_the_next_turn_before_the_terminal_slot():
    net, s = make()
    net.eval()
    owner = torch.arange(2)
    tokens = torch.full((2, 3), -1)
    lengths = torch.tensor([3, 3])
    goal = s.destination.detach().clone().requires_grad_(True)
    score = net.navigation(s, tokens, lengths, owner, keys=s.keys, goal=goal)
    grad, = torch.autograd.grad(score[0, 0, 1], goal)
    assert grad[0].abs().sum() > 0 and torch.isfinite(grad).all()
    assert grad[1].abs().sum() == 0


def test_long_directed_path_can_be_one_leg_without_any_move_count():
    from types import SimpleNamespace
    from cognitive_vln.map_policy.rollout import initialize, Start
    from keypoint_paths import PointIndex
    from keypoint_endpoint_data import reachable
    from keypoint_rollout import execute
    from keypoint_plan import departure
    from keypoint_human_pool import segment
    from keypoint_ordered import reachable_sites
    from keypoint_plan_audit import verify_plan

    n = 301
    xyz = torch.zeros(n, 3)
    xyz[:, 0] = torch.arange(n)
    links = {i: {} for i in range(n)}
    for i in range(n - 1):
        links[i][i + 1] = SimpleNamespace(length=1., path=xyz[i:i+2].tolist())
    graph = SimpleNamespace(links=links, ids=list(range(n)), xyz=xyz.numpy(),
                            edge=lambda u, v: links[u][v])
    index = PointIndex(graph)
    assert reachable(links, 0, {300}) and not reachable(links, 300, {0})
    assert segment(index, list(range(n)), [300])["labels"] == [300]
    net, _ = make()
    m = SimpleNamespace(index=index, rows=torch.arange(n), xyz=xyz,
                        members=torch.ones(n, 1), kind=torch.zeros(n), valid=torch.ones(n).bool(),
                        descriptions=torch.randn(n, 16), links=torch.tensor([[0], [0]]),
                        link_features=torch.ones(1, 1), native=torch.randn(n, 16), local=torch.randn(n, 16))
    start = Start("long", 0, [0., 0., 0., 1.], torch.randn(3, 16))
    inputs = departure(index, [start], "cpu")
    assert inputs[2] is None
    net.eval()
    with torch.no_grad():
        state = net.read_departure(m, inputs)
        assert state.depth is None and state.remaining is None
        assert reachable_sites(m, torch.tensor([0, 300]))[:, [0, 300]].tolist() == [[True, True], [False, True]]
        net.navigation.count.weight.zero_()
        net.navigation.count.bias.fill_(-10.)
        net.navigation.count.bias[0] = 10.
        state.destination.fill_(-10.)
        state.destination[:, -1] = 10.
        assert net.plan(state) == [(300,)]
        owner = torch.tensor([0])
        d = net.decision(state, owner, torch.tensor([[1]]), torch.tensor([1]))
        assert d.possible()[0, 300] and not d.possible()[0, 0]
        # With no path back from a dead end, only the current stop is legal.
        final = net.decision(state, owner, torch.tensor([[300]]), torch.tensor([1]))
        assert not final.possible().any()
        assert final.lengths.isfinite().sum() == 1 and final.goal.isfinite().sum() == 1
    agent, run = initialize(graph, start)
    events, _ = execute(graph, index, agent, run, 300)
    execute(graph, index, agent, run, None)
    assert len(events) == 300 and run["nodes"] == list(range(n)) and run["status"] == "STOP"
    run.update(policy_calls=1, departure_plan=[300], decisions=[
        dict(node=0, selected=300, decision="GO_TO", edge_index=0, plan=[300],
             executed_edges=300, predicted_at_departure=True),
        dict(node=300, selected=None, decision="STOP", edge_index=300, plan=[],
             executed_edges=0, predicted_at_departure=True)])
    verify_plan(run)


def test_final_validation_overlaps_save_and_joins_on_failure(tmp_path):
    started, release = Event(), Event()
    latest = tmp_path / "latest.pt"

    def save():
        started.set()
        assert release.wait(5)
        training.save_checkpoint(latest, {"epoch": 4}, True)

    def transfer():
        assert started.wait(5)
        release.set()
        raise ValueError("score failed")

    with pytest.raises(ValueError, match="score failed"):
        training.finalize_epoch(save, transfer)
    assert latest.samefile(tmp_path / "best.pt")
    assert torch.load(latest, weights_only=True)["epoch"] == 4

    def broken():
        raise OSError("write failed")

    with pytest.raises(OSError, match="write failed"):
        training.finalize_epoch(broken, lambda: None)


def test_shared_validation_batches_keep_every_start_and_reject_extra_rxr_fields(monkeypatch):
    model = SimpleNamespace(bank=SimpleNamespace(rows={}))
    starts = [SimpleNamespace(eid=i, node=i) for i in range(65)]
    batches = []
    graph = SimpleNamespace(ids=list(range(65)))
    monkeypatch.setattr(training, "read_map", lambda *args: (graph, None))
    monkeypatch.setattr(training, "encode", lambda *args: None)
    monkeypatch.setattr(training, "evaluation_starts", lambda *args: starts)

    def plan(net, encoded, g, batch):
        batches.append(len(batch))
        return [dict(episode=s.eid, nodes=[s.node]) for s in batch]

    monkeypatch.setattr(training, "run_plan", plan)
    rows = training.validation_scene({}, model, None, "s", [], {})
    assert batches == [1, 31, 32, 1]
    assert [r["episode"] for r in rows] == list(range(65))
    with pytest.raises(ValueError, match="Unexpected fields"):
        training.validation_scene({}, model, None, "s",
                                  [dict(id=1, text="go", node=0, orientation=[], goal=2)], None)

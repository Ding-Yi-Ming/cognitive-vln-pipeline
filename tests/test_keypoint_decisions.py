"""Small directed maps, no training or evaluation data and no optimizer step."""
from collections import Counter
from types import SimpleNamespace as N

import pytest
import torch

import keypoint_decisions as d
from keypoint_paths import PointIndex
from keypoint_plan import decision_geometry
from keypoint_ranking import Proposal, expand
from test_keypoint_ordered import setup as toy


def fork(reverse=True):
    links = {u: {} for u in (10, 30, 50, 60, 70, 80, 90)}
    for u, v in [(10, 30), (30, 50), (50, 60), (60, 70), (50, 80), (80, 90)]:
        links[u][v] = N(length=1.)
        if reverse:
            links[v][u] = N(length=1.)
    return PointIndex(N(links=links))


def peer_batch(start=10, target=70, demo=(10, 30, 50, 60, 70)):
    return N(labels=True, starts=[N(eid=i, node=start, rotation=(1., 0.)) for i in range(2)],
             rows=[dict(eid=i, stops=[target], route=list(demo)) for i in range(2)],
             spans=[range(2)])


def test_peer_fork_uses_student_history_and_actual_distinct_donor_actions():
    index = fork()
    plans = lambda *seqs: [expand(index, 10, seq, 12) for seq in seqs]
    bad = plans((30, 90), (), (80,), (50,), (30,))
    peers = plans((70,), (30, 60, 70), (30, 70), (50,), (30,))
    stats = Counter()
    f, = d.peer_forks(index, peer_batch(), [bad, peers], 12, stats)
    assert f == d.PeerFork(d.Decision(0, (30,), 30, 1, 2, (60, 70)), 90, ((1, 0), (1, 1), (1, 2)))
    assert stats["peer_seen"] == 2 and stats["peer_with_donor"] == 1
    # The demonstration still supports the student's action at that fork.
    via_other_branch = peer_batch(demo=(10, 30, 50, 80, 90, 80, 50, 60, 70))
    assert not d.peer_forks(index, via_other_branch, [bad, peers], 12, Counter())
    assert not d.peer_forks(index, peer_batch(), [peers, peers], 12, Counter())
    assert not d.peer_forks(index, peer_batch(), [bad, bad], 12, Counter())
    batch = peer_batch()
    batch.spans = [[0], [1]]
    assert not d.peer_forks(index, batch, [bad, peers], 12, Counter())
    batch = peer_batch()
    batch.starts[1].rotation = (0., 1.)
    with pytest.raises(ValueError, match="Invalid peer"):
        d.peer_forks(index, batch, [bad, peers], 12, Counter())
    with pytest.raises(ValueError, match="demonstration"):
        d.peer_forks(index, N(labels=None), [], 12, Counter())


def test_peer_stop_and_continue_gradients_and_unsupported_actions():
    index = fork()
    def compare(seq):
        pair = [[expand(index, 10, p, 12)]*5 for p in (seq, (70,))]
        item, = d.peer_forks(index, peer_batch(), pair, 12, Counter())
        return item
    early, late, wrong = compare((30,)), compare((70, 60)), compare((30, 90))
    assert early.rejected is None and early.decision.targets == (70,)
    assert late.decision.stop and late.rejected == 60
    logits = torch.zeros(4, 1+len(index.column), requires_grad=True)
    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask[3, 1+index.column[70]] = True
    loss, valid = d.peer_contrast(logits.masked_fill(mask, -torch.inf).log_softmax(1),
                                  [early, late, wrong, wrong], index)
    assert valid.tolist() == [True, True, True, False]
    loss.backward()
    assert torch.isfinite(logits.grad).all() and logits.grad[3].abs().sum() == 0
    assert logits.grad[0, 0] > 0 > logits.grad[1, 0]
    assert logits.grad[2, 1+index.column[90]] > 0 > logits.grad[2, 1+index.column[70]]
    assert abs(float(logits.grad[2, 0])) < 1.e-7


def test_peer_only_updates_failed_wording_and_never_uses_the_donor_text():
    net, m, _ = toy()
    net.eval()
    here = torch.tensor([0, 0])
    depth = torch.as_tensor(m.index.metric_depth)[here].long()
    text = torch.randn(2, 3, 16, requires_grad=True)
    state = net.read_departure(m, (here, depth.float().masked_fill(depth == 255, torch.inf),
                                   depth, text, torch.ones(2, 3).bool(), torch.eye(3).repeat(2, 1, 1)))
    state.geometry = decision_geometry(m.index, "cpu", 3.)
    groups = [[expand(m.index, 0, seq, 7)]*5 for seq in ((2, 4), (3,))]
    batch = peer_batch(0, 3, (0, 2, 3))
    stats = Counter()
    loss, proof = d.learn_from_peers(net, state, batch, groups, stats, True)
    loss.backward()
    assert stats["peer_after_start"] == stats["peer_used"] == 1
    assert proof["grad_norm"] > 0 and text.grad[0].norm() > 0 and text.grad[1].norm() == 0


def test_credit_preceding_keypoint_and_recover_at_actual_wrong_arrival():
    index = fork()
    bad = expand(index, 10, (30, 90), 12)
    demo = (10, 30, 50, 60, 70)
    first, back = d.corrections(index, 5, bad, [], demo, {70}, 12)
    assert first == d.Decision(5, (30,), 30, 1, 2, (50, 60, 70))
    assert back == d.Decision(5, (30, 90), 90, 4, 2, (50, 60, 70, 80), False, True)
    assert len(d.corrections(index, 5, bad, [], demo, {70}, 7)) == 1
    assert len(d.corrections(fork(False), 5, bad, [], demo, {70}, 12)) == 1
    with pytest.raises(ValueError, match="executor"):
        d.boundaries(index, Proposal((30, 90), (10, 30, 90), True))


def test_early_stop_overshoot_and_accepted_alternate():
    index = fork()
    demo = (10, 30, 50, 60, 70)
    early = expand(index, 10, (30,), 12)
    wrong = expand(index, 10, (30, 80), 12)
    alternate = expand(index, 10, (30, 90), 12)
    first, = d.corrections(index, 0, early, [alternate], demo, {70, 90}, 12)
    assert set(first.targets) == {50, 60, 70, 80, 90}
    with pytest.raises(ValueError, match="successful"):
        d.corrections(index, 0, alternate, [], demo, {70, 90}, 12)
    assert not d.corrections(index, 0, wrong, [], (), {70}, 12)[0].trusted
    late = expand(index, 10, (70, 30), 12)
    first = d.corrections(index, 0, late, [], demo, {70}, 12)[0]
    assert first.prefix == (70,) and first.stop and not first.targets


def test_selected_anchor_targets_only_verified_dispatches_and_safe_recoveries():
    graph = fork()
    demo = (10, 30, 50, 60, 70)
    bad = expand(graph, 10, (30, 90), 12)
    found = d.corrections(graph, 0, bad, [], demo, {70}, 12)
    targets = d.narrow_expert(found, bad, [], [30, 70])
    assert [t.targets for t in targets] == [(70,), (70,)]
    assert targets[1].recovery
    assert d.narrow_expert(found, bad, [], [30]) == []
    assert d.narrow_expert(found, bad, [expand(graph, 10, (30, 60, 70), 12)], [70])[0].targets == (60, 70)
    late = expand(graph, 10, (70, 30), 12)
    assert d.narrow_expert(d.corrections(graph, 0, late, [], demo, {70}, 12), late, [], [70])[0].stop


def test_selected_dagger_protects_correct_choices_and_ignores_endpoint_only_rows():
    model, m, state = toy()
    model.eval()
    state.geometry = decision_geometry(m.index, "cpu", 3.)
    groups = [[expand(m.index, start, seq, 7) for seq in ((), (4,), (3,), (4, 5), (3, 5, 6))]
              for start in (0, 2)]
    rows = [dict(eid=i, stops=[3], route=([0, 2, 3] if i == 0 else [2, 3])) for i in range(2)]
    batch = N(labels=torch.tensor([[m.index.column[3]]]*2), starts=[N(eid=0), N(eid=1)], rows=rows)
    config = d.OBJECTIVES["dagger-selected"]
    model.selection_weights.copy_(torch.tensor([1., 0.]))
    scores = torch.tensor([[0., 4., 1., 3., 2.], [0., 3., 4., 1., 2.]])
    stats = Counter()
    loss, proof = d.learn(model, state, batch, groups, scores, 572, 1, stats, True, objectives=config)
    config.verify(stats)
    assert stats["screened"] == 2 and stats["protected"] == stats["selected_wrong"] == 1
    assert proof["selected_slots"] == [1, 2] and all(t["owner"] == 0 for t in proof["expert"])
    assert all(t["targets"] == (3,) for t in proof["expert"])
    assert torch.isfinite(loss)
    loss.backward()
    groups[0][0] = groups[0][2]
    stats.clear()
    loss, _ = d.learn(model, state, batch, groups, scores, 572, 1, stats, True, objectives=config)
    assert stats["protected"] == 2 and not loss
    batch.labels = None
    stats.clear()
    loss, _ = d.learn(model, state, batch, groups, scores, 572, 1, stats, True, objectives=config)
    assert stats["without_demo"] == 2 and not loss


def test_split_actions_still_supply_credit_when_other_outcomes_differ():
    z = torch.randn(3, 4, requires_grad=True)
    hits = torch.tensor([[[0,0],[1,1],[1,0],[0,0]], [[0,1],[1,0],[1,1],[1,1]], [[0,0]]*4]).bool()
    active = torch.ones_like(z).bool()
    active[0, 3] = False
    loss, adv, info = d.group_loss(z.log_softmax(1), torch.arange(4).expand(3,-1), active, hits)
    assert info.tolist() == [True, True, False] and not adv[~active].any()
    loss.backward()
    assert z.grad[0, 1] < 0 < z.grad[0, 0]
    assert z.grad[1, 0] > 0 > z.grad[1, 3] and not z.grad[2].any()


def test_arrival_pairs_respect_executed_keypoints_and_repeated_locations():
    from keypoint_verifier import prefix_tree
    index = fork()
    starts = [N(eid=i, node=10) for i in range(4)]
    def plans(*seqs):
        return [expand(index, 10, seq, 12) for seq in seqs]
    groups = [
        plans((70, 30, 70, 60), (90,), (80,), (30,), ()),
        plans((70,), (30, 90), (70,), (70,), (70,)),
        plans(*[(70,)]*5),
        plans(*[(90,)]*5),
    ]
    stops = {0: {70}, 1: {70}, 2: {70}, 3: {50}}
    pairs, counts = d.arrival_pairs(index, starts, groups, stops, torch.zeros(4, 5), 12)
    d.OBJECTIVES["dagger-arrival"].verify(counts)
    assert counts["arrival_skipped"] == 2 and counts["arrival_protect"] == counts["arrival_fix"] == 1
    assert counts["arrival_selected"] == counts["arrival_passed"] == 1
    assert pairs[0] == (d.Arrival(0, 0, (70, 30, 70), 10), d.Arrival(0, 0, (70, 30, 70, 60), 11))
    assert pairs[1] == (d.Arrival(1, 0, (70,), 4), d.Arrival(1, 1, (30, 90), 4))
    cols, _, tree, last = prefix_tree(index, groups, starts, "cpu")
    rows, nodes = d.arrival_columns(pairs, (cols, tree, last), index)
    assert tree[rows, nodes].sum(1).tolist() == [11, 12, 5, 5]
    assert rows.tolist() == [0, 0, 1, 1]
    step = torch.zeros_like(cols, dtype=torch.float32, requires_grad=True)
    d.arrival_loss(step[rows, nodes], len(starts)).backward()
    assert step.grad[rows, nodes].tolist() == [-.125, .125, -.125, .125]
    assert step.grad.count_nonzero() == 4
    with pytest.raises(ValueError, match="physical history"):
        d.arrival_columns(pairs, (cols+1, tree, last), index)


def test_arrival_pairs_ignore_forced_or_missing_stops_and_keep_one_success():
    index = fork()
    starts = [N(eid=0, node=10)]
    scores = torch.tensor([[.1, .2, .8, .9, .3]])
    group = [expand(index, 10, seq, 4) for seq in [(70,), (), (90,), (90,), (70,)]]
    assert not d.arrival_pairs(index, starts, [group], {0: {70}}, scores, 4)[0]
    group[2] = expand(index, 10, (80,), 4)
    pairs, _ = d.arrival_pairs(index, starts, [group], {0: {70}}, scores, 4)
    assert [(p.slot, n.slot) for p, n in pairs] == [(4, 2)]
    with pytest.raises(ValueError, match="Unverified"):
        d.arrival_pairs(index, starts, [group], {0: set()}, scores, 4)
    with pytest.raises(ValueError, match="Unmatched"):
        d.arrival_pairs(index, starts, [group], {0: {70}}, scores * torch.nan, 4)


def test_arrival_uses_same_halt_evidence_as_inference_without_length_prior_gradient():
    net, m, state = toy()
    net.eval()
    group = [expand(m.index, 0, seq, 7) for seq in [(2, 4), (2,), (3,), (2,), (3,)]]
    starts = [N(eid=0, node=0)]
    pairs, counts = d.arrival_pairs(m.index, starts, [group], {0: {2}}, torch.zeros(1, 5), 7)
    loss, audit = d.learn_arrivals(net, state, pairs, counts, True)
    assert audit["evidence"] == [0., 0.]
    loss.backward()
    assert net.halt.weight.grad.norm() > 0 and net.navigation.count.weight.grad is None
    assert not d.learn_arrivals(net, state, [], Counter(), True)[0]


def test_choice_loss_accounts_for_prior_distinct_walks_and_homogeneous_rows():
    import keypoint_verifier as verifier
    z = torch.zeros(3, 4, requires_grad=True)
    ref = torch.zeros_like(z, requires_grad=True)
    last = torch.tensor([[0, 1, 1, 2]]*3)
    truth = torch.tensor([[0,1,1,1],[0,0,0,0],[1,1,1,1]])
    loss, mixed, valid, first, live = verifier.choice_loss(z, ref, truth, last, torch.tensor([2., 1.]))
    assert mixed.tolist() == [True, False, False]
    assert not first.any() and not live.any() and valid.sum() == 9
    loss.backward()
    assert z.grad[0,0] > 0 > z.grad[0,1] == z.grad[0,3] and not z.grad[0,2]
    assert not z.grad[1:].any() and ref.grad is None
    other = z.detach().clone().requires_grad_(True)
    loss = verifier.choice_loss(other, ref, truth*0, last, torch.tensor([2., 1.]))[0]
    loss.backward()
    assert not other.grad.any() and loss == 0


def test_equal_failures_and_equal_success_rates_have_exactly_zero_credit():
    z = torch.randn(4, 6, requires_grad=True)
    choices = torch.arange(4).expand(4, -1)
    active = torch.ones_like(choices).bool()
    active[-1, 3] = False
    hits = torch.zeros(4, 4, 2).bool()
    hits[1] = True
    hits[2, :, 1] = True
    hits[3, 0] = True
    hits[3, 2, 1] = True
    loss, adv, info = d.group_loss(z.log_softmax(1), choices, active, hits)
    assert info.tolist() == [False, False, False, True]
    assert not adv[:3].any() and adv[-1, 3] == 0
    loss.backward()
    assert not z.grad[:3].any() and z.grad[3, 0] < 0 < z.grad[3, 1]


def test_stop_credit_depends_on_sampled_actions_not_just_varying_outcomes():
    # First two actually compare STOP. The rest sample only movements,
    # including a padded zero and two sets of equally unsuccessful actions.
    choices = torch.tensor([[0, 1, 2], [1, 0, 2], [1, 2, 0], [1, 2, 3],
                            [1, 2, 3], [1, 2, 3]])
    active = torch.ones_like(choices).bool()
    active[2, 2] = False
    hits = torch.zeros(6, 3, d.CONTINUATIONS).bool()
    hits[:4, 0] = True
    valid_stop = torch.tensor([True, False, True, False, True, False])
    trusted = torch.tensor([False, False, False, False, True, False])
    stop = torch.zeros(6, 1, requires_grad=True)
    moves = torch.zeros(6, 3, requires_grad=True)
    logp = torch.cat((stop, moves.log_softmax(1)), 1).log_softmax(1)
    loss, adv, info = d.group_loss(logp, choices, active, hits)
    metrics = d.branch_outcomes(choices, active, hits, info, trusted, valid_stop)
    assert metrics == dict(gradient_batches=1, alternatives=17, continuations=17*d.CONTINUATIONS,
                           successes=4*d.CONTINUATIONS, informative=4, all_failed=2,
                           fallback=1, skipped=1, stop_sampled=2, stop_promoted=1,
                           stop_discouraged=1, moves_only_informative=2, missed_valid_stop=2,
                           missed_invalid_stop=1, all_failed_at_valid_stop=1)
    loss.backward()
    assert stop.grad[0] < 0 < stop.grad[1]
    assert stop.grad[2:].abs().max() < 1.e-6
    assert moves.grad[2:4].abs().sum() > 0
    assert not adv[4:].any() and not moves.grad[4:].any()
    extra, gap = d.omitted_stop_credit(logp.detach(), choices, active, hits, valid_stop)
    assert extra == 0 and gap.tolist() == pytest.approx([0., 0., 1., -2./3, 2., 0.])
    metrics = d.branch_outcomes(choices, active, hits, info, torch.zeros_like(trusted), valid_stop, gap)
    assert metrics["stop_extra_positive"] == 2 and metrics["stop_extra_negative"] == 1
    assert metrics["stop_only_signal"] == metrics["stop_only_win"] == 1
    assert metrics["all_failed"] == 2 and metrics["skipped"] == 1


def test_stop_probability_gradient_is_exact_for_fixed_movement_returns():
    # Cases include a successful and an unsuccessful immediate stop, both
    # ties, a sampled STOP, padding and a state with no available movement.
    stop = torch.tensor([-2., .3, .1, -.5, .6, 1., 0.], requires_grad=True)
    moves = torch.randn(7, 2, requires_grad=True)
    logp = torch.cat((stop[:, None], moves.log_softmax(1)), 1).log_softmax(1)
    choices = torch.tensor([[1, 2], [2, 1], [1, 2], [1, 2], [0, 2], [1, 0], [0, 1]])
    active = torch.ones_like(choices).bool()
    active[5:, 1] = False
    here = torch.tensor([True, False, True, False, True, True, False])
    hits = torch.zeros(7, 2, d.CONTINUATIONS).bool()
    hits[0, 1, 0] = True
    hits[1, 0] = hits[2] = hits[4, 0] = hits[5, 1] = True
    loss, gap = d.omitted_stop_credit(logp, choices, active, hits, here)
    assert gap.tolist() == [1.5, -1., 0., 0., 0., 2., 0.]
    loss.backward()
    p = stop.detach().sigmoid()
    torch.testing.assert_close(stop.grad, -p * (1-p) * gap / len(p))
    assert moves.grad.abs().max() < 1.e-7
    assert loss == 0 and not gap.requires_grad


def test_multitarget_action_mass_and_no_unsupported_gradient():
    idx = fork()
    logp = torch.tensor([[.1, .05, .25, .25, .10, .1, .05, .10]]).log().repeat(2, 1).requires_grad_()
    valid = d.Decision(0, (), 10, 0, 0, (30, 50))
    unknown = d.Decision(1, (), 10, 0, 0)
    loss, used = d.expert_loss(logp, [valid, unknown], idx)
    assert used.tolist() == [True, False]
    torch.testing.assert_close(loss, -torch.tensor(.5).log())
    loss.backward()
    assert not logp.grad[1].any() and torch.isfinite(logp.grad).all()


def test_real_pair_categories_and_both_directions_of_default_choice():
    yes = Proposal((3,), (0, 1, 2, 3), True)
    no = Proposal((4,), (0, 1, 3, 2, 4), True)
    obs = {u: ((u,), {1}, (u, u*u)) for u in range(5)}
    counts = Counter()
    pairs, _ = d.hard_pairs([[yes, no, no], [no, yes, yes]], [{3}, {3}], obs, counts, True, [[-.2, -1., -1.]]*2)
    assert len(pairs) == 2 and counts["lower_probability"] == 1
    for key in ("landmark_turn", "landmark_order", "within_room", "late_fork", "missed_stop"):
        assert counts[key] == 2
    assert counts["replace_default"] == counts["preserve_default"] == counts["only_alternative"] == 1
    logits = torch.zeros(2, 3, requires_grad=True)
    d.pair_loss(logits, pairs).backward()
    assert logits.grad[0, 0] < 0 < logits.grad[1, 0]
    assert not logits.grad[:, 2].any()


def test_different_prefix_lengths_replay_every_continuation_and_only_credit_fork():
    model, m, state = toy()
    model.eval()
    geom = decision_geometry(m.index, "cpu", 3.)
    tasks = [d.Decision(0, (), 0, 0, 0), d.Decision(1, (3,), 3, 1, 1),
             d.Decision(0, (2, 4), 4, 2, 2)]
    gen = torch.Generator().manual_seed(17)
    counts = Counter()
    loss, proof = d.branches(model, state, tasks, [{3, 5}, {5}], geom[1], gen, counts, True)
    assert proof["left"] == [7, 6, 5]
    assert proof["here"] == [0, 2, 3] and not proof["suffix_grad"]
    assert proof["stop_here"] == [False, False, False]
    assert counts["alternatives"] == 10 and counts["continuations"] == 20
    for cols, valid in zip(proof["action_columns"], proof["active"]):
        choices = [c for c, use in zip(cols, valid) if use]
        assert len(choices) == len(set(choices))
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_end_to_end_synthetic_fork_and_real_reachable_terminal_only():
    model, m, state = toy()
    model.eval()
    state.geometry = decision_geometry(m.index, "cpu", 3.)
    groups = [[expand(m.index, start, seq, 7) for seq in ((), (4,), (3,), (4, 5), (3, 5, 6))]
              for start in (0, 2)]
    rows = [dict(eid=i, stops=[3], route=([0, 2, 3] if i == 0 else [2, 3])) for i in range(2)]
    batch = N(labels=True, starts=[N(eid=0), N(eid=1)], rows=rows)
    stats = Counter()
    loss, proof = d.learn(model, state, batch, groups, torch.tensor([[0., 4., 1., 3., 2.]]*2),
                          572, 1, stats, True, objectives=d.OBJECTIVES["joint"])
    assert stats["dagger"] >= 2 and stats["forks"] and proof["branches"]["prefix"]
    loss.backward()
    assert model.navigation.query[1].weight.grad.abs().sum()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


@pytest.mark.parametrize("arm", ["grpo", "grpo-stop", "dagger"])
def test_single_objective_never_uses_other_method(arm, monkeypatch):
    model, m, state = toy()
    model.eval()
    state.geometry = decision_geometry(m.index, "cpu", 3.)
    groups = [[expand(m.index, start, seq, 7) for seq in ((), (4,), (3,), (4, 5), (3, 5, 6))]
              for start in (0, 2)]
    rows = [dict(eid=i, stops=[3], route=([0, 2, 3] if i == 0 else [2, 3])) for i in range(2)]
    batch = N(labels=True, starts=[N(eid=0), N(eid=1)], rows=rows)
    def forbidden(*args, **kwargs):
        pytest.fail("An isolated decision objective called the other method")
    monkeypatch.setattr(d, "branches" if arm == "dagger" else "expert_loss", forbidden)
    stats = Counter()
    config = d.OBJECTIVES[arm]
    loss, proof = d.learn(model, state, batch, groups, torch.tensor([[0., 4., 1., 3., 2.]]*2),
                          572, 1, stats, True, objectives=config)
    config.verify(stats)
    assert ("branches" in proof) == config.grpo
    assert ("expert" in proof) == config.dagger
    if config.grpo:
        assert not any(q["stop"] or q["targets"] for q in proof["branches"]["decisions"])
        assert stats["all_failed"] == stats["skipped"] + stats["stop_only_win"]
        assert ("stop_gap" in proof["branches"]) == config.compare_stop
        if config.compare_stop:
            assert stats["stop_checked"] == stats["forks"]
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())
    with pytest.raises(ValueError, match="objectives"):
        d.OBJECTIVES["joint"].verify(stats)


def test_frozen_generator_and_optimizer_do_not_change_in_verifier_only():
    import train_human_decisions as phase
    model = torch.nn.Module()
    model.lower = torch.nn.Linear(2, 1)
    model.critic = torch.nn.Linear(2, 1)
    ctx = N(net=model, maps=N(training=False), decision_phase=True)
    arm = N(module=model, parts={"language": list(model.lower.parameters()),
                                "critic": list(model.critic.parameters())})
    opt = torch.optim.AdamW(model.parameters(), lr=.01)
    x = torch.ones(2, 2)
    (model.lower(x)+model.critic(x)).sum().backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    old = {k: p.detach().clone() for k, p in model.named_parameters()}
    assert phase.isolate_critic(ctx, arm) == {"language": 0, "critic": 3}
    (model.lower(x)+model.critic(x)).sum().backward()
    opt.step()
    phase.t.check_frozen(ctx)
    for k, p in model.named_parameters():
        assert torch.equal(p, old[k]) == k.startswith("lower.")
        assert int(opt.state[p]["step"]) == (1 if k.startswith("lower.") else 2)


def test_fixed_candidates_check_includes_order_unattached_and_duplicates(tmp_path):
    import gzip
    import json
    import train_human_decisions as phase
    group = dict(scene="a", episode=1, nodes=[8], status="STOP",
                 ranking=dict(options=[[3], [8], [4], [5], [6]], complete=[True]*5))
    missing = dict(scene="a", episode=2, status="NO_ATTACHMENT")
    def write(*rows):
        with gzip.open(tmp_path/"trajectories.jsonl.gz", "wt") as file:
            file.writelines(json.dumps(r)+"\n" for r in rows)
    write(group, missing)
    previous = phase.proposals(tmp_path)
    assert previous["a", 2] is None
    group["ranking"]["options"].reverse()
    write(missing, group)
    assert phase.proposals(tmp_path) != previous
    write(group, group)
    with pytest.raises(ValueError, match="Duplicate"):
        phase.proposals(tmp_path)


def test_matched_coverage_does_not_count_selection_swaps_as_new_proposals():
    import train_human_decisions as phase
    original = dict(enumerate(["success", "misrank", "no_hit", "unattached", "success"]))
    updated = dict(enumerate(["misrank", "success", "success", "unattached", "no_hit"]))
    assert phase.paired_effect(original, updated, 5) == dict(
        n=5, success=2, reference=2, won=2, lost=2, coverage_gain=1, coverage_loss=1,
        both_covered=2, recovered=1, misranked=1)
    for key, value in [(3, "no_hit"), (0, "unexpected")]:
        with pytest.raises(ValueError):
            phase.paired_effect(original, {**updated, key: value}, 5)
    with pytest.raises(ValueError):
        phase.paired_effect(original, updated, 6)


def test_decision_trials_compare_with_zero_and_each_other_without_a_supervised_trial(tmp_path):
    import json
    import train_human_decisions as phase

    assert "supervised" not in d.OBJECTIVES
    def write(path, obj):
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(obj))
    for arm in ("dagger", "grpo"):
        trial = tmp_path/arm
        folder = trial/"B/joint"
        train = dict(examples={"r2r": 10}, points=25, added={}, batches=1, draw_epoch=8,
                     rates={}, batches_by_quarter_turn={}, revision="same", policy_gradient_batches=int(arm == "grpo"))
        write(trial/"config.json", dict(objective=arm, scheduled=train["examples"], batches=1,
                                        action_targets=25, grpo=arm == "grpo"))
        write(trial/"inherited.json", {"tag": "joint-07"})
        write(folder/"summary.json", dict(tag="joint-01", training=train))
        write(trial/"B/audits.jsonl", dict(step=1, seed=5, source="r2r", ids=["train"]))
        for split, n in (("r2r", 1839), ("val_seen", 778), ("rxr-en", 3669)):
            ref = trial/"control.json" if split == "r2r" else folder/f"best-eval/parent-{split}.json"
            actual = folder/("joint-01/analysis.json" if split == "r2r" else f"best-eval/analysis-{split}.json")
            labels = {"episodes": {str(i): "misrank" for i in range(n)}}
            write(ref, labels)
            write(tmp_path/"critic/B/zero-update"/f"analysis-{split}.json", labels)
            if arm == "grpo":
                labels["episodes"]["0"] = "success"
            write(actual, labels)
        phase.compare_trial(trial, arm)
        write(trial/"comparison.exit", 0)
        for metrics in json.loads((trial/"comparison.json").read_text()).values():
            assert "vs_supervised" not in metrics
            assert "vs_zero_update" in metrics
            if arm == "grpo":
                assert metrics["vs_dagger"]["won"] == 1



def test_no_change_to_generated_plans_when_recording_low_probability_alternatives():
    model, m, state = toy()
    model.eval()
    geometry = decision_geometry(m.index, "cpu", 3.)
    starts = [N(node=0), N(node=2)]
    for seed in (None, 724):
        likelihood = []
        with torch.no_grad():
            base = model.generate(state, starts, geometry, seed)
            actual = model.generate(state, starts, geometry, seed, likelihood=likelihood)
        assert actual == base and len(likelihood) == 2
        assert torch.tensor(likelihood).shape == (2, 5)
        assert torch.isfinite(torch.tensor(likelihood)).all()


def test_cannot_start_while_supervised_or_with_validation_tasks():
    import train_joint_endpoints as j
    arm = N(module=N(ordered=True, critic=N(route_verifier=True)), opt=None, matched_five=True)
    ctx = N(supervised_only=True, decision_phase=True)
    with pytest.raises(ValueError, match="forbidden"):
        j.update(ctx, arm, None, 1, False, False, False, {})
    ctx.supervised_only = False
    with pytest.raises(ValueError, match="explicit objectives"):
        j.update(ctx, arm, None, 1, False, False, False, {})
    ctx.objectives = d.OBJECTIVES["grpo"]
    ctx.train_ids = {"a"}
    ctx.maps = N(allowed={1}, unseen={2})
    for scene, eid in [(1, "held"), (2, "a")]:
        with pytest.raises(ValueError, match="checked training"):
            j.update(ctx, arm, N(scene=scene, starts=[N(eid=eid)]), 1, False, False, False, {}, step=1)


def test_verified_winner_must_be_selected_across_all_epochs(tmp_path):
    import json
    import train_human_decisions as phase

    parent = tmp_path/"B"
    folder = parent/"joint"
    (folder/"best-eval").mkdir(parents=True)

    def put(path, value):
        (tmp_path/path).write_text(json.dumps(value))
    for stage in ("preflight", "features", "fit", "verify", "B/verify", "select"):
        put(f"{stage}.exit", 0)
    with pytest.raises(ValueError, match="runner"):
        phase.selected_parent(parent)
    put("runner.exit", 0)
    put("config.json", dict(mode="human-supervised-ordered", ordered_read=phase.world.ARRIVAL_READ,
                             grpo=False, dagger=False, expansion=False, unique_instructions=30554,
                             scheduled={"r2r": 30554}, action_targets=109802, batches=2124))
    training = dict(examples={"r2r": 30554}, policy_gradient_batches=0, points=109802,
                    batches=2124, added={}, proposals={})
    rows = [dict(tag=f"joint-{i:02}", training=training,
                 r2r=dict(split="val_unseen", episodes=1839, counts={"success": n},
                          success=n/1839, spl=spl, ndtw=.3))
            for i, (n, spl) in enumerate([(900, .2), (900, .4), (800, .5)], 1)]
    (folder/"epochs.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    put("winner.json", dict(winner="B", checkpoint=str(folder/"best.pt")))
    put(folder/"selection.json", dict(stop=True, epochs=3, best=rows[1]["tag"]))
    put(folder/"best.json", rows[1])
    put(folder/"summary.json", rows[1])
    put(folder/"best-eval/checkpoint.json", dict(tag="joint-02"))
    assert phase.selected_parent(parent)[1]["tag"] == "joint-02"
    put(folder/"best.json", rows[-1])
    with pytest.raises(ValueError, match="disagrees"):
        phase.selected_parent(parent)
    put(folder/"best.json", rows[1])
    put("verify.exit", 1)
    with pytest.raises(ValueError, match="verify"):
        phase.selected_parent(parent)


def test_policy_critic_checks_lineage_replay_and_actual_updates(tmp_path):
    import json
    import train_human_decisions as phase

    def put(path, data):
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(data))

    policy = tmp_path/"decisions-grpo-peer"
    for run in (tmp_path, policy):
        folder = run/"B/joint"
        grpo = run == policy
        for stage in ("runner", "preflight", "features", "fit", "verify", "B/verify", "select"):
            put(run/f"{stage}.exit", 0)
        for name in ("roster.json", "B/trainable.json", "text-checks.json"):
            put(run/name, ["same"])
        config = dict(mode="human-supervised-ordered", grpo=grpo, dagger=False,
                      ordered_read=phase.world.ARRIVAL_READ, expansion=False, unique_instructions=30554,
                      scheduled={"r2r": 30554}, action_targets=109802, batches=2124)
        if grpo:
            (run/"decision-phase").write_text("grpo-peer\n")
            config.update(mode="human-decision-continuation", objective="grpo-peer", critic_only=False,
                          supervision_retained=True, roster_run=str(tmp_path), draw_offset=1, tag="joint-01",
                          initialized_from=str(tmp_path/"B/joint/best.pt"),
                          optimizer_from=str(tmp_path/"B/joint/best-state.pt"))
        put(run/"config.json", config)
        training = dict(examples=config["scheduled"], policy_gradient_batches=int(grpo), points=109802,
                        batches=2124, added={}, proposals={}, draw_epoch=2 if grpo else 1)
        if grpo:
            training["proposals"] = {"r2r": {"decisions": {"gradient_batches": 1}}}
        row = dict(tag="joint-01", training=training,
                   r2r=dict(split="val_unseen", episodes=1839, counts={"success": 900},
                            success=900/1839, spl=.4, ndtw=.3))
        put(folder/"epochs.jsonl", row)
        put(run/"winner.json", dict(winner="B", checkpoint=str(folder/"best.pt")))
        put(folder/"selection.json", dict(stop=True, epochs=1, best="joint-01"))
        put(folder/"best.json", row)
        put(folder/"summary.json", row)
        put(folder/"best-eval/checkpoint.json", dict(tag="joint-01"))
        put(folder/"best-eval/r2r/rollout.json", row["r2r"])
    with pytest.raises(ValueError, match="human supervision"):
        phase.selected_parent(policy/"B")
    original, winner, source = phase.continuation_source(policy/"B")
    assert not original["grpo"] and winner["training"]["draw_epoch"] == 2 and source == tmp_path
    with pytest.raises(ValueError, match="only to the choice critic"):
        phase.run(tmp_path, policy/"B", tmp_path/"trial", "dagger", from_supervised=True)
    put(policy/"roster.json", ["changed"])
    with pytest.raises(ValueError, match="input mismatch"):
        phase.continuation_source(policy/"B")
    put(policy/"roster.json", ["same"])
    put(folder/"best-eval/r2r/rollout.json", dict(row["r2r"], counts={"success": 1}, success=1/1839))
    with pytest.raises(ValueError, match="replay"):
        phase.continuation_source(policy/"B")
    put(folder/"best-eval/r2r/rollout.json", row["r2r"])
    row["training"]["policy_gradient_batches"] = 0
    put(folder/"epochs.jsonl", row)
    with pytest.raises(ValueError, match="policy updates"):
        phase.continuation_source(policy/"B")


def test_random_masks_resume_the_completed_specialist_even_if_it_did_not_win(tmp_path):
    import json
    import train_human_decisions as phase

    def put(p, data):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data))

    continuation = tmp_path/"decisions-masked"
    for run in (tmp_path, continuation):
        child = run == continuation
        folder = run/"B/joint"
        for s in ("runner", "preflight", "features", "fit", "verify", "B/verify", "select"):
            put(run/f"{s}.exit", 0)
        for name in ("roster.json", "B/trainable.json", "text-checks.json"):
            put(run/name, ["same"])
        cfg = dict(mode="human-supervised-ordered", grpo=False, dagger=False, expansion=False,
                   unique_instructions=30554, batches=2124, scheduled={"r2r": 30554},
                   action_targets=109802, ordered_read=phase.world.ARRIVAL_READ)
        training = dict(examples=cfg["scheduled"], points=109802, batches=2124, added={},
                        proposals={}, policy_gradient_batches=0)
        if child:
            (run/"decision-phase").write_text("masked")
            cfg.update(mode="human-supervised-extension", objective="masked", critic_only=False,
                       supervision_retained=True, roster_run=str(tmp_path), tag="joint-01",
                       initialized_from=str(tmp_path/"B/joint/best.pt"),
                       optimizer_from=str(tmp_path/"B/joint/best-state.pt"),
                       draw_offset=1, end_epoch=1, rates=phase.RATES)
            training.update(draw_epoch=2, rates=phase.RATES)
        score = 900 - int(child)
        row = dict(training=training, tag="joint-01",
                   r2r=dict(split="val_unseen", episodes=1839, counts={"success": score},
                            success=score/1839, spl=.4, ndtw=.3))
        put(run/"config.json", cfg)
        put(run/"winner.json", dict(winner="B", checkpoint=str(folder/"best.pt"), beats_parent=False))
        put(folder/"selection.json", dict(stop=True, epochs=1, best="joint-01"))
        for name in ("epochs.jsonl", "best.json", "summary.json"):
            put(folder/name, row)
        put(folder/"best-eval/checkpoint.json", dict(tag="joint-01"))
        put(folder/"best-eval/r2r/rollout.json", row["r2r"])
    _, summary, roster = phase.continuation_source(continuation/"B", masked=True)
    assert roster == tmp_path and phase.draw_epoch(summary) == 2
    assert summary["r2r"]["counts"]["success"] == 899
    put(continuation/"config.json", dict(cfg, optimizer_from=str(tmp_path/"wrong")))
    with pytest.raises(ValueError, match="descend"):
        phase.continuation_source(continuation/"B", masked=True)
    put(continuation/"config.json", dict(cfg, draw_offset=0))
    with pytest.raises(ValueError, match="schedule"):
        phase.continuation_source(continuation/"B", masked=True)


def test_wrong_epoch_adam_moments_are_rejected(tmp_path):
    import train_human_decisions as phase
    (tmp_path/"joint").mkdir()
    torch.save(dict(tag="joint-01", weights={}), tmp_path/"joint/best.pt")
    torch.save(dict(tag="joint-03", weights={}), tmp_path/"joint/best-state.pt")
    with pytest.raises(ValueError, match="Wrong selected epoch"):
        phase.restore_selected(None, None, tmp_path, dict(tag="joint-01"))


def test_replay_skips_completed_controls_without_training(tmp_path, monkeypatch):
    import json
    import train_human_decisions as phase

    out = tmp_path/"controls"
    parent = tmp_path/"old/B"
    for name in phase.CONTROLS:
        path = out/name/"B/joint"
        path.mkdir(parents=True)
        if name == "grpo":
            (path/"best-eval").mkdir()
        (out/name/"inherited.json").write_text('{"tag":"joint-07"}')
        for key in ("text-checks", "roster"):
            (out/name/f"{key}.json").write_text("[]")
            (tmp_path/f"{key}.json").write_text("[]")
    (out/"archive.path").write_text(str(parent))
    for key in ("trial-dagger.exit", "dagger/comparison.exit", "dagger/comparison.json"):
        (out/key).write_text(json.dumps(0))
    ctx = N()
    arm = N(module=torch.nn.Linear(2, 2), opt=N(state={}))
    monkeypatch.setattr(phase, "verified_training", lambda *a: None)
    monkeypatch.setattr(phase, "sources", lambda *a, **kw: ({}, {"tag":"joint-07"}, tmp_path))
    def restore(context, trial, path, summary, *, fresh):
        assert path == parent and fresh
        context.archive = summary["tag"]
        return summary
    monkeypatch.setattr(phase, "restore_selected", restore)
    monkeypatch.setattr(phase.human, "make_training_arm", lambda *a, **kw: (ctx, arm))
    monkeypatch.setattr(phase.human, "verify_inputs", lambda *a: None)
    for key in ("set_per_process_memory_fraction", "empty_cache", "reset_peak_memory_stats", "max_memory_allocated"):
        monkeypatch.setattr(torch.cuda, key, lambda *a: 0)
    seen = []
    def verify(root, ref, folder, name, context, trial):
        assert context.archive == "joint-07"
        assert trial.folder == folder/name/"B/joint"
        assert context.objectives == d.OBJECTIVES[name]
        seen.append((name, context.resume_train_probes))
    monkeypatch.setattr(phase, "verify_trial", verify)
    monkeypatch.setattr(phase.world, "paired_epoch", lambda *a: pytest.fail("training"))
    phase.finish_controls(tmp_path, parent, out, tmp_path, tmp_path)
    assert seen == [("grpo", True), ("critic", False)]


def test_partial_probe_traces_are_complete_and_match_score_inputs(tmp_path):
    import gzip
    import json
    from train_k4 import join_probe_traces

    old, new = tmp_path/"old", tmp_path/"new"
    rows = [dict(episode=i, nodes=[i+1]) for i in (1, 2)]
    for directory, row in zip([old, new], rows):
        directory.mkdir()
        with gzip.open(directory/"trajectories.jsonl.gz", "wt") as stream:
            print(json.dumps(dict(row, decisions=[])), file=stream)
    paths = new/"paths.jsonl"
    paths.write_text("".join(json.dumps(r)+"\n" for r in reversed(rows)))
    with pytest.raises(ValueError, match="scored path"):
        join_probe_traces(old, new)
    paths.write_text("".join(json.dumps(r)+"\n" for r in rows))
    join_probe_traces(old, new)
    with gzip.open(new/"trajectories.jsonl.gz", "rt") as stream:
        assert [json.loads(row)["episode"] for row in stream] == [1, 2]


@pytest.mark.parametrize("objective", ["grpo", "grpo-stop", "grpo-peer", "supervised", "masked", "masked-next",
                                      "dagger-selected", "critic-choice", "grpo-paired", "full-next"])
def test_continuation_reuses_selected_moments_and_only_requested_objective(tmp_path, monkeypatch, objective):
    import json
    import train_human_decisions as phase

    run = tmp_path/"human"
    next_mask = objective in ("masked-next", "full-next")
    parent = run/"decisions-masked/B" if next_mask else run/"B"
    folder = parent/"joint"
    out = parent.parent/"continuation-02" if next_mask else run/f"decisions-{objective}"
    (folder/"best-eval/r2r").mkdir(parents=True)
    (out/"B").mkdir(parents=True)
    (out/"B/baseline").symlink_to(tmp_path/"archive")
    if next_mask:
        objective = "masked" if objective == "masked-next" else "supervised"
        (parent.parent/"decision-phase").write_text("masked")
    old = dict(unique_instructions=1, reference_metrics=str(tmp_path/"archive/joint/summary.json"))
    for path in (out, run):
        (path/"B").mkdir(exist_ok=True)
        for file in ("config.json", "B/config.json", "text-checks.json", "B/trainable.json", "roster.json"):
            (path/file).write_text(json.dumps(old))
    model = torch.nn.Module()
    model.lower = torch.nn.Linear(2, 2).requires_grad_(False).eval()
    model.reader = torch.nn.Linear(2, 1)
    if objective == "grpo-paired":
        model.critic = torch.nn.Linear(2, 1)
    if objective == "critic-choice":
        model.map_encoder = torch.nn.Linear(2, 2)
        model.critic = torch.nn.Linear(2, 1)
    opt = torch.optim.AdamW([dict(name="policy", params=model.reader.parameters())])
    model.reader(torch.ones(2, 2)).sum().backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    target = model.reader.weight.detach().clone()
    summary = dict(tag="joint-08", training=dict(draw_epoch=8), r2r=dict(counts=dict(success=1097)))
    if next_mask:
        summary.update(tag="joint-01", training=dict(draw_epoch=9))
    state = dict(tag=summary["tag"], weights=model.state_dict())
    torch.save(state, folder/"best.pt")
    torch.save(dict(**state, optimizer=opt.state_dict()), folder/"best-state.pt")
    with torch.no_grad():
        model.reader.weight.zero_()
    opt.state.clear()
    ctx = N(net=model, out=out/"B", maps=N(training=False, memories={}), supervised_only=True,
            data=[N(starts=[N(eid="a")])], end_epoch=None)
    arm = N(module=model, opt=opt, lr_schedule=True)
    if objective == "critic-choice":
        arm.parts = {"critic": list(model.critic.parameters()), "policy": list(model.reader.parameters())}
        monkeypatch.setattr(phase, "critic_comparison", lambda *args: None)
    def selected(p, *, archive=False):
        assert p == parent and not archive
        return old, summary
    monkeypatch.setattr(phase, "selected_parent", selected)
    if next_mask:
        def next_epoch(p, *, masked):
            assert p == parent and masked
            return old, summary, run
        monkeypatch.setattr(phase, "continuation_source", next_epoch)
    monkeypatch.setattr(phase.human, "make_training_arm", lambda *a, **kw: (ctx, arm))
    monkeypatch.setattr(phase.world, "audit", lambda *args: dict(success=1097))
    called = []
    def check_fit(root, reference, path, arms, epoch):
        assert reference == parent and path == out and epoch == 0
        assert arms[0][1] is arm and arms[0][0] is ctx
        assert ctx.draw_offset == (9 if next_mask else 8)
        if objective in ("supervised", "masked"):
            assert not ctx.decision_phase and ctx.supervised_only
            assert ctx.epoch_probes and ctx.end_epoch == (1 if next_mask or objective == "masked" else 4)
            assert hasattr(ctx, "description_sampler") == (objective == "masked")
            assert ctx.objectives == d.SUPERVISED
        elif objective in phase.REFINEMENTS:
            assert ctx.end_epoch == 1 and ctx.decision_phase and not ctx.supervised_only
            assert ctx.objectives == d.OBJECTIVES[objective]
            if objective == "grpo-paired":
                assert ctx.epoch_probes and model.reader.weight.requires_grad
                assert not ctx.reference_critic.weight.requires_grad and model.critic.weight.requires_grad
                assert torch.equal(ctx.reference_critic.weight, model.critic.weight)
            if objective == "critic-choice":
                assert ctx.reference_critic is not model.critic
                assert not ctx.reference_critic.weight.requires_grad and model.critic.weight.requires_grad
                assert not model.reader.weight.requires_grad and not model.map_encoder.weight.requires_grad
                assert (ctx.out/"zero-update/r2r").resolve() == folder/"best-eval/r2r"
        else:
            assert ctx.end_epoch is None
            assert ctx.decision_phase and not ctx.supervised_only
            assert ctx.objectives == d.Objectives(grpo=True, compare_stop=objective == "grpo-stop",
                                                 peer=objective == "grpo-peer")
        assert torch.equal(model.reader.weight, target)
        assert opt.state[model.reader.weight]["step"].item() == 1
        called.append(True)
    monkeypatch.setattr(phase.world, "train_and_evaluate", check_fit)
    for name in ("critic", "joint", "controls"):
        with pytest.raises(ValueError, match="one tested"):
            phase.run(tmp_path, parent, out, name, from_supervised=True)
    with pytest.raises(ValueError, match="only to the choice critic" if next_mask else "Separate rosters"):
        phase.run(tmp_path, parent, out, "grpo", from_supervised=True, roster_run=tmp_path)
    phase.run(tmp_path, parent, out, objective, from_supervised=True)
    assert called == [True]
    cfg = json.loads((out/"config.json").read_text())
    assert cfg["optimizer_from"] == str(folder/"best-state.pt") and cfg["draw_offset"] == (9 if next_mask else 8)
    if next_mask:
        assert cfg["demonstration_input"] == ("random mask" if objective == "masked" else "full")
        assert cfg["end_epoch"] == 1 and cfg["roster_run"] == str(run)
    if objective == "masked":
        assert cfg["description_mask"]["full_probability"] == 1 / 3
        assert cfg["mask_round"] == (2 if next_mask else 1)
        assert cfg["roster_run"] == str(run)
        assert not any(cfg["description_mask"][key] for key in ("online", "calibration", "evaluation"))
    else:
        assert "description_mask" not in cfg
    assert cfg["supervision_retained"] == (objective != "critic-choice")
    assert cfg["grpo"] == (cfg["online_policy_weight"] > 0) == objective.startswith("grpo")
    assert cfg["compare_omitted_stop"] == (objective == "grpo-stop")
    assert cfg["peer_weight"] == (d.PEER_WEIGHT if objective == "grpo-peer" else 0.)
    assert cfg["dagger"] == (objective in ("dagger-selected", "grpo-paired"))
    assert cfg["selected_and_greedy_failed"] == (objective == "dagger-selected")
    if objective == "grpo-paired":
        assert (cfg["interval"], cfg["continuations"], cfg["max_continuations"]) == (1, 4, 8)
    assert cfg["fixed_calibration"] == cfg["critic_only"] == (objective == "critic-choice")
    assert not cfg["hard_pairs"] and cfg["hard_pair_weight"] == 0
    assert cfg["dagger_weight"] == (d.DAGGER_WEIGHT if cfg["dagger"] else 0.)


def test_extension_panel_rejects_leaks_and_counts_closed_loop_outcomes(tmp_path, monkeypatch):
    import train_route_world as world
    ids = {src: {f"{src}/{i}": {"success": i % 2 == 0} for i in range(1024)}
           for src in ("rxr", "r2r")}
    ctx = N(c={}, maps=N(), pools=ids, train_ids=set(ids["r2r"]) | set(ids["rxr"]))
    arm = N(module=torch.nn.Linear(2, 1))
    def rollout(c, net, maps, pools, dest):
        assert not net.training and not torch.is_grad_enabled()
        dest.mkdir(exist_ok=True)
        world.t.write(dest/"metrics.json", ids)
        return {s: dict(n=1024, success=.5) for s in ids}
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda device: None)
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda state, device: None)
    monkeypatch.setattr(world.t.k, "probes", rollout)
    monkeypatch.setattr(world.t, "check_frozen", lambda ctx: None)
    world.measure_fit(ctx, arm, tmp_path)
    assert world.t.read(tmp_path/"fit-probes.json")["results"]["rxr"]["success_count"] == 512
    ctx.train_ids.remove("rxr/13")
    with pytest.raises(ValueError, match="outside"):
        world.measure_fit(ctx, arm, tmp_path)


def test_live_roster_never_needs_a_selected_policy_for_archived_controls(tmp_path, monkeypatch):
    import json
    import train_human_decisions as phase
    parent = tmp_path/"runs"/phase.ARCHIVE/"B"
    roster = tmp_path/"human"
    roster.mkdir()
    (roster/"config.json").write_text(json.dumps(dict(mode="human-supervised-ordered",
        unique_instructions=30554, reference_metrics=str(parent/"joint/summary.json"))))
    seen = []
    def selected(path, *, archive=False):
        seen.append((path, archive))
        return {}, {"tag": "joint-07"}
    monkeypatch.setattr(phase, "selected_parent", selected)
    _, best, actual = phase.sources(tmp_path, parent, roster, trial=True)
    assert seen == [(parent, True)] and best["tag"] == "joint-07" and actual == roster
    (roster/"user-paused.json").touch()
    with pytest.raises(ValueError):
        phase.sources(tmp_path, parent, roster, trial=True)


def test_interleaving_rebinds_both_maps_and_separates_same_named_graphs():
    import train_human_decisions as phase
    first, second = fork(), fork()
    cache = phase.GraphCache(limit=1)
    g1, g2 = {"room": 1}, {"room": 2}
    first._metric_edges, second._metric_edges = 1, 2
    for graph, store in ((first, g1), (first, g1), (second, g2)):
        cache.visit(N(index=graph, rows=graph.rows, scene="room"), store)
    assert not g1 and g2 and not hasattr(first, "_metric_edges") and second._metric_edges == 2
    cache.clear()
    assert not g2 and cache.used == 0
    ctx = N(maps=N(), endpoint_maps=N())
    for model in (object(), object()):
        phase.world.bind(ctx, N(module=N(map_encoder=model)))
        assert ctx.maps.model is ctx.endpoint_maps.model is model


def test_evicted_training_graph_rebuilds_the_original_distances_and_events():
    import train_human_decisions as phase
    import keypoint_policy_pair as pair
    from test_keypoint_world import scene
    from keypoint_world import prepare_scene
    m = scene()
    m.scene = "room"
    ctx = N(geometry={}, graph_cache=phase.GraphCache(), net=N(radius=3.),
            maps=N(allowed={"room"}, unseen=set()))
    expected = decision_geometry(m.index, m.xyz.device, 3.)
    reference = prepare_scene(m)
    for _ in range(2):
        actual = pair.geometry(ctx, m)
        assert pair.geometry(ctx, m) is actual
        for x, y in zip((*actual, *m.index._route_observations), (*expected, *reference), strict=True):
            assert torch.equal(x, y)
        ctx.graph_cache.clear()


def test_archive_controls_never_attach_moments_from_latest_epoch(tmp_path):
    import train_human_decisions as phase
    archive = tmp_path/phase.ARCHIVE
    parent = archive/"B"
    folder = parent/"joint"
    folder.mkdir(parents=True)
    (archive/"user-paused.json").write_text('{"epoch":10}')
    model = torch.nn.Module()
    model.lower = torch.nn.Linear(2, 2).requires_grad_(False).eval()
    model.reader = torch.nn.Linear(2, 1)
    opt = torch.optim.AdamW([dict(name="policy", params=model.reader.parameters())])
    arm = N(module=model, opt=opt, lr_schedule=True)
    ctx = N(net=model, maps=N(training=False), decision_phase=True)
    original = model.reader.weight.detach().clone()
    inherited = model.lower.weight.detach().clone()
    torch.save(dict(tag="joint-07", weights=model.state_dict()), folder/"best.pt")
    with torch.no_grad():
        model.lower.weight.add_(1.)
        model.reader.weight.add_(42.)
    torch.save(dict(tag="joint-09", weights=model.state_dict(), optimizer={}), folder/"latest.pt")
    proof = phase.restore_selected(ctx, arm, parent, dict(tag="joint-07"), fresh=True)
    assert torch.equal(model.reader.weight, original)
    assert torch.equal(model.lower.weight, inherited)
    assert not model.lower.weight.requires_grad
    assert proof["optimizer_states"] == 0 and proof["optimizer_from"] is None
    assert proof["initialized_from"] == str(folder/"best.pt")
    assert opt.param_groups[0]["lr"] == phase.RATES["policy"]
    assert (archive/"user-paused.json").exists()
    with pytest.raises(ValueError, match="active supervised"):
        phase.selected_parent(parent)
    with pytest.raises(ValueError, match="archive"):
        phase.selected_parent(tmp_path/"other"/"B", archive=True)
    with pytest.raises(ValueError, match="separate roster"):
        phase.run(tmp_path, parent, tmp_path/"trial", objective="dagger")
    model.reader(torch.ones(1, 2)).sum().backward()
    opt.step()
    phase.t.check_frozen(ctx)
    assert torch.equal(model.lower.weight, inherited)
    with pytest.raises(ValueError, match="fresh"):
        phase.restore_selected(ctx, arm, parent, dict(tag="joint-07"), fresh=True)

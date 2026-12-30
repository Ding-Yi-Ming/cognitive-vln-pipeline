"""The route critic consumes physical observations without goal information."""

from types import SimpleNamespace

import pytest
import torch
from keypoint_comparison import ArrivalCritic
from keypoint_plan import decision_geometry
from keypoint_ranking import Proposal, targets
from keypoint_verifier import (RouteCritic, fit_selection, matched_walks, prefix_labels, prefix_tree,
                               read_instances, train_evidence, verification_loss)
from test_keypoint_ordered import setup

MODEL = dict(hidden_dim=16, attention_heads=4, dropout=0., text_dim=16)


def walk(*nodes, complete=True):
    return Proposal((nodes[-1],), nodes, complete)


def case():
    _, m, state = setup()
    m.regions = torch.arange(len(m.members))
    m.passages = torch.empty(2, 0, dtype=torch.long)
    state.geometry = decision_geometry(m.index, m.rows.device, 3.)
    state.joint_words = state.joint_words.detach().requires_grad_()
    state.valid[0, -1] = False
    first = [walk(0, 2, 3, 5), walk(0, 2, 4, 5), walk(0, 2), walk(0, 2, 3, 5), walk(0)]
    other = [walk(2, 3), walk(2, 4, 5), walk(2, 4), walk(2), walk(2, 3, 5, complete=False)]
    starts = [SimpleNamespace(eid=i, node=u, rotation=(0, 0, 0, 1)) for i, u in enumerate((0, 2))]
    scorer = RouteCritic(MODEL, 32).eval()
    with torch.no_grad():
        scorer.predict[-1][-1].weight.normal_()
    return m, state, [first, other], starts, scorer


def test_object_read_is_independent_of_the_site_key_and_can_abstain():
    query = torch.zeros(2, 1, 16, requires_grad=True)
    items = torch.randn(2, 1, 4, 16, requires_grad=True)
    seen = torch.tensor([[[True, False, True, False]], [[False]*4]])
    view = read_instances(query, items, seen)
    # A neutral query gives equal mass to each visible instance and the null.
    torch.testing.assert_close(view[0], (items[0, :, 0] + items[0, :, 2])/3)
    assert view[1].count_nonzero() == 0
    view.sum().backward()
    assert query.grad[0].norm() > 0 and query.grad[1].count_nonzero() == 0
    assert items.grad[seen].norm() > 0 and items.grad[~seen].count_nonzero() == 0


def test_object_attention_tiles_preserve_every_prefix_and_both_gradients():
    import torch.nn.functional as F
    q = torch.randn(5, 319, 16, requires_grad=True)
    x = torch.randn(5, 319, 4, 16, requires_grad=True)
    seen = torch.rand(5, 319, 4) > .35
    seen[:, -1] = False
    values = F.pad(x, (0, 0, 1, 0))
    expected = F.scaled_dot_product_attention(
        q[:, :, None], F.layer_norm(values, (16,)), values,
        F.pad(seen, (1, 0), value=True)[:, :, None]).squeeze(2)
    tiled = read_instances(q, x, seen)
    torch.testing.assert_close(tiled, expected)
    grad = torch.randn_like(q)
    for a, b in zip(torch.autograd.grad(tiled, (q, x), grad),
                    torch.autograd.grad(expected, (q, x), grad), strict=True):
        torch.testing.assert_close(a, b)


def test_policy_reliability_is_learned_from_distinct_mixed_pairs():
    scores = torch.tensor([[0., 0., 1.], [1., 1., 2.], [1., 2., -2.]])
    good = torch.tensor([[1, 0, 0], [1, 0, 0], [0, 1, 0]])
    keep = torch.tensor([[True, True, False], [True, True, False], [True, True, True]])
    beta, stats = fit_selection(scores, good, keep)
    assert stats["mixed"] == 3 and stats["pairs"] == 4
    assert beta.min() > 0
    # Ineligible duplicates and all-wrong groups have no preference to teach.
    scores[~keep] = 99.
    z = torch.zeros(1, 3)
    adjusted, _ = fit_selection(torch.cat((scores, z)), torch.cat((good, z)),
                                torch.cat((keep, ~z.bool())))
    torch.testing.assert_close(adjusted, beta)
    flipped, _ = fit_selection(scores, 1 - good, keep)
    torch.testing.assert_close(flipped, -beta)
    with pytest.raises(ValueError, match="mixed"):
        fit_selection(scores, torch.zeros_like(good), keep)


def test_selection_survives_checkpoint_and_restores_identity_only_for_older_weights():
    net, _, _ = setup()
    logits = torch.tensor([[0., 1., -1.], [1., 2., 4.]])
    assert torch.equal(net.selection_scores(logits), logits.sigmoid())
    net.selection_weights.copy_(torch.tensor([.8, 1.2]))
    assert net.selection_scores(logits).argmax(-1).tolist() == [0, 2]
    saved = net.state_dict()
    assert "selection_weights" not in dict(net.named_parameters())
    restored, _, _ = setup()
    restored.load_state_dict(saved, strict=True)
    assert torch.equal(restored.selection_scores(logits), net.selection_scores(logits))
    del saved["selection_weights"]
    with pytest.raises(RuntimeError, match="selection_weights"):
        restored.load_state_dict(saved, strict=True)
    saved._metadata[""]["version"] = 1
    restored.load_state_dict(saved, strict=True)
    assert torch.equal(restored.selection_scores(logits), logits.sigmoid())


def test_comparison_rejects_unseen_scenes_before_reading_them(tmp_path):
    import train_route_world as w
    net, _, _ = setup()
    b = SimpleNamespace(scene="held", starts=[SimpleNamespace(eid=1)]*12, source="rxr")
    ctx = SimpleNamespace(maps=SimpleNamespace(allowed={"held"}, unseen={"held"}),
                          data=[b], out=tmp_path)
    with pytest.raises(ValueError, match="training scenes"):
        w.calibrate_selection(ctx, net)


def test_diverge_rejoin_duplicate_and_zero_edge_stop():
    m, state, groups, starts, critic = case()
    cols, parent, visible, ends = prefix_tree(m.index, groups, starts, m.rows.device)
    assert m.rows[cols[0]].tolist() == [0, 2, 3, 5, 4, 5]
    assert parent[0].tolist() == [0, 0, 1, 2, 1, 4]
    assert ends[0].tolist() == [3, 5, 1, 3, 0]
    assert visible[0, 5].tolist() == [True, True, False, False, True, True]
    inputs = critic.inputs(state, groups, state.geometry[1], starts)
    logits, steps = critic(*inputs, return_steps=True)
    assert logits.isfinite().all() and torch.equal(logits, steps.gather(1, ends))
    assert logits[0, 0] == logits[0, 3] and logits[0, 0] != logits[0, 1]
    # An arbitrary new suffix cannot retroactively explain earlier evidence.
    changed = list(inputs)
    changed[6] = inputs[6].clone()
    changed[6][0, 2] += torch.randn(16)
    after, _ = critic(*changed, return_steps=True)
    assert after[0, 0] != logits[0, 0]
    assert torch.equal(after[0, [1, 2, 4]], logits[0, [1, 2, 4]])
    permuted = [list(reversed(g)) for g in groups]
    other = critic(*critic.inputs(state, permuted, state.geometry[1], starts))
    torch.testing.assert_close(other, logits.flip(-1))


def test_egocentric_turns_local_objects_text_and_no_generator_shortcut():
    m, state, groups, starts, critic = case()
    x = critic.inputs(state, groups, state.geometry[1], starts)
    # Start facing -Z, arrive at 2, then take a right vs a left turn.
    assert x[7][0, 2, 1] > 0 and x[7][0, 4, 1] < 0
    assert x[10][0, 1].any()
    v = critic(*x)
    words, local, native, hidden, intent = torch.autograd.grad(
        v.sum(), (state.joint_words, m.local, m.native, state.nodes, state.task),
        allow_unused=True)
    # Only the previous node and word tokens are reused. The arrival at
    # row 5 is terminal on every walk and never a predecessor.
    assert hidden[:, m.index.column[5]].norm() == 0
    assert hidden[:, m.index.column[2]].norm() > 0
    assert intent[:, 0].norm() == 0 and intent[:, 1:].norm() > 0
    assert words[0, :-1].norm() > 0 and words[0, -1].norm() == 0
    assert local[2].norm() > 0 and native[[1, 8]].norm() > 0
    # Preserve the old optimizer's tensor order, shapes and names.
    previous = ArrivalCritic(MODEL, 32)
    previous.load_state_dict(critic.state_dict(), strict=True)
    assert [n for n, _ in previous.named_parameters()] == [n for n, _ in critic.named_parameters()]


def test_prefix_supervision_marks_already_successful_stops_and_ignores_incomplete():
    m, state, groups, starts, critic = case()
    x = critic.inputs(state, groups, state.geometry[1], starts)
    stops = {0: {3, 5}, 1: {4}}
    labels = targets(groups, starts, stops)
    hits, valid = prefix_labels(m.index, x, groups, starts, stops, labels[1])
    assert hits[0].tolist() == [False, False, True, True, False, True]
    assert valid[0].tolist() == [False, False, True, False, True, True]
    assert not valid[1].any()
    sample = x, *labels
    batch = SimpleNamespace(starts=starts)
    examples = [sample, sample]
    supervision, proof = train_evidence(critic, state, batch, groups, stops, examples, {}, True)
    assert (proof["prefixes"], proof["successes"]) == (3, 2)
    detached = verification_loss(critic, examples, supervision, True)
    detached.backward()
    assert critic.predict[-1][-1].weight.grad.norm() > 0
    assert state.joint_words.grad is m.local.grad is None
    critic.requires_grad_(False)
    verification_loss(critic, examples, supervision, False).backward()
    assert m.local.grad.norm() > 0 and state.joint_words.grad.norm() > 0


def test_reciprocal_commands_require_identical_pose_disjoint_labels_and_valid_walks():
    m, _, _, _, _ = case()
    starts = [SimpleNamespace(eid=i, node=0, rotation=(0, 0, 0, int(i != 2))) for i in range(3)]
    rows = [dict(stops=[3], route=[0, 2, 3]), dict(stops=[4], route=[0, 2, 4]),
            dict(stops=[5], route=[0, 2, 3, 5])]
    b = SimpleNamespace(scene="one", labels=True, rows=rows, starts=starts)
    paired = matched_walks([b], {"one": m}, 4)
    assert set(paired) == {0, 1} and paired[0] is paired[1]
    truth, keep = targets([paired[0], paired[1]], starts[:2], {0: {3}, 1: {4}})
    assert keep.all() and torch.equal(truth[0], 1 - truth[1])
    rows[0]["stops"].append(4)
    assert not matched_walks([b], {"one": m}, 4)
    rows[0] = dict(stops=[3], route=[0, 3])
    with pytest.raises(ValueError, match="Unverified"):
        matched_walks([b], {"one": m}, 4)


def test_verifier_only_hides_the_parent_on_training_contrasts():
    m, state, groups, starts, critic = case()
    x = critic.inputs(state, groups, state.geometry[1], starts)
    targets_for_walk = targets(groups, starts, {0: {3, 5}, 1: {4}})
    samples = [(tuple(z.detach().clone() for z in x), *targets_for_walk) for _ in range(3)]
    for inputs, _, _ in samples:
        for j in (3, 6, 8, 11, 12):
            inputs[j].requires_grad_()
    y, valid = prefix_labels(m.index, x, groups, starts, {0: {3, 5}, 1: {4}}, targets_for_walk[1])
    seen = []
    hook = critic.register_forward_pre_hook(lambda _m, args: seen.append(args))
    for detach in (True, False):
        seen.clear()
        critic.requires_grad_(detach)
        loss = verification_loss(critic, samples[:2], (y, valid, samples[2]), detach)
        loss.backward()
        assert len(seen) == 3
        for i, (record, sample) in enumerate(zip(seen, samples, strict=True)):
            assert all(torch.equal(a, b) for a, b in zip(record[:-1], sample[0][:-1], strict=True))
            assert bool(record[-1].count_nonzero()) == (i == 0)
            assert sample[0][-1].count_nonzero() > 0
            if detach:
                assert all(z.grad is None for z in sample[0])
            else:
                assert (sample[0][-1].grad is None) == (i != 0)
                for j in (3, 6, 8, 11):
                    assert sample[0][j].grad.norm() > 0
    hook.remove()


def test_replay_uses_the_winning_critic_even_when_the_generator_is_identical(tmp_path):
    import train_route_world as w
    net, _, _ = setup()
    net.critic = RouteCritic(MODEL, 32)
    (tmp_path / "code").mkdir()
    (tmp_path / "code/keypoint_ordered.py").write_text("from keypoint_ordered import OrderedPolicy\n")
    (tmp_path / "code/keypoint_comparison.py").write_text("from keypoint_comparison import ArrivalCritic\n")
    (tmp_path / "revision.txt").write_text("old")
    w.t.write(tmp_path / "best.json", {"training": dict(revision="old", ordered_read=w.ARRIVAL_READ)})
    arm = SimpleNamespace(folder=tmp_path, module=net)
    replay = w.replay_arm(tmp_path, arm)
    assert type(replay.module.critic) is ArrivalCritic and type(net.critic) is RouteCritic
    assert replay.module.critic.site is net.critic.site
    w.t.write(tmp_path / "best.json", {"training": dict(ordered_read=w.ARRIVAL_READ,
                                                        ordered_critic=w.ORDERED_CRITIC)})
    assert w.replay_arm(tmp_path, arm) is arm


def test_switching_only_the_critic_keeps_the_current_best_and_reopens_training(tmp_path, monkeypatch):
    import train_route_world as w
    work = w.update_dir(tmp_path, 4)
    (work / "B").mkdir(parents=True)
    (tmp_path / "B").mkdir()
    (work / "revision.txt").write_text("new")
    cfg = dict(mode=w.ORDERED, ordered_read=w.ARRIVAL_READ, branch_loss="unchanged",
               early_stop_control=1100)
    for folder in (tmp_path, tmp_path / "B"):
        w.t.write(folder / "config.json", cfg)
    w.t.write(work / "config.json", dict(cfg, ordered_critic=w.ORDERED_CRITIC,
                                         paired_commands=24, scoring="walk"))
    w.t.write(tmp_path / "analysis-04.json", {"B": {"counts": {"success": 1130}}})
    arm = SimpleNamespace(rows=[dict(r2r=dict(counts=dict(success=n)), training=dict(revision="old"))
                                for n in [1100, 1129, 1144, 1130]],
                          opt=SimpleNamespace(param_groups=[]))
    ctx = SimpleNamespace()
    calls = []
    monkeypatch.setattr(w, "check_boundary", lambda *_: None)
    monkeypatch.setattr(w.j, "restore_joint", lambda *a, **kw: calls.append(kw) or {})
    w.resume_update(tmp_path, work, 4, ctx, arm)
    assert calls == [dict(updated_objective=True)]
    assert ctx.objective_after == 4 and ctx.control == 1144
    assert w.t.read(work / "resumed.json")["first_epoch"] == 5
    for folder in (tmp_path, tmp_path / "B"):
        updated = w.t.read(folder / "config.json")
        assert updated["ordered_critic"] == w.ORDERED_CRITIC and updated["paired_commands"] == 24
        assert updated["early_stop_control"] == 1144 and updated["scoring"] == "walk"

"""Guard which histories may receive a generator or verifier correction."""
from collections import Counter
from types import SimpleNamespace as N

import pytest
import torch

import keypoint_decisions as d
import keypoint_paired as p
from keypoint_plan import decision_geometry
from keypoint_ranking import expand
from test_keypoint_decisions import fork, peer_batch
from test_keypoint_ordered import setup as toy


def test_only_missed_groups_teach_dispatch_and_recovery_at_actual_decisions():
    index, b = fork(), peer_batch()
    b.labels = torch.tensor([[index.column[u] for u in (30, 60, 70)]]*2)
    bad = expand(index, 10, (30, 90), 12)
    ok = expand(index, 10, (70,), 12)
    groups = [[bad]*5, [bad, ok, bad, bad, bad]]
    for role, winner in (("misrank", 0), ("protected", 1)):
        counts = Counter()
        asks = p.collect(index, b, groups, [3, winner], 12, 11, counts)
        assert counts[role] == counts["no_hit"] == 1 and counts["screened"] == 2
        assert all(x.decision.owner == 0 and x.slot == 3 for x in asks)
        start, back = sorted(asks, key=lambda x: x.decision.recovery)
        assert (start.decision.at, start.decision.split, start.original) == (30, 2, 90)
        assert start.decision.targets == (60, 70) and not start.off_demo
        assert back.decision.at == 90 and back.original is None and back.off_demo
    b.labels = None
    assert not p.collect(index, b, groups, [0, 0], 12, 11, Counter())


def test_forced_stop_and_reachable_actions_only_no_duplicates():
    index = fork()
    f = [p.Fork(d.Decision(0, (), 10, 0, 0, (60, 70)), None, False, 0),
         p.Fork(d.Decision(1, (70,), 70, 4, 4, stop=True), 60, False, 1)]
    scores = torch.full((2, 1+len(index.column)), -torch.inf)
    go = 1 + index.column[60]
    scores[:, [0, go]] = -2.
    scores[0, 1+index.column[70]] = -1.
    gen = torch.Generator().manual_seed(15)
    picks, on, allowed = p.action_set(scores, f, index, gen)
    assert picks[0, on[0]].tolist() == [0, 1+index.column[70], go]
    assert picks[1, on[1]].tolist() == [go, 0]
    assert allowed.sum(1).tolist() == [2, 1]
    scores[1, 0] = -torch.inf
    with pytest.raises(ValueError, match="expert"):
        p.action_set(scores, f, index, gen)


def test_conditional_policy_gradient_exact_ties_failures_and_repeats():
    # Expert win, original win, total failure, weak difference, balanced two-way tie.
    won = torch.tensor([[0, 3, 1], [3, 0, 1], [0, 0, 0], [1, 2, 1], [3, 3, 1]])
    hits = torch.arange(4) < won[..., None]
    repeat = p.needs_repeat(hits)
    assert repeat.tolist() == [False, False, True, True, True]
    x = torch.randn(5, 4, requires_grad=True)
    actions = torch.tensor([[0, 1, 2]]*5)
    on = torch.ones_like(actions, dtype=torch.bool)
    on[-1, 2] = False
    actions[-1, 2] = 0
    allowed = torch.tensor([[False, True, False, True]]*5)
    pg, dag, ev = p.objectives(x.log_softmax(1), actions, on, allowed, hits, hits, repeat)
    assert ev["informative"].tolist() == [True, True, False, False, False]
    assert ev["taught"].tolist() == [True, False, True, False, False]
    assert ev["failed"].tolist() == [False, False, True, False, False]
    expected = -(x[:2, :3].softmax(1) * (won[:2] / 2 - 1)).sum() / len(x)
    g, = torch.autograd.grad(pg, x, retain_graph=True)
    torch.testing.assert_close(g, torch.autograd.grad(expected, x)[0])
    target = -((x[0].log_softmax(0)[1]) + x[2].softmax(0)[[1, 3]].sum().log()) / len(x)
    torch.testing.assert_close(dag, target)
    assert torch.isfinite(torch.autograd.grad(dag, x)[0]).all()


def test_audited_rollouts_mask_padding_keep_prefix_and_count_each_actual_draw():
    net, m, state = toy()
    net.eval()
    state.geometry = decision_geometry(m.index, "cpu", 3.)
    rows = [dict(eid=i, stops=[3], route=([0, 2, 3] if i == 0 else [2, 3])) for i in range(2)]
    batch = N(labels=torch.tensor([[m.index.column[3]]]*2),
              starts=[N(eid=i, node=start) for i, start in enumerate((0, 2))], rows=rows)
    groups = [[expand(m.index, start, seq, 7) for seq in ((), (4,), (), (4, 5), (4, 5, 6))]
              for start in (0, 2)]
    stats = Counter()
    loss, ev = d.learn(net, state, batch, groups, torch.tensor([[4., 1., 1., 0., 0.]]*2), 572, 1,
                       stats, True, objectives=d.OBJECTIVES["grpo-paired"])
    assert stats["forks"] == stats["no_hit"] == 2
    assert stats["continuations"] == 4 * (stats["alternatives"] + stats["repeat_alternatives"])
    assert all(item["original"] is None for item in ev["forks"])
    loss.backward()
    assert all(torch.isfinite(w.grad).all() for w in net.parameters() if w.grad is not None)

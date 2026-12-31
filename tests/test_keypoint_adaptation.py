import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import keypoint_ranking as ranking
from keypoint_comparison import Sites, contrasting_stops, forks
from keypoint_endpoint_data import reachable
import train_route_adaptation as adapt
from keypoint_language import InstructionBank, InstructionTop
from train_route_adaptation import candidate_audit, check_labels, low_return, update, verify_parent


def test_continue_pair_keeps_best_and_adamw_and_runs_all_extra_epochs(tmp_path, monkeypatch):
    old, new = tmp_path/"old", tmp_path/"new"
    for folder in (old, new):
        folder.mkdir()
        (folder/"config.json").write_text('{"mode":"policy"}')
    for stage in ("runner", "fit", "verify"):
        (old/f"{stage}.exit").write_text("0")

    def metrics(n):
        return dict(split="val_unseen", episodes=1839, counts={"success": n},
                    success=n/1839, spl=.5, ndtw=.6)

    arms = []
    for name in adapt.policy_pair.NAMES:
        src, dst = old/name, new/name
        src.mkdir()
        dst.mkdir()
        model = torch.nn.Linear(1, 1)
        opt = torch.optim.AdamW(model.parameters())
        for epoch in (1, 2):
            opt.zero_grad()
            model(torch.ones(1, 1)).sum().backward()
            opt.step()
            tag = f"joint-{epoch:02d}"
            (src/tag).mkdir()
            row = dict(tag=tag, phase="joint", training={"steps": 1}, r2r=metrics(1100-epoch))
            with (src/"epochs.jsonl").open("a") as f:
                print(json.dumps(row), file=f)
            if epoch == 1:
                (src/"best.json").write_text(json.dumps(row))
                torch.save(dict(tag=tag, weights=model.state_dict()), src/"best.pt")
        torch.save(dict(tag=tag, weights=model.state_dict(), optimizer=opt.state_dict()), src/"latest.pt")
        other = torch.nn.Linear(1, 1)
        arms.append(SimpleNamespace(name=name, module=other, folder=dst, rows=[],
                                    opt=torch.optim.AdamW(other.parameters())))
    ctx = SimpleNamespace(mode="policy", out=new, data=[None], control=1167,
                          ref={"r2r": metrics(1167)}, maps=None,
                          ev=SimpleNamespace(run=lambda *args: metrics(1000)))
    assert adapt.resume_pair(ctx, arms, old, 4) == 2
    monkeypatch.setattr(adapt, "activate", lambda *_: None)
    monkeypatch.setattr(adapt, "compare", lambda *_: dict(won=0, lost=167))
    for arm in arms:
        latest = torch.load(old/arm.name/"latest.pt", weights_only=True)
        torch.testing.assert_close(arm.module.state_dict(), latest["weights"])
        torch.testing.assert_close(arm.opt.state_dict(), latest["optimizer"])
        ctx.net = arm.module
        for epoch in range(3, 7):
            adapt.validate(ctx, arm, epoch, {"steps": 1})
            assert arm.stop == (epoch == 6)
        assert adapt.read(arm.folder/"best.json")["tag"] == "joint-01"
        assert len((arm.folder/"epochs.jsonl").read_text().splitlines()) == 6


def test_two_full_validations_compare_with_inherited_and_later_best():
    assert not low_return(1167, [1060])
    assert low_return(1167, [1060, 1130])
    assert not low_return(1167, [1160, 1171])
    assert not low_return(1167, [1160, 1171, 1172])
    assert low_return(1167, [1160, 1171, 1172, 1174])
    assert not low_return(1167, [1160, 1171, 1172, 1175])


def test_probes_with_same_id_use_the_matching_sentence():
    bank = InstructionBank()
    a, b = torch.randn(2, 4, 5)
    bank.rows["scene", "x"] = [(a, 1), (b, 2)]
    start = SimpleNamespace(eid="x", words=b.clone())
    assert bank.lookup("scene", start) == 2
    with pytest.raises(ValueError, match="Unverified"):
        bank.lookup("different", start)
    start.words = torch.zeros_like(a)
    with pytest.raises(ValueError, match="Unverified"):
        bank.lookup("scene", start)


def test_rollout_tokens_and_training_features_require_the_verified_sentence():
    bank = InstructionBank()
    features = torch.randn(3, 8)
    full = torch.tensor([101, 341, 510, 701, 102])
    bank.register("building", "10", features, full[1:-1], full)
    other = torch.tensor([101, 341, 511, 701, 102])
    bank.register("building", "10", features + 1, other[1:-1], other)
    for words, target in [(full[1:-1], full), (features, full), (other[1:-1], other), (features + 1, other)]:
        start = SimpleNamespace(eid="10", words=words.clone())
        assert torch.equal(bank.lookup("building", start), target)
    for words in (full, full[1:-1].flip(0), full[1:-1].float(), features + 2):
        with pytest.raises(ValueError, match="Unverified"):
            bank.lookup("building", SimpleNamespace(eid="10", words=words))
    with pytest.raises(ValueError, match="Unaligned"):
        bank.register("building", "10", features, full, full)


def test_failed_rollout_keeps_training_state_and_prior_validated_checkpoint(tmp_path, monkeypatch):
    net = torch.nn.Linear(2, 1)
    opt = torch.optim.AdamW(net.parameters())
    net(torch.ones(1, 2)).sum().backward()
    opt.step()
    adapt.save_atomic(tmp_path/"latest.pt", {"tag": "joint-01"})
    arm = SimpleNamespace(module=net, opt=opt, folder=tmp_path)
    monkeypatch.setattr(adapt, "activate", lambda *_: None)

    def failed(*args):
        raise RuntimeError("test rollout interrupted")

    with pytest.raises(RuntimeError, match="test rollout interrupted"):
        adapt.validate(SimpleNamespace(net=net, maps=None, ev=SimpleNamespace(run=failed)),
                       arm, 2, {"batches": 1})
    assert torch.load(tmp_path/"latest.pt", weights_only=True)["tag"] == "joint-01"
    pending = torch.load(tmp_path/"pending.pt", weights_only=True)
    assert pending["tag"] == "joint-02"
    torch.testing.assert_close(pending["weights"], net.state_dict())
    torch.testing.assert_close(pending["optimizer"], opt.state_dict())
    assert adapt.read(tmp_path/"joint-02/training.json") == {"batches": 1}


def test_neo_token_boundaries_and_padding():
    class Layer(torch.nn.Module):
        def forward(self, x, mask, freq, attention):
            assert mask.shape == (2, 1, 1, 6) and mask.sum() == 10
            assert freq.shape[1] == 6
            return x+1, None

    upper = InstructionTop(torch.nn.ModuleList([Layer(), Layer()]), torch.nn.Identity(), torch.ones(9, 2))
    h = torch.randn(2, 6, 4, requires_grad=True)
    words = upper(h, torch.tensor([4, 6]))
    torch.testing.assert_close(words[0, :2], ((h[0, 1:3]+1)+1).bfloat16())
    assert torch.count_nonzero(words[0, 2:]) == 0
    words.sum().backward()
    assert h.grad[0, 3:].abs().sum() == 0
    assert torch.count_nonzero(h.grad[1]) == 16


def test_endpoint_labels_ignore_incomplete_duplicates_and_reference_shape():
    stop = ranking.Proposal((), (0,), True)
    a = ranking.Proposal((2,), (0, 1, 2), True)
    b = ranking.Proposal((3, 2), (0, 3, 2), True)
    bad = ranking.Proposal((4,), (0, 2), False)
    groups = [[bad, stop, a, b, stop, a, a, stop, bad, bad, bad, bad]]
    for ref in ((0, 1, 2), (0, 3, 2)):
        labels, keep = ranking.targets(groups, [SimpleNamespace(eid="x", node=ref[0])], {"x": {2}})
        check_labels(labels, keep, 1)
        assert labels.tolist() == [[0, 0, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0]]
        assert keep.nonzero().tolist() == [[0, 1], [0, 2]]
        assert candidate_audit(labels, keep) == dict(groups=1, distinct=2, hits=1,
                                                     anchor=0, available=1, mixed=1)
    z = torch.zeros_like(labels, requires_grad=True)
    loss = ranking.ranking_loss(z, labels, keep)
    loss.backward()
    assert z.grad[0, 2] < 0 < z.grad[0, 1] and z.grad[~keep].count_nonzero() == 0
    labels[0, 1] = .8
    with pytest.raises(ValueError, match="Invalid"):
        check_labels(labels, keep, 1)


def test_mining_competitors_respects_reachability_depth_and_duplicate_peaks(monkeypatch):
    monkeypatch.setattr(ranking, "site_table", lambda *_: None)
    monkeypatch.setattr(ranking, "contrasting_stops", lambda *_: [None]*3)
    index = SimpleNamespace(rows=list(range(6)), column=dict(enumerate(range(6))),
                            path=lambda a, b: [b])
    state = SimpleNamespace(index=index, map_memory=None, task=[None], here=torch.tensor([0]),
                            destination=torch.tensor([[1., 4., 2., 3., 5., 6.]]),
                            depth=torch.tensor([[0, 1, 2, 3, 4, 5]]),
                            reachable=torch.tensor([[1, 1, 1, 1, 0, 1]], dtype=torch.bool))
    near = torch.eye(6)
    near[2, 3] = near[3, 2] = 1.
    group = [ranking.Proposal((1,), (0, 1), True)]
    result, = ranking.alternatives(state, [group], near, 3)
    assert [q.route[-1] for q in result if q.complete] == [1, 2, 0]
    assert len(result) == 1 + ranking.EXTRA_STOPS + len(ranking.CONTRASTS)


def test_distinct_physical_foils_and_stop_at_first_divergence():
    xyz = np.array([[0, 0, 0], [0, 0, -4], [0, 0, -8], [0, 0, -12], [4, 0, -8.]])
    graph = SimpleNamespace(xyz=xyz, edge=lambda *_: SimpleNamespace(length=4.))
    index = SimpleNamespace(column={j:j for j in range(5)}, graph=graph, rows=np.arange(5),
                            tree=lambda _: (np.array([8., 4., 0., 4., 4.]),))
    sites = Sites(None, np.eye(2, dtype=bool)[[0,0,0,0,1]], np.array([[0,1],[1,0]], dtype=bool))
    main = ranking.Proposal((2,), (0, 1, 2), True)
    assert contrasting_stops(index, sites, main) == [(1,), (2,3), (2,4)]
    left = ranking.Proposal((3,), (0, 1, 2, 3), True)
    right = ranking.Proposal((4,), (0, 1, 2, 4), True)
    start = SimpleNamespace(node=0, rotation=[0., 0., 0., 1.])
    split, relative, keep = forks(index, [[main, left, right, main]], [start])
    assert keep.tolist() == [[True, True, True, False]]
    assert split[0, 1, 2] == 2 and split[0, 0, 1] == 2
    assert relative[0, 0, 1, 3] == 1
    np.testing.assert_allclose(relative[0, 1, 2, :2], [1., 0.])
    np.testing.assert_allclose(relative[0, 2, 1, :2], [0., 1.])


def test_endpoint_only_tasks_must_reach_a_stop_within_directed_budget():
    edges = {0: [1], 1: [2, 0], 2: []}
    assert reachable(edges, 0, {2}, 2)
    assert not reachable(edges, 0, {2}, 1)
    assert not reachable(edges, 2, {0}, 117)


def test_endpoint_critic_compares_peers_and_ignores_generator_hidden_features():
    torch.manual_seed(237)
    model = dict(hidden_dim=8, attention_heads=2, dropout=0, text_dim=6)
    net = ranking.EndpointCritic(model, 16)
    xyz = np.array([[0.,0.,0.],[0.,0.,-1.],[1.,0.,-1.],[-1.,0.,-1.]])
    index = SimpleNamespace(column=dict(enumerate(range(4))), graph=SimpleNamespace(xyz=xyz))
    index._endpoint_sites = Sites(torch.randn(4,12), None, None)
    start = SimpleNamespace(node=0, words=torch.randn(4,6), rotation=[0.,0.,0.,1.])
    state = SimpleNamespace(index=index, here=torch.tensor([0]), map_memory=SimpleNamespace(index=index),
                            task=[None], destination=torch.randn(1,4))
    group = [ranking.Proposal((1,), (0,1), True), ranking.Proposal((2,), (0,1,2), True)]
    other = ranking.Proposal((3,), (0,1,3), True)
    invalid = ranking.Proposal((3,), (0,1,3), False)
    def compute(g, **kwargs):
        return net(*net.inputs(state, [g], torch.eye(4), [start]), **kwargs)
    y = compute(group)
    torch.testing.assert_close(y.sigmoid(), .01 + .98 * state.destination.softmax(-1)[:, [1,2]])
    loss = ranking.ranking_loss(y, torch.tensor([[0., 1.]]), torch.ones_like(y, dtype=torch.bool))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    assert update(loss, net, opt, True)["changed"] > 0
    with torch.no_grad():
        net.predict[-1][-1].weight.normal_()
    z = compute(group)
    torch.testing.assert_close(z.flip(1), compute(group[::-1]))
    extra, short = compute(group+[other], natural=2)
    torch.testing.assert_close(z, short)
    assert not torch.allclose(z, extra[:, :2])
    torch.testing.assert_close(z, compute(group+[invalid])[:, :2])
    dup = compute(group+[group[0]])
    torch.testing.assert_close(z, dup[:, :2])
    torch.testing.assert_close(z[:, 0], dup[:, 2])
    state.task = [float("nan")]
    state.nodes = None
    torch.testing.assert_close(z, compute(group))
    start.words = -start.words
    assert not torch.allclose(z, compute(group))


def test_budget_and_impossible_proposals():
    index = SimpleNamespace(path=lambda a, b: list(range(a+1, b+1)))
    a = ranking.expand(index, 0, (2, 2, 3), 3)
    b = ranking.expand(index, 0, (4,), 3)
    assert a.complete and a.route == (0, 1, 2, 3)
    assert not b.complete and b.route == a.route
    assert ranking.winners(torch.tensor([[.1, .9]]), [[a,b]]).tolist() == [0]
    assert ranking.winners(torch.tensor([[.1, .9]]), [[b,b]]).tolist() == [0]


def test_control_requires_both_stage_markers_for_completed_epochs(tmp_path):
    (tmp_path/"epochs.jsonl").write_text('{"tag":"joint-01"}\n')
    (tmp_path/"fit-joint-01.exit").write_text("0")
    (tmp_path/"r2r-joint-01.exit").write_text("1")
    with pytest.raises(ValueError, match="Incomplete history"):
        verify_parent(SimpleNamespace(base=tmp_path))


def test_control_rejects_wrong_inherited_score(tmp_path, monkeypatch):
    (tmp_path/"epochs.jsonl").write_text('{"tag":"joint-01","r2r":{"count":2}}\n')
    (tmp_path/"fit-joint-01.exit").write_text("0")
    (tmp_path/"r2r-joint-01.exit").write_text("0")
    monkeypatch.setattr("train_route_adaptation.k.validation_rank", lambda row: row["count"])
    with pytest.raises(ValueError, match="best complete"):
        verify_parent(SimpleNamespace(base=tmp_path, tag="joint-01", ref={"r2r":{"count":1}}))


def test_joint_evaluation_first_reproduces_selected_single_plan(tmp_path, monkeypatch):
    source = tmp_path/"adapter"
    policy = source/"endpoint_grpo"
    policy.mkdir(parents=True)
    arm = SimpleNamespace(folder=tmp_path/"critic", module=torch.nn.Identity())
    arm.folder.mkdir()
    model = torch.nn.Linear(2, 2)
    model.cuda = lambda: model
    monkeypatch.setattr(adapt, "RankedPolicy", lambda _: model)
    adapt.write(source/"config.json", dict(mode="policy", source="parent", tag="joint-11",
                                            comparison=adapt.policy_pair.describe()))
    result = dict(counts={"success": 1100}, success=1100/1839)
    adapt.write(policy/"summary.json", dict(tag="joint-02", r2r=result, baseline="joint-11"))
    adapt.write(policy/"selection.json", {"best": "joint-02"})
    adapt.write(arm.folder/"summary.json", {"tag": "joint-03"})
    torch.save(dict(tag="joint-02", weights=model.state_dict()), policy/"best.pt")
    for stage in ("runner", "fit", "verify"):
        (source/(stage+".exit")).write_text("0")
    calls = []

    def replay(net, maps, epoch, dest):
        calls.append((epoch, hasattr(net, "critic"), dest.name))
        assert not net.training
        return result

    ctx = SimpleNamespace(out=tmp_path, c={}, ev=SimpleNamespace(run=replay),
                          seen=SimpleNamespace(decision="rank"), pools={}, maps=None,
                          held=None, tag="joint-11", base="parent")
    monkeypatch.setattr(adapt.k, "validation_rank", lambda r: r["success"])
    monkeypatch.setattr(adapt, "plan_outcomes", lambda p: {"x": 1})
    monkeypatch.setattr(adapt, "compare", lambda *a: dict(won=1, lost=1))
    monkeypatch.setattr(adapt, "check_frozen", lambda _: None)
    monkeypatch.setattr(adapt.k, "evaluate_auxiliary", lambda *a: {"rxr": {"sr": .5}})
    monkeypatch.setattr(adapt, "wording_probe", lambda *a: adapt.write(a[-1]/"paired.json", {"n": 512}))
    adapt.evaluate_combined(ctx, arm, source)
    assert calls == [(2, False, "single"), (2, True, "r2r")]
    meta = adapt.read(tmp_path/"combined/checkpoint.json")
    assert meta["critic_tag"] == "joint-03" and meta["policy_tag"] == "joint-02"
    (source/"user-paused.json").write_text("{}")
    with pytest.raises(ValueError, match="verified"):
        adapt.evaluate_combined(ctx, arm, source)

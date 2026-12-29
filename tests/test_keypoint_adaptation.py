import json
from types import SimpleNamespace

import pytest
import torch

import keypoint_ranking as ranking
import train_route_adaptation as adapt
from keypoint_language import InstructionBank, InstructionTop
from keypoint_layers import Block
from train_route_adaptation import check_labels, low_return, reward_audit, update, verify_parent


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


def test_grpo_diagnosis_excludes_deterministic_plan():
    labels = torch.zeros(4, 5, 2)
    labels[0, 0, 0] = 1
    labels[1, 1, 0] = 1
    labels[2, 1:, 0] = 1
    labels[2, 1, 1] = .9
    labels[3, 1, 1] = .005
    check_labels(labels, 4)
    assert reward_audit(labels) == dict(groups=4, mixed=1, all_succeed=1, none_succeed=2,
                                         tracking_only=2, tracking_only_under_01=1)
    labels[1, 1, 0] = .8
    with pytest.raises(ValueError, match="Invalid"):
        check_labels(labels, 4)


def test_no_candidate_order_or_reference_as_input_and_only_scorer_updates():
    torch.manual_seed(237)
    net = ranking.RouteCritic(dict(hidden_dim=8, dropout=0), 16)
    layers = torch.nn.ModuleList([torch.nn.ModuleList([Block(8, 2, 0), Block(8, 2, 0)])])
    layers.requires_grad_(False).eval()
    graph = SimpleNamespace(edge=lambda a,b: SimpleNamespace(length=1.))
    index = SimpleNamespace(column={0: 0, 1: 1, 2: 2}, graph=graph)
    state = SimpleNamespace(index=index, here=torch.tensor([0]), nodes=torch.randn(1, 3, 8),
                            task=torch.randn(1, 6, 8), valid=torch.ones(1, 6, dtype=torch.bool),
                            destination=torch.randn(1, 3))
    group = [ranking.Proposal((), (0,), True), ranking.Proposal((2,), (0, 1, 2), True)]
    def compute(g):
        return net(layers, *net.inputs(state, [g], torch.eye(3)))
    y = compute(group)
    torch.testing.assert_close(y.flip(1), compute(group[::-1]))
    loss = ranking.ranking_loss(y, torch.tensor([[[0., .01], [1., .99]]]))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    assert update(loss, net, opt, True)["changed"] > 0
    assert all(p.grad is None for p in layers.parameters())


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

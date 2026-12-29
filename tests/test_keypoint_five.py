from types import SimpleNamespace

import pytest
import torch
from keypoint_ranking import Proposal, ranking_loss, targets
from keypoint_world import AlongRoute
from train_joint_endpoints import score_loss, shared_five
from train_route_world import inherit_experience, selected_experience, t


def test_share_a_real_mixed_set_only_for_the_same_physical_task():
    def row(endpoints):
        return [Proposal((i,), (0, i), i >= 0) for i in endpoints]

    candidates = [
        row(r)
        for r in (
            [1, 1, 1, 1, -1],
            [1, 1, 2, 3, -1],
            [2, 2, 3, 3, 3],
            [4, 4, 4, 4, 4],
            [5, 5, -1, -1, -1],
        )
    ]
    starts = [SimpleNamespace(node=0, eid=i) for i in range(5)]
    batch = SimpleNamespace(spans=[range(3), range(3, 5)], starts=starts)
    accepted = {i: {1} if i < 3 else {4} for i in range(5)}
    pooled, sources = shared_five(candidates, batch, accepted, 12)
    assert sources[0] == 1 and sources[1] in (3, 4)
    assert all(pooled[i] is candidates[1] for i in range(3))
    assert pooled[3] is pooled[4] is candidates[sources[1]]
    y, k = targets(pooled, starts, accepted)
    assert y[0].tolist() == [1, 1, 0, 0, 0]
    assert k[0].tolist() == [True, False, True, True, False]
    accepted[0] = {3}
    with pytest.raises(ValueError, match="Mismatched"):
        shared_five(candidates, batch, accepted, 12)


def test_five_candidate_mass_ignores_duplicates_padding_and_homogeneous_sets():
    x = torch.tensor(
        [
            [1.0, 2.0, 100.0, 3.0, -99.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [100.0, -20.0, 40.0, 20.0, 0.0],
        ],
        requires_grad=True,
    )
    y = torch.tensor([[1.0, 0.0, 1.0, 1.0, 0.0], [1.0] * 5, [0.0] * 5, [0.0] * 5])
    valid = torch.tensor([[1, 1, 0, 1, 0], [1] * 5, [1] * 5, [0] * 5], dtype=torch.bool)
    got = ranking_loss(x, y, valid, listwise=True)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    cal = sum(bce(x[i, valid[i]], y[i, valid[i]]) for i in range(3)) / 3
    mass = x[0, [0, 1, 3]].softmax(0)[[0, 2]].sum()
    torch.testing.assert_close(got, cal - mass.log())
    got.backward()
    assert (x.grad[0, [0, 3]] < 0).all() and x.grad[0, 1] > 0
    assert (x.grad[1] < 0).all() and (x.grad[2] > 0).all()
    assert x.grad.isfinite().all() and not x.grad[~valid].any()


def test_matched_critic_and_feedback_updates_are_separate():
    critic = torch.nn.Linear(3, 5)
    x = torch.randn(4, 3, requires_grad=True)
    y = torch.tensor([[1.0, 1.0, 0.0, 1.0, 0.0]] * 4)
    examples = [((x,), y, torch.ones_like(y, dtype=torch.bool))]
    score_loss(critic, examples, True, listwise=True).backward()
    assert critic.weight.grad.norm() > 0 and x.grad is None
    critic.zero_grad(set_to_none=True)
    score_loss(critic.requires_grad_(False), examples, False, listwise=True).backward()
    assert x.grad.norm() > 0 and critic.weight.grad is None


@pytest.mark.parametrize("mode", ["A", "B"])
def test_only_residual_outputs_are_reset_on_transferring_experience(mode):
    c = {"model": {"hidden_dim": 16, "text_dim": 12}, "policy": {"edge_budget": 6}}
    original = AlongRoute(c, mode)
    new = AlongRoute(c, mode)
    for p in original.parameters():
        torch.nn.init.normal_(p)
    weights = {"navigation.refine." + k: v for k, v in original.state_dict().items()}
    weights["critic.foo"] = torch.zeros(1)
    assert inherit_experience(new, weights) == len(original.state_dict()) - 2
    for k, v in new.state_dict().items():
        if k in ("delta.1.weight", "direction.weight"):
            assert v.count_nonzero() == 0
        else:
            torch.testing.assert_close(v, original.state_dict()[k])


def test_tie_break_by_spl_and_verified_ancestor(tmp_path, monkeypatch):
    parent = tmp_path / "full"
    prior = tmp_path / "pair"
    monkeypatch.setattr(t.k, "validation_rank", tuple)
    for mode, score in [
        (parent, (1181, 0.49, 0.60)),
        (prior / "A", (1160, 0.48, 0.60)),
        (prior / "B", (1160, 0.49, 0.59)),
    ]:
        (mode / "joint").mkdir(parents=True)
        t.write(mode / "joint/summary.json", {"r2r": score})
    for k in ("fit", "verify", "select", "runner"):
        t.write(prior / (k + ".exit"), 0)
    t.write(prior / "config.json", {"initialized_from": str(parent / "joint/best.pt")})
    t.write(
        prior / "winner.json",
        {"winner": "B", "checkpoint": str(prior / "B/joint/best.pt")},
    )
    assert selected_experience(prior, parent) == "B"
    t.write(
        prior / "winner.json",
        {"winner": "A", "checkpoint": str(prior / "A/joint/best.pt")},
    )
    with pytest.raises(ValueError, match="selection"):
        selected_experience(prior, parent)

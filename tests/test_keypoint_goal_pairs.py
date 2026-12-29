from types import SimpleNamespace as NS

import pytest
import torch
from keypoint_goal_pairs import align_groups, goal_loss, paired_preference
from train_route_world import t, verified_parent


def test_alignment_preserves_batches_and_requires_exact_pose_and_disjoint_goals():
    keys = {}

    def group(name, end, origin=0, count=3, stops=None):
        rows = []
        for i in range(count):
            s = NS(eid=f"{name}_{i}", words=[0] * (end + i), rotation=[1], node=10)
            keys[s.eid] = ("r2r", "a", name, (origin,), (1,), (end,), ())
            rows.append((s, {"stops": stops or [end]}))
        return rows

    a, b = group("a", 1), group("b", 2)
    c, d = group("c", 3, 2), group("d", 4, 2, stops=[3, 4])
    extra = group("e", 5, count=6)
    bins = [[a, c, extra], [d, b]]
    ids = sorted(s.eid for row in bins for g in row for s, _ in g)
    matched = align_groups(bins, keys)
    assert sum(map(len, matched.values())) == 1
    assert bins[0][2] is extra
    for i, ((l, r),) in matched.items():
        assert {id(bins[i][l]), id(bins[i][r])} == {id(a), id(b)}
    assert ids == sorted(s.eid for row in bins for g in row for s, _ in g)
    assert not align_groups([[a], [b]], keys)


def test_direction_changes_without_reward_for_any_fixed_site_bias():
    torch.manual_seed(33)
    scores = torch.randn(12, 2, requires_grad=True)
    loss, gaps = paired_preference(scores)
    assert gaps.shape == (2, 2, 3)
    shifted = scores + torch.tensor([3., -1.])
    torch.testing.assert_close(loss, paired_preference(shifted)[0])
    permuted = scores.reshape(2, 6, 2)[:, [0, 2, 1, 5, 3, 4]].reshape(-1, 2)
    torch.testing.assert_close(loss, paired_preference(permuted)[0])
    loss.backward()
    grad = scores.grad.reshape(2, 2, 3, 2)
    assert (grad[:, 0, :, 0] < 0).all() and (grad[:, 1, :, 0] > 0).all()
    torch.testing.assert_close(grad.sum((1, 2)), torch.zeros(2, 2), atol=1e-6, rtol=0)
    with pytest.raises(ValueError):
        paired_preference(scores[:5])


def test_goal_loss_sees_no_prior_and_isolated_words(monkeypatch):
    import keypoint_goal_pairs as p

    class Reader(torch.nn.Module):
        def forward(self, ids, words, mask, sites, split, motion, unique, mass, nodes):
            assert not self.training
            assert not words.requires_grad and not sites.requires_grad
            assert torch.all(mass == .5) and torch.all(ids == torch.tensor([0, 1]))
            assert not nodes.requires_grad
            assert torch.equal(nodes, expected[:, :2])
            return self.scale * words[:, 0]

    critic = Reader().train()
    critic.scale = torch.nn.Parameter(torch.tensor(1.))
    index = NS(column={12: 0, 13: 1}, path=lambda s, t: (t,))
    starts = [NS(node=0, rotation=(1,)) for _ in range(6)]
    rows = [dict(stops=[n], route=[0, n]) for n in [12]*3 + [13]*3]
    batch = NS(starts=starts, goal_pairs=((0, 1),), spans=[range(3), range(3, 6)], rows=rows)
    words = torch.tensor([[0., 1.]] * 3 + [[1., 0.]] * 3, requires_grad=True)
    features = None, words[:, None], torch.ones(6, 1), torch.ones(2, 2, requires_grad=True)
    monkeypatch.setattr(p, "forks", lambda *args: (torch.zeros(1),)*3)
    expected = torch.randn(6, 5, 2, requires_grad=True)
    order = torch.tensor([3, 4, 5, 0, 1, 2])
    batch.spans = [range(3, 6), range(3)]
    batch.rows = [rows[i] for i in order]
    loss, proof = goal_loss(critic, batch, index, features, 4, True, ranking_nodes=expected[order])
    loss.backward()
    assert proof["rows"] == order.tolist() and critic.training
    assert critic.scale.grad < 0 and words.grad is None and expected.grad is None
    with pytest.raises(ValueError, match="Unexecutable"):
        goal_loss(critic, batch, index, features, 0, False)
    batch.rows[-1]["stops"] = [13]
    with pytest.raises(ValueError, match="pose or stop"):
        goal_loss(critic, batch, index, features, 4, False)


def test_reuse_of_verified_whole_model_requires_a_winning_arm(tmp_path):
    arm = tmp_path / "B"
    arm.mkdir()
    for name in ["select", "verify", "runner", "fit"]:
        t.write(tmp_path / f"{name}.exit", 0)
    t.write(arm / "verify.exit", 0)
    cfg = dict(mode="rotated-direct-and-diffusion", arm="B")
    checkpoint = str(arm / "joint/best.pt")
    winner = dict(winner="B", checkpoint=checkpoint, preferred_checkpoint=checkpoint,
                  beats_zero_update=True, beats_parent=True)
    t.write(tmp_path / "winner.json", winner)
    assert verified_parent(arm, cfg)
    t.write(tmp_path / "winner.json", dict(winner, preferred_checkpoint="earlier"))
    with pytest.raises(ValueError, match="best verified"):
        verified_parent(arm, cfg)

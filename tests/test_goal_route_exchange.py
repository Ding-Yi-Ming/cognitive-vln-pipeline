"""Cross-instruction supervision never mixes unlike demonstrations or later poses."""
import pytest
import torch

from goal_route_forks import route_batches, paraphrase_groups
from goal_route_grpo import goal_credit, shared_departure


def test_split_respects_actual_human_groups():
    a = dict(source="r2r", rotation=[0, 1], raw_start=[0, 1, 2], route=[1, 2],
             labels=[1], stops=[2, 3])
    rows = [dict(a, trajectory=i // 3, text=str(i)) for i in range(9)]
    ids = list(range(9))
    samples = {i: ("s", rows[i]) for i in ids}
    assert list(route_batches(ids, samples, 4)) == [ids[:6], ids[6:]]
    assert list(route_batches(ids, samples, 1)) == [ids[:3], ids[3:6], ids[6:]]
    with pytest.raises(ValueError):
        list(route_batches([0, 3, 1, 4], samples, 2))
    for change in ({"raw_start": [1, 1, 2]}, {"rotation": [1, 0]}, {"stops": [1]},
                   {"route": [1, 3, 2]}, {"source": "rxr"}, {"trajectory": 11}):
        assert not paraphrase_groups([rows[0], dict(rows[1], **change)])


def test_broadcast_matches_explicit_cross_scoring_for_every_draw():
    # 1,2 are right under the two other phrasings. 0 gets it wrong.
    x = torch.tensor([[.2, 1.2, -.3, .1, -torch.inf], [1., .0, .6, .1, -torch.inf],
                      [-.1, .1, 2., .3, -torch.inf]], requires_grad=True)
    p = x.softmax(1)
    good = torch.tensor([[True, False, True, False, False]]).expand_as(x)
    received, stats, proof = shared_departure(x, p, good, torch.tensor([False, True, True]),
                                             [[0, 1, 2]], audit=True)
    assert proof["receiver"] == [0, 0] and proof["donor"] == [1, 2]
    assert stats["peer_receivers"].sum() == 1
    logp = x.log_softmax(1)
    signed = torch.tensor([1., -1.])
    advantage = (signed - signed.mean()) / (signed.std() + 2.e-4)
    brute = 0.
    for other in (1, 2):
        for i in (0, 2):
            for j in (1, 3):
                pair = logp[0, [i, j]]
                ratio = (pair - pair.detach()).exp()
                reference = -(ratio * advantage).mean()
                brute = brute + reference * p[other, i].detach() * p[0, j].detach() / 2
    a, = torch.autograd.grad(received.sum(), x)
    b, = torch.autograd.grad(brute, x)
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-7)
    assert a[1:].count_nonzero() == 0 and a[:, -1].count_nonzero() == 0
    assert (a[0, [0, 2]] < 0).all() and (a[0, [1, 3]] > 0).all()


def test_only_eligible_departures_transfer_and_ties_never_invent_a_reward():
    x = torch.tensor([[0., 2., 1.], [2., 0., 1.], [0., 1., 2.]], requires_grad=True)
    sites = torch.tensor([[0, -1]] * 3)
    near = torch.eye(3)
    a, _ = goal_credit(x, near, sites, audit=True)
    b, info = goal_credit(x, near, sites, audit=True, peers=[[0, 1]])
    c, _ = goal_credit(x, near, sites, audit=True, peers=[[0, 2]])
    assert info["exchange"][1]["receiver"] == [0]
    torch.testing.assert_close(a, c)
    torch.testing.assert_close(a[1:], b[1:])
    assert b[0] > a[0]
    with pytest.raises(ValueError):
        goal_credit(x, None, sites, audit=True, peers=[[0, 1]])
    with pytest.raises(ValueError):
        goal_credit(x, near, sites, audit=True, peers=[[0, 1], [1, 2]])
    with pytest.raises(ValueError):
        goal_credit(x, near, torch.tensor([[0], [0], [2]]), audit=True, peers=[[0, 2]])


def test_use_the_covered_mass_greedy_choice_instead_of_the_maximum_raw_node():
    scores = torch.tensor([[1., 1.1, -2.], [1., 1.1, .9]], requires_grad=True)
    near = torch.eye(3)
    near[0, 2] = 1
    sites = torch.tensor([[0], [0]])
    _, info = goal_credit(scores, near, sites, audit=True, peers=[[0, 1]])
    assert info["greedy"].tolist() == [1, 0]
    assert info["exchange"][1]["receiver"] == [0]

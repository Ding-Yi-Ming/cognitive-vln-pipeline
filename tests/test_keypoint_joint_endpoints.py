from collections import Counter
from types import SimpleNamespace as N

import pytest
import torch

import train_joint_endpoints as joint
from keypoint_ranking import Proposal, targets


def example(eid, labels, stop=7, rotation=(0, 0, 0, 1)):
    start = N(eid=eid, node=1, rotation=rotation)
    y = torch.tensor(labels)
    return start, dict(stops=[stop]), y, y[:, None], torch.tensor([stop])


def test_pack_keeps_each_wordings_own_actions_and_rejects_different_tasks():
    a, b = example(1, [2, 7]), example(2, [7])
    batch = joint.pack("scene", "rxr", [[a, b]])
    assert batch.labels.tolist() == [[2, 7], [7, -1]]
    assert torch.equal(batch.labels, batch.choices.squeeze(-1))
    for other in (example(3, [8], 8), example(4, [7], rotation=(1, 0, 0, 0))):
        with pytest.raises(ValueError, match="poses or success"):
            joint.pack("scene", "rxr", [[a, other]])
    endpoint = joint.pack("scene", "rxr_endpoint", [[(*x[:2], None, None, None) for x in (a, b)]])
    assert endpoint.labels is endpoint.choices is endpoint.sites is None


def test_common_candidates_share_only_complete_stops_within_the_route():
    def plan(u, complete=True):
        return Proposal((u,), (1, u), complete)

    own = [[plan(2), plan(2)], [plan(7), plan(9, False)], [plan(3)], [plan(3)]]
    augmented = [g + [plan(10+i)] for i, g in enumerate(own)]
    shared = joint.common_candidates(own, augmented, [range(2), range(2, 4)], 1)
    assert shared[0] == shared[1] and shared[2] == shared[3]
    assert [p.route[-1] for p in shared[0]] == [2, 7, 11]
    assert [p.route[-1] for p in shared[2] if p.complete] == [3, 13]
    assert own[0][0].route == (1, 2) and len(own[0]) == 2
    starts = [N(node=1, eid=i) for i in range(4)]
    y, keep = targets(shared, starts, {0: {7}, 1: {7}, 2: {3}, 3: {3}})
    assert y.tolist() == [[0, 1, 0]]*2 + [[1, 0, 0]]*2
    assert keep.sum(1).tolist() == [3, 3, 2, 2]


def test_detached_critic_and_live_feedback_have_opposite_gradient_paths():
    x = torch.tensor([[.3, -.4]], requires_grad=True)
    model = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.eye(2))
    batch = [((x,), torch.tensor([[1., 0.]]), torch.ones(1, 2, dtype=torch.bool))]
    joint.score_loss(model, batch, True).backward()
    assert model.weight.grad.norm() > 0 and x.grad is None
    model.zero_grad(set_to_none=True)
    joint.score_loss(model.requires_grad_(False), batch, False).backward()
    assert x.grad.norm() > 0 and model.weight.grad is None


def test_schedule_preserves_data_and_samples_each_source_separately():
    data = [N(source="r2r", labels=1) for _ in range(9)]
    data += [N(source="rxr_endpoint", labels=None)]*4
    order = list(joint.schedule(data, epoch=1))
    assert order == list(joint.schedule(data, epoch=1))
    assert Counter(id(b) for b, _, _ in order) == Counter(map(id, data))
    assert Counter(b.source for b, rl, _ in order if rl) == {"r2r": 3, "rxr_endpoint": 1}
    assert sum(deploy for b, _, deploy in order if b.labels is None) == 1
    assert not any(rl and deploy for _, rl, deploy in order)

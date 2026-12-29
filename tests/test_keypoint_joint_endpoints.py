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


def test_reuse_walk_for_online_rewards_including_budget_boundary():
    index = N(path=lambda src, dst: list(range(src+1, dst+1)))
    for plan, expected in ((None, (False, "INCOMPLETE")), ((), (False, "STOP")),
                           ((1, 1, 2), (True, "STOP")), ((3,), (False, "MOVE_LIMIT"))):
        q = joint.ranking.expand(index, 0, plan, 2)
        assert joint.executed_outcome(q, {2}) == expected


def test_restore_joint_preserves_each_groups_adam_steps_and_epoch(tmp_path, monkeypatch):
    import json

    def new_arm():
        module = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 1))
        parts = dict(policy=list(module[0].parameters()), language=[module[1].weight],
                     critic=[module[1].bias])
        opt = torch.optim.AdamW([dict(params=p, name=k, lr=joint.RATES[k]) for k, p in parts.items()])
        return N(folder=tmp_path, module=module, parts=parts, opt=opt, rows=[])

    original, current = new_arm(), new_arm()
    for i in range(2):
        original.opt.zero_grad(set_to_none=True)
        original.module(torch.ones(1, 2)).sum().backward()
        if i == 1:
            original.module[0].bias.grad = None
        original.opt.step()
    tag = "joint-01"
    row = dict(tag=tag, phase="joint", training=dict(batches=2, examples={"r2r": 5}, points=9))
    ctx = N(data=[1, 2], expected=Counter(r2r=5), end_epoch=6, points=9)
    monkeypatch.setattr(joint.t.k, "phase_status", lambda rows, phase: {"best": tag})
    for name, obj in (("epochs.jsonl", row), ("best.json", row), ("selection.json",
                      dict(epochs=1, end_epoch=6, stop=False, control=1170))):
        (tmp_path/name).write_text(json.dumps(obj))
    torch.save(dict(tag=tag, weights=original.module.state_dict(), optimizer=original.opt.state_dict()),
               tmp_path/"latest.pt")
    restored = joint.restore_joint(ctx, current, 1)
    assert restored["steps"]["policy"] == {1: 1, 2: 1}
    assert current.rows == [row] and ctx.control == 1170
    for a in (original, current):
        a.opt.zero_grad(set_to_none=True)
        a.module(torch.ones(1, 2)).sum().backward()
        a.opt.step()
    for p, q in zip(original.module.parameters(), current.module.parameters(), strict=True):
        torch.testing.assert_close(p, q, rtol=0, atol=0)
    with pytest.raises(ValueError, match="Missing joint epoch"):
        joint.restore_joint(ctx, new_arm(), 2)


def test_fork_reuse_respects_initial_heading_and_mask_for_identical_groups():
    import numpy as np
    from keypoint_comparison import forks

    index = N(graph=N(xyz=np.array([[0., 0., 0.], [0., 0., -1.], [1., 0., 0.]], np.float32)),
              column={0: 0, 1: 1, 2: 2})
    g = [Proposal((1,), (0, 1), True), Proposal((2,), (0, 2), True),
         Proposal((), (0,), False), Proposal((1,), (0, 1), True)]
    a = N(node=0, rotation=[0., 0., 0., 1.])
    b = N(node=0, rotation=[0., 1., 0., 0.])
    split, motion, keep = forks(index, [g, g, g], [a, a, b])
    assert not split.any()
    assert keep.tolist() == [[True, True, False, False]]*3
    np.testing.assert_array_equal(motion[0], motion[1])
    np.testing.assert_array_equal(motion[:, 0, 1, 0], [1., 1., -1.])
    assert not motion[:, 2].any() and not motion[:, :, 2].any()

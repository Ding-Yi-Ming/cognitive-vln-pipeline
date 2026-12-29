from types import SimpleNamespace as N

import keypoint_replan as rp
import keypoint_replan_audit as audit
import pytest
import torch
from keypoint_ranking import Proposal


def test_all_miss_is_about_feasible_endpoints_only():
    y = torch.tensor([[1, 0, 0], [0, 1, 1], [0, 0, 0]])
    valid = torch.tensor([[0, 1, 1], [1, 1, 0], [0, 0, 0]]).bool()
    assert rp.all_miss(y, valid).tolist() == [True, False, True]


def test_review_is_permutation_invariant_and_excludes_duplicates():
    torch.manual_seed(9)
    head = rp.Review(16)
    x = torch.randn(3, 5, 16)
    scores, mass = torch.randn(3, 5), torch.rand(3, 5)
    valid = torch.tensor([[1, 0, 1, 0, 1], [0] * 5, [1] * 5], dtype=torch.bool)
    covered = torch.rand(3)
    first = head(x, scores, mass, valid, covered)
    assert not first.argmax(1).any()
    torch.nn.functional.cross_entropy(first, torch.tensor([0, 1, 1])).backward()
    assert head.read[-1].weight.grad.norm() > 0
    with torch.no_grad():
        head.read[-1].weight.normal_()
    answer = head(x, scores, mass, valid, covered)
    assert torch.isfinite(answer).all()
    order = [2, 4, 0, 1, 3]
    x[~valid] = -1e4
    torch.testing.assert_close(
        answer,
        head(x[:, order], scores[:, order], mass[:, order], valid[:, order], covered),
    )


def test_retry_prefers_uncovered_probability_and_respects_reachability():
    scores = torch.tensor([[8.0, 7.0, 6.0, 5.0, 4.0, 3.0]])
    nearby = torch.eye(6)
    nearby[0, 1] = nearby[1, 0] = nearby[2, 3] = nearby[3, 2] = 1
    legal = torch.tensor([[True] * 4 + [False, True]])
    used = nearby[0:1].bool()
    old = torch.tensor([[0, -1, -1, -1, -1]])
    goals = rp.next_goals(scores, legal, used, old, nearby)
    assert goals.tolist() == [[2, 5, -1, -1, -1]]
    assert legal.sum() == 5
    assert (
        rp.next_goals(scores, legal, torch.ones_like(used), old, nearby) == -1
    ).all()


def test_review_request_and_safe_second_decision():
    def group(value, feasible=True):
        return {"risk": value, "complete": [feasible] * 5}

    assert not rp.rejected(group(0))
    assert rp.rejected(group(-1, False))
    assert not rp.use_retry(group(-1), group(-2))
    assert rp.use_retry(group(1), group(-1))
    assert rp.use_retry(group(2), group(1))
    assert not rp.use_retry(group(1), group(2))
    assert not rp.use_retry(group(1), group(-1, False))


def test_cross_wording_targets_and_disjoint_rivals():
    def batch(scene, poses, goals):
        return N(
            scene=scene,
            starts=[N(node=n, rotation=[v], eid=i) for i, (n, v) in enumerate(poses)],
            rows=[{"stops": u} for u in goals],
        )

    full = batch(
        "a", [(1, 0), (1, 0), (1, 0), (1, 1), (2, 0)], [[1], [1], [3], [4], [5]]
    )
    targets = rp.rivals([full, batch("b", [(1, 0)], [[2]])])
    assert targets[("a", 0)] == [3] and not targets[("a", 3)] and not targets[("a", 4)]
    b = batch("a", [(1, 0), (1, 0)], [[1], [1]])
    b.spans = [range(2)]
    logits = torch.zeros((2, 6), requires_grad=True)
    state = N(
        task=logits, destination=logits, index=N(column=dict(enumerate(range(6))))
    )
    proposals = [[Proposal((1,), (0, 1), True)], [Proposal((3,), (0, 3), True)]]
    loss, info = rp.task_loss(state, b, proposals, targets, True)
    assert info["recovered"] == [1] and info["contrast"] == [0, 1]
    loss.backward()
    assert (logits.grad[:, 1] < 0).all() and (logits.grad[:, 3] > 0).all()
    targets["a", 0] = [1]
    with pytest.raises(ValueError, match="Overlapping"):
        rp.task_loss(state, b, proposals, targets, False)


def test_audit_distinguishes_rescue_from_a_false_rejection(monkeypatch):
    def replay(index, start, plan, valid):
        return {"nodes": [start, plan[-1]], "status": "STOP"}

    monkeypatch.setattr(audit, "replay", replay)

    def group(end, risk):
        return {
            "complete": [True] * 5,
            "options": [[end]] * 5,
            "risk": risk,
            "scores": [1.0] * 5,
            "mass": [0.8] * 5,
            "chosen": 0,
        }

    a, b = group(1, 1), group(2, -1)
    result = dict(**b, first=a, retry=b, replaced=True)
    row = {"ranking": result, "nodes": [0, 2], "status": "STOP", "success": True}
    pos = dict(enumerate(range(3)))
    counts = audit.compare(row, None, pos, lambda end: 0 if end == 2 else 3.0)
    assert counts["true_reject"] == counts["new_coverage"] == counts["saved"] == 1
    row["success"] = False
    counts = audit.compare(row, None, pos, lambda end: 3.0 if end == 2 else 0)
    assert counts["false_reject"] == counts["lost"] == 1
    row["ranking"]["retry"] = None
    with pytest.raises(ValueError, match="Replanning"):
        audit.compare(row, None, pos, lambda _: 3.0)

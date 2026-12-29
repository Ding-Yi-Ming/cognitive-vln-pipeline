from types import SimpleNamespace

import numpy as np
import pytest
import torch

from keypoint_direct import direct_plan, direct_target, ordered_error, shorten_batch, stop_comparison
from keypoint_plan import destination_loss
from train_joint_endpoints import Batch


def decision_state(scores, nearby):
    z = torch.tensor(scores, dtype=torch.float32, requires_grad=True)
    return SimpleNamespace(
        index=SimpleNamespace(rows=np.arange(z.size(1))),
        here=torch.zeros(len(z), dtype=torch.long),
        destination=z,
        reachable=torch.ones_like(z, dtype=torch.bool),
        depth=torch.zeros_like(z, dtype=torch.long),
        remaining=torch.ones(len(z), dtype=torch.long),
        geometry=(None, torch.tensor(nearby, dtype=torch.float32)),
    )


def test_stop_comparison_separates_competing_directed_neighborhoods():
    # Stops 0 and 1 share site 2. Changing its logit cannot change their order.
    s = decision_state([[1, 2, 4], [2, 1, 5]], [[1, 0, 1], [0, 1, 1], [0, 0, 1]])
    loss, proof = stop_comparison(s, torch.tensor([[0, -1], [0, -1]]), s.geometry, audit=True)
    assert proof["active"] == [True, True]
    assert proof["success"] == [False, True]
    assert proof["chosen"] == [1, 0]
    assert direct_plan(s, 3) == [(1,), ()]
    ref = torch.nn.functional.cross_entropy(s.destination[:, :2], torch.tensor([0, 0]))
    torch.testing.assert_close(loss, ref)
    loss.backward()
    assert (s.destination.grad[:, 0] < 0).all()
    assert (s.destination.grad[:, 1] > 0).all()
    assert (s.destination.grad[:, 2] == 0).all()


def test_stop_comparison_excludes_inaccessible_and_over_budget_and_padding():
    s = decision_state([[2, 1, 10, 20, 0]], np.eye(5))
    s.depth[0, 2] = 2
    s.reachable[0, 3] = False
    sites = torch.tensor([[1, 4, -1]])
    loss, proof = stop_comparison(s, sites, s.geometry, audit=True)
    assert proof["positive"] == [1] and proof["negative"] == [0]
    assert proof["chosen"] == [0] and not proof["success"][0]
    loss.backward()
    assert torch.equal(s.destination.grad[0, 2:], torch.zeros(3))


def test_stop_comparison_keeps_set_supervision_if_no_decisive_pair():
    s = decision_state([[0, 1, 0]] * 3, [[1, 1, 1], [0, 1, 0], [0, 0, 1]])
    # Nested neighborhoods, all hits, no direct hit within the edge budget.
    s.depth[2, 2] = 2
    sites = torch.tensor([[1, -1, -1], [0, 1, 2], [2, -1, -1]])
    loss, proof = stop_comparison(s, sites, s.geometry, audit=True)
    assert proof["active"] == [False] * 3
    assert proof["negative"][1] == -1 and proof["positive"][2] == -1
    ref = destination_loss(s.destination, sites).mean()
    torch.testing.assert_close(loss, ref)
    grad = torch.autograd.grad(loss, s.destination)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(ref, s.destination)[0])
    assert torch.isfinite(grad).all()


def test_stop_comparison_preserves_ties_and_extreme_logits():
    s = decision_state([[0, 0, 0], [-1000, 10, -20]], np.eye(3))
    loss, proof = stop_comparison(s, torch.tensor([[1], [0]]), s.geometry, audit=True)
    assert proof["chosen"] == [0, 1]
    assert proof["loss"][1] == pytest.approx(1010)
    loss.backward()
    assert torch.isfinite(s.destination.grad).all()


def test_equal_coverage_uses_raw_logit_before_node_order_for_both_classes():
    nearby = [[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1], [0, 0, 1, 1]]
    s = decision_state([[-1, 2, 0, 1]], nearby)
    loss, proof = stop_comparison(s, torch.tensor([[0, 1]]), s.geometry, audit=True)
    assert proof["chosen"] == proof["positive"] == [1]
    assert proof["negative"] == [3]
    assert proof["active"] == [True]
    assert torch.isfinite(loss)


def test_departure_uses_reachable_coverage_not_a_single_node():
    # The unconnected peak must not displace a pair of covered sites.
    logits = torch.tensor([[0.0, 0.1, 0.3, 5.0], [0.0, 0.1, 0.3, 5.0]])
    nearby = torch.eye(4)
    nearby[0, 1] = nearby[1, 0] = 1
    state = SimpleNamespace(
        index=SimpleNamespace(rows=np.array([2, 5, 8, 9])),
        destination=logits,
        here=torch.tensor([0, 1]),
        depth=torch.tensor([[0, 1, 1, 9], [1, 0, 1, 2]]),
        remaining=torch.tensor([2, 2]),
        reachable=torch.tensor([[True] * 4, [True, True, True, False]]),
        geometry=(None, nearby),
    )
    assert direct_plan(state, 3.0) == [(5,), ()]
    # Moving the best site outside the physical budget excludes it.
    state.depth[0, 1] = 3
    assert direct_plan(state, 3.0)[0] == (8,)


def test_ordered_error_cannot_reverse_visits():
    trail = [(0, 0, 0), (2, 0, 0), (4, 0, 0)]
    assert ordered_error(trail, trail) == 0
    assert ordered_error(trail, trail[::-1]) == 2
    assert ordered_error(trail, [trail[1]] * 2) == 0


class Graph:
    xyz = [(0, 0, 0), (1, 0, 2), (2, 0, 0)]

    def edge(self, u, v):
        return SimpleNamespace(path=[self.xyz[u], self.xyz[v]])


class Index:
    graph = Graph()
    rows = np.array([2, 0, 1])
    column = {2: 0, 0: 1, 1: 2}

    @staticmethod
    def path(u, v):
        assert u != v
        return [v]


def test_reject_direct_leg_on_disagreement_with_path_or_order():
    idx = Index()
    route = (0, 1, 2)
    bent = tuple(idx.graph.xyz)
    straight = (bent[0], bent[2])
    assert direct_target(idx, route, bent, bent, 10, 3)[0] == "path"
    assert direct_target(idx, route, straight, bent, 10, 3)[0] == "order"
    assert direct_target(idx, route, straight, straight, 0, 3)[0] == "budget"
    assert direct_target(idx, (0, 1, 0), bent, bent, 10, 3)[0] == "loop"
    how, proof = direct_target(idx, route, straight, straight, 10, 3)
    assert how == "direct" and proof["route"] == (0, 2)
    assert proof["ndtw"][1] == pytest.approx(1.0)


def test_update_one_label_without_changing_other_instructions_or_sites():
    from collections import Counter

    idx = Index()
    bent = tuple(idx.graph.xyz)
    straight = (bent[0], bent[2])
    batch = Batch(
        scene="house",
        source="r2r",
        starts=[SimpleNamespace(eid=e, node=0) for e in "ab"],
        rows=[dict(eid=e, node=0, route=(0, 1, 2), stops=[0, 1, 2]) for e in "ab"],
        spans=[range(2)],
        labels=torch.tensor([[2, 0], [2, 0]]),
        choices=torch.tensor([[[2], [0]], [[2], [0]]]),
        sites=torch.tensor([[0, 1, 2], [0, 1, 2]]),
    )
    records = {
        e: ("r2r", dict(scene="house", id=e, anchors=p, locations=p))
        for e, p in zip("ab", (straight, bent))
    }
    flags, counts = {}, Counter()
    result = shorten_batch(
        batch, idx, records, lambda *args: direct_target(idx, *args, 117, 3), 117, flags, counts
    )
    assert batch.labels.tolist() == [[2, 0], [2, 0]]
    assert result.labels.tolist() == [[0, -1], [2, 0]]
    assert result.choices[0].tolist() == [[0, 2, -1], [-1, -1, -1]]
    assert result.choices[1].tolist() == [[2, -1, -1], [0, -1, -1]]
    assert result.rows[0]["route"] == (0, 2)
    assert result.rows[1] == batch.rows[1]
    assert result.sites is batch.sites
    assert flags.keys() == {"a"} and counts["removed"] == 1
    assert counts["direct"] == counts["path"] == 1
    with pytest.raises(ValueError, match="Duplicate"):
        shorten_batch(
            batch, idx, records, lambda *args: direct_target(idx, *args, 117, 3), 117, flags, counts
        )

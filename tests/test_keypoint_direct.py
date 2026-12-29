from types import SimpleNamespace

import numpy as np
import pytest
import torch

from keypoint_direct import direct_plan, direct_target, ordered_error, shorten_batch
from train_joint_endpoints import Batch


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

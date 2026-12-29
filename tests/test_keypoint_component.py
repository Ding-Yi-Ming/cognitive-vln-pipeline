from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from keypoint_component import (
    ComponentEvaluation,
    ReachableScene,
    compact,
    retained_rows,
)
from keypoint_layers import FlatGraph
from keypoint_model import KeypointMap
from keypoint_paths import PointIndex

from cognitive_vln.map_policy.geometry_graph import Edge, GeometryGraph
from cognitive_vln.map_policy.rollout import Start
from cognitive_vln.static_map.data import RELATIONS


@pytest.fixture
def building():
    # The other side is physically close but disconnected. A shared object
    # has a distinct approach from each side. Point 4 is far up the stairs.
    ids = [str(i) for i in range(12)]
    coords = np.zeros((12, 3), np.float32)
    coords[1], coords[2], coords[4] = (0.1, 0, 0), (0, 2, 2), (12, 4, 3)
    graph = GeometryGraph(coords, ids, [0, 1, 2, 4], {"radius_m": 1, "min_move_m": 0})
    for i, j in [(0, 2), (2, 4), (4, 2)]:
        graph.add(
            i,
            j,
            Edge([coords[i], coords[j]], float(np.linalg.norm(coords[i] - coords[j]))),
        )
    triples = [
        (0, 5, "membership"),
        (2, 5, "membership"),
        (1, 6, "membership"),
        (3, 5, "membership"),
        (3, 8, "object_approach"),
        (3, 9, "object_approach"),
        (8, 2, "approach_geometry"),
        (9, 1, "approach_geometry"),
        (7, 2, "portal_geometry"),
        (10, 6, "membership"),
    ]
    kinds = torch.tensor([0, 0, 0, 1, 0, 2, 2, 3, 4, 4, 1, 1])
    ref = {
        "node_kind": kinds,
        "edge_references": {
            "edge": torch.tensor([(u, v) for u, v, _ in triples]).T,
            "rel": torch.tensor([RELATIONS.index(name) for _, _, name in triples]),
        },
    }
    links = torch.tensor([[3, 1], [0, 2], [3, 2], [2, 4]]).T
    members = torch.zeros((12, 2))
    members[[0, 2, 3], 0] = 1
    members[[1, 10], 1] = 1
    m = KeypointMap(
        scene="building",
        ids=ids,
        local=None,
        native=None,
        xyz=torch.tensor(coords),
        kind=kinds,
        valid=torch.ones(12, dtype=torch.bool),
        regions=torch.tensor([5, 6]),
        descriptions=torch.randn(12, 8),
        flags=torch.zeros((12, 2)),
        links=links,
        link_features=torch.zeros((4, 7)),
        link_counts=torch.bincount(links[1], minlength=12),
        members=members,
        index=PointIndex(graph),
        rows=torch.tensor([0, 1, 2, 4]),
        approach=kinds == 4,
        passages=torch.empty((2, 0), dtype=torch.long),
    )
    return graph, m, ref


def test_one_way_access_includes_distant_nodes_without_crossing_object(building):
    graph, m, ref = building
    scene = ReachableScene.__new__(ReachableScene)
    scene.base, scene.groups = m, {}
    assert scene.scope(0) == (0, 2, 4)
    assert scene.scope(4) == (2, 4)
    assert scene.scope(1) == (1,)
    assert retained_rows(ref, scene.scope(1)).tolist() == [1, 3, 6, 9, 10]
    selected = retained_rows(ref, scene.scope(0))
    assert selected.tolist() == [0, 2, 3, 4, 5, 7, 8]
    sub, lookup = compact(m, graph, selected)
    assert [sub.ids[u] for u in sub.index.path(lookup[0], lookup[4])] == ["2", "4"]
    assert sub.members.shape == (7, 1)
    assert sub.links.T.tolist() == [[0, 1], [2, 1], [1, 3]]
    assert torch.equal(sub.link_counts, torch.bincount(sub.links[1], minlength=7))
    assert graph.ids == m.ids and len(graph.links) == 4
    with pytest.raises(ValueError, match="before encoding"):
        compact(replace(m, native=m.descriptions), graph, selected)


def test_hidden_island_cannot_change_encoded_features(building):
    graph, m, ref = building
    keep = retained_rows(ref, (0, 2, 4))
    net = FlatGraph(
        {
            "model": {
                "hidden_dim": 16,
                "attention_heads": 2,
                "dropout": 0.0,
                "text_dim": 8,
            },
            "map_architecture": {"layers": 1},
        }
    ).eval()
    isolated, _ = compact(m, graph, keep)
    altered = m.descriptions.clone()
    altered[[1, 6, 9, 10, 11]] = torch.nan
    other, _ = compact(replace(m, descriptions=altered), graph, keep)
    with torch.no_grad():
        before = net(isolated)
        after = net(other)
    assert all(torch.equal(a, b) for a, b in zip(before, after, strict=True))


def test_mixed_starts_keep_order_and_original_ids(building, monkeypatch):
    graph, m, ref = building
    scene = ReachableScene.__new__(ReachableScene)
    scene.base, scene.groups = m, {}

    def encode(g, scope):
        sub, lookup = compact(m, g, retained_rows(ref, scope))
        return SimpleNamespace(memory=sub), lookup

    scene.encode = encode

    def run(net, encoded, g, starts, budget):
        assert budget == 117
        return [{"episode": s.eid, "nodes": [g.ids[s.node]]} for s in starts]

    monkeypatch.setattr("keypoint_component.run_plan", run)
    starts = [Start(str(i), n, [], torch.empty(0)) for i, n in enumerate([4, 1, 2, 0])]
    rows = ComponentEvaluation.rollout(None, scene, graph, starts, 117)
    assert [r["episode"] for r in rows] == ["0", "1", "2", "3"]
    assert [r["nodes"][0] for r in rows] == ["4", "1", "2", "0"]
    assert [r["scope"]["geometry"] for r in rows] == [2, 1, 2, 3]
    assert [s.node for s in starts] == [4, 1, 2, 0]

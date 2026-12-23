import sys
from types import SimpleNamespace

import numpy as np
import pytest

from cognitive_vln.mapping.geometry import Floor
from cognitive_vln.semantic.official_surface import (
    add_surface_link,
    resolve_fragments,
    separate_cells,
)
from scripts.audit_exported_surfaces import check_graph


class StraightMesh:
    def __init__(self, mode):
        self.mode = mode
        self.calls = []

    def find_path(self, query):
        a, b = query.requested_start, query.requested_end
        self.calls.append((float(a[0]), float(b[0])))
        if self.mode == "disjoint" or (self.mode == "one_way" and a[0] > b[0]):
            return False
        query.geodesic_distance = float(np.linalg.norm(a - b))
        query.points = [a, b]
        return True

    def snap_point(self, point, island):
        return point


@pytest.fixture
def strip(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "habitat_sim", SimpleNamespace(ShortestPath=SimpleNamespace)
    )
    free = np.zeros((45, 3), dtype=bool)
    free[[1, 2, 38, 39], 1] = True
    floor = Floor(
        0,
        0.0,
        0.1,
        [0, 0],
        free.copy(),
        np.zeros_like(free),
        np.zeros(free.shape),
        free,
        heights=np.zeros(free.shape),
        links={((1, 1), (2, 1)), ((38, 1), (39, 1))},
        offsets=np.zeros((*free.shape, 2)),
    )
    nodes = {
        str(i): dict(position=floor.xyz((i, 1)), cell=[i, 1], floor=0, adjacent=[])
        for i in (1, 2, 38, 39)
    }
    edges = {}
    for a, b in [("1", "2"), ("38", "39")]:
        add_surface_link(
            nodes, edges, a, b, ([nodes[a]["position"], nodes[b]["position"]], 0.1)
        )
    return floor, nodes, edges


def test_long_native_path_is_split_at_verified_subcell_sample(strip):
    floor, nodes, edges = strip
    count, extra = resolve_fragments(
        StraightMesh("walk"), [floor], nodes, edges, [0], 0.1
    )
    assert count == 2 and not extra and len(nodes) == 5
    sample = next(v for k, v in nodes.items() if k.startswith("transit_"))
    c = tuple(sample["cell"])
    assert floor.contains(c) and floor.clearance[c] == 0
    np.testing.assert_allclose(floor.xyz(c), sample["position"])
    assert all(0 < edge["length_m"] <= 3.0 for edge in edges.values())
    stats = check_graph(
        dict(nodes=nodes, edges=edges), [0], 3.0, lambda *a: None, {}, None
    )
    assert stats["components"] == 1


def test_physical_separation_needs_every_directed_pair_and_is_retested(strip):
    floor, nodes, edges = strip
    mesh = StraightMesh("disjoint")
    count, extra = resolve_fragments(mesh, [floor], nodes, edges, [0], 0.1)
    assert count == 0 and len(extra) == 2 and len(nodes) == 4
    assert len(set(mesh.calls)) == 8
    assert set(separate_cells(floor, nodes, extra)) == {
        tuple(nodes[k]["cell"]) for k in extra
    }
    args = (dict(nodes=nodes, edges=edges), [0], 3.0, lambda *a: None)
    with pytest.raises(ValueError, match="disconnected"):
        check_graph(*args, {}, None)
    with pytest.raises(ValueError, match="Detached reachable"):
        check_graph(*args, extra, lambda u, v: True)
    counts = check_graph(*args, extra, lambda u, v: False)
    assert counts["components"] == 2 and counts["unreachable_queries"] == 8


def test_one_way_surface_is_never_silently_declared_detached(strip):
    floor, nodes, edges = strip
    with pytest.raises(ValueError, match="No verifiable reciprocal"):
        resolve_fragments(StraightMesh("one_way"), [floor], nodes, edges, [0], 0.1)


def test_readback_rejects_corrupt_reverse_and_extra_long_edges(strip):
    floor, nodes, edges = strip
    resolve_fragments(StraightMesh("walk"), [floor], nodes, edges, [0], 0.1)
    graph = dict(nodes=nodes, edges=edges)
    with pytest.raises(ValueError, match="disconnected"):
        check_graph(graph, [0], 1.0, lambda *a: None, {}, None)
    edges["2>1"]["path"] = []
    with pytest.raises(ValueError, match="reciprocal"):
        check_graph(graph, [0], 3.0, lambda *a: None, {}, None)

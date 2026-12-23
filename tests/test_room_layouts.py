"""Auxiliary synthetic layouts never supply formal navigation labels."""

import pytest

nx = pytest.importorskip("networkx")

from scripts.prepare_room_layouts import Shapes, junctions, prepare, room_graph


def test_openings_require_two_distinct_rooms_and_open_entries():
    def opening(owner, x):
        return {
            "empty": True,
            "roomId": owner,
            "polygon": [{"x": x, "z": 0}, {"x": x, "z": 2}],
        }

    def door(a, b, kind="Doorway", **fields):
        return dict(room0=a, room1=b, assetId=kind, **fields)

    graph = room_graph(
        {
            "rooms": [{"id": i, "roomType": "LivingRoom"} for i in range(6)],
            "walls": [
                opening(0, 1),
                opening(1, 1),
                opening(2, 2),
                opening(3, 2),
                opening(4, 2),
                opening(3, 3),
            ],
            "doors": [
                door(0, 0, openness=1),
                door(1, 2, openness=1),
                door(2, 3, "Doorframe_1"),
                door(3, 4, openness=0),
                door(4, 5, openness=0.5),
                door(2, 7, openness=1),
            ],
        }
    )
    assert set(graph.edges) == {(0, 1), (1, 2), (2, 3)}


def test_tied_shortest_exits_and_no_trivial_junction():
    graph = nx.Graph([(0, 1), (0, 2), (1, 3), (2, 3), (0, 4), (3, 5), (5, 6)])
    data = list(junctions(graph))
    assert [0, 3, 2, [1, 2]] in data
    assert [0, 5, 3, [1, 2]] in data
    assert not any(a == 0 and b == 6 for a, b, _, _ in data)
    assert not any(a == 4 for a, _, _, _ in data)
    assert list(junctions(nx.path_graph(3))) == []


def test_shapes_count_isomorphic_layouts_with_or_without_types():
    a = nx.path_graph(4)
    nx.set_node_attributes(a, "bedroom", "kind")
    b = nx.relabel_nodes(a, {0: 4, 1: 7, 2: 6, 3: 1})
    simple, typed = Shapes(False), Shapes(True)
    assert simple.index(a) == simple.index(b)
    assert typed.index(a) == typed.index(b)
    c = b.copy()
    c.nodes[1]["kind"] = "kitchen"
    assert simple.index(c) == simple.index(a)
    assert typed.index(c) != typed.index(a)


def test_reject_other_splits(tmp_path):
    with pytest.raises(ValueError, match="training split"):
        prepare(tmp_path / "test.jsonl.gz", tmp_path)

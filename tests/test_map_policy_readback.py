import numpy as np
import pytest

from cognitive_vln.map_policy.geometry_graph import Edge, GeometryGraph
from scripts.audit_policy_execution import replay


def test_execution_rebuilds_intermediate_edges_and_enforces_threshold_and_budget():
    xyz = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    graph = GeometryGraph(
        xyz, ["a", "b", "c"], range(3), dict(radius_m=3.0, min_move_m=0.3)
    )
    for u, v in ((0, 1), (1, 2)):
        graph.add(u, v, Edge(xyz[[u, v]].tolist(), 1.0))
    move = dict(
        node="a",
        edge_index=0,
        candidates=["b", "c"],
        move_logits=[-0.1, 0.5],
        stop_probability=0.24,
        decision="GO_TO",
        selected="c",
    )
    stop = dict(
        node="c",
        edge_index=2,
        candidates=[],
        move_logits=[],
        stop_probability=0.25,
        decision="STOP",
        selected=None,
    )
    result = replay(graph, 0, [move, stop], 0.25, 117)
    assert result == dict(
        nodes=["a", "b", "c"], path=xyz.tolist(), length_m=2.0, status="STOP"
    )
    limited = replay(graph, 0, [move], 0.25, 1)
    assert limited["status"] == "MOVE_LIMIT" and limited["nodes"] == ["a", "b"]
    with pytest.raises(ValueError, match="Selected waypoint"):
        replay(graph, 0, [dict(move, selected="b")], 0.25, 117)
    with pytest.raises(ValueError, match="Incorrect stop"):
        replay(graph, 0, [dict(move, stop_probability=0.25)], 0.25, 117)
    with pytest.raises(ValueError, match="Truncated"):
        replay(graph, 0, [move], 0.25, 117)

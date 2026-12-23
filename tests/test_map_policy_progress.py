import numpy as np
import pytest
import torch
from scipy.sparse.csgraph import dijkstra

from cognitive_vln.map_policy.candidates import RouteState
from cognitive_vln.map_policy.corrections import Rollin, reversed_arcs
from cognitive_vln.map_policy.dataset import Segment, collate, complete_demonstration
from cognitive_vln.map_policy.geometry_graph import Edge, GeometryGraph
from cognitive_vln.map_policy.losses import progress_loss


def fork(route=(0, 1, 3, 4)):
    xyz = np.array(
        [[0.0, 0, 0], [0.8, 0, 0], [1.6, 0, 0], [0.8, 0, 0.8], [0.8, 0, 1.6]]
    )
    g = GeometryGraph(
        xyz, list("abcde"), range(5), {"radius_m": 3.0, "min_move_m": 0.3}
    )
    for a, b in [(0, 1), (1, 2), (1, 3), (3, 4)]:
        for u, v in [(a, b), (b, a)]:
            g.add(u, v, Edge([xyz[u], xyz[v]], 0.8))
    state = RouteState(g, 0, [0, 0, 0, 1])
    events = [state.event]
    rows = []
    for i, u in enumerate(route):
        if i:
            events.append(state.advance(u))
        x = state.snapshot(i)
        x["label"] = {
            "stop": i == len(route) - 1,
            "positive": [],
            "hits": {route[-1]},
            "traversed": [i >= n for n in range(1, 5)],
        }
        rows.append(x)
    seg = Segment("room", "0", torch.randn(2, 8), events, rows)
    costs = dijkstra(reversed_arcs(g), indices=list(route), directed=True)
    return Rollin(seg, RouteState(g, 0, [0, 0, 0, 1]), costs)


def test_equivalent_landing_does_not_force_a_return_to_origin():
    lane = fork()
    x = lane.ref[0]
    x["label"]["positive"] = [x["rows"].index(2)]
    lane.follow(lane.state.waypoints[2])
    assert lane.cursor == 1 and lane.progress == pytest.approx(1.5)
    assert [e[1] for e in lane.history] == [0, 1, 2]
    row = lane.state.snapshot(2)
    stop, positive = lane.teacher(row)
    assert not stop and positive and all(row["rows"][i] in (3, 4) for i in positive)


def test_rejoining_at_the_planned_endpoint_after_a_shortcut():
    lane = fork((0, 1, 2, 1, 3, 4))
    # The route doubles back at 2. A direct walk to 3 is shorter than its arc.
    assert lane.ref[lane.horizon()]["node"] == 3
    lane.follow(lane.state.waypoints[3])
    assert lane.cursor == 4
    row = lane.state.snapshot(2)
    stop, positive = lane.teacher(row)
    assert not stop and [row["rows"][i] for i in positive] == [4]


def test_repeated_node_does_not_end_a_loop_prematurely():
    lane = fork((0, 1, 2, 1, 0))
    lane.follow(lane.state.waypoints[1])
    assert lane.cursor == 1
    lane.follow(lane.state.waypoints[2])
    assert lane.cursor == 2
    lane.follow(lane.state.waypoints[0])
    assert lane.cursor == 4 and lane.teacher(lane.state.snapshot(4)) == (True, [])


def test_demonstrated_chain_preserves_alternatives_and_requires_identical_hops():
    lane = fork()
    x = lane.ref[0]
    other = x["rows"].index(2)
    x["label"]["positive"] = [other]
    choices = {r["node"]: lane.state.graph.waypoints(r["node"]) for r in lane.ref}
    complete_demonstration(lane.ref, choices, 1.5)
    assert x["label"]["positive"] == [other, x["rows"].index(3)]
    assert lane.ref[2]["label"]["positive"] == [lane.ref[2]["rows"].index(4)]
    assert not lane.ref[-1]["label"]["positive"]
    complete_demonstration(lane.ref, choices, 1.5)
    assert len(x["label"]["positive"]) == 2
    loop = fork((0, 1, 2, 1, 3, 4))
    choices = {r["node"]: loop.state.graph.waypoints(r["node"]) for r in loop.ref}
    complete_demonstration(loop.ref, choices, 1.5)
    first = loop.ref[0]
    assert [first["rows"][j] for j in first["label"]["positive"]] == [2]


def test_stage_supervision_never_enters_policy_inputs():
    lane = fork()
    last = lane.ref[-1]["label"]
    last.update(hits={1, 3, 4}, terminal={4})
    batch = collate([lane.segment], shuffle=True)
    assert "traversed" not in batch.inputs
    assert (batch.targets["outcome"][-1, 1:] == -1).all()
    scores = torch.zeros(4, 4, requires_grad=True)
    loss = progress_loss({"traversed_logits": scores}, batch, None)
    loss.backward()
    assert (scores.grad < 0).tolist() == [r["label"]["traversed"] for r in lane.ref]

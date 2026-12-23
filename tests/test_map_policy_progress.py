import numpy as np
import pytest
import torch
from scipy.sparse.csgraph import dijkstra

from cognitive_vln.map_policy.action_alignment import action_chains, ordered_actions
from cognitive_vln.map_policy.candidates import RouteState
from cognitive_vln.map_policy.corrections import Rollin, reversed_arcs
from cognitive_vln.map_policy.dataset import Segment, collate
from cognitive_vln.map_policy.prepare import require_complete
from cognitive_vln.map_policy.targets import certify_movement


def test_readiness_requires_whole_corpus_and_move_labels():
    report = {
        k: dict(episodes=n, aligned=n, covered=10, move=10)
        for k, n in (("train", 10819), ("val_seen", 778), ("val_unseen", 1839))
    }
    require_complete(report)
    for field in ("episodes", "aligned", "covered"):
        report["val_unseen"][field] -= 1
        with pytest.raises(ValueError, match="val_unseen"):
            require_complete(report)
        report["val_unseen"][field] += 1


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


def test_low_cost_arrivals_are_neutral_but_return_shortcuts_stay_supervised():
    from cognitive_vln.map_policy.route_supervision import annotate_traces

    lane = fork((0, 1, 3, 4))
    origin = lane.ref[0]
    origin["label"]["positive"] = [origin["rows"].index(3)]
    annotate_traces(lane.state.graph, [lane.ref])
    # Both 1 and 4 continue efficiently towards 4. Going to 2 is a detour.
    assert origin["label"]["neutral_moves"] == {1, 4}
    assert not origin["label"]["optional_stop"]
    lane = fork((0, 1, 2, 1, 3, 4))
    annotate_traces(lane.state.graph, [lane.ref])
    assert not lane.ref[0]["label"].get("neutral_moves")


def test_alternatives_use_actual_arc_direction_and_terminal_phase():
    from cognitive_vln.map_policy.route_supervision import alternatives

    lane = fork((0, 1, 3, 4))
    row = lane.ref[0]
    row["label"]["hits"] = {0, 4}
    row["label"]["positive"] = [row["rows"].index(1)]
    costs = np.array([2.4, 1.6, np.inf, 0.8, 0.0])
    alternatives(row, lane.ref[1], costs, 2.4, on_route=True)
    assert not row["label"]["optional_stop"]
    alternatives(row, lane.ref[-1], costs, 2.4, on_route=True)
    assert row["label"]["optional_stop"]
    assert row["label"]["neutral_moves"] == {3, 4}
    assert 2 not in row["label"]["neutral_moves"]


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


def test_demonstrated_chain_requires_identical_hops_and_a_legal_suffix():
    lane = fork()
    x = lane.ref[0]
    other = x["rows"].index(2)
    x["label"]["positive"] = [other]
    g = lane.state.graph
    choices = action_chains([0, 1, 3, 4], g.waypoints)
    certify_movement(x, g.waypoints(0), choices[0], 1.5)
    assert x["label"]["positive"] == [x["rows"].index(3)]
    assert x["label"]["destinations"] == {3: 2}
    assert choices[-1] == {}
    loop = fork((0, 1, 2, 1, 3, 4))
    choices = action_chains([r["node"] for r in loop.ref], g.waypoints)
    first = loop.ref[0]
    certify_movement(first, g.waypoints(0), choices[0], 1.5)
    assert [first["rows"][j] for j in first["label"]["positive"]] == [2]


def test_ordered_solver_preserves_a_return_and_consumes_each_edge():
    import math
    from types import SimpleNamespace

    lane = fork((0, 1, 2, 1, 3, 4))
    g = lane.state.graph
    surface = SimpleNamespace(distance=math.dist)
    target = [0, 1, 2, 1, 3, 4]
    args = (g, surface, g.xyz[target], 0, g.xyz[4], 0.3)
    assert ordered_actions(*args, 5, 3.0) == target
    assert ordered_actions(*args, 4, 3.0) is None
    assert action_chains([0, 1, 0, 1, 3, 4], g.waypoints)[0] == {1: 1}


def test_internal_edge_updates_history_but_cannot_be_a_decision():
    xyz = np.array([[0, 0, 0], [0.12, 0, 0], [1, 0, 0], [2, 0, 0]])
    g = GeometryGraph(
        xyz, list("abcd"), range(4), {"radius_m": 3.0, "min_move_m": 0.30}
    )
    for i in range(3):
        g.add(i, i + 1, Edge([xyz[i], xyz[i + 1]], xyz[i + 1, 0] - xyz[i, 0]))
    choices = action_chains([0, 1, 2, 3], g.waypoints)
    assert choices == [{2: 2, 3: 3}, {}, {3: 3}, {}]
    assert not any(action_chains([0, 1], g.waypoints))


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

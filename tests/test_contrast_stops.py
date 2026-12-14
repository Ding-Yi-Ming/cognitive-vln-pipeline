from copy import deepcopy
from types import SimpleNamespace

import pytest

from cognitive_vln.semantic.contrast_stops import contrast_stops, progress_cost, replay_slot, select_stops


def fork():
    nodes = {n: dict(position=[x, 0., z], regions=["hall"], adjacent=[])
             for n, x, z in [("s", 0, 8), ("t", 0, 2), ("a", 0, .5), ("b", 1.5, 2),
                             ("c", -1.5, 2), ("d", 0, .4)]}
    edges = {}
    for x, y, length in [("s", "t", 6), ("t", "a", 1.5), ("t", "b", 1.5),
                         ("t", "c", 1.5), ("s", "d", 9)]:
        for u, v in [(x, y), (y, x)]:
            nodes[u]["adjacent"].append(u+v)
            edges[u+v] = {"from": u, "to": v, "length_m": length}
    planner = SimpleNamespace(nodes=nodes, edges=edges, start_attachment={"node": "s"}, blocked=set())
    routes = [dict(id=n, goal=n, matched=[n], edges=["st", "t"+n] if n != "d" else ["sd"])
              for n in "abcd"]
    return planner, routes, {n: 2./61 for n in "abcd"}


def test_prefix_can_cover_multiple_competitors_but_not_a_neighbor_behind_a_wall():
    p, routes, scores = fork()
    chosen = select_stops(routes, scores, p)
    assert [entry["stop"] for entry in chosen] == ["t", "d"]
    assert chosen[0]["edge_count"] == 1
    assert chosen[0]["residual_support"] == pytest.approx(.75)
    p.nodes["t"]["navigation_attributes"] = dict(can_stop=False)
    assert select_stops(routes, scores, p)[0]["stop"] == "a"
    p.nodes["t"]["navigation_attributes"]["can_stop"] = True
    p.blocked.update({"tb", "tc"})
    with pytest.raises(ValueError):
        select_stops(routes, scores, p)


def test_cut_rebuilds_physical_goal_and_only_displays_branch_evidence():
    p, routes, scores = fork()
    snapshot = deepcopy(routes)
    index = SimpleNamespace(names=dict(hall="hall", seat="chair", book="bookcase"),
                            local={"t": ["seat"], "d": ["book"], "a": ["book"]})
    def materialize(p, r, point, local):
        return [point, p.nodes[r["goal"]]["position"]]
    result, (choice, info) = contrast_stops(
        routes, (routes[0], dict(combined=scores)), p, index, [0, 0, 8], [0, 0, -1],
        None, materialize, lambda idx, p, r, f: r["goal"])
    assert result[0] is choice
    assert choice["edges"] == ["st"] and choice["matched"] == ["t"]
    assert choice["path"][-1] == p.nodes["t"]["position"]
    assert choice["description"] == choice["id"] == choice["goal"] == "t"
    assert [r["distinct_nearby"] for r in info["contrast"]["alternatives"]] == [
        ["chair"], ["bookcase"]]
    assert routes == snapshot


def test_duplicate_and_nonfinite_scores_cannot_gain_mass():
    p, routes, scores = fork()
    assert select_stops([], {}, p) == []
    with pytest.raises(ValueError):
        select_stops(routes*2, scores, p)
    with pytest.raises(ValueError):
        select_stops(routes, dict(scores, b=float("nan")), p)
    assert select_stops(routes[:1], scores, p)[0]["stop"] == "a"


def test_r2r_progress_is_soft_and_independent_from_walk_repetitions():
    p, routes, scores = fork()
    assert 0 == progress_cost(8) < progress_cost(4) < progress_cost(0) == 1
    assert progress_cost(27) == 1
    p.edges["st"]["length_m"] = 1.
    routes[0]["edges"] = ["st", "ts", "st", "ta"]
    assert select_stops(routes, scores, p)[0]["lead"] == "d"
    assert select_stops(routes, scores, p, progress=False)[0]["lead"] == "a"


def test_motor_replay_is_fixed_without_relabeling_the_production_ranking():
    p, routes, scores = fork()
    ranked = (routes[0], {"mode": "contrast_stops", "combined": scores})
    assert replay_slot(routes, ranked, 1) is ranked
    assert replay_slot(routes[:2], ranked, 3) is None
    alternate, info = replay_slot(routes, ranked, 2)
    assert alternate == routes[1] and info["forced_slot"] == 2
    assert info["mode"] == "contrast_replay" and ranked[1]["mode"] == "contrast_stops"
    with pytest.raises(ValueError):
        replay_slot(routes, ranked, 0)

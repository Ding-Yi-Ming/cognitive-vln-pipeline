from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from cognitive_vln.mapping.geometry import graph_distances
from cognitive_vln.semantic.landmark_search import align, backtrack, propagate
from cognitive_vln.semantic.landmark_routes import LandmarkIndex, landmarks, heading_preference
from cognitive_vln.semantic.evaluate_landmark_routes import choose, navigate


def graph():
    nodes = {n: {"adjacent": []} for n in "abcde"}
    edges = {}
    for src, dest, length in [("a", "b", 1), ("b", "c", 2), ("c", "b", 1),
                              ("a", "d", 2), ("d", "c", 1)]:
        nodes[src]["adjacent"].append(src + dest)
        edges[src + dest] = {"from": src, "to": dest, "length_m": length}
    return nodes, edges


def test_alignment_matches_exhaustive_ordered_search():
    nodes, edges = graph()
    cues = [{"b": 1., "d": 1.2}, {"c": 1.}, {"b": 1.}]
    scores, tables = align(nodes, edges, "a", cues, .2)
    distances = {n: graph_distances(nodes, edges, n)[0] for n in nodes}
    for goal in scores:
        oracle = []
        for x, y in product(nodes, repeat=2):
            seq = ["a", x, y, goal]
            cost = sum(distances[u].get(v, float("inf")) for u, v in zip(seq, seq[1:]))
            oracle.append(sum(c.get(n, 0) for c, n in zip(cues, seq[1:])) - .2*cost)
        assert scores[goal] == pytest.approx(max(oracle))
    assert "e" not in scores
    assert backtrack(edges, tables, "b") == (["ad", "dc", "cb"], ["d", "c", "b"])


def test_no_terminal_credit_after_departure_or_blocked_edge():
    nodes, edges = graph()
    scores, tables = align(nodes, edges, "a", [{"d": 2}, {"c": 3}], .1, {"dc"})
    assert scores["d"] == pytest.approx(1.8)
    assert backtrack(edges, tables, "c")[0] == ["ab", "bc"]
    assert scores["c"] == pytest.approx(2.7)
    edges["ab"]["length_m"] = -1
    with pytest.raises(ValueError):
        propagate(nodes, edges, {"a": 0}, .1)


def test_door_and_room_are_ordered_and_unmatched_adjectives_kept():
    sem = {"entities": {}, "regions": {"r": {"label": "kitchen", "category": "kitchen"}},
           "portals": {"p": {}}}
    cues = landmarks("Go into the kitchen, stop at the red sliding door.", sem)
    assert [r["phrase"] for r in cues] == ["kitchen", "red sliding door"]
    assert [r["ids"] for r in cues] == [["r"], ["p"]]
    assert not landmarks("Walk forward and turn left.", sem)


def test_heading_sign_is_habitat_convention():
    args = ("turn left", [0, 0, -1], [0, 0, 0])
    assert heading_preference(*args, [-1, 0, 0]) > heading_preference(*args, [1, 0, 0])


def test_view_only_is_not_an_approach_and_never_cross_a_disconnected_wall():
    facts = dict(regions={}, portals={}, landmarks={"obj": {"name": "bed"}})
    bindings = {"b": {"observe_landmark": ["obj"]}, "e": {"near_landmark": ["obj"]}}
    obj = {"name": "bed", "category": "bed", "status": "confirmed"}
    with patch("cognitive_vln.semantic.landmark_routes.map_facts", return_value=(facts, bindings)):
        idx = LandmarkIndex({"semantic": {"entities": {"obj": obj}, "regions": {}}})
    nodes, edges = graph()
    assert idx.links["obj"] == {"e": 1.}
    planner = SimpleNamespace(nodes=nodes, edges=edges, blocked=set())
    _, layers, _ = idx.ground("Walk to the bed", planner)
    assert layers[0].get("b", 0.) == 0.


def test_reranker_has_no_map_ids_and_balances_order():
    class Ranker:
        def call(self, request):
            assert set(request) == {"prompt", "ids", "system"}
            assert "private_" not in request["prompt"]
            return dict(scores={"A": 5, "B": 0}, input_tokens=20, output_tokens=0, seconds=.1)
    rows = [dict(id="private_"+str(i), description="an option", score=i) for i in range(2)]
    best, stat = choose("go", rows, Ranker())
    assert best == rows[1] and stat["input_tokens"] == 40
    assert stat["passes"][0]["order"] == stat["passes"][1]["order"][::-1]


def test_controller_stops_only_after_verified_arrival():
    from unittest.mock import Mock
    cfg = {"decision": {"max_decisions": 10, "max_stationary_repeats": 3}}
    point = [0, 0, 0]
    sim = Mock()
    sim.pose.return_value = {"position": point}
    index = Mock()
    index.routes.return_value = ([dict(goal="a")], [], {})
    module = "cognitive_vln.semantic.evaluate_landmark_routes."
    with patch(module+"Planner") as planner, patch(module+"Motor") as motor, patch(module+"Live"), \
            patch(module+"materialize"), patch(module+"describe"), patch(module+"route_choices", return_value={}):
        m = motor.return_value
        m.steps = [sim.pose()]
        planner.return_value.attach_start.return_value = {"node": "x"}
        for result, stopped in [("arrived", True), ("collision", False), ("budget", False)]:
            m.execute.return_value = result
            row = navigate(sim, SimpleNamespace(instruction="go"), {}, [], cfg, index, None)
            assert row["stopped"] is stopped
            assert (row["decisions"][-1]["selected_id"] == "stop") is stopped

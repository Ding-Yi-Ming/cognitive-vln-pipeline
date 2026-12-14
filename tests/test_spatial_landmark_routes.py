from types import SimpleNamespace
from unittest.mock import patch

import pytest

from cognitive_vln.semantic.evaluate_landmark_routes import main
from cognitive_vln.semantic.instruction_roles import (assign_roles, focus_index, normalize, opening_request,
                                               terminal_rewards)
from cognitive_vln.semantic.landmark_routes import LandmarkIndex, landmarks
from cognitive_vln.semantic.ordered_retrieval import words
from cognitive_vln.semantic.route_relations import (choose_spatial_route, end_of_flight, opening_evidence,
                                             opposite_side, transitions)


def semantic():
    rooms = {k: dict(category=name, label=name, nodes=[k]) for k, name in
             zip("abcde", ("bedroom", "bedroom", "kitchen", "stairs", "patio"))}
    entities = {k: dict(name="table", status="confirmed", region=r, position=[0, 0, 0])
                for k, r in zip("xyz", "ace")}
    return dict(entities=entities, regions=rooms, portals={"p": {}})


def parse(text, sem=None):
    sem = sem or semantic()
    text = normalize(text, sem)
    cues = landmarks(text, sem, contextual=True, roles=True)
    assign_roles(cues, words(text))
    return cues


@pytest.mark.parametrize("text,expected", [
    ("From the kitchen enter the bedroom through the door. Wait by the table.",
     [("start", "from"), ("via", "enter"), ("via", "through"), ("stop", "approach")]),
    ("Leave the bedroom and walk past the stairs into the kitchen.",
     [("start", "exit"), ("via", "pass"), ("destination", "enter")]),
    ("Stop before the door.", [("stop", "before")]),
    ("Go to the stairs. Stop just beyond the stairs.", [("via", "approach"), ("stop", "pass")]),
])
def test_ordered_roles(text, expected):
    assert [(c["role"], c["motion"]) for c in parse(text)] == expected


def test_stop_complements_do_not_displace_target():
    cues = parse("Stop by the table in the kitchen facing the door and the stairs.")
    assert [c["role"] for c in cues] == ["stop", "qualifier", "orientation", "orientation"]
    assert cues[focus_index(cues)]["phrase"] == "table"
    layers = [{"a": 1., "b": 1.}, {"a": .8}, {"b": 50.}, {"b": 40.}]
    terminal_rewards(cues, layers)
    assert layers[-1] == pytest.approx({"a": 2.56, "b": 1.8})
    assert not any(layers[:-1])
    assert parse("Wait at the entrance to the bedroom.")[0]["role"] == "stop"


def test_outdoor_names_only_fall_back_if_missing():
    assert parse("Go onto the deck.")[0]["ids"] == ["e"]
    data = semantic()
    data["regions"]["f"] = dict(category="deck", label="deck")
    assert parse("Go onto the deck.", data)[0]["ids"] == ["f"]


def fixture_index(roles=True):
    sem = semantic()
    facts = dict(regions=sem["regions"], landmarks=sem["entities"],
                 portals={"p": dict(description="bedroom door", regions=["a", "b"],
                                    binding_status="semantic_only",
                                    nearest_nodes=[dict(region="b", node="b", distance_m=.4)])})
    bindings = {"a": {"near_landmark": ["x"]}, "e": {"observe_landmark": ["z"]},
                "c": {"near_side_m": {"y": ["N", .5]}}}
    nodes = {k: dict(adjacent=[], position=[i-1, 0, 0], regions=[k]) for i, k in enumerate("abcde")}
    planner = SimpleNamespace(nodes=nodes, edges={}, blocked=set(), regions=sem["regions"],
                              data=dict(semantic=sem))
    with patch("cognitive_vln.semantic.landmark_routes.map_facts", return_value=(facts, bindings)):
        return LandmarkIndex({"semantic": sem}, roles=roles), planner


def test_context_cannot_add_landings_and_keeps_semantic_portal_separate():
    new, planner = fixture_index()
    old, _ = fixture_index(False)
    assert old.links == new.links and old.ids == new.ids and new.documents == old.documents
    assert "z" not in new.context and "z" not in new.links
    assert new.context["p"]["kind"] == "semantic_only"
    assert new.context["p"]["sides"] == {"b": "b"}
    assert new.context["y"]["approaches"] == {"c": ["N", .5]}
    assert new.context["c"]["neighbors"] == ["y"]
    cues, layers, _ = new.ground("Stop by the table in the kitchen.", planner)
    assert cues[0]["preferred_regions"] == ["c"]
    assert layers[-1]["c"] > layers[-1]["a"] > 0.
    assert "e" not in layers[-1]
    assert opposite_side(cues[0], new, planner, "a", "c") > 0
    assert opposite_side(cues[0], new, planner, "a", "a") == 0.


def test_changes_are_ordered_and_require_distinct_known_rooms():
    cues = parse("Leave the kitchen and enter a bedroom.")
    assert not transitions([{"c"}, {"c", "a"}, {"a"}, set(), {"c"}], cues, semantic()["regions"])
    events = transitions([{"c"}, {"a"}], cues, semantic()["regions"])
    assert [e["motion"] for e in events] == ["exit", "enter"]


def test_typed_ordinal_excludes_wrong_room_and_handles_final_turn():
    req = opening_request("enter the second bedroom on the left", semantic())
    assert req == dict(number=2, rooms=["a", "b"], side="left")
    path = [[0, 0, 2], [0, 0, 0], [-1, 0, 0]]
    doors = [dict(id=k, side="left", gap=2.) for k in "xyz"]
    doors[-1].update(side="ahead", gap=.15)
    ctx = {k: {"rooms": [r]} for k, r in zip("xyz", "acb")}
    info, bonus = opening_evidence(req, doors, ctx, path, {"z": dict(position=[-.9, 0, 0])})
    assert info["sequence"] == ["x", "z"] and bonus > 0.
    assert opening_evidence(dict(req, number=-1), doors, ctx, path, {}) == ({}, 0.)


def test_flight_uses_local_height_not_world_height():
    idx, planner = fixture_index()
    idx.links["d"]["low"] = 1.
    planner.nodes["low"] = dict(position=[0, -2, 0], regions=["d"])
    focus = parse("Go up to the first step and wait.")[-1]
    assert focus["end_of_flight"] == "first_step"
    assert end_of_flight(focus, planner.nodes["low"], idx, planner) > 0.
    assert end_of_flight(focus, planner.nodes["d"], idx, planner) == 0.


def test_all_candidates_reranked_without_unverified_crossing_bonus():
    idx, planner = fixture_index()
    idx.semantic["portals"]["p"].update(position=[0, 0, 0], geometry_edges=[])
    cues = parse("Walk through the door. Stop in the kitchen.")
    candidates = [dict(id=str(i), goal="c", path=[[0, 0, 0], [1, 0, 0]], edges=[],
                       score=1., matched=["c", "c"]) for i in range(8)]
    _, stats = choose_spatial_route("Walk through the door. Stop in the kitchen.",
                                    candidates, cues, idx, planner, [1, 0, 0])
    assert len(stats["reranked"]) == 8
    assert all("through" not in e["adjustments"] for e in stats["evidence"].values())
    assert all("threshold" not in e["adjustments"] for e in stats["evidence"].values())


@pytest.mark.parametrize("flag", [["--instruction-aware"], ["--ranker", "unused"]])
def test_reject_incompatible_rankers_before_loading_models(flag):
    with pytest.raises(SystemExit):
        main(["--map", "map", "--config", "config", "--output", "out", "--spatial-routes", *flag])


def test_side_without_number_does_not_invent_first():
    req = opening_request("enter the door on your right", semantic())
    assert req == dict(number=None, rooms=[], side="right")
    doors = [dict(id="p", side="right", gap=.35)]
    info, bonus = opening_evidence(req, doors, {"p": {"rooms": []}}, [[0, 0, 0], [1, 0, 0]], {})
    assert bonus > 0 and "observed_order" not in info


def test_context_vectors_do_not_create_a_match_to_an_unrelated_head():
    class Encoder:
        def call(self, request):
            # A word that matches only a room's context, not its own features.
            vectors = [[1., 0.] if t == "mural" or "contains" in t else [0., 1.]
                       for t in request["texts"]]
            return dict(vectors=vectors, input_tokens=len(vectors), seconds=0.)
    sem = semantic()
    facts = dict(regions=sem["regions"], landmarks=sem["entities"], portals={})
    bindings = {"a": {"near_landmark": ["x"]}}
    with patch("cognitive_vln.semantic.landmark_routes.map_facts", return_value=(facts, bindings)):
        idx = LandmarkIndex({"semantic": sem}, Encoder(), contextual=True)
    assert idx.cost["input_tokens"] == 2*len(idx.ids)
    _, planner = fixture_index()
    assert not idx.ground("Stop by the mural.", planner)[0]


def test_guard_rejects_unrequested_height_and_semantic_only_approach():
    from cognitive_vln.semantic.route_guard import arbitrate
    idx, planner = fixture_index()
    planner.floors = [SimpleNamespace(cell=.1)]
    def route(goal, rise=0.):
        return dict(goal=goal, edges=[], path=[[0., 0., 0.], [1., rise, 0.]])
    text = "Stop by the table in the kitchen."
    cues = parse(text)
    def audit(a, b):
        return arbitrate(text, route(a), b, cues, idx, planner)
    assert audit("a", route("c"))["selected"] == "spatial"
    assert audit("a", route("c", -2.))["reason"] == "worse_height"
    assert audit("a", route("e"))["reason"] == "no_direct_landing"
    assert audit("c", route("a"))["selected"] == "ordered"
    assert audit("c", route("c"))["reason"] == "same_endpoint"


def test_guard_safeguards_qualifier_and_ignores_marginal_traversal_difference():
    from cognitive_vln.semantic.route_guard import prefer_spatial
    prior = dict(goal="a", bindings=["x"], matched_words=["table"], owner=False,
                 qualifiers=["chair"], vertical_cost=0., across_m=2.)
    other = dict(prior, goal="b", bindings=["y"], across_m=2.1)
    assert prefer_spatial(prior, other, .1) == (False, "insufficient_change")
    assert prefer_spatial(prior, dict(other, across_m=3.), .1) == (True, "area_traversal")
    assert prefer_spatial(prior, dict(other, qualifiers=[], across_m=3.), .1) == (False, "lost_qualifier")


def test_guard_reuses_index_without_changing_either_route_or_hiding_costs():
    from cognitive_vln.semantic.evaluate_landmark_routes import guarded_proposals
    idx, planner = fixture_index()
    planner.floors = [SimpleNamespace(cell=.1)]
    def generate(index, *args):
        key = "c" if index.roles else "a"
        option = dict(id=key, goal=key, score=1. if index.roles else 20., edges=[],
                      matched=[key, key], path=[[0., 0., 0.], [1., 0., 0.]])
        return [option], parse("Wait by the table in the kitchen."), dict(calls=1, input_tokens=9)
    idx.semantic["portals"] = {}
    with patch("cognitive_vln.semantic.evaluate_landmark_routes.proposals", side_effect=generate):
        pool, _, cost, (choice, meta) = guarded_proposals(
            idx, "Wait by the table in the kitchen.", planner, "a", [1., 0., 0.], [0., 0., 0.], None)
    assert choice is pool[0] and choice["goal"] == "c"
    assert idx.roles and idx.contextual
    assert meta["guard"]["pools"] == {"ordered": ["a"], "spatial": ["c"]}
    assert cost == dict(calls=2, input_tokens=18)


def test_context_preserves_partial_batch_and_ordered_embeddings_exactly():
    class PaddingSensitiveEncoder:
        def __init__(self):
            self.sizes = []

        def call(self, request):
            texts = request["texts"]
            self.sizes.append(len(texts))
            width = max(map(len, texts))
            return dict(vectors=[[len(t), width] for t in texts], input_tokens=len(texts), seconds=.1)

    rooms = {str(i): dict(label="kitchen", category="kitchen", nodes=[str(i)]) for i in range(129)}
    sem = dict(entities={}, regions=rooms)
    facts = dict(regions=rooms, landmarks={}, portals={})
    first, second = PaddingSensitiveEncoder(), PaddingSensitiveEncoder()
    with patch("cognitive_vln.semantic.landmark_routes.map_facts", return_value=(facts, {})):
        pure = LandmarkIndex({"semantic": sem}, first)
        extra = LandmarkIndex({"semantic": sem}, second, roles=True)
    assert first.sizes == [128, 1]
    assert second.sizes == first.sizes * 2
    assert (pure.embeddings == extra.embeddings).all()
    assert extra.cost["calls"] == 4 and extra.cost["compute_seconds"] == pytest.approx(.4)

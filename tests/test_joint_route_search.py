from itertools import combinations_with_replacement
from types import SimpleNamespace

import pytest

from cognitive_vln.semantic.entrance_context import destination_context, entrance_evidence
from cognitive_vln.semantic.evaluate_landmark_routes import main
from cognitive_vln.semantic.joint_route_search import align_walk, fuse_walks, joint_proposals
from cognitive_vln.semantic.pilot import route_groups


def test_groups_are_per_route_and_exclude_mapping_siblings():
    rows = [dict(id=str(i), trajectory_id=i//3) for i in range(24)]
    mapping = [dict(id="2", trajectory_id="0")]
    groups = route_groups(rows, mapping, development_ids=["3", "4", "9"])
    assert [e["id"] for e in groups["mapping"]] == ["0", "1", "2"]
    assert [e["id"] for e in groups["development"]] == ["3", "4", "5", "9", "10", "11"]
    assert len(groups["validation"]) == 15
    def ids(v):
        return {k: {e["trajectory_id"] for e in a} for k, a in v.items()}
    assert ids(route_groups(rows, mapping, seed=5)) == ids(route_groups(rows[::-1], mapping, seed=5))
    for bad in (["0"], ["100"], ["3", "3"], [str(i) for i in range(3, 24)]):
        with pytest.raises(ValueError):
            route_groups(rows, mapping, development_ids=bad)


def test_ordered_alignment_matches_brute_force_with_a_revisit():
    path = list("abaca")
    layers = [{"b": 3}, {"a": 2}, {"c": 7}, {"b": 99, "a": 1}]
    score, nodes = align_walk(path, layers)
    oracle = max(sum(q.get(path[j], 0.) for q, j in zip(layers, (*seq, len(path)-1)))
                 for seq in combinations_with_replacement(range(len(path)), len(layers)-1))
    assert score == oracle == 13
    assert nodes == list("baca")
    assert align_walk(["a"], layers) == (3, list("aaaa"))
    with pytest.raises(ValueError):
        align_walk([], layers)


def test_fusion_can_pick_neither_winner_and_does_not_double_count():
    def item(n, x, y):
        return dict(goal=n, scores=dict(ordered=x, spatial=y))
    pool = [item("a", 5, 1), item("a", 4.5, .5), item("b", 4, 4),
            item("c", 1, 5), item("d", 3, 2)]
    best = fuse_walks(pool)[0]
    assert best["goal"] == "b" and best["fused"] == pytest.approx(2/62)
    for p in pool:
        p["scores"]["ordered"] *= 1000
    assert fuse_walks(pool)[0]["goal"] == "b"


def corridor():
    def node(x, z, room):
        return dict(position=[x, 0, z], regions=[room])
    nodes = dict(s=node(0, 4, "hall"), a=node(0, 2, "hall"), b=node(0, 0, "hall"),
                 x=node(-1, 2, "r1"), y=node(-1, 0, "r2"))
    edges = {"by": {"from": "b", "to": "y"}}
    planner = SimpleNamespace(nodes=nodes, edges=edges)
    sem = dict(regions={r: dict(category="bedroom", label="bedroom") for r in ("r1", "r2")},
               portals={"p": dict(position=[-.5, 0, 2], geometry_edges=[]),
                        "q": dict(position=[-.5, 0, 0], geometry_edges=["by"])})
    context = dict(p=dict(sides=dict(a="hall", x="r1"), rooms=["hall", "r1"], kind="semantic_only"),
                   q=dict(sides=dict(b="hall", y="r2"), rooms=["hall", "r2"], kind="verified_crossing"))
    idx = SimpleNamespace(semantic=sem, context=context, names={"r1": "bedroom", "r2": "bedroom"},
                          documents=dict(r1="bedroom, blue curtains", r2="bedroom, yellow curtains"),
                          local=dict(a=["p"], b=["q"], y=["q"]))
    openings = [dict(id="p", crossed=False, gap=2., along=2.),
                dict(id="q", crossed=True, gap=.5, along=4.)]
    return idx, planner, openings


def test_direction_local_number_and_distinguishing_room_cues():
    idx, planner, openings = corridor()
    cues = [dict(index=3, ids=["r1", "r2"], role="destination", motion="enter")]
    req = destination_context("Enter the second bedroom on the left with yellow curtains", cues, idx)
    facts = entrance_evidence(req, list("saby"), openings, idx, planner)
    assert facts["approach"]["crossed"] and facts["approach"]["source"] == "hall"
    assert facts["sequence"] == ["p", "q"] and facts["adjustments"]["local_order"] > 0
    assert facts["distinctive"] == {"r2": ["yellow"]}
    # A new hallway starts a new count.
    planner.nodes["t"] = dict(position=[0, 0, 1], regions=["junction"])
    different = entrance_evidence(req, list("satby"), openings, idx, planner)
    assert different["sequence"] == ["q"]
    assert different["adjustments"].get("local_order", 0.) <= 0.


def test_visual_threshold_does_not_verify_crossing_or_grant_room_entry():
    idx, planner, openings = corridor()
    req = dict(rooms=["r1", "r2"], origin=["hall"], entering=True, before=False, door=True,
               ordinal=None, features={})
    idx.context["q"]["kind"] = "semantic_only"
    facts = entrance_evidence(req, list("saby"), openings, idx, planner)
    assert not facts["approach"]["crossed"]
    assert "entered" not in facts["adjustments"]
    assert facts["adjustments"]["typed_threshold"] > 0
    idx.context["q"]["kind"] = "verified_crossing"
    idx.semantic["portals"]["q"]["geometry_edges"] = []
    assert not entrance_evidence(req, list("saby"), openings, idx, planner)["approach"]["crossed"]
    idx.context["q"]["sides"] = {"b": "hall"}
    assert entrance_evidence(req, list("saby"), openings, idx, planner)["approach"] is None


def test_shared_goal_alternatives_are_scored_before_dedup_and_no_extra_encoding():
    idx, planner, _ = corridor()
    planner.regions = {}
    idx.semantic["portals"] = {}
    planner.data = {"semantic": idx.semantic}
    planner.edges.update(sa=dict(to="a", **{"from": "s"}, length_m=2.),
                         ab=dict(to="b", **{"from": "a"}, length_m=2.),
                         sb=dict(to="b", **{"from": "s"}, length_m=4.))
    class Index:
        roles = contextual = True
        semantic, local = idx.semantic, idx.local

        def ground(self, instruction, planner):
            cues = [dict(ids=[], phrase=k, role=r, motion="approach", index=i)
                    for i, (k, r) in enumerate([("chair", "via"), ("bed", "stop")])]
            return cues, [{"a": 1.}, {"b": 1.}], dict(calls=1, input_tokens=2, compute_seconds=0.)
    def generate(index, *args, grounded):
        edges = ["sa", "ab"] if index.roles else ["sb"]
        options = [dict(id="b", goal="b", edges=edges, matched=["b", "b"],
                        path=[[0, 0, 4], [0, 0, 0]])]
        return options, grounded[0], grounded[2]
    results, _, cost, (winner, meta) = joint_proposals(
        Index(), "chair bed", planner, "s", [0, 0, -1], None, None, generate)
    assert len(meta["walks"]) == 2 and len(results) == 1
    assert winner["edges"] == ["sa", "ab"] and cost["calls"] == 2
    assert winner["matched"] == ["b", "b"]


@pytest.mark.parametrize("flag", ["--guarded-routes", "--instruction-aware"])
def test_mixed_ranker_flags_are_rejected_before_loading_models(flag):
    with pytest.raises(SystemExit):
        main(["--map", "x", "--output", "y", "--config", "z", "--entrance-aware", flag])


def test_untyped_opening_keeps_actual_entry_direction():
    idx, planner, openings = corridor()
    req = dict(rooms=[], origin=[], entering=True, before=False, door=True, features={},
               ordinal=dict(rooms=[], side="left", number=2))
    approach = entrance_evidence(req, list("saby"), openings, idx, planner)
    assert approach["approach"]["source"] == "hall"
    assert approach["approach"]["destination"] == "r2"
    assert approach["approach"]["crossed"] and approach["sequence"] == ["p", "q"]

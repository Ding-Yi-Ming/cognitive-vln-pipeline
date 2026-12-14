from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from cognitive_vln.semantic.evaluate_landmark_routes import main
from cognitive_vln.semantic.landmark_routes import LandmarkIndex
from cognitive_vln.semantic.landmark_weights import ORIGINAL, SINGLE_CHANGES, map_scales, resolve_weights
from scripts.audit_landmark_weights import compare


def geometry(scale=1.):
    nodes = {n: {"adjacent": []} for n in "abcd"}
    edges = {}
    for key, length in (("ab", 1.), ("ab2", 8.), ("bc", 3.)):
        nodes[key[0]]["adjacent"].append(key)
        edges[key] = {"from": key[0], "to": key[1], "length_m": length * scale}
    return dict(nodes=nodes, edges=edges)


def test_directed_units_ignore_self_unreachable_and_longer_parallel_edges():
    # Reachable distances are 1, 3 and 4. Adjacent distances are 1 and 3.
    assert map_scales(geometry()) == {"route_m": 3., "edge_m": 2.}
    for name, local in (("global", 3.), ("local", 2.)):
        w = resolve_weights(name, geometry())
        assert w.walk == 1. / 3
        assert w.proximity == w.portal == 1. / local
        cm = resolve_weights(name, geometry(100))
        for field in ("walk", "proximity", "portal"):
            assert getattr(cm, field) * 100 == pytest.approx(getattr(w, field))
    with pytest.raises(ValueError):
        map_scales(geometry(0))
    with pytest.raises(ValueError):
        map_scales(geometry(-1))


def test_fixed_controls_and_matching():
    assert resolve_weights("orig", {}) is ORIGINAL
    assert ORIGINAL.match(True, .5, .7) == 1 + (.38 * .5 + .82 * .7)
    assert ORIGINAL.match(False, 1., -.3) == .38
    assert resolve_weights("binary", {}).match(True, 1., 1.) == 1
    assert resolve_weights("unit", {}).match(True, 1., 1.) == 3
    assert resolve_weights("keepwalk", {}).walk == ORIGINAL.walk
    assert resolve_weights("walkonly", {}).walk == 1.
    changes = {name: {k for k, v in asdict(w).items() if getattr(ORIGINAL, k) != v}
               for name, w in SINGLE_CHANGES.items()}
    assert changes == dict(binary={"binary"}, head={"heading"}, relation={"relation"},
                           terminal={"terminal"}, round_walk={"walk"},
                           equal_text={"lexical", "dense"}, round_text={"lexical", "dense"})


def test_binary_keeps_admission_and_spatial_binding_rules():
    facts = dict(regions={}, portals={}, landmarks={"e": {"name": "bed"}})
    obj = {"name": "bed", "category": "bed", "status": "confirmed"}
    data = {"semantic": {"entities": {"e": obj}, "regions": {}}}
    planner = SimpleNamespace(**geometry(), blocked=set())
    with patch("cognitive_vln.semantic.landmark_routes.map_facts",
               return_value=(facts, {"c": {"patch_side_m": ["e"]}})):
        idx = LandmarkIndex(data, weights=SINGLE_CHANGES["binary"])
    assert idx.ground("Walk to the bed", planner)[1][0]["c"] == pytest.approx(.8 * 1.8)
    assert idx.ground("Walk to the refrigerator", planner)[1] == []


def test_endpoint_comparison_keeps_missing_plans_and_separates_changed_alignment():
    def plan(n, matched, hit):
        return dict(goal=n, edges=[], matched=matched, hit=hit)
    rows = [dict(orig=plan(None, [], False), test=plan("b", ["b"], True)),
            dict(orig=plan("a", ["c"], True), test=plan("a", ["d"], True))]
    assert compare(rows, ["test"])["test"] == dict(tasks=2, hits=2, changed_stop=1,
                                                  changed_plan=2, won=1, lost=0)


@pytest.mark.parametrize("option", ["--joint-routes", "--contextual-landmarks", "--height-aware"])
def test_ablation_rejects_secondary_scoring(option):
    with pytest.raises(SystemExit) as err:
        main(["--config", "x", "--map", "y", "--output", "z", "--landmark-ablation", "unit", option])
    assert err.value.code == 2

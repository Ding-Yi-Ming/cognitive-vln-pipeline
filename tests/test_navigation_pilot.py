from types import SimpleNamespace

import numpy as np
import pytest

from cognitive_vln.mapping.geometry import Floor
from cognitive_vln.semantic.instruction_progress import (parse, turns, alignment, ordinal_score,
                                                    opening_sequence, add_progress, score)
from cognitive_vln.semantic.pilot import selected_episodes
from cognitive_vln.semantic.portal_discovery import elevation_threshold
from cognitive_vln.semantic.refine_navigation_map import grow, watershed, threshold_pair
from cognitive_vln.semantic.route_recovery import quarantine, recover_route, alternatives


def test_scene_subset_has_no_silent_fallback():
    eps = [{"id": "1"}, {"id": "2"}]
    assert selected_episodes(eps, None) == eps
    assert selected_episodes(eps, ["2"]) == eps[1:]
    for bad in ([], ["1", "1"], ["3"]):
        with pytest.raises(ValueError):
            selected_episodes(eps, bad)


def test_direction_and_order():
    plan = parse("Turn right and take the second door on your left. Wait inside.")
    assert plan["turns"] == ["right"]
    assert plan["terminal"] == "inside"
    actual = turns([[0, 0, 0], [2, 0, 0], [2, 0, -1]], [0, 0, -1])
    assert actual == ["right", "left"]
    assert alignment(["right", "left"], actual) > alignment(["left", "right"], actual)
    assert alignment(["right", "right"], actual) == .5
    seq = [dict(side="left", gap=2), dict(side="right", gap=.1), dict(side="left", gap=.5)]
    assert ordinal_score(plan, seq) > 0
    assert ordinal_score(plan, seq[1:]) < 0


def test_opening_proximity_does_not_mean_crossing():
    path = [[0, 0, 0], [0, 0, -2]]
    ports = {k: {"geometry_edges": ["e"], "position": q} for k, q in
             (("p", [-.25, 0, -1]), ("above", [.1, 2, -1]), ("r", [.6, 0, -1.7]))}
    seen = opening_sequence(path, ports, set())
    assert [o["side"] for o in seen] == ["left", "right"]
    assert not any(o["crossed"] for o in seen)
    assert [o["crossed"] for o in opening_sequence(path, ports, {"e"})] == [True, False]


def test_plans_are_not_execution_receipts():
    payload = {"instruction": "Leave the room and turn left", "candidates": []}
    travel = add_progress(payload, [], None, None, {"movements": []})
    assert travel and not payload["progress"]["observed_turns"]
    moved = {"moved_m": 1, "events": [{"type": "turn", "label": "left"}]}
    assert not add_progress(payload, [], None, None, {"movements": [moved]})
    assert payload["progress"]["observed_turns"] == ["left"]
    payload["instruction"] = "Wait here."
    assert not add_progress(payload, [], None, None, {"movements": []})


def test_motion_need_not_follow_from_co_located_nouns():
    p = SimpleNamespace(edges={}, nodes={"a": {"regions": ["r"]}}, regions={"r": {}})
    r = dict(edges=[], goal="a", matched=["a", "a"])
    def part(text):
        return score(parse(text), {"openings": []}, r, [{"ids": []}]*2, SimpleNamespace(local={}), p)
    assert part("Cross through the room")["no_transition"] < 0
    assert "no_transition" not in part("Wait by the sink in the kitchen")


def graph():
    points = {"a": [-.4, 0, 0], "b": [.4, .2, 0]}
    nodes = {k: dict(position=p, floor=i, regions=[k], adjacent=[k+">"+other])
             for i, (k, p, other) in enumerate([("a", points["a"], "b"), ("b", points["b"], "a")])}
    edges = {u+">"+v: {"from": u, "to": v, "status": "geometry_verified", "length_m": .83,
                       "from_floor": nodes[u]["floor"], "to_floor": nodes[v]["floor"],
                       "path": [points[u], points[v]]} for u, v in [("a", "b"), ("b", "a")]}
    return dict(nodes=nodes, edges=edges)


def test_transition_requires_reciprocal_measured_links():
    g = graph()
    record = dict(floor=0, connections=["a", "b"], position=[0, .1, 0])
    assert set(elevation_threshold(record, g)) == set(g["edges"])
    assert not elevation_threshold({**record, "position": [0, 1.9, 0]}, g)
    del g["edges"]["b>a"]
    assert not elevation_threshold(record, g)


def test_threshold_preserves_verified_seeds():
    g = graph()
    g["nodes"]["b"]["floor"] = 0
    p = dict(connections=["a", "b"], floor=0, position=[0, .1, 0])
    fixed = {"a": {"a"}, "b": {"b"}}
    assert threshold_pair(p, g["nodes"], g["edges"], fixed) == ("a", "b")
    assert not threshold_pair({**p, "position": [0, 0, 1]}, g["nodes"], g["edges"], fixed)
    g["edges"]["b>a"]["status"] = "unverified"
    assert not threshold_pair(p, g["nodes"], g["edges"], fixed)


def test_isolated_cells_are_never_joined_by_watershed():
    nav = np.ones((9, 9), bool)
    nav[4, :] = False
    f = Floor(0, 0., .1, (0, 0), nav, ~nav, np.ones_like(nav, float), nav)
    owners = grow(f, set(map(tuple, np.argwhere(nav))), {"left": {(1, 1)}}, np.zeros_like(nav))
    assert all(x < 4 for x, y in owners)
    assert not grow(f, {(1, 1)}, {"x": {(1, 1)}, "y": {(1, 1)}}, np.zeros_like(nav))


def test_hov_markers_leave_occupancy_unchanged():
    pytest.importorskip("cv2")
    nav = np.ones((80, 80), bool)
    nav[40, :] = False
    before = nav.copy()
    basins = watershed(nav, .05)
    assert np.array_equal(nav, before)
    assert basins.shape == nav.shape and np.all(basins[~nav] == 0)
    assert len(set(basins[basins > 0])) >= 2


def test_recovery_excludes_only_the_failed_direction(monkeypatch):
    p = SimpleNamespace(**graph(), blocked=set(), start_snap_m=.94)
    key = quarantine(p, {"edges": ["a>b"]}, [-.4, 0, 0])
    assert key == "a>b" and p.blocked == {key}
    assert not alternatives(p, "b", {"ids": ["seat"]}, SimpleNamespace(links={"seat": {"a": 1, "b": 1}}))
    monkeypatch.setattr("cognitive_vln.semantic.route_recovery.route_choices",
                        lambda *args: {"b": (1., "a", ["a>b"])})
    assert recover_route(p, None, [-.4, 0, 0], "b", {}, {("b", ("a>b",))}) is None


@pytest.mark.parametrize("text", ["Do not move.", "Stop before you enter the hallway.", "Wait here."])
def test_stationary_instructions(text):
    assert not parse(text)["requires_travel"]

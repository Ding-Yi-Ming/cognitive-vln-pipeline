"""Closed-loop regressions for folded routes and live rejoin checks."""
from math import dist
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from cognitive_vln.mapping.geometry import Floor
from cognitive_vln.mapping.navigation import smooth_path
from cognitive_vln.semantic import navigation as nav
from cognitive_vln.semantic.sol_navigation import checked_path
from test_waypoint_navigation import Sim


def folded_route():
    # A side cell can be reached only from the rear anchor. A straight
    # approach to that cell fails, but the main corridor is unobstructed.
    cells = np.ones((3, 13), dtype=bool)
    links = {((1, z), (1, z+1)) for z in range(12)}
    links.add(((1, 12), (2, 12)))
    floor = Floor(0, 0., .1, [0, 0], cells, ~cells, cells.astype(float), cells, links=links)
    path = [floor.xyz(c) for c in [(1, 6), (1, 12), (2, 12), (1, 0)]]
    planner = SimpleNamespace(floor=lambda p: floor, steerable=Mock(return_value=True),
                              edges={"e": {"path": path[1:]}})
    return floor, planner, path


def test_rejoin_only_with_verified_line_and_live_clearance():
    floor, planner, path = folded_route()
    start, anchor, _, end = path
    local = object()
    assert smooth_path(floor, path) == [start, anchor, end]
    assert checked_path(planner, start, end, ["e"], local) == [start, end]
    planner.steerable.assert_called_once_with(start, end, local)
    planner.steerable.return_value = False
    assert checked_path(planner, start, end, ["e"], local) == [start, anchor, end]


@pytest.mark.parametrize("veto", ["missing_link", "height_change", "other_layer"])
def test_rejoin_respects_map_and_elevation(veto):
    floor, planner, path = folded_route()
    if veto == "missing_link":
        floor.links.remove(((1, 3), (1, 4)))
    elif veto == "height_change":
        path[1][1] = .14
    else:
        planner.floor = lambda p: floor if p == path[0] else None
    assert nav.smooth_route(planner, path, object()) == smooth_path(floor, path)
    planner.steerable.assert_not_called()


def make_motor():
    sim = Sim([0., 0., 0.])
    live = SimpleNamespace(local=object(), capture=lambda *args: True)
    cfg = {"execution": {"max_actions": 100, "max_travel_m": 20.}, "evidence": {"arrival_m": .26}}
    planner = SimpleNamespace(steerable=lambda p, q, local: abs(q[0]) < .14)
    motor = nav.Motor(sim, planner, live, cfg)
    motor.steps = list(sim.steps)
    return motor


def test_motor_tracks_return_leg_even_when_first_segment_is_closer_in_height():
    motor = make_motor()
    path = [[0., 0., 0.], [-.1, -.08, .6], [0., -.08, -.2], [0., -.08, -1.]]
    assert motor.execute({"path": path}) == "arrived"
    points = [s["position"] for s in motor.steps if s.get("action") == "move_forward"]
    assert max(p[2] for p in points) > .4  # actually followed the outbound leg
    assert dist(points[-1], path[-1]) <= motor.arrival


def test_no_progress_cycle_yields_to_replanning_and_does_not_poison_next_leg():
    motor = make_motor()
    # Force a side-to-side oscillation at constant arc length.
    def reverse(path, p, forward, best, projection):
        return [(1., 12, (np.asarray(p) - .25*forward).tolist())]

    with patch.object(nav, "route_step_candidates", reverse):
        assert motor.execute({"path": [[0., 0., 0.], [1., 0., 0.]]}) == "route_stalled"
    assert sum(s.get("action") == "move_forward" for s in motor.steps) == 2
    assert motor.execute({"path": [[0., 0., 0.], [0., 0., -1.]]}) == "arrived"

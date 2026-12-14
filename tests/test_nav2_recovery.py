"""Check the Nav2 port and the native-action boundary without a path oracle."""
from math import dist
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from cognitive_vln.mapping.geometry import Floor
from cognitive_vln.semantic import navigation as nav
from cognitive_vln.semantic.nav2_recovery import PositionGoalChecker, SmacLattice, recover
from test_waypoint_navigation import Sim


def grid(height=0., ident=0):
    cells = np.ones((17, 17), dtype=bool)
    links = {((x, z), (x+dx, z+dz)) for x, z in np.ndindex(cells.shape)
             for dx, dz in ((0, 1), (1, 1), (1, -1), (1, 0))}
    return Floor(ident, height, .25, [-8, -8], cells, ~cells, cells.astype(float),
                 cells.copy(), links=links)


def motor_on_grid():
    floor = grid()
    sim = Sim([.125, 0., .125])
    live = SimpleNamespace(local=object(), capture=lambda *args: True)
    planner = SimpleNamespace(floors=[floor], floor=lambda p: floor,
                              steerable=lambda p, q, local: True)
    motor = nav.Motor(sim, planner, live,
                      {"execution": {"max_actions": 100, "max_travel_m": 20.},
                       "evidence": {"arrival_m": .26}})
    motor.steps = list(sim.steps)
    return motor


def test_position_checker_state_reset_and_path_length():
    goal = [0., 0., 0.]
    check = PositionGoalChecker(.25, buffer=.1)
    assert not check.is_goal_reached(goal, goal, 1.01)
    assert check.is_goal_reached([.25, 0., 0.], goal, .2)
    assert check.is_goal_reached([.3, 0., 0.], goal, .3)
    assert not check.is_goal_reached([.36, 0., 0.], goal, .36)
    assert not check.is_goal_reached([.3, 0., 0.], goal, .3)
    assert check.is_goal_reached(goal, goal, 0.)
    check.reset()
    assert not check.is_goal_reached([.3, 0., 0.], goal, .3)


@pytest.mark.parametrize("gap", [.12, .141, .166, .196, .225])
def test_reselect_reached_node_never_oscillates(gap):
    motor = motor_on_grid()
    goal = [.125, 0., -.125-gap]
    assert motor.execute({"path": [motor.steps[0]["position"], goal]}) == "arrived"
    assert len(motor.steps) == 2
    for _ in range(3):
        assert motor.execute({"path": [motor.steps[-1]["position"], goal]}) == "arrived"
    assert len(motor.steps) == 2


def test_no_arrival_through_wall_or_on_folded_path():
    motor = motor_on_grid()
    motor.planner.steerable = lambda *args: False
    p = motor.steps[0]["position"]
    close = [.125, 0., 0.]
    for path in ([p, close], [p, [.125, 0., -.8], close], [p, [.125, .48, .125]]):
        assert motor.execute({"path": path}) != "arrived"
    assert len(motor.steps) == 1


def test_only_competing_mapped_layers_affect_step_preference():
    a, b = grid(), grid(.18, 1)
    p, q, other = [.125, .18, .125], [.125, 0., -.125], [.375, 0., .125]
    b.nav[b.index(other)] = False
    planner = SimpleNamespace(floors=[a, b], steerable=lambda p, dest, local: dest[1] == 0.)
    opts = [(2., 0, q), (1., -6, other)]
    assert nav.verified_step(planner, p, opts, None) == (-6, other)
    b.nav[b.index(q)] = False
    assert nav.verified_step(planner, p, opts, None) == (0, q)


def test_smac_detours_and_respects_expansion_bound():
    motor = motor_on_grid()
    start = motor.steps[0]["position"]
    goal = [.125, 0., -.875]
    def clear(a, b):
        return dist(b, [.125, 0., -.125]) > .16
    lattice = SmacLattice(motor.planner.floors[0], motor.sim.forward(), clear)
    assert not lattice.create_path(start, goal, .15, max_iterations=1)
    plan = lattice.create_path(start, goal, .15)
    assert plan and plan[0].startswith("turn_")
    for action in plan:
        assert motor.action(action) is None
        assert clear(None, motor.steps[-1]["position"])
    assert dist(motor.steps[-1]["position"], goal) < .15


def test_recovery_rejoins_and_only_primary_can_declare_arrival():
    motor = motor_on_grid()
    goal = [.125, 0., -1.125]
    original = nav.route_step_candidates
    with patch.object(nav, "route_step_candidates",
                      lambda *args: [] if len(motor.steps) == 1 else original(*args)):
        assert motor.execute({"path": [motor.steps[0]["position"], goal]}) == "arrived"
    assert motor.recovery["executed"] < motor.recovery["planned_actions"]
    assert dist(motor.steps[-1]["position"], goal) <= motor.arrival
    assert motor.distance == 1.


def test_recovery_never_drives_through_missing_links():
    motor = motor_on_grid()
    motor.planner.floors[0].links.clear()
    with patch.object(nav, "route_step_candidates", return_value=[]):
        assert motor.execute({"path": [motor.steps[0]["position"], [.125, 0., -.875]]}) == "local_unverified"
    assert motor.recovery["planned_actions"] == 0 and len(motor.steps) == 1


@pytest.mark.parametrize("budget,expected", [(1, "budget"), (100, "local_unverified")])
def test_recovery_revalidates_after_turn_and_honors_budget(budget, expected):
    motor = motor_on_grid()
    motor.config["max_actions"] = budget
    motor.planner.steerable = lambda *args: len(motor.steps) == 1
    with patch.object(nav, "route_step_candidates", return_value=[]), \
            patch.object(SmacLattice, "create_path", return_value=["turn_right", "move_forward"]):
        assert motor.execute({"path": [motor.steps[0]["position"], [.125, 0., -.875]]}) == expected
    assert motor.distance == 0.
    assert len(motor.steps) == (1 if budget == 1 else 2)


def test_retry_limit_and_terminal_outcomes():
    retry = Mock(return_value=None)
    primary = Mock(return_value="route_stalled")
    assert recover(primary, retry) == "route_stalled"
    assert primary.call_count == 2 and retry.call_count == 1
    for result in ("budget", "collision", "invalid_observation", "arrived", "target_observed"):
        assert recover(lambda: result, retry) == result
    assert retry.call_count == 1

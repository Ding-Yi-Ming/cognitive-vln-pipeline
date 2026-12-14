from unittest.mock import Mock, patch
from types import SimpleNamespace
import pytest

from cognitive_vln.semantic.nav2_recovery import DecisionProgressChecker
from cognitive_vln.semantic.route_elevation import choose_by_height, elevation_intent, height_penalty
from cognitive_vln.semantic.evaluate_landmark_routes import navigate


@pytest.mark.parametrize("instruction,directions", [
    ("Walk up to the stairs and wait at the first step.", []),
    ("Go down the hallway and turn by the stairs.", []),
    ("Walk past the stairs. Take three steps towards the sink.", []),
    ("Go to the top of the stairs.", []),
    ("Go upstairs. Walk up the second flight.", [1]),
    ("Turn left and go down a short flight of stairs.", [-1]),
    ("Climb the stairs and go down three steps.", [1, -1]),
    ("Descend to the landing. Then climb up the ramp.", [-1, 1]),
])
def test_explicit_height_language(instruction, directions):
    assert elevation_intent(instruction) == directions


def path(*heights):
    return [[i, h, 0.] for i, h in enumerate(heights)]


def test_order_and_height_offsets():
    assert height_penalty(path(2., 3., 2.), [1, -1]) == 0
    assert height_penalty(path(-2., -1., -2.), [1, -1]) == 0
    assert height_penalty(path(2., 1., 2.), [1, -1]) > 0
    assert height_penalty(path(2., 1., 2.), []) > 0
    assert height_penalty(path(0., .1), []) == 0
    assert height_penalty(path(0., .4), [1]) < height_penalty(path(0., -.4), [1])


def test_only_reweights_existing_routes():
    rows = [dict(id="hi", path=path(0., 2.), score=1.2), dict(id="lo", path=path(0., 0.), score=1.)]
    assert choose_by_height("Wait by the stairs", rows)[0] is rows[1]
    chosen, info = choose_by_height("Go upstairs", rows)
    assert chosen is rows[0] and info["calls"] == 0
    assert [r["score"] for r in rows] == [1.2, 1.]
    assert choose_by_height("Go downstairs", rows[:1])[0] is rows[0]


def test_progress_baseline_accounts_for_vertical_motion_and_small_steps():
    checker = DecisionProgressChecker([0., 0., 0.], 3)
    for height in [.25, .5, .75]:
        assert checker.check([0., height, 0.])
    assert checker.count == 0
    assert [checker.check([0., .75, 0.]) for _ in range(3)] == [True, True, False]


def test_loops_are_failed_movements_not_stops():
    sim, index = Mock(), Mock()
    sim.pose.return_value = {"position": [0., 0., 0.]}
    index.routes.return_value = ([dict(goal="a")], [], {})
    cfg = {"decision": {"max_decisions": 10, "max_stationary_repeats": 3}}
    module = "cognitive_vln.semantic.evaluate_landmark_routes."
    with patch(module+"Planner") as planner, patch(module+"Motor") as motor, patch(module+"Live"), \
            patch(module+"materialize"), patch(module+"route_choices", return_value={"a": (0,0,[])}), \
            patch(module+"checked_path"), patch(module+"describe"):
        m = motor.return_value
        m.steps = [sim.pose()]
        planner.return_value.attach_start.return_value = {"node": "x"}
        planner.return_value.nodes = {"a":{"position":[2., 0., 0.]}}
        def loop(choice):
            m.steps.extend([{"position":[.5, 0., 0.]}, sim.pose()])
            return "local_unverified"
        m.execute.side_effect = loop
        row = navigate(sim, SimpleNamespace(instruction="Walk."), {}, [], cfg, index, None, check_progress=True)
        assert not row["stopped"] and row["terminal"] == "repeated_stationary_goal"
        assert len(row["decisions"]) == 3
        assert row["decisions"][-1]["executed"]["moved_m"] == 1.

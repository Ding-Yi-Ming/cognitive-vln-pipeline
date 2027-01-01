import pytest

from goal_route_changes import transitions


def test_equal_success_can_hide_a_new_failure_and_a_different_persistent_error():
    graph = {"a": dict(name={"k": "kitchen", "a": "bedroom", "b": "bedroom"},
                       by_id={"x": "a", "y": "b", "z": "k"})}
    rooms = {i: dict(sc="a", target="a") for i in "1234"}

    def row(end, ok=False, passed=False):
        return dict(scene="a", end=end, ok=ok, passed=passed)

    before = dict(zip("1234", [row("x", True), row("y"), row("y"), row("x")]))
    after = dict(zip("1234", [row("y", passed=True), row("x", True), row("z"), row("x")]))
    totals, details = transitions(before, after, rooms, graph, {}, [before])
    c = totals["all"]
    assert c["fixed"] == c["lost"] == 1
    assert c["fixed/other_same_type"] == c["new/passed"] == 1
    assert c["different_error_type"] == c["same_wrong_node"] == 1
    assert c["never_solved"] == 2 and c["new_after_always_correct"] == 1
    assert details["4"]["now"] == "target_room"
    del before["1"]
    with pytest.raises(ValueError):
        transitions(before, after, rooms, graph, {}, [])

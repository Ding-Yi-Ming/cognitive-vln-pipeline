from types import SimpleNamespace

import pytest

from keypoint_candidate_sweep import choose, replay


def test_prefix_is_independent_of_later_options_and_skips_infeasible_plans():
    scores = [0.1, 0.8, 0.8, 1., 1.1, 1.2]
    feasible = [True, True, True, False, False, True]
    assert [choose(scores, feasible, n) for n in (1, 5, 6)] == [0, 1, 5]
    assert choose(scores, [False] * 6, 6) == 0
    with pytest.raises(ValueError):
        choose(scores, feasible, 7)
    with pytest.raises(ValueError):
        choose([float("nan")], [True], 1)


def test_shortest_path_replay_uses_physical_edges_and_keeps_stop_at_budget():
    graph = SimpleNamespace(
        xyz=range(120), ids=range(120),
        edge=lambda u, v: SimpleNamespace(length=1., path=[u, v]),
    )
    index = SimpleNamespace(graph=graph, path=lambda a, b: range(a+1, b+1))
    at_limit = replay(index, 0, [2, 2, 117], True)
    assert at_limit["status"] == "STOP" and at_limit["length_m"] == 117
    assert at_limit["nodes"] == at_limit["path"] == list(range(118))
    for plan in ([118], [117, 118]):
        assert replay(index, 0, plan, False)["status"] == "MOVE_LIMIT"
    assert replay(index, 0, [], True)["status"] == "STOP"
    assert replay(index, 0, [], False)["status"] == "INCOMPLETE"
    with pytest.raises(ValueError):
        replay(index, 0, [118], True)

from types import SimpleNamespace

import pytest
import torch

from collect_goal_prefixes import decision_trace
from goal_route_dagger import departure
from goal_route_grpo import goal_credit
from keypoint_paths import PointIndex
from prepare_goal_precision import align, destinations


def example():
    row = dict(source="rxr", trajectory="demo", route=[0, 1], stops=[1, 2, 3, 4])
    case = dict(source="rxr", traj="demo", start=0, expert=1, stops=[1, 2, 3, 4],
                distance=[1.1, .749, .75, .01], reachable=[True, True, True, False])
    return row, case


def test_native_distance_excludes_boundary_and_inaccessible_points():
    row, case = example()
    assert destinations(row, case) == {2: .749}
    case["distance"][1] = .75
    with pytest.raises(ValueError, match="No reachable"):
        destinations(row, case)


@pytest.mark.parametrize("patch", [dict(expert=2), dict(traj="other"), dict(stops=[2, 1, 3, 4]),
                                   dict(distance=[.5]), dict(distance=[.5, .6, .7, float("nan")])])
def test_distance_evidence_must_match_source(patch):
    row, case = example()
    with pytest.raises(ValueError):
        destinations(row, {**case, **patch})


def test_realigned_teacher_and_learner_use_the_same_strict_set():
    edge = SimpleNamespace(length=.6)
    index = PointIndex(SimpleNamespace(links={0: {1: edge}, 1: {2: edge}, 2: {3: edge}, 3: {}, 4: {}}))
    memory = SimpleNamespace(index=index, scene="train")
    row, case = example()
    row["context_stops"] = row["stops"]
    row.update(align(index, row, destinations(row, case)))
    assert row["route"] == [0, 1, 2]
    assert row["labels"] == [2] and row["choices"] == [[2]] and row["stops"] == [2]
    for choice in (1, 2, 3):
        trace = decision_trace(row, [choice], memory, [1], choice)
        trace["departure_candidates"] = [choice]
        correction = departure(index, row, trace, 3.)
        scores = torch.zeros(1, 5)
        scores[0, choice] = 4
        _, proof = goal_credit(scores.requires_grad_(), torch.eye(5),
                               torch.tensor([row["stops"]]), audit=True)
        assert proof["correct"].item() == trace["success"] == (choice == 2)
        assert (correction is None) == (choice == 2)
        if correction:
            assert correction.positive == (2,)


def test_inaccessible_extension_is_not_fabricated():
    index = PointIndex(SimpleNamespace(links={0: {1: SimpleNamespace(length=1.)}, 1: {}, 2: {}}))
    with pytest.raises(ValueError, match="Cannot finish"):
        align(index, example()[0], {2: .1})

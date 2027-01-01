from types import SimpleNamespace

import numpy as np
import pytest
import torch

from goal_route_direction import action_loss, branch_sides, first_action, opening, training_rows
from keypoint_paths import PointIndex
from keypoint_plan import decision_geometry
from test_goal_route import make


def branch():
    # Node 5 ends on the right but is only reached via the left corridor.
    links = {i: {} for i in (0, 2, 3, 4, 5, 6, 7, 8)}
    for u, v, length in [(0, 2, 1), (2, 3, 1), (0, 4, 2), (3, 5, 6),
                         (0, 6, 2), (5, 8, 2)]:
        links[u][v] = SimpleNamespace(length=length)
    xyz = np.array([[0, 0, 0], [10, 0, 0], [-1, 0, 0], [-2, 0, 0], [2, 0, 0],
                    [4, 0, 0], [0, 0, -2], [0, 0, 2], [6, 0, 0]], dtype=float)
    return PointIndex(SimpleNamespace(links=links, xyz=xyz))


def test_graph_columns_bend_and_heading():
    index = branch()
    sides, both = branch_sides(index, 0, [0, 0, 0, 1])
    assert both and sides.tolist() == [0, -1, -1, 1, -1, 0, 0, -1]
    rotated, both = branch_sides(index, 0, [0, 1, 0, 0])
    np.testing.assert_array_equal(rotated, -sides)
    assert both and not branch_sides(index, 4, [0, 0, 0, 1])[1]


def test_pairs_attested_only_and_verified_full_instructions():
    index = branch()

    def command(text, end, stops):
        return "train", dict(route=[0, end], rotation=[0, 0, 0, 1], text=text,
                             labels=[index.column[end]], stops=stops)

    samples = {"a": command("Turn left past a desk.", 3, [3]),
               "b": command("Turn right.", 4, [4]),
               "c": command("Go right into the hall.", 3, [4]),
               "d": command("Turn left.", 3, [4])}
    groups, report = training_rows({"train": SimpleNamespace(index=index)}, samples, 7)
    assert report["clauses"] == {"turn {}": {-1: "a", 1: "b"}}
    assert report["counts"]["full"] == 2 and set(groups) == {"a", "b"}
    left, right, rev_left, rev_right, original = groups["a"]
    assert original.text == samples["a"][1]["text"]
    assert left.target == rev_left.target == -1 and right.target == rev_right.target == 1
    assert left.start == rev_right.start == 0
    assert rev_left.text == left.text == "Turn left."
    np.testing.assert_array_equal(left.sides, -rev_right.sides)
    assert opening("Pass the chair to your left.") is None
    with pytest.raises(ValueError, match="attested"):
        training_rows({"train": SimpleNamespace(index=index)}, {"a": samples["a"]}, 7)


@pytest.mark.parametrize("middle", [0, 1, 2])
def test_first_action_agrees_with_plan(middle):
    model, state = make()
    model.eval()
    with torch.no_grad():
        model.navigation.count.weight.zero_()
        model.navigation.count.bias.fill_(-10)
        model.navigation.count.bias[middle] = 10
    plans, horizons, _ = model.plan(state, trace=True)
    nearby = decision_geometry(state.index, state.here.device, model.radius)[1]
    scores, chosen, length = first_action(model, state, nearby)
    for i, p in enumerate(plans):
        assert length[i] == horizons[i][0]
        assert int(chosen[i]) == (state.index.column[p[0]] if p else int(state.here[i]))
    assert scores.requires_grad


def test_group_recovery_corrects_even_near_zero_probability():
    scores = torch.tensor([[-1000., 3., -1000., -torch.inf],
                           [2., 2., 2., -torch.inf]], requires_grad=True)
    valid = torch.tensor([[True, False, True, False], [False, True, False, False]])
    loss, p = action_loss(scores, valid, 4)
    assert loss.isfinite().all() and p[0] == 0.
    loss.sum().backward()
    assert (scores.grad[valid] < 0).all()
    assert (scores.grad[~valid] >= 0).all()
    assert not scores.grad[:, 3].any()

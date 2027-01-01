from types import SimpleNamespace

import pytest
import torch

from collect_goal_prefixes import decision_trace, departure_choices
from goal_route_dagger import (Duel, Turn, attach, contrast_loss, duel, interventions,
                               objective, opposite_goals, replay)
from keypoint_paths import PointIndex
from test_goal_route import make


def fork():
    links = {i: {} for i in [0, 2, 3, 4, 5, 6]}
    for u, v in ((0, 2), (2, 3), (3, 5), (2, 4), (4, 2), (4, 6)):
        links[u][v] = SimpleNamespace(length=1.)
    index = PointIndex(SimpleNamespace(links=links))
    memory = SimpleNamespace(scene="house", index=index)
    teacher = dict(route=[0, 2, 3, 5], stops=[5], source="rxr", choices=[[2], [4]])
    return memory, teacher


def test_actual_dispatch_inside_leg_and_recovery_are_not_on_the_expert_prefix():
    m, row = fork()
    record = decision_trace(row, (4, 6), m, [3, 3, 3], m.index.column[6])
    record["prior"] = 6
    result = attach({"house": m}, {"a": ("house", row)}, {"a": record}, {}, 8, .5)
    counts = result["by_source"]["rxr"]
    assert counts["inside_leg"] == counts["recovery"] == 1
    assert row["turns"] == [Turn((), 3, (2,), False, 0, 1), Turn((3,), 3, (2,), True, 2, 1)]
    assert not row["duels"]  # no reverse edge from node 6


def test_no_intervention_after_terminal_or_penalty_for_a_valid_alternative():
    m, row = fork()
    r = decision_trace(row, (4,), m, [1], 3)
    r["prior"] = 4
    assert not interventions(m.index, row, r, replay(m.index, row, r, 8), slots=8)
    assert duel(m.index, row, r, .5).prefix == ()
    row["stops"].append(4)
    r = decision_trace(row, (4,), m, [1], 3)
    r["prior"] = 4
    assert not interventions(m.index, row, r, replay(m.index, row, r, 8), slots=8)
    assert duel(m.index, row, r, .5) is None
    with pytest.raises(ValueError, match="stop set"):
        duel(m.index, row, dict(r, success=False), .5)
    with pytest.raises(ValueError, match="extra"):
        attach({}, {}, {"val": r}, {}, 8, .5)
    with pytest.raises(ValueError, match="scene"):
        attach({"train": m}, {"a": ("train", row)}, {"a": r}, {}, 8, .5)


def test_terminal_dispatch_can_skip_a_needed_turn_but_not_force_a_detour():
    m, row = fork()
    # 0 -> 5 bypasses the demonstration's required visit to 3.
    links = m.index.graph.links
    links[0][5] = SimpleNamespace(length=1.)
    m.index = PointIndex(SimpleNamespace(links=links))
    row["choices"] = [[m.index.column[3]], [m.index.column[5]]]
    r = decision_trace(row, (4,), m, [1], m.index.column[4])
    plan = replay(m.index, row, r, 8)
    expected = Turn((), 2, (m.index.column[3],), False, 0, 1, True)
    assert interventions(m.index, row, r, plan, slots=8) == [expected]
    assert not interventions(m.index, row, r, plan, slots=1)
    row["stops"].append(0)
    assert not interventions(m.index, row, r, plan, slots=8)


def test_retain_rescue_and_restore_a_lost_goal_on_the_actual_prefix():
    m, row = fork()
    few = dict(moves=[2], prior=5, end=4, success=False)
    lost = duel(m.index, row, few, .5)
    assert (lost.kind, lost.prefix, lost.target, lost.rival) == ("restore", (1,), 5, 4)
    helped = duel(m.index, row, dict(few, prior=4, end=5, success=True), .5)
    assert helped.kind == "retain" and helped.positive == lost.positive
    assert helped.negative == lost.negative and helped.prefix == lost.prefix
    assert duel(m.index, row, dict(few, end=5, success=True), .5) is None
    with pytest.raises(ValueError, match="unreachable"):
        duel(m.index, row, dict(few, prior=0), .5)


def test_replay_preserves_stationary_terminal_without_fake_motion():
    net, state = make()
    net.eval()
    with torch.no_grad():
        net.navigation.count.weight.zero_()
        net.navigation.count.bias.fill_(-20)
        net.navigation.count.bias[0] = 30
        state.destination.fill_(-20)
        state.destination[0, 0] = 20
        state.destination[1, 4] = 20
    points, horizons, terminals = net.plan(state, trace=True)
    assert points == net.plan(state) == [(), (5,)]
    assert horizons == [[1], [1]] and terminals == [0, 4]
    assert departure_choices(state, points, horizons, net.radius) == [0, 5]
    m, row = fork()
    rec = decision_trace(row, (4,), m, [2, 2], 3)
    assert rec["moves"] == [4] and rec["end"] == 4
    assert replay(m.index, row, rec, 8).route == (0, 2, 4)
    with pytest.raises(ValueError, match="trace"):
        replay(m.index, row, dict(rec, horizons=[1, 2]), 8)


def test_pairs_require_same_pose_distinct_reference_and_disjoint_stop_sets():
    rows, raw = {}, []
    for i, (start, rot, end, goal, route) in enumerate([
            (0, 0, 5, 1, 1), (0, 0, 5, 1, 1), (0, 0, 6, 8, 2),
            (0, 1, 7, 9, 3), (1, 0, 7, 9, 4), (0, 0, 5, 8, 5)]):
        e = dict(text=str(i), id=str(i), rotation=[rot], start=[start], goal=[goal], trajectory=route)
        rows[str(i)] = "house", dict(text=str(i), rotation=[rot], source="r2r", trajectory=str(route),
                                     route=[0, end], stops=[end])
        raw.append(e)
    rivals, count = opposite_goals(rows, {"house": raw}, 3)
    assert count == 1 and rivals == {"0": {6}, "1": {6}, "2": {5}}


def test_pair_compares_covered_probability_not_the_top_node():
    scores = torch.tensor([[.3, .3, .4]]).log().requires_grad_()
    loss = contrast_loss(scores, torch.tensor([[0, 1]]), torch.tensor([[2, -1]]))
    torch.testing.assert_close(loss, -torch.tensor([.6]).log())
    loss.backward()
    assert (scores.grad[0, :2] < 0).all() and scores.grad[0, 2] > 0


def test_different_history_lengths_and_gradient_to_the_live_policy():
    net, state = make()
    rows = [dict(route=[0, 2, 3, 5], turns=[Turn((), 2, (1,), False, 0, 0, True)],
                 duels=[Duel((), (4,), (3,), 4, "terminal", 5)]),
            dict(route=[2, 3, 5], turns=[], duels=[Duel((2,), (4,), (2,), 3, "retain", 5)])]
    loss, parts, audit = objective(net, state, rows, audit=True)
    assert all(torch.isfinite(v) and v > 0 for v in parts.values())
    assert [item["at"] for item in audit] == [0, 0, 2]
    gradient, = torch.autograd.grad(loss, net.navigation.count.bias, retain_graph=True)
    assert gradient[0] > 0 and (gradient[1:] < 0).all()
    loss.backward()
    for p in (net.revise.weight, net.navigation.query[-1].weight, net.reader.spatial[0].weight):
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0

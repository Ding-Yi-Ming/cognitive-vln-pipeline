from types import SimpleNamespace

import pytest
import torch

from collect_goal_prefixes import decision_trace, departure_choices
from goal_route_dagger import (Duel, Turn, attach, contrast_loss, departure, duel, interventions,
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
    record["departure_candidates"] = [6, 5]
    result = attach({"house": m}, {"a": ("house", row)}, {"a": record}, {}, 8, .5)
    counts = result["by_source"]["rxr"]
    assert counts["inside_leg"] == counts["recovery"] == 1
    assert row["turns"] == [Turn((), 3, (2,), False, 0, 1), Turn((3,), 3, (2,), True, 2, 1)]
    assert not row["duels"]  # no reverse edge from node 6
    assert row["departure"].candidates == (6, 5)  # the expert was reachable at departure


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


def test_departure_overlapping_rivals_exclude_every_valid_stop():
    m, row = fork()
    row["stops"] = [3, 5]
    # Nodes 2 and 4 overlap, and 2 covers an acceptable alternate stop 3.
    # The graph rows are [0, 2, 3, 4, 5, 6], not the policy columns.
    record = dict(departure_candidates=[2, 4, 3])
    initial = departure(m.index, row, record, 1.1)
    assert initial.positive == (2, 4)
    assert initial.negative == (1, 3, 5)
    logits = torch.tensor([[.1, .1, .2, .2, .1, .3]]).log().requires_grad_()
    state = SimpleNamespace(index=m.index, here=torch.tensor([0]), destination=logits)
    loss, terms, proof = objective(None, state, [dict(row, departure=initial, turns=[], duels=[])],
                                   audit=True)
    torch.testing.assert_close(loss, .5 * torch.tensor(3.).log())
    assert not terms["departure"].requires_grad
    assert terms["terminal"] == 0
    assert proof[0]["kind"] == "departure" and proof[0]["accepted"] == [3]
    loss.backward()
    assert logits.grad[0, 0] == 0
    assert (logits.grad[0, [2, 4]] < 0).all() and (logits.grad[0, [1, 3, 5]] > 0).all()


def test_history_correction_respects_verified_stops_in_both_neighbourhoods():
    m, row = fork()
    # Graph neighbours can disagree with the official success surface. Node
    # 6 is close to both candidates but is never a good stop. Node 2 is valid.
    links = m.index.graph.links
    links[5][6] = SimpleNamespace(length=1.)
    index = PointIndex(SimpleNamespace(links=links))
    row["stops"] = [2, 5]
    rec = dict(moves=[2], prior=5, end=4, success=False)
    correction = duel(index, row, rec, 1.1)
    assert correction.positive == (index.column[5],)
    assert correction.negative == (index.column[4], index.column[6])


def test_final_dispatch_can_stay_when_expert_point_is_unreachable_and_neighbourhoods_overlap():
    m, row = fork()
    row["stops"] = [2, 5]
    rec = dict(moves=[2], end=4, prior=4, success=False)
    result = duel(m.index, row, rec, 1.5)
    assert result.kind == "leave_valid" and result.target == 2 and result.rival == 4
    assert set(result.positive) == {m.index.column[2], m.index.column[5]}
    assert m.index.column[2] not in result.negative
    # From the new terminal pose, the original expert and its room are now unreachable.
    m.index.graph.links[2].pop(3)
    index = PointIndex(m.index.graph)
    result = duel(index, row, rec, 1.5)
    assert result.positive == (index.column[2],)
    assert duel(index, row, dict(rec, success=True, end=2, prior=2), 1.5) is None


def test_direct_all_missed_uses_one_expert_target_and_no_duplicate_terminal():
    m, row = fork()
    rec = decision_trace(row, (4,), m, [1], m.index.column[4])
    rec.update(departure_candidates=[4, 6], prior=4)
    with pytest.raises(ValueError, match="Direct stop"):
        attach({"house": m}, {"a": ("house", row)},
               {"a": dict(rec, departure_candidates=[6, 4])}, {}, 8, .5)
    r = attach({"house": m}, {"a": ("house", row)}, {"a": rec}, {}, 8, .5)
    c = r["by_source"]["rxr"]
    assert c["departure_wrong"] == c["departure_missed"] == 1
    assert c["departure_candidates"] == 2 and c["departure_covered"] == 0
    assert row["departure"].positive == (m.index.column[5],)
    assert not row["duels"] and not row["turns"]
    net, state = make()
    loss, _, _ = objective(net, state, [row, dict(turns=[], duels=[])])
    loss.backward()
    assert net.revise.weight.grad is None
    assert net.navigation.query[-1].weight.grad.abs().sum() > 0


def test_departure_and_last_choice_have_separate_credit():
    m, row = fork()
    recovered, lost = dict(row), dict(row)
    a = decision_trace(row, (2, 5), m, [2, 2], m.index.column[5])
    b = decision_trace(row, (2, 4), m, [2, 2], m.index.column[4])
    a.update(departure_candidates=[4, 5], prior=4)
    b.update(departure_candidates=[5, 4], prior=5)
    stats = attach({"house": m}, {"a": ("house", recovered), "b": ("house", lost)},
                   {"a": a, "b": b}, {}, 8, .5)["by_source"]["rxr"]
    assert stats["departure_coverage"] == 1 and stats["departure_error_rate"] == .5
    assert stats["departure_lost"] == stats["departure_recovered"] == 1
    assert recovered["departure"] and recovered["duels"][0].kind == "retain"
    assert lost["departure"] is None and lost["duels"][0].kind == "restore"
    # A prior re-masked at a later pose cannot stand in for the original ranking.
    assert departure(m.index, row, dict(a, prior=5), .5) == recovered["departure"]


def test_departure_rejects_missing_repeated_wrong_or_unreachable_nodes():
    m, row = fork()
    for candidates in (None, [], [4, 4], [4, 1], [True], [4.0]):
        with pytest.raises(ValueError, match="departure candidate"):
            departure(m.index, row, dict(departure_candidates=candidates), .5)
    row["route"] = [3, 5]
    with pytest.raises(ValueError, match="Unreachable"):
        departure(m.index, row, dict(departure_candidates=[5, 4]), .5)

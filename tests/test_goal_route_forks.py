"""Fork labels refer to policy decisions, not invisible graph intersections."""

from types import SimpleNamespace

import torch

from goal_route_forks import attach_forks, fork_loss, stop_ranking
from keypoint_paths import PointIndex


def pair(arrival=False):
    links = {n: {} for n in (1, 3, 5, 7, 9, 11, 13, 15)}
    for src, dst in ((1, 3), (3, 5), (5, 7), (5, 9), (7, 11), (9, 13), (13, 15)):
        links[src][dst] = SimpleNamespace(length=1.)
    index = PointIndex(SimpleNamespace(links=links))

    def demo(point, end):
        start = [1] if arrival else []
        labels = [index.column[n] for n in ([3] if arrival else []) + [point, end]]
        choices = [[c] for c in labels]
        choices[-2].append(index.column[5])  # common road cannot demonstrate the turn
        return "home", dict(source="r2r", text=str(point), route=start+[3, 5, point, end],
                            labels=labels, choices=choices, rotation=[0, 0, 0, 1],
                            offsets=[0, 1, 3, 4] if arrival else [0, 2, 3], stops=[end])

    return {"home": SimpleNamespace(index=index)}, {"a": demo(7, 11), "b": demo(9, 13)}


def test_shared_first_leg_routes_back_to_the_actual_decision():
    maps, samples = pair(arrival=True)
    samples["b"][1]["rotation"] = [0, 1, 0, 0]
    counts = attach_forks(maps, samples, 13)
    assert counts == {"r2r": {"arrival": 2, "inside_leg": 2}}
    a, b = samples["a"][1], samples["b"][1]
    assert a["fork"] == dict(step=1, peer="b", dispatch=1, split=2,
                             positive=[a["labels"][1]], negative=[b["labels"][1]])
    assert b["fork"]["negative"] == a["fork"]["positive"]


def test_refuse_different_headings_valid_stops_rejoins_and_stale_labels():
    maps, samples = pair()
    a, b = samples["a"][1], samples["b"][1]
    assert attach_forks(maps, samples, 77)["r2r"]["departure"] == 2
    b["rotation"] = [0, 1, 0, 0]
    assert not attach_forks(maps, samples, 77)
    assert "fork" not in a and "fork" not in b
    b["rotation"] = a["rotation"]
    b["stops"].append(11)
    assert not attach_forks(maps, samples, 77)
    b["stops"] = [13]
    b["route"].insert(-1, 7)
    assert not attach_forks(maps, samples, 77)


def test_no_target_for_terminal_slot_or_point_short_of_junction():
    maps, samples = pair()
    a = samples["a"][1]
    a["offsets"][1] = 1
    assert not attach_forks(maps, samples, 13)
    a["labels"] = [a["labels"][-1]]
    assert not attach_forks(maps, samples, 13)


def test_exact_view_and_slot_receive_gradient_normalized_per_instruction():
    scores = torch.zeros(6, 4, 8, requires_grad=True)
    forks = [(0, dict(step=1, positive=[3, 4], negative=[2])),
             (2, dict(step=0, positive=[7], negative=[1, 3]))]
    loss = fork_loss(scores, forks, 3)
    assert torch.allclose(loss, torch.log(torch.tensor(1.5 * 3)) / 3)
    loss.backward()
    assert scores.grad[1, 1, 3] < 0 < scores.grad[1, 1, 2]
    assert scores.grad[4, 0, 7] < 0 < scores.grad[4, 0, 1]
    assert scores.grad.count_nonzero() == 6
    assert fork_loss(scores - scores.grad, forks, 3) < loss


def test_stop_competition_uses_deployed_neighbourhood_mass_and_filters_unreachable():
    from keypoint_plan import destination_choice

    # The best individual point is correct but the two-point rival wins.
    near = torch.tensor([[1., 0., 0., 0.], [0., 1., 1., 0.],
                         [0., 1., 1., 0.], [0., 0., 0., 1.]])
    logits = torch.tensor([[.4, .25, .35, 0.]]).log().requires_grad_()
    sites = torch.tensor([[0, 3, -1]])
    assert destination_choice(logits, near).item() == 2
    loss, trace = stop_ranking(logits, sites, near, audit=True)
    assert trace["accepted"] == [0] and trace["rival"] == [2]
    assert torch.allclose(loss, -torch.tensor(.4).log())
    loss.backward()
    assert logits.grad[0, 0] < 0 and (logits.grad[0, 1:3] > 0).all()
    assert logits.grad[0, 3] == 0
    assert destination_choice(logits - logits.grad, near).item() == 0


def test_stop_ranking_no_impossible_competitors_and_no_nan():
    near = torch.eye(3)
    logits = torch.tensor([[1., -torch.inf, 2.], [-torch.inf, 0., -torch.inf]], requires_grad=True)
    loss, trace = stop_ranking(logits, torch.tensor([[0, 2], [1, -1]]), near, audit=True)
    assert trace["active"] == 0 and trace["rival"] == [-1, -1]
    loss.backward()
    assert loss == 0 and logits.grad.count_nonzero() == 0


def test_stop_ranking_preserves_correct_choice_and_uses_directed_neighbourhoods():
    logits = torch.tensor([[1., 0., -30.]], requires_grad=True)
    near = torch.tensor([[1., 1., 0.], [0., 1., 0.], [0., 0., 1.]])
    loss, trace = stop_ranking(logits, torch.tensor([[0]]), near, audit=True)
    assert trace["accepted"] == [0] and trace["rival"] == [1]
    assert torch.allclose(loss, torch.log1p(1 / (torch.tensor(1.).exp() + 1)))
    loss.backward()
    assert logits.grad[0, 0] < 0 < logits.grad[0, 1]

"""Strict training, deployment and checkpoint migration."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from goal_route_direction import action_targets
from goal_route_precision import (
    load_optimizer,
    precision_counts,
    stop_competition,
    tighten_auxiliary,
)
from keypoint_plan import destination_choice, distance_masks
from test_goal_route import make


def test_exact_boundary_is_a_miss_and_gradient_reverses_wrong_choice():
    m = np.asarray([[0.0, 0.75, 2.0], [0.75, 0.0, 1.25], [2.0, 1.25, 0.0]])
    _, nearby = distance_masks(m, "cpu", 0.75)
    scores = torch.tensor([[0.0, 2.0, -1.0], [1.0, 0.0, -torch.inf]], requires_grad=True)
    sites = torch.tensor([[0, -1], [0, 1]])
    loss, proof = stop_competition(scores, sites, nearby, audit=True)
    assert proof["chosen"] == destination_choice(scores, nearby).tolist() == [1, 0]
    assert proof["hit"] == [False, True]
    assert loss[0] > 0 and loss[1] == 0
    loss.sum().backward()
    assert scores.grad.isfinite().all()
    assert scores.grad[0, 0] < 0 < scores.grad[0, 1]
    assert not scores.grad[1].any()
    with pytest.raises(ValueError, match="Missing reachable"):
        stop_competition(scores, torch.tensor([[0], [2]]), nearby, audit=True)
    stats = precision_counts({"metrics": {"ne": ne}} for ne in [0.7499, 0.75, 1.0, 2.0, 3.0, None])
    assert stats == dict(hits=1, n=6, radius_m=0.75, unavailable=1)


def test_overlapping_neighborhoods_train_the_deployed_tie_break():
    raw = torch.tensor([[1.0, 2.0]], requires_grad=True)
    loss, proof = stop_competition(raw, torch.tensor([[0]]), torch.ones(2, 2), audit=True)
    assert proof["chosen"] == [1] and not proof["hit"][0]
    loss.sum().backward()
    assert raw.grad[0, 0] < 0 < raw.grad[0, 1]


def test_route_stops_after_each_confirmed_prefix_and_old_checkpoint_policy():
    model, state = make()
    legacy = {k: v.clone() for k, v in model.state_dict().items() if k != "precise_stop"}
    radius = model.radius
    model.use_precision()
    targets = torch.tensor([[1, 2, 4], [4, -1, -1]])
    loss, terms, proof = model.objective(
        state, targets, targets[..., None], torch.tensor([[4], [4]]), audit=True
    )
    assert terms["stop_competition"].isfinite()
    assert len(proof["precise_choices"]["chosen"]) == len(proof["progress"]["row"]) == 4
    loss.backward()
    assert all(p.grad.isfinite().all() for p in model.navigation.query.parameters())
    other, _ = make()
    other.load_state_dict(model.state_dict(), strict=True)
    assert other.radius == 0.75 and other.precise
    other.load_state_dict(legacy, strict=True)
    assert other.radius == radius and not other.precise


def test_adam_moments_survive_both_checkpoint_layouts():
    model, _ = make()

    def fresh():
        return torch.optim.AdamW([{"name": "policy", "lr": 2e-6, "params": list(model.parameters())}])

    first = fresh()
    p = next(model.navigation.query.parameters())
    p.grad = torch.ones_like(p)
    first.step()
    original = deepcopy(first.state_dict())
    for _ in range(2):
        new = fresh()
        load_optimizer(model, new, original)
        assert [g["lr"] for g in new.param_groups] == [2e-6, 4e-6]
        assert set(new.param_groups[1]["params"]) == set(model.navigation.query.parameters()) | set(
            model.navigation.key.parameters()
        )
        torch.testing.assert_close(new.state[p]["exp_avg"], first.state[p]["exp_avg"])
        assert new.state[p]["step"] == 1
        original = deepcopy(new.state_dict())


def test_strict_auxiliary_labels_no_fallback_to_wider_radii():
    def source(*rows):
        return {"a": dict(enumerate(rows))}, None

    sources = {
        "scale": source(dict(route=[0, 2], stops=[1, 2])),
        "segment": source(
            dict(error=0.7, target=1, stops=[1, 2]), dict(error=0.75, target=1, stops=[1])
        ),
        "reverie": source(
            dict(
                stops=[1, 2], points=[dict(row=1, object_range_m=0.4), dict(row=2, object_range_m=0.8)]
            ),
            dict(stops=[2], points=[dict(row=2, object_range_m=0.75)]),
        ),
    }
    inventory = tighten_auxiliary(sources)
    assert inventory["reverie"]["no_verified_site"] == inventory["segment"]["no_verified_site"] == 1
    for key, stop in [("scale", 2), ("segment", 1), ("reverie", 1)]:
        assert sources[key][0]["a"][0]["stops"] == [stop]
        assert inventory[key]["retained"] == inventory[key]["sites"] == 1


def test_turn_in_correct_direction_cannot_substitute_for_a_correct_final_stop():
    full = SimpleNamespace(kind="full", terminal_sites=(1, 2))
    rows = [full, full, SimpleNamespace(kind="paired")]
    valid = torch.tensor([[True, True, False]] * 3)
    accepted = action_targets(rows, valid, torch.tensor([1, 2, 1]))
    assert accepted[0].tolist() == [False, True, False]
    assert torch.equal(accepted[1:], valid[1:])

"""Departure interventions, directed continuations, and credit on the sampled actions."""

import pytest
import torch

import goal_route_grpo as grpo
from keypoint_grpo import point_logits, success_loss
from keypoint_plan import decision_geometry, destination_loss
from test_goal_route import make, multi_leg_state


def force_length(model, length):
    with torch.no_grad():
        model.navigation.count.weight.zero_()
        model.navigation.count.bias.fill_(-20)
        model.navigation.count.bias[length - 1] = 20


def test_compressed_geometry_matches_strict_directed_deployment_mask(monkeypatch):
    _, state = make()
    trainer = grpo.DepartureGRPO()
    nearby = decision_geometry(state.index, state.here.device, 3.)[1]
    mask = trainer._nearby(state.map_memory, "cpu", 3.)
    torch.testing.assert_close(mask, nearby)
    assert mask[0, 2] and not mask[2, 0] and not mask[0, 4]  # exactly 3 m

    def fail(**kwargs):
        pytest.fail("A repeated scene must not run all-pairs paths again")

    monkeypatch.setattr(state.index, "distances", fail)
    torch.testing.assert_close(trainer._nearby(state.map_memory, "cpu", 3.), nearby)


@pytest.mark.parametrize("endpoint_only", [True, False])
def test_training_path_accepts_new_scene_without_human_trajectory(monkeypatch, endpoint_only):
    model, state = make()
    multi_leg_state(model, state)
    force_length(model, 3)
    training = grpo.DepartureGRPO(draws=6)
    memory = state.map_memory
    # Make the geometry cold, as on the first visit to a ScaleVLN building.
    del memory.index._route_observations
    monkeypatch.setattr(model, "forward", lambda encoded, starts: state)

    def encode(net, scene):
        assert scene is memory and not net.training
        return scene

    sites = torch.tensor([[2, -1], [4, 5]])
    proof = training.backward(model, memory, [object(), object()], sites, .5, encode,
                              audit=True, endpoint_only=endpoint_only)
    assert model.training and proof["here"] == [0, 1]
    assert proof["endpoint_only"] == endpoint_only
    if endpoint_only:
        assert proof["initial"] == proof["final"] and proof["prefixes"] == [[], []]
        assert not hasattr(memory.index, "_route_observations")
    else:
        assert any(proof["prefixes"])
        assert all(h == (pre[-1] if pre else start) for h, pre, start in
                   zip(proof["last_here"], proof["prefixes"], proof["here"]))
    for key in ("initial", "final"):
        expected = (torch.tensor(proof[key]["greedy"])[:, None] == sites).any(1)
        assert proof[key]["correct"] == expected.tolist()
    counts = training.stats()
    assert counts["groups"] == 2 and counts["poses"] == 2 + counts["multi"]
    assert counts["expected_draws"] == 6 and counts["location_only"] == 2 * endpoint_only
    grad = model.navigation.query[-1].weight.grad
    assert grad is not None and grad.isfinite().all()
    assert model.navigation.count.weight.grad is None


@pytest.mark.parametrize("draws", [2, 3, 4, 6])
@pytest.mark.parametrize("direct", [False, True])
def test_integrated_gradient_equals_every_ordered_group_including_rescue(draws, direct):
    x = torch.tensor([[-.1, -.6, -.4, -torch.inf]], requires_grad=True)
    sites = torch.tensor([[0, 2, -1]])
    near = torch.eye(4)
    near[0, 1] = 1
    exact, stats = grpo.goal_credit(x, None if direct else near, sites, audit=True, draws=draws)
    # Enumerate all 3**G draws, including repeated proposals. The reference
    # uses the production signed rewards, sample std, epsilon and reduction.
    logits = x if direct else point_logits(x, torch.tensor([True]), near)
    logp = logits.log_softmax(1)
    combos = torch.cartesian_prod(*[torch.arange(3)] * draws)
    hits = combos != 1
    chosen = logp[0][combos].flatten()[:, None]
    pg, _ = success_loss(chosen, torch.ones_like(chosen, dtype=torch.bool), hits, draws=draws)
    per_group, = torch.autograd.grad(pg, chosen, retain_graph=True)
    weights = logp.detach()[0][combos].sum(1).exp()
    assert torch.allclose(weights.sum(), torch.tensor(1.))
    mixed = hits.any(1) & ~hits.all(1)
    torch.testing.assert_close(weights[mixed].sum(), stats["mixed"][0])
    full = (per_group.detach() * chosen).view_as(hits).sum(1) * len(hits)
    rescue = grpo.RESCUE * weights[~hits.any(1)].sum() * destination_loss(x, sites)
    brute = grpo.WEIGHT * (weights * full).sum() + rescue
    torch.testing.assert_close(torch.autograd.grad(exact, x)[0], torch.autograd.grad(brute, x)[0],
                               rtol=1e-5, atol=2e-6)


def test_direct_dispatch_gets_credit_once_and_prefix_cannot_change_departure():
    model, state = make()
    multi_leg_state(model, state)
    model.eval()
    sites = torch.tensor([[0, -1], [1, -1]])
    near = decision_geometry(state.index, "cpu", model.radius)[1]
    force_length(model, 1)
    expected, _ = grpo.goal_credit(state.destination, near, sites, audit=True)
    direct, stats, proof = grpo.decision_credit(model, state, near, sites, audit=True, draws=4)
    torch.testing.assert_close(direct, expected.mean())
    assert stats["poses"] == 2 and stats["multi"] == 0
    force_length(model, 2)
    loss, stats, after = grpo.decision_credit(model, state, near, sites, audit=True, draws=4)
    assert after["initial"] == proof["initial"] and stats["multi"] == 2
    assert loss.isfinite() and stats["poses"] == 4

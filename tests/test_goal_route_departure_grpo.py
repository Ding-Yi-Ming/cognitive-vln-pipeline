"""Departure interventions, directed continuations, and credit on the sampled actions."""

import pytest
import torch

import goal_route_grpo as grpo
from keypoint_grpo import point_logits
from keypoint_plan import decision_geometry
from test_goal_route import make


def force_length(model, length):
    with torch.no_grad():
        model.navigation.count.weight.zero_()
        model.navigation.count.bias.fill_(-20)
        model.navigation.count.bias[length - 1] = 20


def test_compressed_geometry_matches_strict_directed_deployment_mask(monkeypatch):
    _, state = make()
    trainer = grpo.DepartureGRPO("cpu", seed=1)
    nearby = decision_geometry(state.index, state.here.device, 3.)[1]
    mask = trainer._nearby(state.map_memory, "cpu", 3., True)
    torch.testing.assert_close(mask, nearby)
    assert mask[0, 2] and not mask[2, 0] and not mask[0, 4]  # exactly 3 m

    def fail(**kwargs):
        pytest.fail("A repeated scene must not run all-pairs paths again")

    monkeypatch.setattr(state.index, "distances", fail)
    torch.testing.assert_close(trainer._nearby(state.map_memory, "cpu", 3., False), nearby)


def test_direct_stop_executes_the_draw_even_if_neighbourhoods_overlap():
    model, state = make()
    model.eval()
    force_length(model, 1)
    picks = torch.tensor([[0, 2, 1, 2], [1, 2, 3, 5]])
    # Starting at the sampled site is a valid stop, including zero movement.
    first, ends, prefix = grpo.rollout_goals(model, state, picks, torch.ones(7, 7))
    assert torch.equal(first, picks) and torch.equal(ends, picks)
    assert (prefix == -1).all()


def test_draw_conditions_both_inputs_then_policy_revises_from_real_prefix(monkeypatch):
    model, state = make()
    model.eval()
    force_length(model, 2)
    nearby = decision_geometry(state.index, state.here.device, model.radius)[1]
    # The original belief ranks 2 first. Going to 3 makes 2 unreachable on
    # this directed graph. At 1 or 2, the learner may still finish at 2.
    state.destination = torch.zeros_like(state.destination).masked_fill(~state.reachable, -torch.inf)
    state.destination[:, 2] = 5.
    original = state.task.clone()
    expected = torch.bmm(state.destination.softmax(1)[:, None], state.nodes).squeeze(1)
    seen = []
    arrivals = []
    decide = model.decision

    def denoise(s, draft, length, owner, *, keys, conditioned_task, goal, output_slot):
        assert output_slot == 0 and (draft == -1).all() and not torch.is_grad_enabled()
        assert (goal.isfinite().sum(1) == 1).all() and (length == 2).all()
        target = goal.argmax(1)
        delta = model.condition(s.nodes[owner, target] - expected[owner])
        torch.testing.assert_close(conditioned_task[:, 0], original[owner, 0] + delta)
        seen.extend(zip(owner.tolist(), target.tolist()))
        # Collapse two distinct proposals to the same first waypoint. The
        # re-estimator should run once for each distinct observed history.
        move = torch.where((target == 4) & (owner == 0), 1, target)
        return torch.full_like(goal, -torch.inf).scatter_(1, move[:, None], 0.)[:, None]

    def review(s, owner, prefix, done):
        assert (done == 1).all()
        arrivals.extend(zip(owner.tolist(), prefix[:, 0].tolist()))
        return decide(s, owner, prefix, done)

    monkeypatch.setattr(grpo, "NODE_BUDGET", 14)
    monkeypatch.setattr(model.navigation, "forward", denoise)
    monkeypatch.setattr(model, "decision", review)
    picks = torch.tensor([[1, 3, 1, 4], [2, 2, 3, 4]])
    first, ends, past = grpo.rollout_goals(model, state, picks, nearby)
    assert first.tolist() == [[1, 3, 1, 1], [2, 2, 3, 4]]
    assert torch.equal(past[:, :, 0], first) and (past[:, :, 1:] == -1).all()
    assert ends[0, 0] == ends[0, 2] == ends[0, 3] == 2
    assert ends[0, 1] == 3
    assert sorted(seen) == [(0, 1), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4)]
    assert sorted(arrivals) == [(0, 1), (0, 3), (1, 2), (1, 3), (1, 4)]
    torch.testing.assert_close(state.task, original)


def test_credit_uses_executed_outcome_but_gradient_uses_departure_log_probability():
    # A wrong proposal happens to lead to a correct stop, and vice versa.
    # Only the stopping outcome should supply the reward.
    scores = torch.tensor([[0., 0., -torch.inf]], requires_grad=True)
    nearby = torch.eye(3)

    def reverse(picks):
        return picks, 1 - picks, picks[..., None]

    loss, counts, proof = grpo.terminal_loss(
        scores, nearby, torch.tensor([[1]]), torch.Generator().manual_seed(7),
        audit=True, rollout=reverse)
    picks = torch.tensor(proof["picks"])
    hits = torch.tensor(proof["hits"])
    assert hits.any() and not hits.all()
    assert torch.equal(hits, ~torch.tensor(proof["initial_hits"]))
    assert counts["lost"] + counts["gained"] == picks.numel()
    logp = point_logits(scores, torch.tensor([True]), nearby).log_softmax(1)
    torch.testing.assert_close(torch.tensor(proof["logp"]), logp.gather(1, picks))
    loss.backward()
    assert scores.grad[0, 0] < 0 < scores.grad[0, 1] and scores.grad[0, 2] == 0


@pytest.mark.parametrize("endpoint_only", [True, False])
def test_training_path_accepts_new_scene_without_human_trajectory(monkeypatch, endpoint_only):
    model, state = make()
    force_length(model, 3)
    training = grpo.DepartureGRPO("cpu", seed=88, draws=6)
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
        assert proof["picks"] == proof["first"] == proof["ends"]
        assert not hasattr(memory.index, "_route_observations")
    else:
        assert any(prefix for row in proof["prefixes"] for prefix in row)
    for key, hit in (("picks", "initial_hits"), ("ends", "hits")):
        expected = (torch.tensor(proof[key])[:, :, None] == sites[:, None]).any(2)
        assert proof[hit] == expected.tolist()
    counts = training.stats()
    assert counts["groups"] == sum(counts[k] for k in (
        "mixed", "recover", "all_hit", "unreachable")) == 2
    assert 1 <= counts["unique_ends"] <= counts["unique_picks"] <= 6
    assert 1 <= counts["unique_first"] <= counts["unique_picks"]
    assert counts["draws"] == 6 and counts["endpoint_only"] == 2 * endpoint_only
    grad = model.navigation.query[-1].weight.grad
    assert grad is not None and grad.isfinite().all()
    assert model.navigation.count.weight.grad is None

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from keypoint_paths import PointIndex
from keypoint_world import AlongRoute, event_targets, trace


def scene(objects=True):
    links = {i: {} for i in (0, 2, 3, 4, 5, 6, 7)}
    for u, v in ((0, 2), (2, 3), (2, 4), (4, 5), (3, 5), (5, 6)):
        links[u][v] = SimpleNamespace(length=1.0)
    idx = PointIndex(SimpleNamespace(links=links))
    xyz = torch.tensor(
        [
            [0, 0, 1],
            [1, 0, 0],
            [0, 0, 0],
            [1, 0, 0],
            [-1, 0, 0],
            [0, 0, -1],
            [1, 0, -1],
            [5, 0, 0],
            [-1, 0, 1],
        ]
    ).float()
    return SimpleNamespace(
        index=idx,
        xyz=xyz,
        rows=torch.tensor(idx.rows),
        kind=torch.zeros(9),
        valid=torch.ones(9).bool(),
        descriptions=torch.randn(9, 16),
        members=torch.eye(9),
        links=torch.tensor([[1, 1, 8], [2, 2, 4]]),
        link_features=torch.full((3, 1), float(objects)),
        native=torch.randn(9, 16, requires_grad=True),
        local=torch.randn(9, 16, requires_grad=True),
    )


def test_landmark_context_is_not_a_landing_or_an_arbitrary_four_item_subset():
    from keypoint_world import prepare_scene
    m = scene(False)
    m.kind = torch.tensor([0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    m.xyz = torch.cat((m.xyz, torch.zeros(5, 3)))
    m.descriptions = torch.randn(14, 16)
    m.valid = torch.ones(14, dtype=torch.bool)
    m.members = torch.zeros(14, 2)
    m.members[[0, 1, 8, 9, 10, 11, 12], 0] = 1
    m.members[13, 1] = 1
    from keypoint_world import local_descriptions
    m.index._route_observations = prepare_scene(m)
    _, ids, _ = m.index._route_observations
    assert set(ids[0].tolist()) == {1, 8, 9, 10, 11, 12}
    assert (ids[1:] == -1).all()
    means = local_descriptions(m)
    torch.testing.assert_close(means[0], m.descriptions[[1, 8, 9, 10, 11, 12]].mean(0))
    assert not means[1:].count_nonzero()
    assert not set(ids[0].tolist()).intersection(m.index.column)
    assert not torch.isfinite(torch.as_tensor(m.index.tree(0)[0])[-1])


def test_all_pairs_observations_replay_executor():
    m = scene()
    idx = m.index
    meters, tables = idx.distances(events=True)
    assert np.array_equal(meters, idx.distances()[0])
    for a, u in enumerate(idx.rows):
        for b, v in enumerate(idx.rows):
            if not np.isfinite(meters[a, b]):
                assert (tables[a, b] == -1).all()
            elif a == b:
                assert (tables[a, b] == a).all()
            else:
                path = [a] + [idx.column[x] for x in idx.path(u, v)]
                mid = len(path) // 2
                assert tables[a, b].tolist() == [
                    path[1],
                    path[mid - 1],
                    path[mid],
                    path[-2],
                ]


def test_side_depends_on_arrival_and_stationary_slots_do_not_reset_pose():
    m = scene()
    draft = torch.tensor([[1, 2, 2, 4], [1, 3, 4, 5]])
    active = torch.ones_like(draft).bool()
    r = trace(m, torch.zeros(2).long(), torch.eye(3).repeat(2, 1, 1), draft, active)
    assert r.motion[:, 1, 0, 1].tolist() == [1.0, -1.0]
    assert not r.active[0, 2].any()
    assert r.headings[0, 3, 0].tolist() == [1.0, 0.0]
    assert r.landmarks[0, 1, 0, 0] == 1 and r.offsets[0, 1, 0, 0, 1] > 0
    assert r.landmarks[0, 1, 0, 1] != 1
    m = scene(False)
    r = trace(m, torch.zeros(2).long(), torch.eye(3).repeat(2, 1, 1), draft, active)
    assert not r.seen.any() and event_targets(m, r)[..., 8:].count_nonzero() == 0


def test_motion_supervision_is_independent_of_the_first_visible_landmark():
    from keypoint_world import reconstruction
    m = scene()
    target = torch.tensor([[1, 2, 5]])
    r = trace(m, torch.tensor([0]), torch.eye(3)[None], target, target >= 0)
    assert r.seen.any()
    labels = event_targets(m, r)
    assert torch.equal(labels[..., :8], r.motion)
    assert not labels[..., 8:].count_nonzero()
    m.descriptions.normal_()
    r.offsets.normal_()
    assert torch.equal(labels, event_targets(m, r))
    output = torch.randn_like(labels, requires_grad=True)
    loss = reconstruction(output, labels, r, r.active)
    loss.backward()
    assert output.grad[..., :8].norm() > 0
    assert not output.grad[..., 8:].count_nonzero()
    assert reconstruction(output, labels, r, torch.zeros_like(r.active)) == 0


@pytest.mark.parametrize("mode", ["A", "B"])
def test_warm_start_training_and_inference(mode):
    from keypoint_diffusion import NodeDiffusion
    from keypoint_plan import RoutePolicy

    torch.manual_seed(78)
    m = scene()
    config = {
        "model": {
            "hidden_dim": 16,
            "attention_heads": 4,
            "dropout": 0.0,
            "text_dim": 16,
            "interaction_rounds": 1,
        },
        "policy": {"edge_budget": 8},
    }
    generator = NodeDiffusion(config)
    net = SimpleNamespace(navigation=generator)
    net.count_logits = lambda state: RoutePolicy.count_logits(net, state)
    net.supervised_count_logits = net.count_logits
    state = SimpleNamespace(
        index=m.index,
        map_memory=m,
        rotation=torch.eye(3).repeat(2, 1, 1),
        here=torch.zeros(2, dtype=torch.long),
        depth=torch.tensor([[0, 1, 2, 2, 3, 4, 9]]).expand(2, -1),
        reachable=torch.tensor([[1, 1, 1, 1, 1, 1, 0]]).expand(2, -1).bool(),
        remaining=torch.full((2,), 8),
        nodes=torch.randn(2, 7, 16),
        task=torch.randn(2, 5, 16),
        valid=torch.ones(2, 5).bool(),
        stop=torch.zeros(2),
        destination=torch.zeros(2, 7),
    )
    state.keys = generator.key(state.nodes)
    y = torch.tensor([[1, 2, 5], [3, 4, -1]])
    count = (y >= 0).sum(1)
    tokens = torch.full_like(y, -1)
    base = generator(state, tokens, count, torch.arange(2))
    refine = generator.refine = AlongRoute(config, mode)
    logits = generator(state, tokens, count, torch.arange(2))
    assert torch.equal(base, logits)
    assert logits[..., -1].isneginf().all()
    sites = torch.tensor([[5], [4]])
    loss, _, _ = RoutePolicy.objective(net, state, y, y[..., None], sites, audit=True)
    extra, audit = refine.supervision(generator, state, y, y[..., None], True)
    if mode == "B":
        loss = loss + extra
        assert (
            audit["hidden_events"] + audit["observed_events"] == audit["expert_events"]
        )
        # Physical consequences are invariant under a change of wording.
        events = state.draft_facts
        a = refine.consequences(m, events, (y >= 0).repeat_interleave(2, 0))
        state.task = -state.task
        b = refine.consequences(m, events, (y >= 0).repeat_interleave(2, 0))
        assert torch.equal(a, b)
    else:
        assert extra is None
    assert torch.isfinite(loss)
    loss.backward()
    assert refine.delta[-1].weight.grad.norm() > 0
    assert refine.direction.weight.grad.norm() > 0
    assert all(
        p.grad is not None and p.grad.isfinite().all() for p in refine.parameters()
    )
    if mode == "B":
        assert refine.predict[-1].weight.grad.norm() > 0
        assert not refine.predict[-1].weight.grad[8:].count_nonzero()
        assert not refine.observe.weight.grad[:, 8:].count_nonzero()
        assert refine.object.weight.grad.norm() > 0
    torch.optim.AdamW(refine.parameters(), lr=0.01).step()
    generator.eval()
    with torch.inference_mode():
        changed = generator(state, tokens, count, torch.arange(2))
        assert not torch.equal(changed, base) and torch.equal(
            changed.isfinite(), base.isfinite()
        )
        assert generator(state, tokens[:1], count[:1], torch.tensor([1])).shape == (
            1,
            3,
            7,
        )


def test_small_norm_step_is_distinct_from_a_frozen_or_dropped_update():
    from train_joint_endpoints import verify_norm_step

    weight = torch.nn.Parameter(torch.tensor([9.0, 9.5]))
    opt = torch.optim.AdamW([weight], lr=3e-7, weight_decay=0.01)
    before = weight.detach().clone()
    weight.grad = torch.tensor([1.0, -1.0])
    opt.step()
    assert torch.equal(before, weight)
    record = verify_norm_step(opt, weight, 0, 0.0)
    assert record["rounded"] and 0.30 < record["max_ulp"] < 0.32
    assert record["max_proposed"] == pytest.approx(3e-7)
    with pytest.raises(RuntimeError, match="optimizer step"):
        verify_norm_step(opt, weight, 1, 0.0)
    weight.requires_grad_(False)
    with pytest.raises(RuntimeError, match="optimizer step"):
        verify_norm_step(opt, weight, 0, 0.0)
    weight.requires_grad_(True)
    weight.grad = None
    with pytest.raises(RuntimeError, match="optimizer step"):
        verify_norm_step(opt, weight, 0, 0.0)


def test_large_expected_norm_step_cannot_be_reported_as_roundoff():
    from train_joint_endpoints import verify_norm_step

    weight = torch.nn.Parameter(torch.tensor([5.0]))
    opt = torch.optim.AdamW([weight], lr=3e-7, weight_decay=0.01)
    before = weight.detach().clone()
    weight.grad = torch.tensor([1.0])
    opt.step()
    delta = (weight.detach() - before).abs().max().item()
    assert delta > 0
    assert not verify_norm_step(opt, weight, 0, delta)["rounded"]
    with pytest.raises(RuntimeError, match="Unexplained"):
        verify_norm_step(opt, weight, 0, 0.0)

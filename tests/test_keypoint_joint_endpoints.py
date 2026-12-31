from collections import Counter
from types import SimpleNamespace as N

import pytest
import torch

import train_joint_endpoints as joint
from keypoint_masking import DescriptionSampler, TextMask
from keypoint_ranking import Proposal, targets


def test_teacher_map_mask_is_applied_before_encoding_and_leaves_raw_map_intact():
    from dataclasses import replace
    from keypoint_model import KeypointMaps, KeypointMap

    class Encoder(torch.nn.Module):
        def forward(self, memory):
            return memory.descriptions, memory.descriptions.sum(0)

    maps = KeypointMaps.__new__(KeypointMaps)
    torch.nn.Module.__init__(maps)
    maps.model = Encoder()
    maps.device = torch.device("cpu")
    maps.allowed, maps.unseen = {"train"}, {"val"}
    features = torch.arange(1., 13.).view(6, 2).requires_grad_()
    block = {key: None for key in KeypointMap.__dataclass_fields__}
    block.update(scene="train", descriptions=features, kind=torch.tensor([0, 1, 2, 1, 4, 2]),
                 rows=torch.tensor([0]), index=object())
    base = KeypointMap(**block)
    maps.memories = {"train": base, "val": replace(base, scene="val")}
    ctx = N(maps=maps, encoded=None)
    net = N(map_encoder=maps.model, encode=lambda x: x)
    original = features.detach().clone()
    mask = TextMask("train", "mixed", (2,), (3,))
    masked = joint.training_map(ctx, net, "train", text_mask=mask)
    assert joint.check_descriptions(base, masked, mask) == dict(
        stage="mixed", mode="mixed", region=dict(total=2, rows=[2]), object=dict(total=2, rows=[3]))
    assert masked.native[[2, 3]].count_nonzero() == 0
    assert torch.equal(masked.local, original[[0, 1, 4, 5]].sum(0))
    masked.local.sum().backward()
    assert (features.grad[[0, 1, 4, 5]] == 1).all() and (features.grad[[2, 3]] == 0).all()
    assert torch.equal(joint.training_map(ctx, net, "train").descriptions, original)
    with pytest.raises(ValueError, match="Unexpected description"):
        joint.check_descriptions(base, masked)
    with pytest.raises(ValueError, match="selection"):
        joint.check_descriptions(base, masked, replace(mask, objects=(0,)))
    with pytest.raises(ValueError, match="disagree"):
        joint.training_map(ctx, net, "train", text_mask=replace(mask, scene="other"))
    with pytest.raises(ValueError):
        joint.training_map(ctx, net, "val", text_mask=mask)
    with torch.no_grad(), pytest.raises(ValueError):
        joint.training_map(ctx, net, "train", text_mask=mask)
    maps.eval()
    with pytest.raises(ValueError):
        joint.training_map(ctx, net, "train", text_mask=mask)


def test_mask_draws_are_independent_of_training_randomness():
    import random
    state, rng = random.getstate(), torch.get_rng_state()
    scene = N(kind=torch.tensor([0, 3, 4] + [2] * 100 + [1] * 100))
    sampler = DescriptionSampler({"a": scene}, 2124)
    decisions = [sampler.draw("a", i, i+1) for i in range(2124)]
    assert decisions == [sampler.draw("a", i, i+1) for i in range(2124)]
    assert {m.mode for m in decisions[:708]} == {"full", "region", "object"}
    assert {m.mode for m in decisions[708:]} == {"full", "mixed"}
    assert 600 < sum(m.mode == "full" for m in decisions) < 800
    for i, m in enumerate(decisions):
        assert m.stage == ("single" if i < 708 else "mixed")
        assert not m.regions or (40 if i < 708 else 20) <= len(m.regions) <= (95 if i < 708 else 80)
        assert not m.objects or (10 if i < 708 else 5) <= len(m.objects) <= (40 if i < 708 else 35)
        assert set(m.regions) <= set(range(3, 103)) and set(m.objects) <= set(range(103, 203))
        assert len(set(m.regions + m.objects)) == len(m.regions) + len(m.objects)
    assert len({len(m.regions) for m in decisions}) > 40
    assert len({len(m.objects) for m in decisions}) > 20
    assert random.getstate() == state and torch.equal(torch.get_rng_state(), rng)


@pytest.mark.parametrize("kinds", ([0], [0, 2], [1, 2], [1, 1, 2], [1, 2, 2, 2]))
def test_masking_keeps_evidence_in_tiny_scenes(kinds):
    sampler = DescriptionSampler({"s": N(kind=torch.tensor(kinds))}, 48)
    for i in range(48):
        m = sampler.draw("s", i, i+1)
        assert len(m.regions) <= max(0, kinds.count(2)-1)
        assert len(m.objects) <= max(0, kinds.count(1)-1)
    with pytest.raises(ValueError, match="schedule"):
        sampler.draw("s", 1, 49)


def test_ordered_checkpoints_share_one_file_and_survive_next_update(tmp_path):
    import train_route_adaptation as adaptation
    latest = tmp_path / "latest.pt"
    winner = tmp_path / "best.pt"
    state = tmp_path / "best-state.pt"
    for step in range(3):
        adaptation.save_atomic(latest, dict(tag=step, weights=dict(w=torch.tensor([step])),
                                            optimizer=dict(step=step)))
        if step != 1:
            adaptation.retain_best_state(tmp_path)
        assert winner.samefile(state)
        assert winner.samefile(latest) == (step != 1)
        ckpt = torch.load(winner, weights_only=True, mmap=True)
        assert ckpt["weights"]["w"].item() == ckpt["optimizer"]["step"] == (0 if step == 1 else step)


def test_trainable_map_rebuilds_even_on_the_same_scene():
    class Maps(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Linear(2, 1)
            self.memories = {"s": torch.ones(1, 2)}

        def forward(self, memory):
            return self.model(memory)

    ctx = N(maps=Maps(), encoded=None)
    net = N(map_encoder=ctx.maps.model, encode=lambda x: x)
    first = joint.training_map(ctx, net, "s")
    first.sum().backward()
    with torch.no_grad():
        net.map_encoder.bias.add_(1)
    second = joint.training_map(ctx, net, "s")
    second.sum().backward()
    torch.testing.assert_close(first + 1, second)
    assert net.map_encoder.bias.grad.item() == 2
    ctx.encoded = {"s": first.detach()}
    with pytest.raises(RuntimeError, match="stale"):
        joint.training_map(ctx, net, "s")


@pytest.mark.parametrize("width", (520, 2050))
def test_long_instruction_recomputation_matches_every_layer_gradient(width):
    from keypoint_language import instruction_prefix

    class Block(torch.nn.Linear):
        def forward(self, x, attention, freqs, return_attention):
            assert not return_attention
            return x + super().forward(x) * attention[:, 0, 0, :, None], None

    lower = torch.nn.Module()
    lower.encoder = torch.nn.Embedding(11, 4)
    lower.freqs_cis = torch.zeros(width)
    lower.transformer_encoder = torch.nn.ModuleList([Block(4, 4) for _ in range(10)])
    ids, lengths = torch.randint(0, 11, (2, width)), torch.tensor([width, 206])
    x = lower.encoder(ids)
    mask = torch.arange(ids.size(1)) < lengths[:, None]
    for block in lower.transformer_encoder:
        x, _ = block(x, mask[:, None, None, :], None, False)
    y = instruction_prefix(lower, ids, lengths)
    torch.testing.assert_close(x, y)
    params = list(lower.parameters())
    torch.testing.assert_close(torch.autograd.grad(x.mean(), params), torch.autograd.grad(y.mean(), params))


def test_frozen_prefix_cache_requires_same_tokens_masks_and_weights():
    from keypoint_language import FrozenPrefixCache, LanguagePolicy, instruction_prefix

    class Lower(torch.nn.Module):
        def forward(self, input_ids, attention_mask):
            assert attention_mask.shape == (2, 4) and attention_mask.dtype == torch.bool
            return N(last_hidden_state=self.encoder(input_ids) + attention_mask[..., None].float())

    class Tail(torch.nn.Linear):
        def forward(self, hidden, lengths):
            return super().forward(hidden)

    lower = Lower()
    lower.encoder = torch.nn.Embedding(11, 4)
    lower.eval().requires_grad_(False)
    ids = torch.tensor([[3, 5, 8, 6], [5, 8, 6, 0]])
    lengths = torch.tensor([4, 3])
    cache = FrozenPrefixCache(limit=128)
    with torch.no_grad():
        first = cache(lower, ids, lengths)
        assert cache(lower, ids.clone(), lengths.clone()) is first
        for words, mask in [(ids.flip(0), lengths.flip(0)), (ids, lengths+1)]:
            assert torch.equal(cache(lower, words, mask), instruction_prefix(lower, words, mask))
        assert cache.used == 128 and cache.hits == 1 and cache.misses == 3
        lower.encoder.weight.add_(2)
        fresh = cache(lower, ids, lengths)
        torch.testing.assert_close(fresh, first+2)
        assert cache.used == 128

    # Both passes must still train the tail. A cache cannot include its output.
    net = N(lower=lower, tail=Tail(4, 3))
    inputs = (None, None, None, ids, torch.tensor([[1, 1], [1, 0]]), None)
    for _ in range(2):
        net.tail.zero_grad(set_to_none=True)
        out = LanguagePolicy.instruction_words(net, inputs, prefix_cache=cache)
        out.sum().backward()
        assert net.tail.weight.grad.norm() > 0 and lower.encoder.weight.grad is None
    assert cache.hits == 3
    with pytest.raises(ValueError, match="frozen"), torch.no_grad():
        cache(lower.train(), ids, lengths)
    with pytest.raises(ValueError, match="frozen"), torch.no_grad():
        cache(lower.eval().requires_grad_(True), ids, lengths)


def test_shared_instruction_preserves_separate_bf16_gradients():
    import copy

    original = torch.nn.Linear(4, 3)
    shared = copy.deepcopy(original)
    x = torch.arange(8.).reshape(2, 4)
    original(x).bfloat16().float().sum().backward()
    (original(x).bfloat16().float() / 1024).sum().backward()
    words = shared(x).bfloat16()
    proxy = words.detach().requires_grad_(True)
    joint.backward_online(proxy.float().sum(), words, proxy)
    (words.float() / 1024).sum().backward()
    for first, second in zip(original.parameters(), shared.parameters()):
        torch.testing.assert_close(first.grad, second.grad, rtol=0, atol=0)


def test_reader_control_keeps_language_projection_trainable_and_detects_drift():
    import copy
    from keypoint_policy import FullReader

    config = dict(hidden_dim=32, attention_heads=4, dropout=0., interaction_rounds=2,
                  text_dim=768, language_ffn_dim=64)
    original = N(reader=FullReader(config).requires_grad_(False))
    net = copy.deepcopy(original)
    net.reader.requires_grad_(True)
    fixed = joint.reader_parameters(net)
    for p in fixed.values():
        p.requires_grad_(False)
    assert set(p for p in net.reader.parameters() if p.requires_grad) == set(net.reader.language.parameters())
    joint.check_reader(net, original)
    with torch.no_grad():
        net.reader.norm.weight.add_(1.)
    with pytest.raises(RuntimeError, match="Fixed reader"):
        joint.check_reader(net, original)


def test_inference_first_geometry_and_site_cache_can_backpropagate():
    import numpy as np
    from keypoint_plan import decision_geometry
    from keypoint_comparison import site_table

    class Index:
        def distances(self):
            return np.array([[0., 3.], [1., 0.]]), None

    ix = Index()
    ix._route_observations = (None, torch.full((2, 1), -1), None)
    m = N(index=ix, rows=torch.tensor([0, 1]), regions=torch.tensor([2]),
          descriptions=torch.ones(3, 4), members=torch.ones(3, 1),
          links=torch.empty((2, 0), dtype=torch.long), link_features=torch.empty((0, 1)),
          passages=torch.empty((2, 0), dtype=torch.long))
    with torch.inference_mode():
        _, cached = decision_geometry(ix, "cpu", 3.)
        table = site_table(m, cached)
    _, nearby = decision_geometry(ix, "cpu", 3.)
    sites = site_table(m, nearby)
    assert cached is nearby and sites is table
    assert not nearby.is_inference() and not sites.descriptions.is_inference()
    x = torch.ones(1, 2, requires_grad=True)
    y = torch.ones(8, 1, dtype=torch.bfloat16, requires_grad=True)
    ((x @ nearby.T).sum() + (sites.descriptions @ y).sum()).backward()
    assert x.grad.abs().sum() > 0 and y.grad.abs().sum() > 0


def test_same_five_routes_coverage_excludes_incomplete_and_exact_radius(monkeypatch):
    import keypoint_reader_coverage as diagnostic

    def replay(index, start, points, complete):
        return dict(nodes=[start] + points, status="STOP" if complete else "MOVE_LIMIT")

    monkeypatch.setattr(diagnostic, "replay", replay)
    ranking = dict(chosen=1, options=[[k] for k in range(1, 6)], complete=[False] + [True]*4,
                   scores=[.99, .8, .7, .6, .4], coverage_scores=[.95, .6, .8, .8, .2])
    row = dict(nodes=[0, 2], success=False, status="STOP", ranking=ranking)
    stats = diagnostic.compare_one(row, None, dict(enumerate(range(6))), {2: 3., 3: 2.9, 4: 3.2, 5: 5.}.get)
    assert stats["learned_lost"] == stats["coverage"] == stats["available"] == 1
    assert stats["learned"] == stats["anchor"] == 0
    ranking["chosen"] = 0
    with pytest.raises(ValueError, match="winner"):
        diagnostic.compare_one(row, None, dict(enumerate(range(6))), float)


def example(eid, labels, stop=7, rotation=(0, 0, 0, 1)):
    start = N(eid=eid, node=1, rotation=rotation)
    y = torch.tensor(labels)
    return start, dict(stops=[stop]), y, y[:, None], torch.tensor([stop])


def test_pack_keeps_each_wordings_own_actions_and_rejects_different_tasks():
    a, b = example(1, [2, 7]), example(2, [7])
    batch = joint.pack("scene", "rxr", [[a, b]])
    assert batch.labels.tolist() == [[2, 7], [7, -1]]
    assert torch.equal(batch.labels, batch.choices.squeeze(-1))
    for other in (example(3, [8], 8), example(4, [7], rotation=(1, 0, 0, 0))):
        with pytest.raises(ValueError, match="poses or success"):
            joint.pack("scene", "rxr", [[a, other]])
    endpoint = joint.pack("scene", "rxr_endpoint", [[(*x[:2], None, None, None) for x in (a, b)]])
    assert endpoint.labels is endpoint.choices is endpoint.sites is None


def test_common_candidates_share_only_complete_stops_within_the_route():
    def plan(u, complete=True):
        return Proposal((u,), (1, u), complete)

    own = [[plan(2), plan(2)], [plan(7), plan(9, False)], [plan(3)], [plan(3)]]
    augmented = [g + [plan(10+i)] for i, g in enumerate(own)]
    shared = joint.common_candidates(own, augmented, [range(2), range(2, 4)], 1)
    assert shared[0] == shared[1] and shared[2] == shared[3]
    assert [p.route[-1] for p in shared[0]] == [2, 7, 11]
    assert [p.route[-1] for p in shared[2] if p.complete] == [3, 13]
    assert own[0][0].route == (1, 2) and len(own[0]) == 2
    starts = [N(node=1, eid=i) for i in range(4)]
    y, keep = targets(shared, starts, {0: {7}, 1: {7}, 2: {3}, 3: {3}})
    assert y.tolist() == [[0, 1, 0]]*2 + [[1, 0, 0]]*2
    assert keep.sum(1).tolist() == [3, 3, 2, 2]


def test_detached_critic_and_live_feedback_have_opposite_gradient_paths():
    x = torch.tensor([[.3, -.4]], requires_grad=True)
    model = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.eye(2))
    batch = [((x,), torch.tensor([[1., 0.]]), torch.ones(1, 2, dtype=torch.bool))]
    joint.score_loss(model, batch, True).backward()
    assert model.weight.grad.norm() > 0 and x.grad is None
    model.zero_grad(set_to_none=True)
    joint.score_loss(model.requires_grad_(False), batch, False).backward()
    assert x.grad.norm() > 0 and model.weight.grad is None


def test_schedule_preserves_data_and_samples_each_source_separately():
    data = [N(source="r2r", labels=1) for _ in range(9)]
    data += [N(source="rxr_endpoint", labels=None)]*4
    order = list(joint.schedule(data, epoch=1))
    assert order == list(joint.schedule(data, epoch=1))
    assert Counter(id(b) for b, _, _ in order) == Counter(map(id, data))
    assert Counter(b.source for b, rl, _ in order if rl) == {"r2r": 3, "rxr_endpoint": 1}
    assert sum(deploy for b, _, deploy in order if b.labels is None) == 1
    assert not any(rl and deploy for _, rl, deploy in order)


def test_reuse_walk_for_online_rewards_including_budget_boundary():
    index = N(path=lambda src, dst: list(range(src+1, dst+1)))
    for plan, expected in ((None, (False, "INCOMPLETE")), ((), (False, "STOP")),
                           ((1, 1, 2), (True, "STOP")), ((3,), (False, "MOVE_LIMIT"))):
        q = joint.ranking.expand(index, 0, plan, 2)
        assert joint.executed_outcome(q, {2}) == expected


def test_restore_joint_preserves_each_groups_adam_steps_and_epoch(tmp_path, monkeypatch):
    import json

    def new_arm():
        module = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 1))
        parts = dict(policy=list(module[0].parameters()), language=[module[1].weight],
                     critic=[module[1].bias])
        opt = torch.optim.AdamW([dict(params=p, name=k, lr=joint.RATES[k]) for k, p in parts.items()])
        return N(folder=tmp_path, module=module, parts=parts, opt=opt, rows=[])

    original, current = new_arm(), new_arm()
    for i in range(2):
        original.opt.zero_grad(set_to_none=True)
        original.module(torch.ones(1, 2)).sum().backward()
        if i == 1:
            original.module[0].bias.grad = None
        original.opt.step()
    tag = "joint-01"
    row = dict(tag=tag, phase="joint", training=dict(batches=2, examples={"r2r": 5}, points=9))
    ctx = N(data=[1, 2], expected=Counter(r2r=5), end_epoch=6, points=9)
    monkeypatch.setattr(joint.t.k, "phase_status", lambda rows, phase: {"best": tag})
    for name, obj in (("epochs.jsonl", row), ("best.json", row), ("selection.json",
                      dict(epochs=1, end_epoch=6, stop=False, control=1170))):
        (tmp_path/name).write_text(json.dumps(obj))
    torch.save(dict(tag=tag, weights=original.module.state_dict(), optimizer=original.opt.state_dict()),
               tmp_path/"latest.pt")
    restored = joint.restore_joint(ctx, current, 1)
    assert restored["steps"]["policy"] == {1: 1, 2: 1}
    assert current.rows == [row] and ctx.control == 1170
    for a in (original, current):
        a.opt.zero_grad(set_to_none=True)
        a.module(torch.ones(1, 2)).sum().backward()
        a.opt.step()
    for p, q in zip(original.module.parameters(), current.module.parameters(), strict=True):
        torch.testing.assert_close(p, q, rtol=0, atol=0)
    with pytest.raises(ValueError, match="Missing joint epoch"):
        joint.restore_joint(ctx, new_arm(), 2)
    sel = tmp_path / "selection.json"
    sel.write_text(json.dumps({**json.loads(sel.read_text()), "stop": True}))
    with pytest.raises(ValueError, match="Missing joint epoch"):
        joint.restore_joint(ctx, new_arm(), 1)
    resumed = new_arm()
    assert joint.restore_joint(ctx, resumed, 1, updated_objective=True) == restored
    assert resumed.rows == [row]
    for p, q in zip(original.module.parameters(), resumed.module.parameters(), strict=True):
        # The previous optimizer step was not applied to the saved checkpoint.
        assert resumed.opt.state[q]["step"].item() + 1 == original.opt.state[p]["step"].item()


@pytest.mark.parametrize("use_state", [True, False])
def test_winner_restart_keeps_history_without_reusing_later_moments(tmp_path, monkeypatch, use_state):
    import json
    import train_route_adaptation as adaptation

    def arm():
        net = torch.nn.Linear(2, 1)
        parts = {"policy": list(net.parameters())}
        opt = torch.optim.AdamW([dict(name="policy", params=parts["policy"])])
        return N(module=net, parts=parts, opt=opt, folder=tmp_path, rows=[])

    old, fresh = arm(), arm()
    ctx = N(data=[1], expected={"r2r": 1}, end_epoch=None, points=3)
    rows = [dict(tag=f"joint-{i:02}", training=dict(batches=1, examples=ctx.expected, points=3))
            for i in (1, 2)]
    monkeypatch.setattr(joint.t.k, "phase_status", lambda *_: {"best": "joint-01"})
    (tmp_path/"epochs.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    (tmp_path/"best.json").write_text(json.dumps(rows[0]))
    (tmp_path/"selection.json").write_text(json.dumps(dict(epochs=2, stop=True, control=12)))
    for i, row in enumerate(rows):
        old.opt.zero_grad(set_to_none=True)
        old.module(torch.ones(1, 2)).sum().backward()
        old.opt.step()
        saved = dict(tag=row["tag"], weights=old.module.state_dict())
        adaptation.save_atomic(tmp_path/"latest.pt", dict(saved, optimizer=old.opt.state_dict()))
        if not i:
            adaptation.save_atomic(tmp_path/"best.pt", saved)
            expected = old.module.weight.detach().clone()
            if use_state:
                adaptation.retain_best_state(tmp_path)
    restart = dict(through=2, tag="joint-01", optimizer="winner" if use_state else "fresh")
    with pytest.raises(ValueError, match="verified winner"):
        joint.restore_joint(ctx, fresh, 2, updated_objective=True, restart=dict(restart, tag="joint-02"))
    proof = joint.restore_joint(ctx, fresh, 2, updated_objective=True, restart=restart)
    assert proof["restored"] == "joint-01" and proof["through"] == "joint-02"
    assert fresh.rows == rows and torch.equal(expected, fresh.module.weight)
    assert not torch.equal(expected, old.module.weight)
    if use_state:
        assert proof["steps"]["policy"] == {1: 2}
    else:
        assert not fresh.opt.state and proof["steps"] == {}


def test_fork_reuse_respects_initial_heading_and_mask_for_identical_groups():
    import numpy as np
    from keypoint_comparison import forks

    index = N(graph=N(xyz=np.array([[0., 0., 0.], [0., 0., -1.], [1., 0., 0.]], np.float32)),
              column={0: 0, 1: 1, 2: 2})
    g = [Proposal((1,), (0, 1), True), Proposal((2,), (0, 2), True),
         Proposal((), (0,), False), Proposal((1,), (0, 1), True)]
    a = N(node=0, rotation=[0., 0., 0., 1.])
    b = N(node=0, rotation=[0., 1., 0., 0.])
    split, motion, keep = forks(index, [g, g, g], [a, a, b])
    assert not split.any()
    assert keep.tolist() == [[True, True, False, False]]*3
    np.testing.assert_array_equal(motion[0], motion[1])
    np.testing.assert_array_equal(motion[:, 0, 1, 0], [1., 1., -1.])
    assert not motion[:, 2].any() and not motion[:, :, 2].any()

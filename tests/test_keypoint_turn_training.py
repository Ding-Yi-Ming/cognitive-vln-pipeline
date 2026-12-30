from types import SimpleNamespace

import numpy as np
import pytest
import torch
from keypoint_model import KeypointMap
from keypoint_spatial_audit import check_pair
from keypoint_spatial_training import SpatialTraining, branch_loss, pair_capacity, restricted_map, schedule
from train_route_world import t, verified_parent


def test_exclusive_direction_preference_and_absolute_target_gradients():
    logits = torch.tensor([[.3, -.4, .25, .3], [.3, -.4, .25, .3]], requires_grad=True)
    target = torch.tensor([[0, 3], [1, -1]])
    loss, pref = branch_loss(logits, target)
    p = logits.softmax(-1)
    a, b = p[0, 0]+p[0, 3], p[1, 1]
    truth = torch.stack([a, b])
    torch.testing.assert_close(loss, -.5*(truth.log() + (truth/(a+b)).log()))
    assert pref[0] > 0 > pref[1]
    loss.sum().backward()
    assert logits.grad[0, 0] < 0 < logits.grad[1, 0]
    assert logits.grad[1, 1] < 0 < logits.grad[0, 1]
    assert (logits.grad[:, 2] > 0).all()
    with pytest.raises(ValueError):
        branch_loss(logits[:1], target[:1])


def test_spatial_schedule_covers_both_types_once_without_changing_step_count():
    data = [("x", True, list(range(47)), 8), ("x", False, list(range(47, 65)), 7)]
    a = schedule(data, 4, 123)
    assert len(a) == 4 and a == schedule(data, 4, 123) and a != schedule(data, 4, 456)
    assert sorted(x for jobs in a for _, _, pairs in jobs for x in pairs) == list(range(65))
    assert all((x < 47) == objects for jobs in a for _, objects, pairs in jobs for x in pairs)


def test_spatial_capacity_and_packing_keep_tails_without_overloading_early_steps():
    assert [pair_capacity(n) for n in (355, 2553, 8127)] == [80, 46, 14]
    assert pair_capacity(120_001) == 1
    with pytest.raises(ValueError, match="Empty spatial map"):
        pair_capacity(0)
    buckets = [("x", True, list(range(161)), 80), ("y", False, list(range(161, 192)), 14)]
    jobs = schedule(buckets, 4, 91)
    assert sorted(sum(len(p) for _, _, p in step) for step in jobs) == [15, 17, 80, 80]
    assert sorted(k for step in jobs for _, _, p in step for k in p) == list(range(192))
    for step in jobs:
        for s, is_object, pairs in step:
            assert (s == "x") == is_object
            assert all((k < 161) == is_object for k in pairs)
    trainer = SpatialTraining.__new__(SpatialTraining)
    trainer.buckets = buckets
    assert trainer.batches_per_epoch == 2 * sum(map(len, jobs)) == 12


def test_two_map_views_share_labels_and_weight_without_dropping_a_task():
    from collections import Counter

    trainer = SpatialTraining.__new__(SpatialTraining)
    trainer.summary = {"geometry": {"examples": 4}, "objects": {"examples": 2},
                       "all": {"examples": 6}}
    trainer.buckets = [("x", False, [1, 2], 1), ("x", True, [3], 1)]
    net = SimpleNamespace(map_encoder=object(), training=True)
    trainer.maps = SimpleNamespace(model=net.map_encoder)
    trainer.start(2, 117)
    views = [SimpleNamespace(rows=[0, 1], xyz=torch.eye(2)) for _ in range(2)]
    calls = []

    def render(*args):
        return (views, [0, 1], object(), object(), object())

    def record(model, base, full, starts, frozen, sites, via, pairs, objects, turns, checks):
        assert model is net and base is views[int(full)]
        calls.append((pairs[0], objects, full, starts, frozen, sites, via, turns))
        key = ("full_" if full else "") + ("objects" if objects else "geometry")
        trainer.seen[key] += len(starts)
        trainer.totals[key] = torch.zeros(8)

    trainer.batch = render
    trainer.backward_view = record
    for step in (1, 2):
        trainer.backward(net, step, step, True)
    assert trainer.examples_per_epoch == 12 and trainer.average == 6
    assert Counter(x[0] for x in calls) == {1: 2, 2: 2, 3: 2}
    for a, b in zip(calls[::2], calls[1::2], strict=True):
        assert a[:2] == b[:2] and not a[2] and b[2]
        assert a[3:] == b[3:]
    result = trainer.finish()
    assert {k: v["examples"] for k, v in result.items()} == {
        "geometry": 4, "objects": 2, "full_geometry": 4, "full_objects": 2}
    assert trainer.groups == trainer.batches_per_epoch == 6
    trainer.groups -= 1
    with pytest.raises(ValueError, match="Incomplete or duplicated"):
        trainer.finish()
    trainer.groups += 1
    trainer.seen["full_geometry"] -= 2
    with pytest.raises(ValueError, match="full_geometry"):
        trainer.finish()
    views[1].xyz[0, 0] += 1
    with pytest.raises(ValueError, match="position"):
        trainer.backward(net, 1, 0, True)


def test_reduced_inputs_exclude_room_tokens_roles_and_cached_landmark_ids():
    records = (torch.zeros(2, 2), torch.tensor([[1, -1], [1, -1]]), torch.ones(4))
    base = KeypointMap(
        scene="x", ids=["a", "obj", "room", "b"], native=None, local=None,
        xyz=torch.arange(12).view(4, 3), kind=torch.tensor([0, 1, 2, 0]),
        rows=torch.tensor([0, 3]), valid=torch.ones(4, dtype=torch.bool),
        descriptions=torch.ones(4, 4), flags=torch.ones(4, 2), members=torch.ones(4, 1),
        regions=torch.tensor([2]), passages=torch.tensor([[2], [2]]),
        links=torch.tensor([[0, 1, 2], [3, 3, 0]]), link_features=torch.ones(3, 7),
        link_counts=torch.tensor([1, 0, 0, 2]), approach=torch.ones(4, dtype=torch.bool),
        index=SimpleNamespace(_route_observations=records))
    obj = restricted_map(base, True)
    only = restricted_map(base, False)
    assert obj.ids == ["a", "b", "obj"] and only.ids == ["a", "b"]
    assert obj.links.tolist() == [[0, 2], [1, 1]] and only.links.tolist() == [[0], [1]]
    assert obj.index._route_observations[1].tolist() == [[2, -1], [2, -1]]
    assert not (only.index._route_observations[1] >= 0).any()
    for m in (obj, only):
        assert not m.members.numel() and not m.regions.numel() and not m.passages.numel()
        assert not m.descriptions[m.rows].any() and not m.flags.any()
        assert not m.link_features[:, 5].any()
        assert torch.equal(m.xyz[m.rows], base.xyz[base.rows])
    assert base.members.sum() == 4 and base.descriptions.min() == 1
    assert base.index._route_observations is records and base.link_features.min() == 1


def test_audit_rejects_left_right_inversion_wrong_instance_and_ambiguous_names():
    graph = SimpleNamespace(xyz=np.array([[0., 0., 0.], [-4., 0., 0.], [4., 0., 0.]]))
    index = SimpleNamespace(graph=graph, path=lambda a, b:[b], column={0:0, 1:1, 2:2})
    items = [dict(name="chair", xyz=[x, 1, 0], links=[i], id=str(i))
             for i, x in [(1, -4.5), (2, 4.5)]]
    objects = dict(zip(["3", "4"], items))
    names = {"chair": items}
    p = dict(start=0, ends=[1, 2], stops=[[1], [2]], via=[], rotation=[0, 0, 0, 1],
             objects=[3, 4], kind="object_side", texts=["chair on your left", "chair on your right"])
    assert check_pair(index, objects, names, p) is None
    too_close = dict(objects, **{"3": dict(items[0], xyz=[-4., 1, 0])})
    assert check_pair(index, too_close, names, p) == "range"
    assert check_pair(index, objects, names, dict(p, rotation=[0, 1, 0, 0])) == "side"
    assert check_pair(index, objects, names, dict(p, objects=[4, 3])) == "missing_link"
    names["chair"] = items+[dict(items[0], id="5", xyz=[-3., 1, 0])]
    assert check_pair(index, objects, names, p) == "ambiguous"


def test_reuse_of_verified_whole_model_requires_a_winning_arm(tmp_path):
    arm = tmp_path / "B"
    arm.mkdir()
    for name in ["select", "verify", "runner", "fit"]:
        t.write(tmp_path / f"{name}.exit", 0)
    t.write(arm / "verify.exit", 0)
    cfg = dict(mode="rotated-direct-and-diffusion", arm="B")
    checkpoint = str(arm / "joint/best.pt")
    winner = dict(winner="B", checkpoint=checkpoint, preferred_checkpoint=checkpoint,
                  beats_zero_update=True, beats_parent=True)
    t.write(tmp_path / "winner.json", winner)
    assert verified_parent(arm, cfg)
    t.write(tmp_path / "winner.json", dict(winner, preferred_checkpoint="earlier"))
    with pytest.raises(ValueError, match="best verified"):
        verified_parent(arm, cfg)


def test_boundary_update_requires_completed_validation_and_consistent_selection(tmp_path, monkeypatch):
    import train_route_world as w

    out = tmp_path
    parent = tmp_path / "source"
    update = w.update_dir(out, 2)
    update.mkdir(parents=True)
    for folder in ("round-02", "B/joint"):
        (out / folder).mkdir(parents=True)
    for stage in ("training-02", "evaluation-02", "B/r2r-02", "round-02/analysis"):
        t.write(out / (stage + ".exit"), 0)
    state = {"epochs": 2, "stop": True, "best": "joint-01"}
    t.write(out / "analysis-02.json", {"B": {"best": state}})
    t.write(out / "B/joint/selection.json", state)
    (update / "revision.txt").write_text("new\n")
    t.write(update / "ready.json", {"revision": "new", "through": 2, "out": str(out)})
    calls = []
    monkeypatch.setattr(w.os, "execve", lambda *a: calls.append(a))
    w.apply_pending(tmp_path, parent, out, 1)
    assert not calls
    w.apply_pending(tmp_path, parent, out, 2)
    assert calls[0][1][-2:] == ["--after", "2"]
    assert calls[0][2]["PYTHONPATH"].split(w.os.pathsep)[0] == str(update / "code")
    t.write(out / "evaluation-02.exit", 1)
    with pytest.raises(ValueError, match="Bad epoch"):
        w.apply_pending(tmp_path, parent, out, 2)
    t.write(out / "evaluation-02.exit", 0)
    t.write(out / "B/joint/selection.json", dict(state, epochs=3))
    with pytest.raises(ValueError, match="Outdated"):
        w.apply_pending(tmp_path, parent, out, 2)
    assert len(calls) == 1


def test_snapshot_path_advances_only_after_successful_restore(tmp_path, monkeypatch):
    import train_route_world as w

    active = tmp_path / "active-code.path"
    active.write_text("old\n")
    code = w.update_dir(tmp_path, 4) / "code"
    monkeypatch.setattr(w, "__file__", str(code / "train_route_world.py"))
    monkeypatch.setattr(w, "check_boundary", lambda *_: None)
    monkeypatch.setattr(w, "prepare_update", lambda *_: (object(), object()))
    monkeypatch.setattr(w, "train_and_evaluate", lambda *_: active.read_text())

    def fail(*args):
        raise ValueError("bad checkpoint")

    monkeypatch.setattr(w, "resume_update", fail)
    with pytest.raises(ValueError, match="bad checkpoint"):
        w.run(tmp_path, tmp_path, tmp_path, after=4)
    assert active.read_text() == "old\n"
    monkeypatch.setattr(w, "resume_update", lambda *_: None)
    assert w.run(tmp_path, tmp_path, tmp_path, after=4).strip() == str(code)
    assert not active.with_suffix(".tmp").exists()

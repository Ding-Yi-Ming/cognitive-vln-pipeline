from types import SimpleNamespace

import numpy as np
import pytest
import torch
from keypoint_model import KeypointMap
from keypoint_spatial_audit import check_pair
from keypoint_spatial_training import branch_loss, restricted_map, schedule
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

"""Physical route mix, held-out split and independent scorer gradient checks."""
import json
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from keypoint_paths import PointIndex
from keypoint_route_mixtures import overlap, route_sets, valid_walk
from train_route_mixture_critic import check_manifest, make_arms, optimize


@pytest.fixture
def fork():
    xyz = np.array([[0,0,0], [1,0,0], [2,0,0], [3,0,0], [4,0,0],
                    [5,0,0], [6,0,0], [2,0,1], [3,0,1], [3,0,2], [0,0,1],
                    [0,0,2], [0,0,3], [3,1,0]], dtype=np.float32)
    edges = {u:{} for u in range(len(xyz))}
    # Node 13 is very close in space, but unreachable.
    for u, v in [(0,1),(1,2),(2,3),(3,4),(4,5),(5,6),(2,7),(7,8),(8,9),
                 (0,10),(10,11),(11,12)]:
        edges[u][v] = SimpleNamespace(length=1.)
    index = PointIndex(SimpleNamespace(links=edges, xyz=xyz))
    return index, dict(node=0, stops=[3,4], route=[0,1,2,3,4])


def test_legal_shared_stem_and_matched_control(fork):
    index, row = fork
    tags = set()
    for seed in range(32):
        data = route_sets(index, row, [4,0,0], [0,10,11,12], random.Random(seed), 7)
        assert len(data["hits"]) == 5
        for i, ((kind, mixed), (_, control)) in enumerate(zip(data["mixed"], data["random"], strict=True)):
            tags.add(kind)
            for path in (mixed, control):
                assert valid_walk(index, path, 0, 7)
                assert 13 not in path
                assert (path[-1] in row["stops"]) == data["hits"][i]
            if data["hits"][i]:
                assert mixed == control
            if kind == "fork":
                assert overlap(mixed, row["route"]) == 3
            if kind == "early":
                assert mixed == tuple(row["route"][:len(mixed)])
            if kind == "over":
                assert mixed[:len(row["route"])] == tuple(row["route"])
        assert len({p[-1] for _, p in data["mixed"]}) == 5
    assert {"alternate_success","fork","early","over","other_instruction"} <= tags


def test_never_treat_another_success_as_a_negative(fork):
    index, row = fork
    with pytest.raises(ValueError, match="reciprocal"):
        route_sets(index, row, [4,0,0], [0,1,2,3], random.Random(2), 7)
    with pytest.raises(ValueError, match="demonstration"):
        route_sets(index, dict(row, route=[0,4]), [4,0,0], None, random.Random(2), 7)
    assert route_sets(index, dict(row, stops=list(range(13))), [4,0,0],
                      None, random.Random(2), 7) is None


def test_mixture_audit_and_split_required(tmp_path):
    split = dict(train=["A"], calibration=["B"], select=["C"])
    audit = dict(counts=dict(examples=2, mixed=10), mismatches=[])
    (tmp_path/"split.json").write_text(json.dumps(split))
    (tmp_path/"audit.json").write_text(json.dumps(audit))
    (tmp_path/"done.exit").write_text("0")
    assert check_manifest(tmp_path) == (split, 2)
    (tmp_path/"split.json").write_text(json.dumps(dict(split, select=["A"])))
    with pytest.raises(ValueError, match="Overlapping"):
        check_manifest(tmp_path)
    (tmp_path/"audit.json").write_text(json.dumps(dict(audit, mismatches=[1])))
    with pytest.raises(ValueError, match="audit"):
        check_manifest(tmp_path)


def test_optimizers_touch_only_their_own_critic():
    base = nn.Module()
    base.actor = nn.Linear(5, 5)
    base.critic = nn.Linear(5, 5)
    with pytest.raises(ValueError):
        make_arms(base, 1e-4)
    base.eval().requires_grad_(False)
    old = [p.detach().clone() for p in base.parameters()]
    arms = make_arms(base, 1e-4)
    features = (base.actor(torch.randn(3,5)),)
    labels = torch.tensor([[1.,0.,1.,0.,0.]]*3)
    inputs = features, labels, torch.ones_like(labels, dtype=torch.bool)
    loss, proof = optimize(*arms["mixed"], inputs, inputs, True)
    assert proof["max_update"] > 0 and torch.isfinite(loss)
    assert all(p.grad is None and torch.equal(p, v) for p,v in zip(base.parameters(), old, strict=True))
    assert all(torch.equal(a,b) for a,b in zip(base.critic.parameters(),
                                              arms["random"][0].parameters(), strict=True))
    with pytest.raises(ValueError, match="detached"):
        optimize(*arms["mixed"], ((features[0].requires_grad_(),), labels, inputs[2]), None, False)

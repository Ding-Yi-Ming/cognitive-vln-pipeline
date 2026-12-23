"""Train-only alignment and checkpointed map feature contract."""

from dataclasses import dataclass
from types import SimpleNamespace
import pytest
import torch

from cognitive_vln.map_policy.joint_map import (
    DeploymentMaps,
    MapTraining,
    align_memory,
    check_parent,
)


@dataclass
class Memory:
    ids: list
    regions: torch.Tensor
    xyz: torch.Tensor
    local: torch.Tensor
    topology: torch.Tensor
    scene: str = "A"


def test_region_projection_and_deployment_consistency():
    m = Memory(
        ["a", "room", "b"],
        torch.tensor([1]),
        torch.zeros(3, 3),
        torch.zeros(3, 2),
        torch.zeros(1, 2),
    )
    z = SimpleNamespace(
        node_embeddings=torch.ones(3, 2, requires_grad=True),
        region_content=torch.full((1, 2), 2.0, requires_grad=True),
        region_topology=torch.full((1, 2), 3.0, requires_grad=True),
    )
    alignment = {
        k: (torch.eye(2) * i, torch.zeros(2))
        for i, k in enumerate(("local", "region_content", "region_topology"), 1)
    }
    updated = align_memory(m, z, alignment)
    assert updated.local[:, 0].tolist() == [1, 4, 1]
    assert updated.topology[0, 0] == 9
    (updated.local.sum() + updated.topology.sum()).backward()
    assert z.node_embeddings.grad[:, 0].tolist() == [1, 0, 1]
    assert z.region_content.grad[0, 0] == 2 and z.region_topology.grad[0, 0] == 3
    bank = DeploymentMaps({"A": (m.ids, m.regions, updated.local, updated.topology)})
    assert torch.equal(bank(m).local, updated.local)
    with pytest.raises(ValueError):
        bank(Memory(m.ids[::-1], m.regions, m.xyz, m.local, m.topology))


def test_held_out_map_cannot_receive_gradients():
    tuner = object.__new__(MapTraining)
    tuner.allowed = {"A"}
    tuner.valid = {"B"}
    with pytest.raises(ValueError, match="training buildings"):
        tuner.encode(SimpleNamespace(scene="B"))
    with torch.no_grad(), pytest.raises(ValueError, match="training buildings"):
        tuner.encode(SimpleNamespace(scene="test"))


def test_check_alignment_disjointness(monkeypatch):
    current = {"static_source": {"run_id": "new"}, "data": {"memory_root": "new"}}
    monkeypatch.setattr(
        "cognitive_vln.map_policy.joint_map.protocol", lambda c: current
    )
    parent = {"static_source": {"run_id": "old"}, "data": {"memory_root": "old"}}
    align = {"source": "new", "parent": "old", "scenes": ["A"]}
    split = {"train": ["A"], "val_unseen": ["B"], "test": ["C"]}
    check_parent({}, parent, align, split)
    with pytest.raises(ValueError):
        check_parent({}, parent, dict(align, scenes=["A", "B"]), split)
    with pytest.raises(ValueError):
        check_parent({}, dict(parent, seed=4), align, split)

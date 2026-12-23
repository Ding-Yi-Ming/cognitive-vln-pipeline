import numpy as np
import pytest
import torch

from cognitive_vln.static_map.data import EDGE_FIELDS, FIELDS
from cognitive_vln.static_map.passage import connectivity
from cognitive_vln.static_map.scalevln import ScaleTopology, geometry
from scripts.prepare_scalevln_topology import partition


def test_uses_surface_links_not_euclidean_proximity(tmp_path):
    # The two parallel arms are 20 cm apart but can only meet at the far end.
    arm = np.arange(25) * 0.2
    xyz = np.stack(
        [np.r_[arm, arm[::-1]], np.zeros(50), np.repeat([0.0, 0.2], 25)], axis=1
    )
    edges = np.stack([np.arange(49), np.arange(1, 50)], axis=1)
    graph = partition(xyz, edges)
    assert graph["owner"][0] != graph["owner"][-1]
    path = tmp_path / "scene.npz"
    np.savez(path, **graph)
    schema = {"labels": [], "attrs": []}
    for name, width in (("x", len(FIELDS)), ("e", len(EDGE_FIELDS))):
        schema[name] = {"mean": [0.0] * width, "std": [1.0] * width}
    g, index, targets = geometry(path, schema, 8)
    assert not g["inventory_known"].any() and not g["annotated"].any()
    assert not g["text"].any()
    a, b = targets["pairs"]
    assert torch.equal(connectivity(index)[a, b], targets["bucket"] == 0)
    graph["passage"] = graph["passage"][1:]
    np.savez(path, **graph)
    with pytest.raises(ValueError, match="physical crossing"):
        geometry(path, schema, 8)
    with pytest.raises(ValueError, match="connected"):
        partition(xyz, edges[1:])


def test_scalevln_epoch_visits_each_training_scene_once():
    data = object.__new__(ScaleTopology)
    data.scenes = list(range(660))
    groups = data.batches(61, 173)
    assert groups == data.batches(61, 173) and groups != data.batches(61, 174)
    assert sorted(sum(groups, [])) == data.scenes
    assert {len(g) for g in groups} == {10, 11}

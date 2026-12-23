from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
import torch

from cognitive_vln.static_map.common import save
from cognitive_vln.static_map.data import EDGE_FIELDS, FIELDS
from cognitive_vln.static_map.facts import FAMILIES
from cognitive_vln.static_map.hm3dsem import (
    SOURCE,
    SemanticRegions,
    records,
    semantic_graph,
)
from cognitive_vln.static_map.text import CHECKPOINTS
from scripts.prepare_hm3dsem_geometry import RGB, bounds


def schema():
    return {
        "object_labels": ["chair", "bed"],
        "labels": ["bed", "bedroom", "chair"],
        "attrs": [],
        "x": {"mean": [0] * len(FIELDS), "std": [1] * len(FIELDS)},
        "e": {"mean": [0] * len(EDGE_FIELDS), "std": [1] * len(EDGE_FIELDS)},
    }


def test_only_training_and_identified_instances(tmp_path):
    (tmp_path / "metadata.csv").write_text("scene,split\na,train\nb,val\n")
    (tmp_path / "statistics").mkdir()
    with ZipFile(tmp_path / "statistics/HM3DSem-v0.2.zip", "w") as z:
        z.writestr(
            "Per_Scene_Region_Neighborhoods.csv",
            "scene,region,n,count,items\na,0,2,3,bed_2:chair_1:chair_3\na,1,1,1,unknown_4\na,3,1,1,bed_5\nb,0,1,1,chair_1\n",
        )
        z.writestr(
            "Per_Scene_Region_Weighted_Votes.csv",
            "scene,region,votes\na,0, Bedroom\na,1, Unknown room\na,3, Tie: Bedroom & Living room\nb,0, Bedroom\n",
        )
    geometry = {"a": {"boxes": {"1": [1, 2, 3, 4, 5, 6]}}}
    data, boxes = records(tmp_path, {"a"}, schema(), geometry)
    assert data == {"a": [(0, [1, 0, 0], 1), (3, [1], -1)]}
    assert boxes["a"] == [None, [1, 2, 3, 4, 5, 6], None, None]
    with pytest.raises(ValueError, match="training buildings"):
        records(tmp_path, {"a", "b"}, schema(), geometry)


def test_linear_rgb_and_ambiguous_geometry():
    assert (RGB[[0, 65535]] == [0, 255]).all()
    chunks = [
        (np.array([[0, 1, 3], [2, 3, 5], [0, 0, 0], [0, 0, 0]]), np.array([1, 1, 2, 0]))
    ]
    boxes, s = bounds(
        chunks,
        {
            1: (1, "chair", 0),
            2: (2, "bed", 0),
            3: (2, "bed", 1),
            4: (3, "chair", 1),
            5: (0, "wall", 2),
        },
    )
    assert boxes == {1: [1, 4, -2, 2, 2, 2]}
    assert s == {"vertices": 4, "localized": 1, "missing": 1, "ambiguous": 3}


def test_missing_position_and_room_proposal_are_not_input_labels():
    vectors = torch.eye(3)
    boxes = [[0, 0, 0, 1, 1, 1], None, [4, 0, 0, 2, 1, 1]]
    g, idx, c, v, f = semantic_graph([(31, [0, 0, 1], 1)], schema(), vectors, boxes)
    assert c.tolist() == [[2, 1]] and v.tolist() == [1]
    assert not g["valid"][1].any() and not g["annotated"].any()
    assert g["coordinates"][-1].tolist() == [2, 0, 0]
    assert idx["region_passage_index"].numel() == 0
    assert torch.equal(g["text"][-1], vectors[-1])
    assert len(f["questions"]) == 9
    assert set(f["questions"][:, 1].tolist()) == {FAMILIES.index("object_cell")}
    assert set(f["questions"][:, 2].tolist()) == {1}
    alternate = semantic_graph([(31, [0, 0, 1], -1)], schema(), vectors, boxes)[0]
    for key, value in g.items():
        if torch.is_tensor(value):
            assert torch.equal(value, alternate[key])


def test_training_cache_rejects_unmatched_building(tmp_path):
    name, rev = CHECKPOINTS["neobert"]
    p = tmp_path / "cache.pt"
    save(
        p,
        {
            "data": {"other": []},
            "boxes": {"other": []},
            "vectors": torch.eye(3),
            "text": {"checkpoint": name, "revision": rev},
            "source": SOURCE,
            "objects": schema()["object_labels"],
            "labels": schema()["labels"],
        },
    )
    with pytest.raises(ValueError, match="semantic training cache"):
        SemanticRegions(
            p,
            SimpleNamespace(scenes=["train"]),
            SimpleNamespace(split="train", schema=schema(), meta={"dimension": 3}),
        )

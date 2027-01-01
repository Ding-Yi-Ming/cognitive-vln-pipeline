"""ScaleVLN physical links, evidence quality, and exact execution."""

from copy import deepcopy

import numpy as np
import pytest
from check_scale_instructions import mentions, ordered, strong
from export_scale_maps import (
    PROTOCOL,
    auto_items,
    bind,
    observer_level,
    physical,
    verify,
)
from keypoint_paths import PointIndex
from scale_map_candidates import reconstruct, tier
from scale_map_mesh import vertical_barriers

from cognitive_vln.semantic.official_training_map import GroundSurface
from cognitive_vln.semantic.official_walls import WallIndex


def observation():
    return {
        "hard_targets": False,
        "status": "provisional",
        "cameras": [
            {"id": 1, "site": "x", "ground": [0.0, 3.0, 0.0]},
            {"id": 2, "site": "y", "ground": [1.0, 3.0, 0.0]},
        ],
        "objects": [
            {
                "category": "sink",
                "position": [0.0, 3.7, 0.0],
                "reliability": 0.82,
                "evidence": [1, 2],
                "sites": ["x", "y"],
                "room": {"label": "bathroom"},
            }
        ],
    }


def test_no_guessed_room_or_authoritative_detections():
    raw = observation()
    obj, _ = auto_items(raw)["0"]
    assert obj["reference_y"] == 3 and "room" not in obj
    assert strong(obj)
    assert not strong({**obj, "sites": ["x"]})
    raw["hard_targets"] = True
    with pytest.raises(ValueError):
        auto_items(raw)
    with pytest.raises(ValueError):
        observer_level({"evidence": []}, {})


def test_multi_landing_requires_same_level_clear_wall_and_usable_node():
    pytest.importorskip("numba")
    xyz = {
        "left": [-0.7, 3, 0],
        "right": [0.7, 3, 0],
        "blocked": [0, 3, 0.6],
        "below": [0, 0, 0],
        "isolated": [0, 3, 0],
    }
    geo = {
        "nodes": {
            n: {
                "position": x,
                "adjacent": [] if n == "isolated" else ["edge"],
                "entities": [],
                "regions": ["a"],
                "island": 0,
                "floor": None,
            }
            for n, x in xyz.items()
        }
    }
    wall = WallIndex(np.array([[[-1.0, 2.0, 0.3], [1.0, 2.0, 0.3], [0.0, 6.0, 0.3]]]))
    raw = observation()
    entities, proof, lost = bind(geo, auto_items(raw), None, wall, "auto")
    assert not lost
    assert {r["node"] for r in entities["object/0"]["targets"]} == {"left", "right"}
    assert verify(geo, entities, proof, wall)["bindings"] == 2
    raw["cameras"][0]["ground"][1] = 0
    assert bind(geo, auto_items(raw), None, wall, "auto")[2]["object/0"]["reason"] == "no_support"


def test_tall_wall_proxy_excludes_short_obstacles_and_another_level():
    tri = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.1], [0.0, 0.1, 0.0]])
    faces = np.stack(
        [tri + [0.0, 0.2 * i, 0.0] for i in range(10)]
        + [tri + [0.0, 5.0, 0.0], tri + [3.0, 0.0, 0.0]]
    )
    np.testing.assert_array_equal(vertical_barriers(faces), faces[:10])
    assert GroundSurface.from_samples([[0, 2, 0], [0, 3, 0]]).lowest == 2
    with pytest.raises(ValueError):
        GroundSurface.from_samples([[0, np.nan, 0]])


def test_select_preserves_weak_inputs_only_when_requested():
    pytest.importorskip("torch")
    from prepare_scale_inputs import select

    src = {
        "protocol": PROTOCOL,
        "scene": "s",
        "dataset_split": "train",
        "annotations_from_instructions": False,
        "object_label_source": "auto",
        "pseudo_labels": True,
        "inventory_known": False,
        "room_votes": {},
        "wall_truth": False,
        "hard_targets": False,
    }
    data = {
        "source": src,
        "schema_version": 7,
        "settings": {"geometry_mode": "scalevln_navmesh"},
        "semantic": {"entities": {"x": {"confidence": 0.76, "sites": [1, 2]}}},
        "geometry": {"nodes": {"a": {"entities": ["x"]}}},
        "decision_graph": {"object_nodes": ["a"]},
    }
    assert not select(deepcopy(data), "s", "auto")["decision_graph"]["object_nodes"]
    assert select(data, "s", "auto", True)["geometry"]["nodes"]["a"]["entities"] == ["x"]
    for key, val in (
        ("hard_targets", True),
        ("dataset_split", "val"),
        ("room_votes", {"a": "bedroom"}),
    ):
        copy = deepcopy(data)
        copy["source"][key] = val
        with pytest.raises(ValueError):
            select(copy, "s", "auto", True)


def test_path_evidence_order_and_disjoint_tiers():
    assert mentions("Go past the couch and wait by the kitchen sink.") == ["sofa", "sink"]
    near = {"sofa": [0.2, 6.0], "sink": [8.0, 1.0]}
    assert ordered(["sofa", "sink"], [0, 1], near)
    assert not ordered(["sink", "sofa"], [0, 1], near)
    assert not ordered(["missing"], [0, 1], near)
    for bits in range(128):
        assert not (tier(bits, True) and tier(bits, False))
        if not bits & 1:
            assert not (tier(bits, True) or tier(bits, False))
    assert tier(31, False) == "ordered"
    assert tier(5, True) == "weak_endpoint_only"
    assert tier(7, True) == "weak_ordered"
    assert tier(17, False) == "endpoint_only"


def test_detour_requires_intermediate_model_choice():
    xyz = [[0, 0, 0], [1, 0, 0], [1, 0, 1]]
    graph = physical(
        {
            "xyz": xyz,
            "ids": ["a", "b", "c"],
            "edges": [
                [i, j, float(np.linalg.norm(np.subtract(xyz[j], xyz[i]))), [xyz[i], xyz[j]]]
                for i, j in [(0, 1), (1, 2), (0, 2)]
            ],
        },
        {"candidates": {"radius_m": 2.0, "min_move_m": 0.1}},
    )
    idx = PointIndex(graph)
    assert reconstruct(idx, [0, 2]) == [2]
    assert reconstruct(idx, [0, 1, 2]) == [1, 2]


def test_comparison_uses_actual_edges_including_bends():
    from probe_scale_maps import curve

    xyz = {"a": [0, 0, 0], "b": [1, 0, 1], "c": [1, 0, 2]}
    turn = [0, 0, 1]
    pieces = {("a", "b"): [xyz["a"], turn, xyz["b"]], ("b", "c"): [xyz["b"], xyz["c"]]}
    assert curve(["a", "b", "c"], xyz, pieces) == [xyz["a"], turn, xyz["b"], xyz["c"]]
    assert curve(["a"], xyz, pieces) == [xyz["a"]]

"""40cm direct same-label merge with no same-frame or box overlap condition."""
import pytest

from cognitive_vln.pipeline.object_fusion import evidence_policy
from cognitive_vln.pipeline.spatial_dedup import consolidate_spatial_entities, SAM31_SPATIAL_MERGE_M


def entity(category, position, frame, confidence=.8):
    return {"source": "yoloe_rgbd", "kind": "landmark", "category": category,
            "position": position, "confidence": confidence, "views": [frame],
            "evidence_refs": [frame], "anchors": ["node-" + frame],
            "attributes": [{"frame": frame, "values": {
                "category": category, "confidence": confidence, "center_xyz": position,
                "bounds_xyz": None, "depth_supported_pixels": 0, "mask_pixels": 100}}]}


def test_same_label_same_frame_no_bound_overlap_merges_at_40cm():
    rows = {"a": entity("chair", [0., 0., 0.], "f0", .9),
            "b": entity("chair", [.40, 0., 0.], "f0", .7),
            "c": entity("chair", [1., 0., 0.], "f1"),
            "d": entity("table", [.1, 0., 0.], "f0"),
            "e": entity("chair", [0., .41, 0.], "f0"),
            "f": entity("chair", None, "f0")}
    result = consolidate_spatial_entities(rows, evidence_policy({}))
    assert SAM31_SPATIAL_MERGE_M == .40
    assert set(rows) == {"a", "c", "d", "e", "f"}
    assert rows["a"]["position"] == [.20, 0., 0.]
    assert rows["a"]["merged_entity_ids"] == ["a", "b"]
    assert rows["a"]["instance_observations"] == 1
    assert len(rows["a"]["attributes"]) == 2
    assert result["before"] == 6 and result["after"] == 5
    assert result["removed_entities"] == result["merged_clusters"] == 1


def test_transitive_nearby_clusters_keep_all_evidence_and_are_order_independent():
    original = {"a": entity("curtain", [0., 0., 0.], "f0"),
                "b": entity("curtain", [.39, 0., 0.], "f1"),
                "c": entity("curtain", [.78, 0., 0.], "f2")}
    copies = dict(reversed(list(original.items())))
    from copy import deepcopy
    for rows in [deepcopy(original), deepcopy(copies)]:
        result = consolidate_spatial_entities(rows, evidence_policy({}))
        assert set(rows) == {"a"}
        assert result["removed_entities"] == 2
        assert rows["a"]["evidence_refs"] == ["f0", "f1", "f2"]
        assert rows["a"]["position"] == [.39, 0., 0.]


def test_radius_override_and_invalid_values():
    rows = {"a": entity("chair", [0., 0., 0.], "f0"), "b": entity("chair", [.39, 0., 0.], "f1")}
    assert consolidate_spatial_entities(rows, evidence_policy({}), .30)["removed_entities"] == 0
    for invalid in [0., -1., float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            consolidate_spatial_entities(rows, evidence_policy({}), invalid)

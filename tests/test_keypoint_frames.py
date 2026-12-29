"""Small invariant checks for the offline geometry probes."""

import numpy as np
import pytest
from keypoint_frame_probe import amplify, face_then_walk, four_views, pick
from keypoint_landmark_frames import (
    evidence,
    instances,
    measure,
    mentions,
    rank,
    vocabulary,
    vocabulary_regex,
)
from keypoint_turn_frame import transform
from scipy.spatial.transform import Rotation


def test_flip_maps_ego_words_to_physical_targets():
    rows = [
        {
            "kind": "test",
            "id": f"s:0:test:{yaw}:{word}",
            "mass": float(yaw == word),
            "opposite": float(yaw != word),
        }
        for yaw in (0, 1)
        for word in (0, 1)
    ]
    assert four_views(rows, "test") == {"sites": 1, "fixed_place": 1, "all_correct": 0}
    with pytest.raises(ValueError):
        four_views(rows[:-1], "test")
    for r in rows:
        r.update(mass=1.0, opposite=0.0)
    assert four_views(rows, "test") == {"sites": 1, "fixed_place": 0, "all_correct": 1}


def test_normalization_counts_two_original_prompts_per_forward_condition():
    rows = [
        {
            "id": f"s:0:lr:{i}:{j}",
            "kind": "lr",
            "available": True,
            "hit": False,
            "side": False,
        }
        for i in range(2)
        for j in range(2)
    ]
    rows.extend(
        {
            "id": f"s:0:fb:{i}:0",
            "kind": "fb",
            "available": True,
            "hit": i == 1,
            "side": True,
        }
        for i in range(2)
    )
    result = face_then_walk(rows, "lr", "fb")
    assert result["original"]["n"] == 4
    assert result["rotated"]["n"] == 2 and result["rotated"]["hit"] == 1


def test_turn_exaggeration_preserves_support_and_coverage_ties():
    p = np.array([[0.75, 0.25, 0.0]])
    assert np.allclose(amplify(p, p), p)
    assert np.allclose(amplify(p, np.array([[0.5, 0.5, 0.0]])), [[0.9, 0.1, 0.0]])
    assert pick(p, np.ones((3, 3))).item() == 0
    with pytest.raises(ValueError):
        amplify(p, np.array([[0.5, 0.0, 0.5]]))


@pytest.mark.parametrize("yaw", [0, 90, 137, 180, 270])
def test_signed_turn_respects_current_pose(yaw):
    q = Rotation.from_euler("y", yaw, degrees=True)
    for word, sign in [("left", -1), ("right", 1)]:
        text = f"Turn to your {word} and enter the kitchen."
        assert transform(text, q.as_quat(), "original")[0] == text
        for mode, axis in (
            ("turn", [sign, 0, 0]),
            ("inverse", [-sign, 0, 0]),
            ("omit", [0, 0, -1]),
        ):
            rest, pose = transform(text, q.as_quat(), mode)
            assert rest == "Enter the kitchen."
            assert np.allclose(
                Rotation.from_quat(pose).apply([0, 0, -1]), q.apply(axis)
            )
    for text in (
        "Walk first, turn left.",
        "Turn left at the bed.",
        "Turn left.",
        "Turn right away.",
        "Turn slightly left and walk.",
    ):
        assert transform(text, q.as_quat(), "turn") is None


@pytest.mark.parametrize("yaw", [0, 90, 213])
def test_right_after_bend_not_right_in_initial_frame(yaw):
    q = Rotation.from_euler("y", yaw, degrees=True)
    initial = q.apply([0, 0, -1])[[0, 2]]
    walk = q.apply([[0, 0, 0], [0, 0, -4], [-4, 0, -4]])
    obj = [("a", q.apply([-2, 0, -5])), ("b", q.apply([-2, 6, -4]))]
    r = measure(walk, initial, obj)
    assert r["n"] == 1 and r["instance"] == "a"
    assert r["start"] < 0
    assert r["tangent"] == pytest.approx(1.0)
    assert r["pooled"] == pytest.approx(r["tangent"])
    assert measure([walk[0]], initial, obj) is None
    assert measure(walk, initial, obj[1:]) is None


def test_word_order_disambiguates_two_instances_without_seeing_direction():
    walk = [[0, 0, 0], [0, 0, -10]]
    objs = [("a", [1, 0, -2]), ("b", [-0.8, 0, -8])]
    before = measure(walk, [0, -1], objs, 0.2)
    after = measure(walk, [0, -1], objs, 0.8)
    assert before["instance"] == after["instance"] == "b"
    assert before["ordered"] > 0 > after["ordered"]
    assert before["backward"] == after["ordered"]


def test_phrase_extraction_distinguishes_egocentric_from_object_relative():
    scene = {
        "a": [1, [1, 0, -2], "Name: sofa.\nCategory: sofa."],
        "b": [2, [1, 0, -2], "Name: room.\nCategory: room."],
    }
    vocab = vocabulary({"scene": scene})
    pattern = vocabulary_regex(vocab)
    text = "Turn right. Keep the couch on your left. Go to the right of the sofa."
    results = list(mentions(text, pattern, vocab, instances(scene)))
    assert len(results) == 1
    assert results[0][:3] == ("couch on your left", -1, [("a", [1, 0, -2])])


def test_no_override_from_missing_or_tied_evidence():
    routes = [[[0, 0, 0], [0, 0, -4]], [[0, 0, -4], [0, 0, 0]], None]
    _, votes = rank(routes, [0, -1], [], 1)
    assert set(votes.values()) == {1}
    score, pick_ = rank(routes, [0, -1], [("x", 1, [("a", [1, 0, -2])], 0.5)], 1)
    assert score["tangent"] == [1, -1, None] and pick_["tangent"] == 0
    data = [
        {
            "ranks": {"old": (score, pick_)},
            "selected": 1,
            "correct": [True, False, False],
        }
    ]
    row = evidence(data, "old")
    assert row["mixed"] == 1 and row["pairs"]["tangent"] == 1.0
    assert row["changes"]["tangent"] == [1, 0]

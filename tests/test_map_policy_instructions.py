from copy import deepcopy
import pickle
from types import SimpleNamespace

import pytest
import torch

from cognitive_vln.map_policy import dataset
from cognitive_vln.map_policy.ce_data import check_pairing
from cognitive_vln.map_policy.config import write
from cognitive_vln.map_policy.instruction_quality import review_training
from cognitive_vln.map_policy.language import verify_features


def annotations():
    eps = [
        dict(
            episode_id=i,
            trajectory_id=4,
            scene_id="house.glb",
            start_position=[0, 0, 0],
            start_rotation=[0, 0, 0, 1],
            reference_path=[[0, 0, 0], [0, 0, -1]],
            goals=[dict(position=[0, 0, -1])],
            instruction=dict(instruction_text=t),
        )
        for i, t in enumerate(["Walk forward.", "Go ahead."])
    ]
    gt = {
        str(i): dict(actions=[1, 0], locations=[[0, 0, 0], [0, 0, -0.8]])
        for i in range(2)
    }
    return eps, gt


def test_pair_by_split_and_episode_id():
    eps, gt = annotations()
    other = deepcopy(eps[::-1])
    other[0]["instruction"]["instruction_tokens"] = [7, 1]
    check_pairing(eps, other, gt, "train")
    other[0]["instruction"]["instruction_text"] = "Go back."
    with pytest.raises(ValueError, match="train/1"):
        check_pairing(eps, other, gt, "train")
    with pytest.raises(ValueError, match="episode IDs"):
        check_pairing(eps, [eps[0], eps[0]], gt, "train")


def test_corrupt_demonstrations_fail_even_when_text_matches():
    eps, gt = annotations()
    gt["0"]["actions"] = [2, 1, 0]
    with pytest.raises(ValueError, match="Paraphrases"):
        check_pairing(eps, eps, gt, "train")
    gt["0"]["locations"][-1] = [1, 1, 1]
    with pytest.raises(ValueError, match="endpoints"):
        check_pairing(eps, eps, gt, "train")


def test_swapping_vectors_with_matching_text_is_detected():
    x, y = torch.eye(2).chunk(2)
    expected = {"a": ("left", x), "b": ("right", y)}
    verify_features(expected, deepcopy(expected), "fixture")
    with pytest.raises(ValueError, match="feature mismatch"):
        verify_features(expected, {"a": ("left", y), "b": ("right", x)}, "fixture")


def route(texts, path):
    return {
        "room": [
            dict(
                id=str(i),
                trajectory=61,
                start=path[0],
                goal=path[-1],
                rotation=[0, 0, 0, 1],
                anchors=path,
                locations=path,
                text=t,
            )
            for i, t in enumerate(texts)
        ]
    }


def test_relative_turn_requires_route_motion_and_peer_support():
    texts = ["Turn left and walk outside.", "Turn right and go out.", "Walk outside."]
    path = [[0, 0, 0], [1, 0, 0], [2, 0, 0]]
    assert set(review_training(route(texts, path))) == {"0"}
    assert not review_training(route(texts, [[0, 0, 0], [0, 0, -1], [1, 0, -1]]))
    assert not review_training(route([texts[0], "Leave the room.", texts[2]], path))
    assert not review_training(route(["Turn left at the lamp.", *texts[1:]], path))
    texts = ["Turn around and walk outside.", "Walk forward.", "Exit."]
    assert set(review_training(route(texts, [[0, 0, 0], [0, 0, -1]]))) == {"0"}


def test_a_later_climb_does_not_disprove_a_real_descent():
    texts = ["Descend the stairs.", "Go upstairs.", "Walk up the steps."]
    assert set(review_training(route(texts, [[0, 0, 0], [0, 1.2, -1]]))) == {"0"}
    assert not review_training(route(texts, [[0, 0, 0], [0, -0.5, -1], [0, 1.2, -2]]))


@pytest.mark.parametrize("split", ["train", "val_unseen", "val_seen"])
def test_review_applies_only_to_training_segments(tmp_path, monkeypatch, split):
    # Split-local IDs overlap. A held training instruction must never censor evaluation.
    out = tmp_path / "data"
    (out / "outcomes").mkdir(parents=True)
    write(out / "ready.json", {})
    write(out / "train-instruction-review.json", {"0": {"scene": "room"}})
    write(out / "outcomes/room.json", {"0": [], "1": []})
    monkeypatch.setattr(dataset, "protocol", lambda c: {})
    monkeypatch.setattr(dataset, "command_ids", lambda c, text: torch.tensor([1]))
    monkeypatch.setattr(
        dataset, "load", lambda p: {k: (k, torch.ones(1, 2)) for k in ("0", "1")}
    )
    monkeypatch.setattr(
        dataset,
        "MemoryAdapter",
        lambda *a: SimpleNamespace(d={"node_ids": ["n"]}, tensors=lambda device: None),
    )
    trace = dict(
        invalid=None,
        events=[1],
        samples=[dict(t=0, rows=[0], candidate_ids=["n"], label=dict(terminal=True))],
    )
    (out / f"{split}-room.pkl").write_bytes(
        pickle.dumps([(k, k, trace) for k in ("0", "1")])
    )
    data = dataset.Dataset(
        dict(run=tmp_path, training=dict(segment_steps=1)), split, "cpu"
    )
    assert data.aligned == data.episodes == 2
    assert [s.eid for s in data.segments["room"]] == (
        ["1"] if split == "train" else ["0", "1"]
    )

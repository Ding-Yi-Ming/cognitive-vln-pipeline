import gzip
import json

import numpy as np
import pytest

from collect_rxr_training_poses import guide_roster, intervals, listeners


def test_observed_revisit_is_not_collapsed_or_retimed():
    times = np.arange(5) * .25
    panos = np.array(list("aabba"))
    assert intervals(times, panos, list("aba")) == [[0, .25], [.5, .75], [1., 1.]]
    with pytest.raises(ValueError):
        intervals(times, panos, list("ab"))
    for invalid in (times[::-1], times[:-1], times * np.nan):
        with pytest.raises(ValueError):
            intervals(invalid, panos, list("aba"))


def test_no_guide_outside_approved_english_train(tmp_path):
    labels = tmp_path / "labels"
    labels.mkdir()
    (labels / "s.json").write_text(json.dumps({
        "rxr/7": dict(trajectory="8", text="go", source="rxr")}))
    train, raw = tmp_path / "train.gz", tmp_path / "guides.gz"
    ins = dict(instruction_id=40, language="en-US", instruction_text="go")
    episode = dict(episode_id=7, instruction=ins, scene_id="s.glb",
                   trajectory_id=8, info=dict(role="guide"))
    with gzip.open(train, "wt") as f:
        json.dump(dict(episodes=[episode]), f)
    ann = dict(instruction_id=40, language="en-US", split="train", instruction="go",
               scan="s", path_id=8, path=list("abc"), timed_instruction=[{}])
    for diff in ({}, {"scan": "t"}, {"split": "val_seen"}, {"instruction": "go left"},
                 {"language": "hi-IN"}, {"instruction_id": 99}):
        with gzip.open(raw, "wt") as f:
            json.dump(dict(ann, **diff), f)
        if not diff:
            assert guide_roster(labels, train, raw) == [(40, "rxr/7", "s", list("abc"))]
        else:
            with pytest.raises(ValueError):
                guide_roster(labels, train, raw)


def test_use_listeners_playing_the_right_recording(tmp_path):
    feed = tmp_path / "train.gz"
    rows = [(i, "rxr/" + str(i), "room", list("abcd")) for i in (1, 2, 3)]
    with gzip.open(feed, "wt") as f:
        for i, path in enumerate(("abcd", "abyd", "abcd", "bcda")):
            print(json.dumps(dict(instruction_id=i, demonstration_id=20+i, path=list(path),
                                  metrics=dict(sdtw=.6 if i == 2 else 1.))), file=f)
    assert listeners(rows, feed) == {1: (21, list("abyd"))}

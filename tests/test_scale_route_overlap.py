"""Direct category evidence is a diagnostic, never a target generator."""
import json
from zipfile import ZipFile

import pytest

from scale_auto_labels import input_attributes
from scale_route_overlap import TRAIN, Overlap, mentions, observations, run


def test_object_mentions_do_not_invent_implicit_goals():
    assert mentions("Step by the TV stand into the bedroom.") == []
    assert mentions("Pass an armchair and the kitchen sink, past the couch.") == [
        "chair", "sink", "sofa"]
    assert mentions("Between the door and the dining table by the door") == ["door", "table", "door"]


def test_category_evidence_vs_random_endpoint():
    a, b = ({"bed", "sink"}, {"bed"}), ({"sink"}, set())
    c = Overlap()
    c.add(["bed", "sink"], [None, a, b], 0)
    c.add(["sink", "bed"], [a, b, None], 0)
    c.add(["bed"], [a], 0)
    c.add(["sink", "bed"], [b, a, b], 0)
    c.add(["sink", "bed"], [a], 0)
    c.add([], [b], 0)
    result = c.summary()
    assert result["routes"] == 6 and result["end_with_mention"] == 4
    assert result["last_at_end"] == 3 and result["permuted_hits"] == 2.5
    assert all(result[k] == 1 for k in ("forward", "reverse", "both", "same_site"))
    d = Overlap()
    d.add(["sink"], [a, b], 1)
    assert d.summary()["overlap"] == d.summary()["last_at_end"] == 0


def row(key, x):
    return dict(image_id=key, included=True, pose=[0, 0, 0, x, 0, 0, 0, -3, 0, 0, 0, 2])


def test_only_exact_scene_positions_count():
    scene = dict(cameras=[dict(site=1, ground=[1, 2, 3])],
                 objects=[dict(category="bed", reliability=.8, sites=[1])])
    data = observations(scene, [row("00", 1), row("01", 1.001)])
    assert data == {"00": ({"bed"}, {"bed"}), "01": None}
    with pytest.raises(ValueError, match="site"):
        observations(scene, [row("01", 1.001)])


def test_offline_audit_respects_replay_and_scene_membership(tmp_path):
    def write(path, data):
        (tmp_path/path).write_text(json.dumps(data))

    archive = tmp_path/"data.zip"
    sample = dict(scan="B", path=["1", "2"], instructions=["Stop at a sink"])
    with ZipFile(archive, "w") as z:
        z.writestr(TRAIN, json.dumps([sample, dict(sample, scan="A"), sample]))
        z.writestr("r2r_preprocess_data/connectivity/B_connectivity.json",
                   json.dumps([row("1", 0), row("2", 1)]))
    write("settings.json", dict(scenes=["B"], inputs={"archive": input_attributes(archive)}, revision="1"))
    write("audit.json", dict(geometry=dict(counts=dict(outside_box=0), scenes=1),
                             per_scene={"B": dict(counts=dict(landmarks=1))}))
    write("result.json", dict(archive_entry=TRAIN, codes=["usable_geometry", "blocked"],
                              scenes={"A": dict(usable_geometry=1), "B": dict(usable_geometry=1, blocked=1)}))
    (tmp_path/"provisional").mkdir()
    write("provisional/B.json", dict(scene="B", source=dict(sha="1"), status="provisional", hard_targets=False,
                                    cameras=[dict(site=0, ground=[1, 2, 3])],
                                    objects=[dict(sites=[0], category="sink", reliability=.5)]))
    codes = tmp_path/"physical.bin"
    codes.write_bytes(bytes([0, 0, 1]))
    run(tmp_path, tmp_path, tmp_path, archive, tmp_path)
    result = json.loads((tmp_path/"overlap.json").read_text())
    assert result["all"]["total"]["routes"] == result["all"]["total"]["last_at_end"] == 1
    assert result["high"]["total"]["last_at_end"] == 0
    assert result["all"]["by_category"]["sink"]["observed"] == 1
    codes.write_bytes(bytes([0, 1, 0]))
    with pytest.raises(ValueError, match="physical replay"):
        run(tmp_path, tmp_path, tmp_path, archive, tmp_path)

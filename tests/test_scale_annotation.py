"""Checks for geometry, data separation and provisional labels."""
import json

import numpy as np
import pytest

import scale_annotation_census as census
from scale_auto_labels import input_attributes, unlabelled, verify_sample
from scale_landmark_confidence import fit, predict
from scale_landmark_observations import localize
from scale_mask_audit import assess
from scale_provisional_objects import clusters, learn_room_votes
from scale_route_census import CODES, classify
from scale_view_sample import check_texture, viewpoints


def test_mesh_validation_reads_only_glb_header_and_checks_building(tmp_path, monkeypatch):
    key = "00012-abc"
    path = tmp_path/key/"abc.basis.glb"
    path.parent.mkdir()
    header = b"glTF" + (2).to_bytes(4, "little") + (20).to_bytes(4, "little")
    path.write_bytes(header + bytes(8))
    monkeypatch.setattr(type(path), "read_bytes", lambda *_: pytest.fail("full file"))
    check_texture(path, key, 20)
    with pytest.raises(ValueError):
        check_texture(path, "00342-abc", 20)
    with pytest.raises(ValueError):
        check_texture(path, key, 21)
    path.write_bytes(bytes(20))
    with pytest.raises(ValueError, match="header"):
        check_texture(path, key, 20)


def test_resume_uses_input_attributes_and_provisional_source(tmp_path):
    weight = tmp_path/"model.pt"
    weight.write_bytes(b"abc")
    old = input_attributes(weight)
    assert old == dict(path=str(weight.resolve()), bytes=3, mtime_ns=weight.stat().st_mtime_ns)
    weight.write_bytes(b"abcd")
    assert input_attributes(weight) != old
    record = dict(path="train/00012-abc/abc.basis.glb", size=20)
    src = dict(k="00012-abc", file=record["path"], sha="revision")
    sample = dict(scene=src["k"], source=src, bytes=20, hard_targets=False, cameras=[1])
    verify_sample(sample, src["k"], record, "revision")
    for change in (dict(bytes=22), dict(hard_targets=True), dict(cameras=[]),
                   dict(source=dict(src, sha="other")), dict(source=dict(src, file="elsewhere"))):
        with pytest.raises(ValueError, match="output mismatch"):
            verify_sample(dict(sample, **change), src["k"], record, "revision")


def test_release_links_are_directed_and_are_not_physical_edges():
    rows = [dict(image_id="b", included=True, unobstructed=[False, True]),
            dict(image_id="a", included=True, unobstructed=[False, False])]
    edges = census.adjacency(rows)
    entry = dict(path=["b", "a"], heading=0, instructions=["Go ahead."])
    assert census.check(entry, edges) == "linked"
    assert census.check(dict(entry, path=["a", "b"]), edges) == "missing_edge"
    index = {"a":1, "b":0}
    assert CODES[classify(entry["path"], (index, {}, set()), 10)] == "blocked_edge"
    assert CODES[classify(entry["path"], (index, {(0,1):4}, {(0,1)}), 10)] == "within_goal"
    assert CODES[classify(entry["path"], (index, {(0,1):4}, set()), 3)] == "over_budget"
    assert CODES[classify(entry["path"], (index, {(0,1):4}, set()), 4)] == "usable_geometry"
    assert CODES[classify(entry["path"], ({"b":0}, {}, set()), 4)] == "unattached"


def test_sampler_ignores_repeated_views_and_uses_correct_vertical_axis():
    rows = [dict(pose=[0,0,0,1,0,0,0,y,0,0,0,3],included=True) for y in (2,2,4)]
    points = viewpoints(rows, 5)
    assert set(map(tuple,points)) == {(1,3,-4),(1,3,-2)}
    assert np.array_equal(viewpoints(rows, 1),viewpoints(rows[::-1], 1))


def test_depth_anchor_is_on_surface_and_requires_valid_depth():
    cam = dict(cx=5.,cy=5.,fx=5.5,fy=5.5,rotation_xyzw=[0.,0.,0.,1.],position=[2.,1.,3.])
    region = np.ones((11,11), bool)
    assert localize(region, np.zeros((11,11)), cam) is None
    assert localize(region, np.ones((11,11)), cam)["position"] == [2.,1.,2.]


def test_same_camera_orientation_does_not_add_a_new_observer():
    rows = [dict(position=[0,0,z], name="chair", score=.8, view=view, site=i)
            for z,view,i in [(0,"a",1), (.1,"b",1), (.2,"c",2), (2,"d",3)]]
    a,b = clusters(rows)
    assert a["sites"] == [1,2] and b["sites"] == [3]
    assert len(a["evidence"]) == 3


def test_mask_label_alone_cannot_certify_an_incorrect_world_position():
    image = np.ones((5,5),np.uint16)
    row = dict(category="sofa", evidence=["v"], sites=[1], score=.8, mask="q", position=[0,0,0],
               room=dict(name="living room", margin=.5))
    ref = (image>0,image,{"1":["couch",0]},{"1":[0,0,0,1,1,1]},{"0":"living room"})
    ok = assess(row, *ref)
    assert ok["placed"] and ok["room_hit"]
    bad = assess(dict(row, position=[3,0,0]), *ref)
    assert bad["matched"] and not bad["placed"] and not bad["room_assessed"]
    wrong = assess(dict(row, category="bed"), *ref)
    assert not wrong["matched"] and not wrong["room_hit"]


def test_room_training_omits_held_out_buildings_and_batch_rejects_overlap(tmp_path):
    for k in ("00001-a", "00002-b"):
        (tmp_path/k).mkdir()
        (tmp_path/k/"map.json").write_text(json.dumps(
            dict(scene=k, labels={"1":["bed",1]}, rooms={"1":"bedroom"})))
    model = learn_room_votes(tmp_path, {"00002-b"})
    assert model["buildings"] == ["00001-a"]
    geo = {"a":dict(semantics=True), "b":dict(semantics=False)}
    counts = {k:dict(usable_geometry=2) for k in geo}
    assert unlabelled(geo, counts, set(geo)) == ["b"]
    with pytest.raises(ValueError):
        unlabelled(geo, counts, {"a"})


def test_calibration_has_no_training_or_label_argument_at_inference():
    model = fit([[0],[0],[1],[1]], [False,False,True,True])
    lo,hi = predict([[0],[1]],model)
    assert 0 < lo < .5 < hi < 1
    with pytest.raises(ValueError):
        fit([[1],[1]], [True,True])

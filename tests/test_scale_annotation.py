"""Checks for geometry, data separation and provisional labels."""
import json

import numpy as np
import pytest

import scale_annotation_census as census
from scale_auto_labels import input_attributes, unlabelled, verify_sample
from scale_landmark_confidence import fit, predict
from scale_landmark_observations import localize
from scale_mask_audit import assess
from scale_provisional_audit import inspect_scene, labelled_audit, run as audit_export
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


def test_export_reprojects_first_view_and_distinguishes_sites():
    cam = dict(id="a", site=0, ground=[0, 0, 0], position=[0, 1.25, 0],
               cx=5., cy=5., fx=5.5, fy=5.5, rotation_xyzw=[0., 2**-.5, 0., 2**-.5])
    obj = dict(evidence=["a", "b"], sites=[0], category="chair", reliability=.8,
               position=[-2., 1.25, 0.], box=[4., 4., 6., 6.])
    sample = dict(scene="s", source=dict(k="s", sha="revision"), status="provisional",
                  hard_targets=False, cameras=[cam, dict(cam, id="b", rotation_xyzw=[0., 0., 0., 1.])],
                  objects=[obj])
    result = inspect_scene(sample, "s", "revision")
    assert result["counts"] == dict(frames=2, landmarks=1, high=1, high_multi=0, outside_box=0)
    obj["box"] = [0., 0., 1., 1.]
    assert inspect_scene(sample, "s", "revision")["counts"]["outside_box"] == 1
    for change, error in [(dict(position=[2., 1.25, 0.]), "depth"),
                          (dict(position=[-2., 1.25, .1]), "pixel"),
                          (dict(sites=[0, 1]), "evidence")]:
        with pytest.raises(ValueError, match=error):
            inspect_scene(dict(sample, objects=[dict(obj, **change)]), "s", "revision")
    with pytest.raises(ValueError, match="provisional"):
        inspect_scene(dict(sample, hard_targets=True), "s", "revision")


def test_export_audit_replays_active_room_weights_and_forbids_overlap(tmp_path):
    rooms = dict(buildings=["other"], priors={"living": .4, "bedroom": .6},
                 likelihood={"chair": {"living": 2., "bedroom": 0.}})
    predictions = {"held": {"one": .8, "two": .79, "three": .99}}
    calibration = dict(training=["separate"])
    objects = [dict(category="chair", mask=m, evidence=["v"], score=.9, position=[0., 1., 0.])
               for m in predictions["held"]]
    rows = [dict(scene="held", mask=m, image="v", category="chair", room="living",
                 placed=m != "three", vote="bedroom") for m in predictions["held"]]
    (tmp_path/"hypotheses").mkdir()
    (tmp_path/"hypotheses/held.json").write_text(json.dumps(dict(scene="held", objects=objects)))
    (tmp_path/"mask-rows.json").write_text(json.dumps(rows))
    assert labelled_audit(tmp_path, predictions, calibration, rooms)["counts"] == dict(
        high=2, placed=1, room_known=1, room_correct=1)
    with pytest.raises(ValueError, match="overlap"):
        labelled_audit(tmp_path, predictions, dict(training=["held"]), rooms)
    with pytest.raises(ValueError, match="overlap"):
        labelled_audit(tmp_path, predictions, calibration, dict(rooms, buildings=["held"]))
    with pytest.raises(ValueError, match="match saved masks"):
        labelled_audit(tmp_path, {"held": {"one": .9}}, calibration, rooms)


def test_completed_export_checks_progress_and_training_split(tmp_path):
    def write(name, data):
        path = tmp_path/name
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(data))
        return path

    official = tmp_path/"metadata.csv"
    official.write_text("scene,split\nheld,train\nnew,train\nother,train\nreserved,val\n")
    inputs = dict(official=input_attributes(official),
                  calibration=input_attributes(write("fit", dict(training=["other"]))),
                  rooms=input_attributes(write("rooms", dict(buildings=["other"]))))
    write("settings.json", dict(inputs=inputs, scenes=["new"], revision="r"))
    geometry = write("geo", {k: dict(semantics=k != "new") for k in ["new", "held", "other"]})
    physical = write("routes", dict(scenes={k: dict(usable_geometry=2) for k in ["new", "held", "other"]}))
    cam = dict(id="a", position=[0, 1.25, 0], ground=[0, 0, 0], rotation_xyzw=[0, 0, 0, 1], fx=1, fy=1)
    write("provisional/new.json", dict(scene="new", source=dict(k="new", sha="r"),
                                       status="provisional", hard_targets=False, cameras=[cam], objects=[]))
    prediction = write("pred", {"held": {"one": .5}})
    write("hypotheses/held.json", dict(scene="held", objects=[dict(category="lamp", mask="one", evidence=["a"])]))
    write("mask-rows.json", [dict(scene="held", mask="one", category="lamp", image="a")])
    args = (tmp_path, geometry, physical, tmp_path, prediction, tmp_path)
    write("progress.json", dict(failed={}, totals=dict(scenes=1, frames=1)))
    audit_export(*args)
    assert json.loads((tmp_path/"audit.json").read_text())["geometry"]["no_high"] == 1
    write("progress.json", dict(failed={}, totals=dict(scenes=1, frames=2)))
    with pytest.raises(ValueError, match="different counts"):
        audit_export(*args)
    write("pred", {"reserved": {"one": .9}})
    with pytest.raises(ValueError, match="separate labelled"):
        audit_export(*args)

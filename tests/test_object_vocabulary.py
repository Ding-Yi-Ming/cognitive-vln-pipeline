"""Regression coverage for the offline YOLOE migration and semantic admission."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch
import json

import pytest

from cognitive_vln import cli
from cognitive_vln.io import read_json
from cognitive_vln.model_worker import Detector
from cognitive_vln.v2.object_vocabulary import (
    BASE_OBJECTS, ALIASES, HAZARD_CLASSES, OBJECT_PROTOCOL, detector_request, filter_detections,
    object_category, prompt_vocabulary,
)
from cognitive_vln.v3.map import build_automatic_evidence, build_geometry_evidence
from cognitive_vln.v2.semantic import bind
from cognitive_vln.v3.review import validate_detector_owned_objects, validate_review
from cognitive_vln.v2.teacher_mapping import MAPPING_PROMPT, REVIEW_PROMPT, SEMANTIC_MAP_ANNOTATION_GUIDE
from test_annotation_pipeline import fixture


@pytest.mark.parametrize("category", [
    "home interior", "kitchen floor", "glass floor", "wall", "glass partition",
    "wooden door", "staircase", "red carpet", "wooden wall paint", "bedroom",
    "floor material", "wall color", "door frame", "living room furniture",
    "dark door frame", "bedside floor strip", "tiled threshold", "bedside aisle",
])
def test_non_objects_are_not_landmarks(category):
    assert object_category(category) is None


@pytest.mark.parametrize("category", [
    "clock", "lamp", "fan",
    "facial tissue holder", "plant", "pool table", "picture", "unusual sculpture",
])
def test_independent_object_noun_phrases_preserved(category):
    assert object_category(category) == category


@pytest.mark.parametrize(("label", "expected"), [
    ("blue armchair", "armchair"), ("white dining chairs", "dining chair"),
    ("curved sofa", "sofa"), ("dark wardrobe", "wardrobe"),
    ("glass cup", "cup"), ("kitchen cabinet", "cabinet"),
    ("window curtains", "curtain"), ("glass dining table", "dining table"),
    ("bathroom cabinets", "cabinet"), ("kitchen cabinets", "cabinet"), ("bedside cabinet", "cabinet"),
    ("mailbox", "mailbox"), ("mailboxes", "mailbox"), ("guitar case", "box"),
    ("storage containers", "box"), ("box of tissues", "facial tissue holder"),
    ("floor lamp", "floor lamp"), ("wall clock", "wall clock"), ("ceiling fan", "fan"),
    ("potted plant", "potted plant"), ("picture frame", "picture frame"), ("light switches", "light switch"),
    ("pews", "bench"), ("mat", "mat"), ("cacti", "plant"),
])
def test_distinguishing_attributes_do_not_create_detector_categories(label, expected):
    assert object_category(label) == expected


def test_scene_vocabulary_uses_only_bound_observed_cues():
    frames = {"f1": {"views": {"front": {}}}, "f2": {"views": {"front": {}}}}
    traces = [{"instruction": "Find a saxophone", "decisions": [{
        "frame": "f1", "choice": {"room_features": ["kitchen floor", "vase"],
        "cues": {"front": ["couch", "tissue box", "wall"], "left": ["violin"]},
        "survey_cues": {"view1": ["guitar"], "view2": ["drum"]}},
        "route_survey": {"frames": {"view1": "f2", "view2": "missing"}},
    }]}]
    classes = prompt_vocabulary({"detector_classes": ["sofa", "chair", "wall"],
                                 "detector_expand_observed_cues": True}, traces, frames)
    assert classes == ["sofa", "chair", "facial tissue holder", "guitar", "vase"]
    assert "saxophone" not in classes
    assert detector_request("a.jpg", "yoloe-26s-seg.pt", classes)["classes"] == classes
    assert "classes" not in detector_request("a.jpg", "yoloe-11s-seg-pf.pt", classes)
    assert "glass partition" in HAZARD_CLASSES and "glass partition" not in classes


def test_fixed_default_vocabulary_is_unique_and_independent_of_gpt():
    cfg = read_json("configs/main.json")["mapping"]
    assert cfg["detector_expand_observed_cues"] is False
    frames = {"f1": {"views": {"front": {}}}}
    traces = [{"instruction": "find a saxophone", "decisions": [{
        "frame": "f1", "choice": {"cues": {"front": ["saxophone", "wall", "guitar"]},
                                  "room_features": ["bedroom"]}}]}]
    classes = prompt_vocabulary(cfg, traces, frames)
    assert classes == list(BASE_OBJECTS)
    assert len(classes) == len(set(classes)) and len(classes) == 233
    assert all(object_category(c) == c for c in classes)
    assert {"facial tissue holder", "light switch", "thermostat", "book", "sofa",
            "runner carpet", "toilet paper", "dispenser", "remote control"} <= set(classes)
    assert not {"wall", "bedroom", "door", "floor", "stairs", "couch", "tv", "kitchen cabinet", "guitar case"} & set(classes)
    assert prompt_vocabulary({"detector_classes": ["sofa", "chair"]}, traces, frames) == ["sofa", "chair"]
    assert object_category("rug") == "rug"
    assert object_category("fridge") == "refrigerator"
    assert object_category("red carpet") is None
    assert "air fryer" not in classes and "floor lamp" not in classes
    assert not set(ALIASES) & set(classes)
    assert prompt_vocabulary({"detector_classes": ["kitchen cabinet", "bathroom cabinet",
          "mailbox", "guitar case", "tissue box"]}, [], {}) == ["cabinet", "mailbox", "box", "facial tissue holder"]
    assert prompt_vocabulary(cfg, [], {}) == classes  # no task/cue dependency


def test_filter_detached_from_raw_record():
    raw = {"detections": [{"category": c, "confidence": .8} for c in
                          ["home interior", "glass floor", "couch", "tissue box", "piano"]]}
    before = deepcopy(raw)
    kept, excluded = filter_detections(raw, ["sofa", "facial tissue holder"])
    assert [r["category"] for r in kept["detections"]] == ["sofa", "facial tissue holder"]
    assert [r["category"] for r in excluded] == ["home interior", "glass floor", "piano"]
    assert raw == before


def test_resolution_replay_preserves_archived_subtype_prompt():
    raw = {"detections": [{"category": "coffee table", "confidence": .8},
                          {"category": "armchair", "confidence": .7}]}
    replay, excluded = filter_detections(raw, ["coffee table", "armchair"], preserve_prompt_labels=True)
    assert replay == raw and not excluded
    active, excluded = filter_detections(raw, ["table", "chair"])
    assert not active["detections"]
    assert len(excluded) == 2
    _, excluded = filter_detections(raw, ["table", "chair"], preserve_prompt_labels=True)
    assert len(excluded) == 2


def test_alias_lookup_is_category_level_not_subtype_evidence():
    from cognitive_vln.v2.semantic import concepts
    from cognitive_vln.v3.task_query import query, matches_target
    assert "box" in concepts("Stop beside the guitar case")
    assert "cabinet" in concepts("Walk past the bathroom cabinets")
    assert matches_target(query({"kind": "object", "category": "mailbox"}),
                          {"category": "box"}, relaxed=True)
    assert not matches_target(query({"kind": "object", "category": "tissue box"}),
                              {"category": "box"}, relaxed=True)
    assert query({"kind": "region", "category": "bathroom"})["category"] == "bathroom"
    assert query({"kind": "object", "category": "cabinet", "attributes": {"color": "orange"}})["attributes"] == {"color": "orange"}
    from cognitive_vln.v2.object_vocabulary import mentioned_object_categories
    assert "stand" not in set(mentioned_object_categories("Turn left and stand near the door."))
    assert "stand" in set(mentioned_object_categories("Stop beside the stand."))


def test_prompted_detector_requires_explicit_classes_and_caches_them():
    detector = Detector.__new__(Detector)
    detector.prompt_free, detector.classes = False, None
    calls = []
    detector.model = SimpleNamespace(
        get_text_pe=lambda c: c, set_classes=lambda c, pe: calls.append(c),
        predict=lambda **kw: [SimpleNamespace(masks=None, boxes=[], names={})])
    with pytest.raises(ValueError, match="explicit"):
        detector.infer({"image": "a.jpg"})
    classes = ["bed", "chair"]
    for _ in range(2):
        assert detector.infer({"image": "a.jpg", "classes": classes}) == {"detections": []}
    assert calls == [classes]
    detector.infer({"image": "a.jpg", "classes": list(HAZARD_CLASSES)})
    assert len(calls) == 2


def test_both_gpt_stages_share_the_annotation_contract():
    assert SEMANTIC_MAP_ANNOTATION_GUIDE in MAPPING_PROMPT
    assert SEMANTIC_MAP_ANNOTATION_GUIDE in REVIEW_PROMPT
    assert "small on-device navigation model" in SEMANTIC_MAP_ANNOTATION_GUIDE
    assert 'room:"kitchen"' in MAPPING_PROMPT
    assert "duplicate of an already recorded physical instance" in REVIEW_PROMPT
    assert "never guess" in SEMANTIC_MAP_ANNOTATION_GUIDE


def test_final_review_cannot_reintroduce_non_object_targets(tmp_path):
    old, traces = fixture()
    old["source"]["object_vocabulary_protocol"] = OBJECT_PROTOCOL
    def row(category):
        return {"category": category, "position": [.8, .5, .8], "evidence_refs": ["f0:front"],
                "aliases": [], "source": "yoloe_depth", "confidence": .8}
    old["semantic"]["entities"] = {"bad": row("glass floor"), "keep": row("chair"),
                                  "correct": row("table"), "duplicate": row("chair")}
    auto = build_automatic_evidence(old, tmp_path, traces)
    assert set(auto["semantic"]["entities"]) == {"keep", "correct", "duplicate"}
    rid = next(iter(auto["semantic"]["regions"]))
    review = {"region_updates": {}, "entity_updates": {"correct": {
        "status": "corrected", "category": "floor", "evidence_refs": ["f0:front"]},
        "duplicate": {"status":"rejected", "evidence_refs":["f0:front"]}},
        "new_entities": {"reintroduced": {"category": "red carpet", "pins": [["f0:front", .2, .2]]}},
        "relations": [{"subject": "reintroduced", "object": rid, "type": "decoration"}]}
    result = build_geometry_evidence(auto, review, tmp_path, traces)
    assert set(result["semantic"]["entities"]) == {"keep"}
    assert set(result["semantic_observation_audit"]["excluded_review_entities"]) == {"correct", "duplicate", "reintroduced"}
    assert all("reintroduced" not in n["entities"] for n in result["geometry"]["nodes"].values())
    assert set(result["geometry"]["nodes"]) == set(old["geometry"]["nodes"])
    assert set(result["geometry"]["edges"]) == set(old["geometry"]["edges"])


def test_rebuild_uses_captured_geometry_settings_and_new_detector(tmp_path):
    capture = tmp_path/"capture"
    capture.mkdir()
    config = read_json("configs/main.json")
    config["mapping"]["detector_weights"] = "models/yoloe-11s-seg-pf.pt"
    config["mapping"]["cell_m"] = .15
    config["mapping_tasks"] = 3
    (capture/"config.json").write_text(json.dumps(config))
    output = tmp_path/"rebuild"
    with patch.object(cli.build, "main") as build, patch.object(cli.review, "main") as review:
        cli.main(["rebuild-map", "--capture", str(capture), "--output", str(output)])
    effective = read_json(output/"rebuild_config.json")
    assert effective["mapping"]["detector_weights"] == "models/yoloe-26s-seg.pt"
    assert effective["mapping"]["detector_expand_observed_cues"] is False
    assert effective["mapping"]["cell_m"] == .15
    assert effective["mapping_tasks"] == 3
    assert effective["sensors"] == config["sensors"]
    assert read_json(capture/"config.json") == config
    build.assert_called_once()
    review.assert_called_once()
    with pytest.raises(FileExistsError):
        cli.main(["rebuild-map", "--capture", str(capture), "--output", str(output)])


def test_fixed_bind_keeps_room_cues_but_does_not_create_gpt_objects():
    old, traces = fixture()
    traces[0]["decisions"][0]["choice"].update(
        room="living room", cues={"front": ["saxophone", "chair"]})
    nodes, edges, frames = old["geometry"]["nodes"], old["geometry"]["edges"], old["frames"]
    detection = {"d1": {"category": "armchair", "position": None, "views": ["f0:front"],
                        "confidence": .8, "attributes": []}}
    rooms, entities, _ = bind(nodes, edges, frames, traces, detection, atomic_objects=True,
                              include_gpt_object_cues=False)
    assert any(r["label"] == "living room" for r in rooms.values())
    assert list(o["category"] for o in entities.values()) == ["armchair"]
    assert next(iter(entities.values()))["source"] == "yoloe_view_only"


def test_fixed_review_cannot_add_or_relabel_detector_objects(tmp_path):
    old,traces=fixture()
    old["source"].update(object_vocabulary_protocol=OBJECT_PROTOCOL,object_label_source="yoloe_fixed")
    old["semantic"]["entities"]={"chair1": {"category":"chair","position":[.8,.5,.8],
         "evidence_refs":["f0:front"],"aliases":[],"source":"yoloe_depth","confidence":.8}}
    auto=build_automatic_evidence(old,tmp_path,traces)
    rid=next(iter(auto["semantic"]["regions"]))
    review={"scene":"test","region_updates":{rid:{"category":"living room","features":[],
            "status":"confirmed","evidence_refs":["f0:front"]}},
            "entity_updates":{"chair1":{"status":"confirmed","navigation_role":"local_object",
                "aliases":["rocking chair"],"evidence_refs":["f0:front"]}},"new_entities":{},"relations":[],"revisit_requests":[]}
    assert validate_review(review,auto,traces)==review
    result=build_geometry_evidence(auto,review,tmp_path,traces)
    assert result["semantic"]["entities"]["chair1"]["category"]=="chair"
    assert result["semantic"]["entities"]["chair1"]["aliases"]==[]
    # An archived fine-grained label is also kept if an old map is reviewed.
    legacy=deepcopy(auto)
    legacy["semantic"]["entities"]["chair1"]["category"]="armchair"
    assert build_geometry_evidence(legacy,review,tmp_path,traces)["semantic"]["entities"]["chair1"]["category"]=="armchair"
    bad=deepcopy(review);bad["new_entities"]={"x":{"category":"vase","pins":[["f0:front",.5,.5]]}}
    with pytest.raises(ValueError,match="new_entities"):
        validate_review(bad,auto,traces)
    with pytest.raises(ValueError,match="new_entities"):
        build_geometry_evidence(auto,bad,tmp_path,traces)
    bad=deepcopy(review);bad["entity_updates"]["chair1"].update(status="corrected",category="sofa")
    with pytest.raises(ValueError,match="relabel"):
        validate_review(bad,auto,traces)
    # Legacy maps and explicit mixed-cue experiments retain their earlier review path.
    auto["source"]["object_label_source"]="mixed_visual"
    validate_detector_owned_objects(bad,auto)


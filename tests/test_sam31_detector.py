import os
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from cognitive_vln.io import file_metadata
from cognitive_vln.sam31_detector import (
    CHECKPOINT, IMAGE_SIZE, PROMPT_BATCH_SIZE, CONFIDENCE, SAM31Detector, checkpoint, deduplicate,
    matches_detector_weights,
)


def proposal(category, confidence, ys, xs):
    mask = np.zeros((30, 30), dtype=bool)
    mask[ys, xs] = True
    return {"category": category, "confidence": confidence,
            "polygon": [[0, 0], [1, 0], [1, 1]]}, mask


def test_recorded_weights_match_without_reading_checkpoint(tmp_path, monkeypatch):
    weights = tmp_path / CHECKPOINT
    weights.write_bytes(b"first")
    record = tmp_path / "inference.json"
    record.write_text("{}")
    actual = {"weights": str(weights), "weights_file": file_metadata(weights)}
    legacy = {"weights": str(weights), "weights_sha256": "old-recording"}

    def cannot_read(*args, **kwargs):
        raise AssertionError("checkpoint matching must use filesystem metadata")

    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"other")
    with monkeypatch.context() as guard:
        guard.setattr("builtins.open", cannot_read)
        assert matches_detector_weights(weights, actual, record)
        assert matches_detector_weights(weights, legacy, record)
        replacement.replace(weights)
        assert not matches_detector_weights(weights, actual, record)
        recorded_at = record.stat().st_mtime_ns
        os.utime(weights, ns=(recorded_at, recorded_at + 1_000_000_000))
        assert not matches_detector_weights(weights, legacy, record)


def test_near_identical_mask_with_different_prompts_is_audited():
    lower = proposal("chair", .40, slice(0, 12), slice(0, 12))
    higher = proposal("armchair", .80, slice(0, 12), slice(0, 12))
    separate = proposal("chair", .70, slice(3, 15), slice(3, 15))
    retained, suppressed, overflow = deduplicate([lower, separate, higher])
    assert [r["category"] for r in retained] == ["armchair", "chair"]
    assert retained[0]["alternative_categories"] == [{"category": "chair", "confidence": .40}]
    assert suppressed[0]["retained_category"] == "armchair"
    assert not overflow


def test_identical_same_class_masks_are_suppressed_and_cap_is_auditable():
    a = proposal("chair", .8, slice(0, 12), slice(0, 12))
    b = proposal("chair", .7, slice(0, 12), slice(0, 12))
    c = proposal("chair", .6, slice(18, 27), slice(18, 27))
    retained, suppressed, overflow = deduplicate([a, b, c], limit=1)
    assert len(retained) == len(overflow) == len(suppressed) == 1
    assert suppressed[0]["suppression_reason"] == "same_class_iou"
    assert overflow[0]["confidence"] == .6


def test_contained_same_class_part_suppressed_but_different_objects_not():
    whole = proposal("curtain", .85, slice(0, 20), slice(0, 20))
    part = proposal("curtain", .55, slice(3, 7), slice(3, 7))
    other = proposal("curtain", .65, slice(22, 28), slice(22, 28))
    different = proposal("picture", .75, slice(3, 7), slice(3, 7))
    retained, suppressed, _ = deduplicate([whole, part, other, different])
    assert len(retained) == 3
    assert suppressed[0]["suppression_reason"] == "same_class_containment"
    assert suppressed[0]["mask_containment"] == 1.
    assert suppressed[0]["mask_iou"] < .70


def test_confidence_threshold_enforced_even_if_worker_returns_low_score():
    class LowScore(FakePredictor):
        def __call__(self, *, text):
            result = super().__call__(text=text)
            result[0].boxes[0].conf = np.asarray(.49)
            return result
    detector = SAM31Detector.__new__(SAM31Detector)
    detector.predictor = LowScore()
    assert CONFIDENCE == .50
    raw = detector.infer({"image": "view.jpg", "classes": ["chair"]})
    assert raw["detections"] == []
    assert raw["low_confidence_excluded"] == raw["raw_proposal_count"] == 1


class FakeMasks:
    def __init__(self, masks):
        self.data = self
        self.masks = masks
        self.xyn = [np.asarray([[0, 0], [.5, 0], [.5, .5]], dtype=float) for _ in masks]

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self.masks)


class FakePredictor:
    def __init__(self):
        self.calls = []
        self.images = []
        self.resets = 0

    def reset_image(self):
        self.resets += 1

    def set_image(self, image):
        self.images.append(image)

    def __call__(self, *, text):
        self.calls.append(list(text))
        box = SimpleNamespace(cls=np.asarray(0), conf=np.asarray(.8))
        # A distinct mask for each chunk so class indices can be inspected.
        mask = np.zeros((30, 30), bool)
        offset = len(self.calls) % 3 * 10
        mask[offset:offset+8, :8] = True
        return [SimpleNamespace(names=dict(enumerate(text)), boxes=[box], masks=FakeMasks([mask]))]


def test_batch_local_indices_one_image_encoding_and_reset():
    detector = SAM31Detector.__new__(SAM31Detector)
    detector.predictor = FakePredictor()
    classes = [f"object {i}" for i in range(PROMPT_BATCH_SIZE + 1)]
    raw = detector.infer({"image": "view1.jpg", "classes": classes, "imgsz": IMAGE_SIZE})
    assert detector.predictor.images == ["view1.jpg"]
    assert detector.predictor.calls == [classes[:PROMPT_BATCH_SIZE], classes[PROMPT_BATCH_SIZE:]]
    assert [d["category"] for d in raw["detections"]] == [classes[0], classes[PROMPT_BATCH_SIZE]]
    detector.infer({"image": "view2.jpg", "classes": ["chair"]})
    assert detector.predictor.images == ["view1.jpg", "view2.jpg"]
    assert detector.predictor.resets == 4


def test_invalid_input_and_class_alignment_fail_explicitly():
    detector = SAM31Detector.__new__(SAM31Detector)
    detector.predictor = FakePredictor()
    with pytest.raises(ValueError, match="unique"):
        detector.infer({"image": "view.jpg", "classes": ["chair", "chair"]})
    with pytest.raises(ValueError, match="native"):
        detector.infer({"image": "view.jpg", "classes": ["chair"], "imgsz": 648})
    class WrongName(FakePredictor):
        def __call__(self, *, text):
            rows = super().__call__(text=text)
            rows[0].names = {0: "wrong"}
            return rows
    detector.predictor = WrongName()
    with pytest.raises(ValueError, match="class"):
        detector.infer({"image": "view.jpg", "classes": ["chair"]})
    assert detector.predictor.resets == 2


def test_sam_checkpoint_rejects_legacy_detector_weights(tmp_path):
    yolo = tmp_path / "yoloe-26s-seg.pt"
    sam = tmp_path / CHECKPOINT
    with pytest.raises(ValueError, match="SAM 3.1 requires"):
        checkpoint({"detector_weights": str(yolo)})
    assert checkpoint({"detector_weights": str(sam)}) == sam


@pytest.mark.parametrize("skip_review", [True, False])
@pytest.mark.parametrize("tier", [None, "core", "full"])
def test_sam31_replay_routes_fixed_prompts_and_preserves_baseline(tmp_path, skip_review, tier):
    from unittest.mock import patch
    from cognitive_vln.io import read_json, write_json
    from cognitive_vln.mapping.object_vocabulary import CORE_OBJECTS, BASE_OBJECTS
    from cognitive_vln.semantic import replay_objects as replay
    expected = list(BASE_OBJECTS if tier == "full" else CORE_OBJECTS)

    capture, output = tmp_path / "capture", tmp_path / "replay"
    baseline, config = tmp_path / "baseline" / "map.json", tmp_path / "config.json"
    weights = tmp_path / CHECKPOINT
    weights.write_bytes(b"test")
    cfg = {"scene": "same_scene", "mapping": {"detector_weights": "unused.pt",
           "detector_rgb_resolution": 648, "detector_imgsz": 648},
           "student": {"model_python": ".model/bin/python"}, "sensors": {}}
    camera = {"position": [0, 1, 0], "rotation_xyzw": [0, 0, 0, 1]}
    frame = {"id": "f0", "episode_id": "0",
             "views": {"front": {"camera": camera, "depth": "depth.npy", "rgb": "front.jpg"},
                       "duplicate": {"camera": camera, "depth": "depth.npy", "rgb": "front.jpg"}}}
    from cognitive_vln.run_identity import code_revision
    revision=code_revision()
    original_detector = {"weights_sha256": "original", "prompt_free": False}
    old = {"source": {"scene": cfg["scene"], "scene_identity": {}, "code_revision":revision,
                       "object_detector": original_detector,
                       "object_candidate_classes": ["chair"]},
           "frames": {"f0": frame}, "semantic": {"entities": {}}}
    write_json(config, cfg)
    write_json(capture / "config.json", cfg)
    write_json(capture / "capture.json", {"code_revision":revision})
    Image.new("RGB",(4,4)).save(capture/"front.jpg")
    write_json(capture / "frames.json", [frame])
    write_json(capture / "split.json", {"mapping": [{"id": "0"}]})
    write_json(baseline, old)
    with patch.object(replay, "DetectorImages") as images_cls, \
            patch.object(replay, "open_detector") as worker_cls, \
            patch.object(replay, "World") as world_cls, \
            patch.object(replay, "load_depth", return_value=np.ones((2, 2))), \
            patch.object(replay, "replace_objects") as replace, \
            patch.object(replay, "run_targeted_review") as targeted, \
            patch.object(replay, "summarize", return_value={}):
        images = images_cls.return_value.__enter__.return_value
        images.path.return_value = capture / "front.jpg"
        images.imgsz = IMAGE_SIZE
        images.metadata.return_value = {"imgsz": IMAGE_SIZE, "rgb_resolution": 648}
        worker = worker_cls.return_value.__enter__.return_value
        worker.meta = {"backend": "sam31", "prompt_free": False, "weights": str(weights)}
        worker.call.return_value = {
            "detections": [{"category": "chair", "confidence": .9, "polygon": [[0, 0], [1, 0], [1, 1]]}],
            "raw_proposal_count": 1, "invalid_masks": 0, "seconds": .1,
            "same_mask_suppressed": [], "max_detections_excluded": []}
        world = world_cls.return_value
        world.object_policy = {}
        world.entities = {}
        world.detect.return_value = {"accepted_categories": ["chair"], "rejected": []}
        world.sam31_range_report.return_value = {}
        if skip_review:
            replace.return_value = None
        if not skip_review:
            review_counts = dict.fromkeys((
                "conflict_eligible", "conflict_reviewed_count", "presented_count",
                "api_attempts", "cache_hits", "region_boundary_eligible",
                "region_boundary_selected", "region_boundary_resolved", "region_boundary_review",
                "object_region_fallback", "structural_portal_review", "shared_max_calls",
                "object_max_calls", "mandatory_core_review", "mandatory_spatial_review",
                "effective_shared_max_calls", "total_requests", "total_api_attempts", "total_cache_hits",
            ), 0)
            targeted.return_value = {**review_counts,"protocol":"test","status":"completed","eligible":1,
                "selected_count":1,"reviewed_count":1,"unreviewed_count":0,"counts":{"confirmed":1},
                "requests":1,"updates":{"test":{"status":"confirmed"}}}
            def replace_mock(data, _world, _capture, *, reviewer=None, independent_labels=False, region_reviewer=None):
                assert data["source"]["object_label_source"]=="sam31_fixed"
                assert reviewer is not None
                return reviewer(data)
            replace.side_effect=replace_mock
        replay.main(["--map", str(baseline), "--capture", str(capture),
                     "--output", str(output), "--config", str(config),
                     "--detector-weights", str(weights)] +
                     ([] if tier is None else ["--current-vocabulary", "--vocabulary-tier", tier, "--detector-backend", "sam31"]) +
                     (["--skip-targeted-object-review"] if skip_review else []))
        assert worker_cls.call_args.args[0]["detector_weights"] == str(weights)
        worker.call.assert_called_once()
        assert worker.call.call_args.args[0]["classes"] == expected
        assert world.detect.call_count == 1  # duplicate pose was skipped
        assert targeted.call_count == (0 if skip_review else 1)
    assert read_json(baseline) == old
    assert read_json(capture / "config.json") == cfg
    result = read_json(output / "map.json")
    assert result["source"]["object_label_source"] == "sam31_fixed"
    assert result["source"]["object_resolution_replay"]["baseline_detector"] == original_detector
    assert result["source"]["object_resolution_replay"]["gpt_object_review"] == (not skip_review)
    assert read_json(output / "comparison.json")["processed_views"] == 1
    assert read_json(output / "vocabulary.json") == expected
    assert read_json(output / "spatial-merge-audit.json")["method"] == "maskclustering"
    assert result["source"]["instance_fusion_method"] == "maskclustering"
    assert read_json(output / "comparison.json")["sam31_spatial_merge"]["removed_entities"] == 0


def test_sam31_fixed_layer_rejects_gpt_new_entities():
    from cognitive_vln.semantic.review import validate_detector_owned_objects
    with pytest.raises(ValueError, match="new_entities"):
        validate_detector_owned_objects({"new_entities": {"fake": {}}},
                                        {"source": {"object_label_source": "sam31_fixed"}})


def test_production_prefetch_warms_sequentially_and_reuses_cache(tmp_path,monkeypatch):
    from cognitive_vln import sam31_detector as sam
    events=[]
    class Worker:
        meta={"inference_protocol":"lazy_query_masks_v1"}
        def __init__(self,i): self.i=i
        def __enter__(self): return self
        def __exit__(self,*exc): pass
        def call(self,request):
            if request.get("control")=="release_cuda_cache":
                events.append((self.i,"release"))
                return {}
            events.append((self.i,request["image"]))
            return {"detections":[]}
    workers=[Worker(0),Worker(1)]
    monkeypatch.setattr(sam,"open_detector",lambda *a,**kw:workers[1])
    paths={}
    for i in range(4):
        path=tmp_path/f"{i}.jpg"
        path.write_bytes(str(i).encode())
        paths[str(i)]=path
    cache=tmp_path/"cache"
    cache.mkdir()
    args=(workers[0],{"sam31_workers":2},paths,["table"],cache,tmp_path/"detector.log")
    report=sam.prefetch_fixed_sam(*args)
    assert events[:4]==[(0,str(paths["0"])),(0,"release"),(1,str(paths["1"])),(1,"release")]
    assert report["warmup_jobs"]==2 and report["counts"]["model_calls"]==4
    events.clear()
    report=sam.prefetch_fixed_sam(*args)
    assert not events and report["warmup_jobs"]==0 and report["counts"]["cache_hits"]==4

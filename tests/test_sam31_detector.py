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


@pytest.mark.parametrize("tier", ["core","detail","full"])
def test_sam31_boxer_collects_pre_geometry_proposals(tmp_path,tier):
    from unittest.mock import patch
    from cognitive_vln.io import read_json
    from cognitive_vln.v2.object_vocabulary import prompt_vocabulary
    from cognitive_vln.v3 import boxer_mapping as mapping
    cfg={"mapping":{"sam31_mode":"hybrid","detector_vocabulary_tier":tier}}
    expected = prompt_vocabulary(cfg["mapping"], [], {})
    data={"source":{"scene_identity":{}},"frames":{}}
    ref="f0:front"
    path=tmp_path/"native.jpg"
    Image.new("RGB",(4,4)).save(path)
    det={"category":"__sam_instance__","proposal_hint":expected[0],
         "confidence":.9,"polygon":[[0,0],[1,0],[1,1]]}
    overflow={**det,"confidence":.8}
    with patch.object(mapping,"DetectorImages") as imgs, \
         patch.object(mapping,"_prepare_detection_images",return_value={ref:str(path)}), \
         patch.object(mapping,"open_detector") as workers, \
         patch.object(mapping,"cached_sam_detection",return_value={"class_agnostic":True,
             "detections":[det],"max_detections_excluded":[overflow]}) as detect:
        workers.return_value.__enter__.return_value.meta={"weights":"sam3.1_multiplex.pt"}
        imgs.return_value.__enter__.return_value.metadata.return_value={}
        imgs.return_value.__enter__.return_value.imgsz=1008
        manifest, meta, stats=mapping.collect_sam(data,tmp_path,cfg,tmp_path,dense=False,cache=tmp_path/"cache")
    request=detect.call_args.args[1]
    assert request["classes"]==meta["prompt_classes"]
    assert set(request["classes"])==set(expected)
    assert request["hybrid_auto_policy"]=="never"
    assert workers.call_args.kwargs["directed_only"] is True
    assert stats["proposals"]==2
    result=read_json(manifest)
    assert result["images"][ref]==str(path)
    assert result["rows"][ref]["response"]["detections"][1]["from_detection_cap"]
    assert mapping.proposal(result["rows"][ref]["response"]["detections"][0])["label"]==expected[0]


def test_sam31_fixed_layer_rejects_gpt_new_entities():
    from cognitive_vln.v3.review import validate_detector_owned_objects
    with pytest.raises(ValueError, match="new_entities"):
        validate_detector_owned_objects({"new_entities": {"fake": {}}},
                                        {"source": {"object_label_source": "sam31_fixed"}})

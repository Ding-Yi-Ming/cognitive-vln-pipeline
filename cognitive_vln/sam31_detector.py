"""Text-prompt SAM 3.1 image inference in a dedicated model environment."""
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np

from .io import digest, file_digest, read_json, write_json
from .worker import ModelWorker, WorkerUnavailable


CHECKPOINT = "sam3.1_multiplex.pt"
IMAGE_SIZE = 1008
PROMPT_BATCH_SIZE = 8
CONFIDENCE = .50
MAX_DETECTIONS = 45
UNLABELED = "__sam_instance__"
SAME_MASK_IOU = .90
SAME_CLASS_MASK_IOU = .70
SAME_CLASS_CONTAINMENT = .90


def checkpoint(settings):
    path = Path(settings.get("detector_weights") or f"models/{CHECKPOINT}").resolve()
    if path.name != CHECKPOINT:
        raise ValueError(f"SAM 3.1 requires {CHECKPOINT}")
    return path


class SAM31Worker(ModelWorker):
    def __init__(self, python, weights, log, *, automatic=False):
        self.worker_args = (python, "sam31-auto" if automatic else "sam31-detector", weights, log)
        super().__init__(*self.worker_args, timeout=120)
        if self.meta.get("backend") != "sam31" or self.meta.get("prompt_free") is not automatic:
            self.close()
            raise RuntimeError("SAM 3.1 worker mode does not match request")

    def call(self, request):
        try:
            return super().call(request)
        except (TimeoutError, WorkerUnavailable):
            self.close()
        print("SAM 3.1 worker stopped responding; restarting for one retry", flush=True)
        expected = self.meta
        try:
            super().__init__(*self.worker_args, timeout=120)
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            raise WorkerUnavailable("SAM 3.1 worker could not restart; inspect detector.log") from error
        if self.meta != expected:
            self.close()
            raise WorkerUnavailable("SAM 3.1 worker identity changed during restart")
        return super().call(request)


def open_detector(settings, log, *, automatic=False):
    weights = checkpoint(settings)
    if not weights.is_file():
        raise FileNotFoundError(f"{weights}; run scripts/download_models.sh --sam31-only")
    return SAM31Worker(settings.get("detector_python", ".sam31/bin/python"), weights, log, automatic=automatic)


def cached_sam_detection(detector, request, cache, stats):
    """Reuse a successful response only for the same image, model and request."""
    key = digest({"cache_protocol":"sam31_exact_image_v1","detector":detector.meta,
                  "parameters":{k:v for k,v in request.items() if k!="image"},
                  "image_sha256":file_digest(request["image"])})
    path = cache / (key + ".json")
    try:
        stored = read_json(path)
        raw = stored["response"]
        if stored["key"] == key and stored["response_sha256"] == digest(raw):
            stats["cache_hits"] += 1
            return raw
    except FileNotFoundError:
        pass
    except (OSError, ValueError, TypeError, KeyError):
        stats["cache_read_errors"] += 1
    stats["model_calls"] += 1
    raw = detector.call(request)
    try:
        write_json(path, {"key":key, "response_sha256":digest(raw), "response":raw})
    except OSError:
        stats["cache_write_errors"] += 1
    return raw


def deduplicate(proposals, limit=MAX_DETECTIONS):
    """Keep the highest scoring mask for duplicate prompts or same-class parts.

    Cross-category masks require near-identical IoU; same-category masks can
    also be duplicates when one is contained in the other. Keep suppressed
    proposals for auditing, never merge solely on 2-D bbox proximity.
    """
    kept, suppressed = [], []
    for original, mask in sorted(proposals, key=lambda p: -p[0]["confidence"]):
        row = dict(original)
        area = np.count_nonzero(mask)
        if not area:
            continue
        duplicate = None
        for other, other_mask, other_area in kept:
            same_class = row["category"] == other["category"] and row["category"] != UNLABELED
            threshold = SAME_CLASS_MASK_IOU if same_class else SAME_MASK_IOU
            if not same_class and min(area, other_area) < threshold * max(area, other_area):
                continue
            intersection = np.count_nonzero(mask & other_mask)
            iou = intersection / (area + other_area - intersection)
            containment = intersection / min(area, other_area)
            if iou >= threshold or (same_class and containment >= SAME_CLASS_CONTAINMENT):
                duplicate = other
                reason = ("same_class_containment" if same_class and iou < threshold else
                          "same_class_iou" if same_class else "automatic_mask_iou" if row["category"] == UNLABELED else "cross_prompt_iou")
                break
        if duplicate is not None:
            if row["category"] != duplicate["category"]:
                duplicate.setdefault("alternative_categories", []).append(
                    {"category": row["category"], "confidence": row["confidence"]})
            suppressed.append({**row, "retained_category": duplicate["category"],
                               "suppression_reason": reason, "mask_iou": float(iou),
                               "mask_containment": float(containment)})
        else:
            kept.append((row, mask, area))
    rows = [row for row, _, _ in kept]
    overflow = rows[limit:]
    return rows[:limit], suppressed, overflow


class SAM31Detector:
    def __init__(self, weights):
        path = Path(weights).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"{path}; run scripts/download_models.sh --sam31-only")
        if path.name != CHECKPOINT:
            raise ValueError(f"SAM 3.1 requires {CHECKPOINT}, not a SAM 3 or YOLO checkpoint")
        import ultralytics
        from ultralytics.models.sam import SAM3SemanticPredictor

        self.predictor = SAM3SemanticPredictor(overrides={
            "model": str(path), "task": "segment", "mode": "predict",
            "imgsz": IMAGE_SIZE, "conf": CONFIDENCE, "device": 0,
            "quantize": 16, "save": False, "verbose": False,
            "agnostic_nms": False,
        })
        # Fail at worker startup if the checkpoint cannot actually be loaded.
        self.predictor.setup_model()
        self.meta = {
            "backend": "sam31", "weights": str(path),
            "weights_sha256": file_digest(path), "ultralytics": ultralytics.__version__,
            "prompt_free": False, "imgsz": IMAGE_SIZE, "confidence_threshold": CONFIDENCE,
            "prompt_batch_size": PROMPT_BATCH_SIZE, "max_detections": MAX_DETECTIONS,
            "cross_prompt_mask_iou": SAME_MASK_IOU,
            "same_class_mask_iou": SAME_CLASS_MASK_IOU,
            "same_class_mask_containment": SAME_CLASS_CONTAINMENT, "precision": "fp16",
            "tracking": False, "interface": "SAM3SemanticPredictor",
        }

    def infer(self, request):
        classes = request.get("classes")
        if (not isinstance(classes, list) or not classes or
                any(not isinstance(c, str) or not c.strip() for c in classes) or
                len(set(classes)) != len(classes)):
            raise ValueError("SAM 3.1 requires explicit unique, nonempty text prompts")
        if request.get("imgsz", IMAGE_SIZE) != IMAGE_SIZE:
            raise ValueError(f"SAM 3.1 uses its native {IMAGE_SIZE}-pixel input")
        proposals = []
        invalid_masks = 0
        low_confidence_excluded = 0
        started = perf_counter()
        self.predictor.reset_image()
        try:
            self.predictor.set_image(str(request["image"]))
            for start in range(0, len(classes), PROMPT_BATCH_SIZE):
                prompts = classes[start:start + PROMPT_BATCH_SIZE]
                results = self.predictor(text=prompts)
                if len(results) != 1:
                    raise ValueError("expected one SAM result per input image")
                image = results[0]
                if len(image.boxes) == 0:
                    continue
                if image.masks is None:
                    raise ValueError("SAM returned boxes without instance masks")
                # Ultralytics class indices are LOCAL to each batch of text prompts.
                polygons = image.masks.xyn
                masks = image.masks.data.cpu().numpy().astype(bool, copy=False)
                if len(image.boxes) != len(polygons) or len(polygons) != len(masks):
                    raise ValueError("SAM boxes and masks are not aligned")
                for box, poly, mask in zip(image.boxes, polygons, masks):
                    idx = int(box.cls.item())
                    if not 0 <= idx < len(prompts) or image.names[idx] != prompts[idx]:
                        raise ValueError("SAM result class does not match the prompt batch")
                    score = float(box.conf.item())
                    if not isfinite(score):
                        raise ValueError("non-finite SAM confidence")
                    if score < CONFIDENCE:
                        low_confidence_excluded += 1
                        continue
                    if len(poly) < 3 or not np.isfinite(poly).all() or not mask.any():
                        invalid_masks += 1
                        continue
                    proposals.append(({"category": prompts[idx], "confidence": score,
                                       "polygon": np.clip(poly, 0, 1).tolist()}, mask))
        finally:
            self.predictor.reset_image()
        detections, suppressed, overflow = deduplicate(proposals)
        return {"detections": detections, "raw_proposal_count": len(proposals) + invalid_masks + low_confidence_excluded,
                "invalid_masks": invalid_masks, "low_confidence_excluded": low_confidence_excluded,
                "seconds": perf_counter() - started,
                "same_mask_suppressed": suppressed, "max_detections_excluded": overflow}


class SAM31AutomaticDetector:
    """Class-agnostic mask proposals via the SAM3 visual predictor's point grid."""
    def __init__(self, weights):
        import ultralytics
        from ultralytics.models.sam.predict import SAM3Predictor

        path = Path(weights).resolve()
        if path.name != CHECKPOINT or not path.is_file():
            raise ValueError(f"expected existing {CHECKPOINT}")
        self.predictor = SAM3Predictor(overrides={
            "model": str(path), "task": "segment", "mode": "predict",
            "imgsz": IMAGE_SIZE, "device": 0, "quantize": 16,
            "save": False, "verbose": False,
        })
        self.predictor.setup_model()
        self.meta = {"backend": "sam31", "prompt_free": True,
                     "interface": "SAM3Predictor.generate", "weights": str(path),
                     "weights_sha256": file_digest(path), "ultralytics": ultralytics.__version__,
                     "imgsz": IMAGE_SIZE, "points_stride": 32, "crop_n_layers": 0,
                     "max_detections": MAX_DETECTIONS, "mask_iou": SAME_MASK_IOU}

    def infer(self, request):
        if request.get("classes") or request.get("imgsz", IMAGE_SIZE) != IMAGE_SIZE:
            raise ValueError("automatic SAM 3.1 accepts images, not text classes")
        started = perf_counter()
        self.predictor.reset_image()
        try:
            results = self.predictor(source=str(request["image"]), points_stride=32,
                                     crop_n_layers=0)
            if len(results) != 1:
                raise ValueError("expected one SAM result per input image")
            image = results[0]
            proposals, invalid = [], 0
            if len(image.boxes):
                if image.masks is None:
                    raise ValueError("SAM returned boxes without masks")
                masks = image.masks.data.cpu().numpy().astype(bool, copy=False)
                polygons = image.masks.xyn
                if not len(masks) == len(polygons) == len(image.boxes):
                    raise ValueError("SAM boxes and masks are not aligned")
                for box, poly, mask in zip(image.boxes, polygons, masks):
                    score = float(box.conf.item())
                    if not isfinite(score) or len(poly) < 3 or not np.isfinite(poly).all() or not mask.any():
                        invalid += 1
                        continue
                    proposals.append(({"category": UNLABELED, "confidence": score,
                                       "polygon": np.clip(poly, 0, 1).tolist()}, mask))
        finally:
            self.predictor.reset_image()
        detections, suppressed, overflow = deduplicate(proposals)
        return {"detections": detections, "raw_proposal_count": len(proposals)+invalid,
                "invalid_masks": invalid, "low_confidence_excluded": 0,
                "seconds": perf_counter()-started, "same_mask_suppressed": suppressed,
                "max_detections_excluded": overflow, "class_agnostic": True}

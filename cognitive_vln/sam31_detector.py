"""Text-prompt SAM 3.1 image inference, isolated from the YOLOE environment."""
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np

from .io import file_digest


CHECKPOINT = "sam3.1_multiplex.pt"
IMAGE_SIZE = 1008
PROMPT_BATCH_SIZE = 8
CONFIDENCE = .20
MAX_DETECTIONS = 45
SAME_MASK_IOU = .90


def deduplicate(proposals, limit=MAX_DETECTIONS):
    """Suppress near-identical masks from different prompts, not overlapping boxes.

    Keep the losing prompt and score in the audit. Do not merge nearby objects.
    """
    kept, suppressed = [], []
    for row, mask in sorted(proposals, key=lambda p: -p[0]["confidence"]):
        area = np.count_nonzero(mask)
        duplicate = None
        for other, other_mask, other_area in kept:
            if row["category"] == other["category"]:
                continue
            # Maximum possible IoU, before scanning pixels.
            if min(area, other_area) < SAME_MASK_IOU * max(area, other_area):
                continue
            intersection = np.count_nonzero(mask & other_mask)
            if intersection >= SAME_MASK_IOU * (area + other_area - intersection):
                duplicate = other
                break
        if duplicate is not None:
            duplicate.setdefault("alternative_categories", []).append(
                {"category": row["category"], "confidence": row["confidence"]})
            suppressed.append({**row, "retained_category": duplicate["category"]})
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
            "cross_prompt_mask_iou": SAME_MASK_IOU, "precision": "fp16",
            "tracking": False, "interface": "SAM3SemanticPredictor",
        }

    def infer(self, request):
        classes = request.get("classes")
        if (not isinstance(classes, list) or not classes or
                any(not isinstance(c, str) or not c.strip() for c in classes) or
                len(set(classes)) != len(classes)):
            raise ValueError("SAM 3.1 requires explicit unique, nonempty text prompts")
        if request.get("imgsz", IMAGE_SIZE) != IMAGE_SIZE:
            raise ValueError(f"SAM 3.1 replay uses its native {IMAGE_SIZE}-pixel input")
        proposals = []
        invalid_masks = 0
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
                    if len(poly) < 3 or not np.isfinite(poly).all() or not mask.any():
                        invalid_masks += 1
                        continue
                    proposals.append(({"category": prompts[idx], "confidence": score,
                                       "polygon": np.clip(poly, 0, 1).tolist()}, mask))
        finally:
            self.predictor.reset_image()
        detections, suppressed, overflow = deduplicate(proposals)
        return {"detections": detections, "raw_proposal_count": len(proposals) + invalid_masks,
                "invalid_masks": invalid_masks, "seconds": perf_counter() - started,
                "same_mask_suppressed": suppressed, "max_detections_excluded": overflow}

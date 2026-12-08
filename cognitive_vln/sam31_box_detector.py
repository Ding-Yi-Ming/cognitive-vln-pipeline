"""Native SAM 3.1 text detection, without constructing/running a mask head.

Isolated from the mask-dependent legacy detector; used by Boxer only.
Pinned Ultralytics 8.4.226 provides enable_segmentation=False.
"""
from pathlib import Path
from time import perf_counter
import numpy as np

from .io import file_metadata
from .sam31_detector import CHECKPOINT, IMAGE_SIZE, PROMPT_BATCH_SIZE

BOX_CONFIDENCE = .40
BOX_NMS_IOU = .90
PROTOCOL = "sam31_native_boxes_no_segmentation_v1"


def native_box_rows(boxes, prompts, names, threshold=BOX_CONFIDENCE, *, width=None, height=None):
    """Convert normalized xyxy, score, class to JSON without rasterization."""
    result = []
    for x1, y1, x2, y2, score, cls in np.asarray(boxes, dtype=float).reshape(-1, 6):
        if not np.isfinite([x1, y1, x2, y2, score, cls]).all():
            raise ValueError("nonfinite SAM native prediction")
        idx = int(cls)
        if idx != cls or not 0 <= idx < len(prompts) or names[idx] != prompts[idx]:
            raise ValueError("SAM box class does not match prompt batch")
        x1, y1, x2, y2 = np.clip([x1, y1, x2, y2], 0., 1.)
        if score < threshold or x2 <= x1 or y2 <= y1:
            continue
        if width is not None and height is not None:
            pixels = np.clip(np.array([x1,y1,x2,y2])*[width,height,width,height]-.5,
                             0, [width-1,height-1,width-1,height-1])
            if pixels[2] <= pixels[0] or pixels[3] <= pixels[1]:
                continue  # no nondegenerate query in calibrated pixel coordinates
        if score > 1:
            raise ValueError("invalid confidence")
        result.append({"category": prompts[idx], "confidence": float(score),
                       "box2d_xyxy_normalized": [float(x1), float(y1), float(x2), float(y2)]})
    return result


class SAM31BoxDetector:
    def __init__(self, weights):
        path = Path(weights).resolve()
        if path.name != CHECKPOINT or not path.is_file():
            raise FileNotFoundError(f"expected SAM 3.1 checkpoint: {path}")
        import ultralytics
        from ultralytics.models.sam import SAM3SemanticPredictor
        from ultralytics.models.sam.build_sam3 import build_sam3_image_model
        from ultralytics.engine.results import Results
        from ultralytics.utils import ops
        import torch
        import torchvision

        class BoxPredictor(SAM3SemanticPredictor):
            def get_model(self):
                model = build_sam3_image_model(self.args.model, enable_segmentation=False,
                                               compile=self.args.compile)
                if model.segmentation_head is not None:
                    raise RuntimeError("SAM mask head was not disabled")
                return model

            def _inference_features(self, features, *args, **kwargs):
                # The no-mask upstream forward may pop backbone_fpn when the
                # last prompt batch contains only one class. Preserve features.
                return super()._inference_features(dict(features), *args, **kwargs)

            def postprocess(self, preds, img, orig_imgs):
                if "pred_masks" in preds:
                    raise RuntimeError("unexpected mask inference in native box mode")
                scores = (preds["pred_logits"].sigmoid() *
                          preds["presence_logit_dec"].sigmoid().unsqueeze(1)).squeeze(-1)
                classes = torch.arange(scores.shape[0], device=scores.device,
                                       dtype=scores.dtype)[:, None].expand_as(scores)
                keep = scores >= self.args.conf
                boxes = torch.cat([ops.xywh2xyxy(preds["pred_boxes"][keep]),
                                   scores[keep].unsqueeze(-1),
                                   classes[keep].unsqueeze(-1)], dim=-1).float()
                if len(boxes):
                    ids = torchvision.ops.batched_nms(boxes[:, :4], boxes[:, 4], boxes[:, 5],
                                                     self.args.iou)
                    boxes = boxes[ids]
                if not isinstance(orig_imgs, list):
                    orig_imgs = ops.convert_torch2numpy_batch(orig_imgs)[..., ::-1]
                if len(orig_imgs) != 1:
                    raise ValueError("SAM native boxes require one source image")
                im = orig_imgs[0]
                boxes[:, 0:4:2] *= im.shape[1]
                boxes[:, 1:4:2] *= im.shape[0]
                return [Results(im, path=self.batch[0][0], names=self.model.names, boxes=boxes)]

        self.predictor = BoxPredictor(overrides={
            "model": str(path), "task": "segment", "mode": "predict",
            "imgsz": IMAGE_SIZE, "conf": BOX_CONFIDENCE, "iou": BOX_NMS_IOU,
            "device": 0, "quantize": 16, "save": False, "verbose": False, "agnostic_nms": False,
        })
        self.predictor.setup_model()
        if self.predictor.model.segmentation_head is not None:
            raise RuntimeError("SAM native box mode requires a disabled segmentation head")
        self.meta = {"backend": "sam31", "weights": str(path),
                     "weights_file": file_metadata(path), "ultralytics": ultralytics.__version__,
                     "prompt_free": False, "imgsz": IMAGE_SIZE, "precision": "fp16",
                     "confidence_threshold": BOX_CONFIDENCE, "prompt_batch_size": PROMPT_BATCH_SIZE,
                     "same_class_box_nms_iou": BOX_NMS_IOU, "cross_class_nms": False,
                     "max_detections": None, "proposal_geometry": "box",
                     "segmentation_head_enabled": False, "protocol": PROTOCOL}

    def infer(self, request):
        classes = request.get("classes")
        if (not isinstance(classes, list) or not classes or
                any(not isinstance(c, str) or not c.strip() for c in classes)
                or len(set(classes)) != len(classes)):
            raise ValueError("SAM native boxes require unique nonempty text prompts")
        if request.get("imgsz", IMAGE_SIZE) != IMAGE_SIZE:
            raise ValueError(f"SAM native boxes require native {IMAGE_SIZE}-pixel input")
        started = perf_counter()
        detections = []
        self.predictor.reset_image()
        try:
            self.predictor.set_image(str(request["image"]))
            for i in range(0, len(classes), PROMPT_BATCH_SIZE):
                prompts = classes[i:i + PROMPT_BATCH_SIZE]
                results = self.predictor(text=prompts)
                if len(results) != 1 or results[0].masks is not None:
                    raise ValueError("expected one native box-only SAM result")
                result = results[0]
                boxes = result.boxes
                if len(boxes):
                    values = boxes.data.detach().cpu().numpy().copy()
                    h, w = result.orig_shape
                    values[:, :4] /= np.asarray([w, h, w, h], dtype=values.dtype)
                    detections.extend(native_box_rows(values, prompts, result.names, width=w, height=h))
        finally:
            self.predictor.reset_image()
        return {"detections": detections, "raw_proposal_count": len(detections),
                "proposal_geometry": "box", "segmentation_head_enabled": False,
                "seconds": perf_counter() - started}

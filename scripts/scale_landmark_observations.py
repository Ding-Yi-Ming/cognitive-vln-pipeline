"""Propose 3-D landmark evidence from Habitat color, depth and poses alone."""
import argparse
import json
from pathlib import Path

import numpy as np

from cognitive_vln.habitat import camera_points

PROMPTS = ("chair", "sofa", "bed", "toilet", "sink", "bathtub", "refrigerator", "stove",
           "microwave", "television", "table", "desk", "cabinet", "bookshelf", "lamp",
           "mirror", "picture", "potted plant", "door", "window", "curtain", "stairs",
           "washing machine", "oven", "piano", "fireplace", "armchair", "vase")


def localize(mask, depth, camera):
    v, u = np.nonzero(mask & (depth > .15) & (depth < 6.))
    if len(v) < 72:
        return None
    xyz = camera_points(u, v, depth[v, u], camera)
    median = np.median(xyz, 0)
    # Keep a surface sample, not a central point in free space.
    position = xyz[np.argmin(np.linalg.norm(xyz-median, axis=1))]
    low, high = np.quantile(xyz, (.05, .95), axis=0)
    return dict(position=position.tolist(), low=low.tolist(), high=high.tolist(),
                pixels=len(v), distance=float(np.median(depth[v, u])))


def detector(weights):
    import cv2
    import torch
    from ultralytics import YOLOE

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    model = YOLOE(str(weights))
    model.set_classes(list(PROMPTS))
    return model


def detect(source, work, weights, *, model=None):
    import cv2
    if model is None:
        model = detector(weights)
    for path in sorted(source.glob("*/cameras.json")):
        if (work/"user-paused.json").exists():
            raise RuntimeError("Paused")
        images = json.loads(path.read_text())
        detected = []
        for camera in images:
            name = path.parent/camera["id"]
            depth = cv2.imread(str(name.with_suffix(".png")), cv2.IMREAD_UNCHANGED).astype(float)/1000
            pred, = model.predict(str(name.with_suffix(".jpg")), imgsz=384, conf=.12, iou=.55,
                                  retina_masks=True, verbose=False, device="cpu", agnostic_nms=True)
            if pred.masks is None:
                continue
            for box, mask in zip(pred.boxes, pred.masks.data, strict=True):
                loc = localize(mask.numpy() > .5, depth, camera)
                if loc is not None:
                    file = f"{path.parent.name}-{len(detected)}.png"
                    if not cv2.imwrite(str(work/file), mask.numpy().astype(np.uint8)):
                        raise RuntimeError("Failed to save evidence")
                    detected.append(dict(**loc, name=pred.names[int(box.cls.item())], score=float(box.conf.item()),
                                         view=camera["id"], site=camera["site"], box=box.xyxy[0].tolist(),
                                         mask=file))
        (work/(path.parent.name+".json")).write_text(json.dumps(detected, allow_nan=False))
        print(path.parent.name, len(images), len(detected), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("weights", type=Path)
    detect(**vars(parser.parse_args()))

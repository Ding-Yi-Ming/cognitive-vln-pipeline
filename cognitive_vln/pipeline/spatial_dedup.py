"""Measured surface evidence for reviewed landmark identity checks."""
from collections import defaultdict

import numpy as np

from .object_fusion import LARGE_OBJECTS
from .surface_voxels import profile, repeated_surface_match



def _box(value):
    if value is None:
        return None
    box = np.asarray(value, dtype=float)
    return box if box.shape == (2, 3) and np.isfinite(box).all() and np.all(box[1] >= box[0]) else None


def _observations(row):
    by_frame = defaultdict(list)
    boxes = []
    for obs in row.get("attributes", []):
        v = obs["values"]
        box = _box(v.get("bounds_xyz"))
        if box is None:
            continue
        boxes.append(box)
        poly = np.asarray(v.get("polygon", []), dtype=float)
        if poly.ndim == 2 and poly.shape[1] == 2 and len(poly) >= 3 and np.isfinite(poly).all():
            by_frame[obs["frame"]].append((box, poly.min(axis=0), poly.max(axis=0)))
    extent = (np.array([np.quantile(np.array(boxes)[:, 0], .10, axis=0),
                        np.quantile(np.array(boxes)[:, 1], .90, axis=0)]) if boxes else None)
    return by_frame, extent


def _distinct(a, b):
    # A single frame can depict two different physical objects. Require both
    # disjoint image support and distinct 3-D support, not just two SAM masks.
    for frame in a.keys() & b.keys():
        for box_a, lo_a, hi_a in a[frame]:
            for box_b, lo_b, hi_b in b[frame]:
                if not np.any(np.maximum(lo_a, lo_b) - np.minimum(hi_a, hi_b) > .01):
                    continue
                gap = np.linalg.norm(np.maximum(np.maximum(box_a[0]-box_b[1], box_b[0]-box_a[1]), 0.))
                center_gap = np.linalg.norm(box_a.mean(axis=0)-box_b.mean(axis=0))
                if gap >= .04 and center_gap >= .15:
                    return True
    return False


def continuous_furniture_replay_match(item, reviewed, policy):
    """Preserve reviewed identities only on measured repeated surface support."""
    label = item.get("category")
    if label not in LARGE_OBJECTS or reviewed.get("category") != label:
        return False
    prior = {"attributes": reviewed.get("detections", [])}
    return (repeated_surface_match(profile(item.get("attributes", []), label),
                                   profile(prior["attributes"], label))
            and not _distinct(_observations(item)[0], _observations(prior)[0]))

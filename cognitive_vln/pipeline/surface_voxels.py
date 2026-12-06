"""Sparse measured RGB-D surface evidence; never fill a bounding box."""
from functools import lru_cache
import base64
import zlib

import numpy as np

from .object_fusion import LARGE_OBJECTS

VOXEL_M = .05
FIELD = "surface_voxels_5cm"
GRAPH_VOXEL_M = .025
GRAPH_FIELD = "surface_voxels_25mm"
VOXEL_CATEGORIES = LARGE_OBJECTS | {"chair", "armchair"}
# Signed grid coordinates mapped to three 21-bit fields, in a fixed world grid.
_OFFSET = 1 << 20
_LIMIT = 1 << 21


def encode_surface(points, voxel_m=VOXEL_M):
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError("surface points must have shape (N,3)")
    p = p[np.isfinite(p).all(axis=1)]
    q = np.floor(p / voxel_m).astype(np.int64) + _OFFSET
    if np.any(q < 0) or np.any(q >= _LIMIT):
        raise ValueError("surface outside voxel coordinate range")
    if not len(q):
        return ""
    packed = np.unique((q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]).astype("<i8")
    return base64.b64encode(zlib.compress(packed.tobytes(), 3)).decode("ascii")


def voxel_centers(cells, voxel_m=VOXEL_M):
    """Decode packed signed cell coordinates into world-space cell centers."""
    ids = np.asarray(sorted(cells), dtype=np.int64)
    mask = _LIMIT - 1
    q = np.column_stack((ids >> 42, (ids >> 21) & mask, ids & mask)) - _OFFSET
    return (q + .5) * voxel_m


@lru_cache(maxsize=256)
def decode_surface(value):
    if not isinstance(value, str) or not value:
        return frozenset()
    try:
        raw = zlib.decompress(base64.b64decode(value, validate=True))
        return frozenset(map(int, np.frombuffer(raw, dtype="<i8")))
    except (ValueError, zlib.error, TypeError):
        return frozenset()


def observed_voxels(v):
    if v.get("possible_reflection"):
        return frozenset()
    return decode_surface(v.get(FIELD) or "")


def overlap(a, b):
    shared = len(a & b)
    small, large = min(len(a), len(b)), max(len(a), len(b))
    return shared, shared / max(1, small), shared / max(1, large), shared / max(1, len(a | b))


def strong_surface_match(a, b, *, min_containment=.65):
    """Conservative association: repeated observations may use GPT if weak.

    Containment alone can join nested or touching independent objects; require
    bilateral support as well as a non-trivial number of actual surface cells.
    """
    n, small, large, _ = overlap(a, b)
    return n >= 12 and small >= min_containment and large >= .25


def profile(observations, label):
    """Only measured, non-reflected, label-compatible surface cells."""
    views = {}
    for d in observations:
        v = d.get("values", {})
        if v.get("category") != label:
            continue
        cells = observed_voxels(v)
        if cells:
            views.setdefault(d["frame"], set()).update(cells)
    total = set().union(*views.values()) if views else set()
    return total, views


def repeated_surface_match(a, b):
    if not strong_surface_match(a[0], b[0], min_containment=.45):
        return False
    # Repeated independent frame references must support the common surface;
    # many pixels/masks on a single frame do not count as extra views.
    common = a[0] & b[0]
    def supporting(p):
        return sum(len(cells & common) >= 12 and len(cells & common) / len(cells) >= .20
                   for cells in p[1].values())
    return supporting(a) >= 2 and supporting(b) >= 2

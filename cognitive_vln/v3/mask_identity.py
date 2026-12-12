"""Same-frame mask identity: distinct mask IDs alone do not prove distinct objects."""
from collections import defaultdict
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

MASK_IOU = .80
MASK_CONTAINMENT = .95
MASK_GRID = 512


def _polygon(obs):
    try:
        p = np.asarray(obs["values"].get("polygon"), dtype=float)
        if (p.ndim != 2 or p.shape[1] != 2 or len(p) < 3
                or not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1)):
            return None
        return tuple(map(tuple, p))
    except (KeyError, TypeError, ValueError):
        return None


@lru_cache(maxsize=128)
def _raster(poly):
    im = Image.new("1", (MASK_GRID, MASK_GRID))
    ImageDraw.Draw(im).polygon([(x*(MASK_GRID-1),y*(MASK_GRID-1)) for x,y in poly],fill=1)
    return np.asarray(im,dtype=bool)


def duplicate_mask(a,b):
    if a["frame"]!=b["frame"]:
        return False
    p,q=_polygon(a),_polygon(b)
    if p is None or q is None:
        return False
    x,y=_raster(p),_raster(q)
    nx,ny=int(x.sum()),int(y.sum())
    if min(nx,ny)<3:
        return False
    n=int(np.count_nonzero(x & y))
    return n/(nx+ny-n)>=MASK_IOU or n/min(nx,ny)>=MASK_CONTAINMENT


def _by_frame(row):
    out=defaultdict(list)
    for o in row.get("attributes",[]):
        out[o["frame"]].append(o)
    return out


def same_frame_conflict(a,b):
    """A shared frame must explain every outline; preserve independent masks."""
    x,y=_by_frame(a),_by_frame(b)
    for f in x.keys() & y.keys():
        if (any(not any(duplicate_mask(o,p) for p in y[f]) for o in x[f])
                or any(not any(duplicate_mask(p,o) for o in x[f]) for p in y[f])):
            return True
    return False


def all_masks_covered(a,b):
    """Visual-only suppression needs direct evidence for every donor view."""
    x,y=a.get("attributes",[]),_by_frame(b)
    return bool(x) and all(any(duplicate_mask(o,p) for p in y.get(o["frame"],[])) for o in x)

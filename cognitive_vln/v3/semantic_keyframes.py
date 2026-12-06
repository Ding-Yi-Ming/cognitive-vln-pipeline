"""Conservative semantic sampling: dense RGB-D geometry remains untouched."""
from collections import defaultdict
from math import cos, floor, isfinite, radians

import numpy as np
from PIL import Image


def pose_signature(camera):
    # Historical pose quantization, retained for the dense ablation.
    return tuple(round(float(v)/.20) for v in camera["position"]) + tuple(
        round(float(v)/.08) for v in camera["rotation_xyzw"])


def depth_profile(depth):
    depth=np.asarray(depth).squeeze()
    if depth.ndim!=2:
        raise ValueError("expected metric depth image")
    ys=np.linspace(0,depth.shape[0]-1,32).astype(int)
    xs=np.linspace(0,depth.shape[1]-1,32).astype(int)
    return depth[np.ix_(ys,xs)].astype(np.float32)


def potentially_near(depth, limit):
    """Conservative 32x32 visibility mask, aligned with the RGB profile.

    Optical-axis depth is a lower bound on radial distance. Only discard a
    block when *every* depth pixel is valid and beyond the buffered limit.
    Keep holes and thin foreground objects rather than subsampling them away.
    """
    depth = np.asarray(depth).squeeze()
    if depth.ndim != 2:
        raise ValueError("expected metric depth image")
    h, w = depth.shape
    if min(h, w) < 32:
        return np.ones((32, 32), dtype=bool)
    near = ~np.isfinite(depth) | (depth <= limit)
    # BOX RGB resampling can include pixels at fractional bin boundaries.
    # Include both adjacent bins conservatively for non-divisible dimensions.
    ys = np.arange(33) * h / 32
    xs = np.arange(33) * w / 32
    if h % 32 == 0 and w % 32 == 0:
        return near.reshape(32, h//32, 32, w//32).any(axis=(1, 3))
    integral = np.pad(near.astype(np.int32), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    y0, y1 = np.floor(ys[:-1]).astype(int), np.ceil(ys[1:]).astype(int)
    x0, x1 = np.floor(xs[:-1]).astype(int), np.ceil(xs[1:]).astype(int)
    return (integral[np.ix_(y1, x1)] - integral[np.ix_(y0, x1)]
            - integral[np.ix_(y1, x0)] + integral[np.ix_(y0, x0)]) > 0


def rgb_profile(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB").resize((32,32),Image.Resampling.BOX),
                          dtype=np.float32)/255.


def local_change(mask):
    """Three neighboring changed cells retain a small newly visible landmark."""
    mask = np.asarray(mask, dtype=np.uint8)
    if min(mask.shape) < 2:
        return False
    return bool(np.any(mask[:-1,:-1] + mask[1:,:-1] + mask[:-1,1:] + mask[1:,1:] >= 3))


def similar_observation(a,b,range_m=3.):
    depth_a,rgb_a=a[:2];depth_b,rgb_b=b[:2]
    # Union: do not lose a foreground object when it appears/disappears.
    relevant = (a[2] | b[2]) if len(a)==len(b)==3 else np.ones(depth_a.shape, dtype=bool)
    va=np.isfinite(depth_a)&(depth_a>.1)
    vb=np.isfinite(depth_b)&(depth_b>.1)
    validity_change=(va!=vb)&relevant
    if np.mean(validity_change)>.12 or local_change(validity_change): return False
    common=va&vb
    if common.any():
        x,y=depth_a[common],depth_b[common]
        changed = np.zeros(common.shape, dtype=bool)
        changed[common] = relevant[common] & (np.abs(x-y)>np.maximum(.35,.15*np.minimum(x,y)))
        if np.mean(changed[common])>.20 or local_change(changed): return False
        newly_near = np.zeros(common.shape, dtype=bool)
        if range_m is not None:
            newly_near[common] = ((x <= range_m) != (y <= range_m)) & (np.abs(x-y) > .10)
        if local_change(newly_near): return False
    if rgb_a is not None and rgb_b is not None:
        changed = (np.max(np.abs(rgb_a-rgb_b),axis=-1)>.15) & relevant
        if np.mean(changed)>.20 or local_change(changed): return False
    return True


class SemanticKeyframes:
    def __init__(self,distance=.55,angle=25.,height=.12, *, probe_every=0,max_probes=0, range_m=3., range_margin_m=.25, near_only=True):
        if ((range_m is not None and (not isfinite(range_m) or range_m <= 0))
                or not isfinite(range_margin_m) or range_margin_m < 0):
            raise ValueError("invalid semantic keyframe range or margin")
        if type(near_only) is not bool:
            raise ValueError("semantic keyframe near_only must be boolean")
        self.range_m, self.range_margin_m = range_m, range_margin_m
        # An uncapped object policy must consider image changes at every depth.
        self.near_only = near_only and range_m is not None
        self.policy = "rgbd_semantic_keyframes_v4_near" if self.near_only else "rgbd_semantic_keyframes_v3"
        self.distance=distance
        self.dot=cos(radians(angle)/2.)
        self.height=height
        self.tiles=defaultdict(list)
        if any(type(n) is not int or n < 0 for n in (probe_every,max_probes)):
            raise ValueError("semantic keyframe probe settings must be non-negative integers")
        self.probe_every=probe_every
        self.max_probes=max_probes
        self.redundant_candidates=0
        self.probe_views=0
        self.last_reason=None

    @classmethod
    def from_mapping(cls,mapping):
        cfg=mapping.get("semantic_keyframes",{})
        return cls(probe_every=cfg.get("probe_every",12),max_probes=cfg.get("max_probes",64),
                   range_m=mapping.get("object_evidence",{}).get("sam31_max_range_m",3.),
                   range_margin_m=cfg.get("range_margin_m",.25),near_only=cfg.get("near_only",True))

    def redundant(self):
        self.redundant_candidates+=1
        if (self.probe_every and self.probe_views < self.max_probes and
                self.redundant_candidates % self.probe_every == 0):
            self.probe_views+=1
            self.last_reason="coverage_probe"
            return True
        self.last_reason="redundant_view"
        return False

    def tile(self,p):
        return floor(p[0]/self.distance),floor(p[2]/self.distance)

    def keep(self,camera,depth,rgb=None,priority=False):
        pos=np.asarray(camera["position"],dtype=float)
        quat=np.asarray(camera["rotation_xyzw"],dtype=float)
        quat=quat/np.linalg.norm(quat)
        profile=(depth_profile(depth),rgb)
        if self.near_only:
            profile += (potentially_near(depth,self.range_m+self.range_margin_m),)
        tile=self.tile(pos)
        # Preserve task/instruction observations more densely than routine
        # transit imagery, while filtering repeated spins and revisits.
        distance=self.distance if not priority else min(self.distance,.25)
        dot=self.dot if not priority else max(self.dot,cos(radians(15.)/2.))
        for dx in (-1,0,1):
            for dz in (-1,0,1):
                for old,q,observed in self.tiles[(tile[0]+dx,tile[1]+dz)]:
                    if (abs(pos[1]-old[1])<=self.height and
                        np.linalg.norm(pos[[0,2]]-old[[0,2]])<=distance and
                        abs(np.dot(quat,q))>=dot and
                        similar_observation(profile,observed,self.range_m)):
                        return self.redundant()
        self.last_reason="distinct_view"
        self.tiles[tile].append((pos,quat,profile))
        return True

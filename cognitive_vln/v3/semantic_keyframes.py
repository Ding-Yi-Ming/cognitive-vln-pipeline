"""Conservative semantic sampling: dense RGB-D geometry remains untouched."""
from collections import defaultdict
from math import cos, floor, radians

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


def similar_observation(a,b):
    depth_a,rgb_a=a;depth_b,rgb_b=b
    va=np.isfinite(depth_a)&(depth_a>.1)
    vb=np.isfinite(depth_b)&(depth_b>.1)
    if np.mean(va!=vb)>.12 or local_change(va!=vb): return False
    common=va&vb
    if common.any():
        x,y=depth_a[common],depth_b[common]
        changed = np.zeros(common.shape, dtype=bool)
        changed[common] = np.abs(x-y)>np.maximum(.35,.15*np.minimum(x,y))
        if np.mean(changed[common])>.20 or local_change(changed): return False
        # Keep a view where a coherent surface crosses into the near range.
        newly_near = common & ((depth_a <= 3.) != (depth_b <= 3.)) & (np.abs(depth_a-depth_b) > .10)
        if local_change(newly_near): return False
    if rgb_a is not None and rgb_b is not None:
        changed = np.max(np.abs(rgb_a-rgb_b),axis=-1)>.15
        if np.mean(changed)>.20 or local_change(changed): return False
    return True


class SemanticKeyframes:
    def __init__(self,distance=.55,angle=25.,height=.12, *, probe_every=0,max_probes=0):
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
        return cls(probe_every=cfg.get("probe_every",12),max_probes=cfg.get("max_probes",64))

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
                        similar_observation(profile,observed)):
                        return self.redundant()
        self.last_reason="distinct_view"
        self.tiles[tile].append((pos,quat,profile))
        return True

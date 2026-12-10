"""Conservative visual scan-hole footprint; not a semantic water classifier.

A large near-black connected RGB region with no credible ground return is
not an exploration target. Keep the existing support-boundary semantics:
measured floor, supported treads and executed paths take precedence.
No RGB-only wall, invented height, or unseen extent is added to geometry.
"""
import numpy as np
from PIL import Image
from scipy.ndimage import label, binary_erosion

from ..habitat import camera_points
from .support_boundary import MAX_GROUND_PROBE_M


def scan_hole_mask(rgb, shape, no_return=None):
    """Large connected near-black components, optionally with exact no-hit depth.

    Joint RGB/depth membership precedes connected component sizing, so a
    dark measured floor with scattered depth dropouts is not a scan hole.
    """
    h,w=shape
    im=np.asarray(Image.fromarray(np.asarray(rgb)[...,:3]).resize((w,h),Image.Resampling.BILINEAR))
    dark=np.max(im,axis=-1)<=8
    if no_return is not None:
        if np.shape(no_return)!=shape:
            raise ValueError("scan hole depth must match the depth raster")
        dark &= np.asarray(no_return,dtype=bool)
    if dark.sum()<max(16,int(.02*dark.size)):
        return np.zeros(shape,dtype=bool)
    labels,n=label(dark,np.ones((3,3),bool))
    counts=np.bincount(labels.ravel(),minlength=n+1)
    keep=counts>=max(16,int(np.ceil(.02*dark.size)))
    keep[0]=False
    return keep[labels]


def footprint(rgb, depth, camera, foot, cell, max_depth):
    """Project observed black scan holes, even without a SAM class.

    Large anchored missing regions use the native V8 ground-edge mechanism.
    An unanchored near black/no-return downward ray has only a conservative
    local ground-plane footprint, bounded by the native near-probe range.
    It is never represented as an actual measured point.
    """
    depth=np.asarray(depth).squeeze()
    # Habitat encodes no-hit depth as exactly zero. Max-range clipping,
    # NaN and RGB darkness alone are not positive ground-loss evidence.
    no_return=np.isfinite(depth)&(depth==0)
    if not no_return.any():
        return []
    mask=scan_hole_mask(rgb,depth.shape,no_return)
    if not mask.any():
        return []
    core=binary_erosion(mask,structure=np.ones((3,3),bool))
    if not core.any():
        return []
    # No-return geometry already has the V8 region representation. Reuse it
    # for the anchored part, restricting membership to this observed black mask.
    from .hazards import anchored_missing_water
    cells=anchored_missing_water(mask,depth,camera,foot,cell,max_depth)
    # In the absence of depth, a local downward ray is only a veto footprint
    # at observed foot height, never an obstacle endpoint or new free cell.
    y=float(foot[1])
    origin=np.asarray(camera["position"],float)
    v,u=np.nonzero(core)
    rays=camera_points(u,v,np.ones(len(u)),camera)-origin
    down=(rays[:,1]<-.25*np.linalg.norm(rays,axis=1)) & (origin[1]>y+.05)
    if down.any():
        rays=rays[down]
        t=(y-origin[1])/rays[:,1]
        points=origin+rays*t[:,None]
        ranges=np.linalg.norm(points-origin,axis=1)
        planar=np.linalg.norm(points[:,[0,2]]-origin[[0,2]],axis=1)
        points=points[(t>.1)&(ranges<max_depth)&(planar>=.15)&(planar<=MAX_GROUND_PROBE_M)]
        if len(points):
            keys,counts=np.unique(np.floor(points[:,[0,2]]/cell).astype(int),axis=0,return_counts=True)
            cells.update(tuple(map(int,p)) for p,n in zip(keys,counts) if n>=2)
    return [list(map(int,c)) for c in sorted(cells)]


def replay_black_void(fusion, frame, load_depth, root):
    """Reapply archived world-cell vetoes; no SAM or GPT needed for replay."""
    marks=frame.get("black_void_regions",{})
    if not marks:
        return
    foot=frame["pose"]["position"]
    row=fusion.floor(foot[1])
    for view,cells in marks.items():
        if view not in frame["views"]:
            raise ValueError("black-void evidence must refer to an acquired view")
        if not isinstance(cells,list) or any(not isinstance(c,list) or len(c)!=2 or
                any(type(v) is not int for v in c) for c in cells):
            raise ValueError("invalid black-void cell evidence")
        for cell in cells:
            row["missing_ground"].region[tuple(cell)].add(float(foot[1]))
    fusion.invalidate(row["id"])

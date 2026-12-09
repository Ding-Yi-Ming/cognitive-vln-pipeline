"""Measured horizontal surface recovery for glass-table SAM hypotheses.

Adapt the existing gravity-aligned RGB-D surface/voxel policy: use a
constrained horizontal plane consensus (the horizontal-plane special case
of sample-consensus plane fitting), not dense depth completion. No inferred
points, no official labels, no assumed table height. A transparent prompt
is a hypothesis; native instance review remains mandatory.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt

from ..habitat import camera_points

GLASS_TABLE_PROMPTS = {
    "glass table": "table",
    "glass coffee table": "coffee table",
    "glass dining table": "dining table",
}
PROTOCOL = "measured_glass_table_horizontal_surface_v1"

def material_hint(item):
    """Preserve material even when a plain table prompt won SAM mask NMS."""
    labels = [item.get("proposal_hint"), item.get("category")]
    labels += [a.get("category") for key in ("proposal_alternatives", "alternative_categories")
               for a in item.get(key, []) if isinstance(a, dict)]
    return next((s for s in labels if s in GLASS_TABLE_PROMPTS), None)

def _planes(xyz, voxel=.025, band=.035):
    """Return measured horizontal planar bands, ranked by occupied area.

    Histogram proposals followed by geometric inlier/normal checks avoid
    choosing the most numerous raw pixels (usually the transmitted floor).
    Each point is assigned to at most one retained band.
    """
    if len(xyz)<12:
        return []
    heights=xyz[:,1]
    origin=float(heights.min())
    bins=np.floor((heights-origin)/voxel).astype(int)
    hist=np.bincount(bins)
    score=np.convolve(hist,np.ones(3,dtype=int),mode="same")
    if len(score)!=len(hist):
        score=hist
    seen=np.zeros(len(xyz),bool)
    planes=[]
    for k in np.argsort(-score,kind="stable")[:48]:
        if score[k]<12: break
        near=np.abs(heights-(origin+(k+.5)*voxel))<=band
        near &= ~seen
        if near.sum()<12: continue
        level=float(np.median(heights[near]))
        keep=(np.abs(heights-level)<=band)&~seen
        if keep.sum()<12: continue
        points=xyz[keep]
        # Use metric area rather than perspective-dependent pixel count.
        cells=np.unique(np.floor(points[:,[0,2]]/voxel).astype(int),axis=0)
        if len(cells)<12: continue
        bounds=np.quantile(points,[.05,.95],axis=0)
        span=bounds[1]-bounds[0]
        if min(span[0],span[2])<.12: continue
        cov=np.cov(points.T)
        eig,axes=np.linalg.eigh(cov)
        if eig[1]<1e-5 or abs(axes[1,0])<.94: continue
        seen |= keep
        planes.append({"level":level,"area":len(cells)*voxel**2,
                       "span":span.tolist(),"bounds":bounds.tolist(),"keep":keep})
    return planes

def recover(depth,v,u,valid,camera,max_depth):
    """Recover only actual table-plane returns from a glass hypothesis.

    A measured broad surrounding floor is required, so a missing floor or a
    degenerate camera cannot turn arbitrary background into a tabletop.
    Returns a bool mask over original polygon pixels and an audit. Does not
    modify depth, add points, or alter ordinary furniture thresholds.
    """
    valid=valid & np.isfinite(depth[v,u]) & (depth[v,u]>.15) & (depth[v,u]<max_depth)
    ids=np.flatnonzero(valid)
    audit={"method":PROTOCOL,"mask_pixels":len(u),"valid_depth_pixels":len(ids)}
    if len(ids)<12:
        return None,{**audit,"reason":"no_measured_glass_surface"}
    xyz=camera_points(u[ids],v[ids],depth[v[ids],u[ids]],camera)
    planes=_planes(xyz)
    if not planes:
        return None,{**audit,"reason":"no_horizontal_surface"}
    mask=np.zeros(depth.shape,bool); mask[v,u]=True
    # Use measured surroundings, not a nominal camera height or GT floor.
    radius=max(4,round(.12*max(np.ptp(u),np.ptp(v))))
    ring=(distance_transform_edt(~mask)<=radius)&~mask
    ring &= np.isfinite(depth)&(depth>.15)&(depth<max_depth)
    rv,ru=np.nonzero(ring)
    if len(ru)>24000:
        i=np.linspace(0,len(ru)-1,24000).astype(int);rv,ru=rv[i],ru[i]
    around=camera_points(ru,rv,depth[rv,ru],camera) if len(ru) else np.empty((0,3))
    support=_planes(around)
    # A floor must be a broad measured horizontal patch below the target,
    # not a hand-picked furniture height. Retain the lowest locally observed
    # broad patch; if absent leave the hypothesis unresolved.
    floor_candidates=[p for p in support if p["area"]>=.055 and min(p["span"][0],p["span"][2])>=.24]
    if not floor_candidates:
        return None,{**audit,"reason":"no_measured_local_floor"}
    floor=min(floor_candidates,key=lambda p:p["level"])
    candidates=[p for p in planes if p["level"]>floor["level"]+.12 and p["area"]>=.012]
    if not candidates:
        return None,{**audit,"floor_y":floor["level"],"reason":"only_background_or_floor"}
    # Larger measured surface first, with foreground median range as the tie
    # breaker. No point on the floor can enter this branch.
    def rank(p):
        q=xyz[p["keep"]]
        return (p["area"],-float(np.median(np.linalg.norm(q-np.asarray(camera["position"]),axis=1))))
    p=max(candidates,key=rank)
    out=np.zeros(len(u),bool);out[ids[p["keep"]]]=True
    q=xyz[p["keep"]]
    audit.update(floor_y=floor["level"],plane_y=p["level"],measured_plane_area_m2=p["area"],
                 measured_plane_span_m=p["span"],depth_supported_pixels=int(out.sum()),
                 depth_supported_fraction=float(out.mean()),
                 median_range_m=float(np.median(np.linalg.norm(q-np.asarray(camera["position"]),axis=1))),
                 plane_candidates=[{k:x for k,x in r.items() if k!="keep"} for r in candidates],
                 reason="measured_horizontal_surface")
    return out,audit

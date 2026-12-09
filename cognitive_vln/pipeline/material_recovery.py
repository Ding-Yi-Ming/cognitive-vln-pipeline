"""Conservative special handling of measured RGB-D surfaces.

Horizontal tables reuse transparent_surface.recover. Vertical front surfaces
adapt the paired-edge logic of v2.hazards.glass_boundary without fabricating
interior geometry or requiring floor contact. Compact and thin shapes use
the existing DepthQuality graph over a measured foreground subset.

These are mapping adaptations, not a trained transparent-depth completion
model. Only acquired depth samples enter the output mask.
"""
from dataclasses import replace

import numpy as np
from scipy.ndimage import distance_transform_edt

from ..habitat import camera_points
from .transparent_surface import recover as horizontal_recovery

PROTOCOL = "material_measured_surface_v1"


def vertical_recovery(depth,v,u,valid,camera,max_depth):
    mask=np.zeros(depth.shape,bool)
    mask[v,u]=True
    good=mask & np.isfinite(depth) & (depth>.15) & (depth<max_depth)
    exterior=(~mask)&np.isfinite(depth)&(depth>.15)&(depth<max_depth)
    if not exterior.any():
        return None,{"method":PROTOCOL,"profile":"vertical","reason":"no_exterior_depth_reference"}
    distance,nearest=distance_transform_edt(~exterior,return_indices=True)
    # A fitted plane alone is insufficient: a wall behind glass is also
    # planar. Require positive foreground contrast along some measured edges.
    pairs=[]
    contrast=[]
    # Both returns must lie INSIDE the object outline, close to opposite
    # sides of the same contiguous silhouette, not on arbitrary neighbors.
    for row in np.flatnonzero(mask.any(axis=1)):
        cols=np.flatnonzero(mask[row])
        if len(cols)<5 or len(cols)<.80*(cols[-1]-cols[0]+1):
            continue
        band=max(2,min(16,int(np.ceil(.12*(cols[-1]-cols[0]+1)))))
        left=cols[(cols<cols[0]+band)&good[row,cols]]
        right=cols[(cols>cols[-1]-band)&good[row,cols]]
        if not len(left) or not len(right):
            continue
        a,b=int(left[0]),int(right[-1])
        dl,dr=float(depth[row,a]),float(depth[row,b])
        apparent=(b-a)*min(dl,dr)/camera["fx"]
        if abs(dl-dr)>max(.12,1.5*apparent+.08):
            continue
        pairs.append((row,a,b))
        flags=[]
        for col,z in ((a,dl),(b,dr)):
            yy,xx=nearest[:,row,col]
            flags.append(distance[row,col]<=max(3,band*2) and
                         depth[yy,xx]-z>max(.045,3*z/camera["fx"]))
        contrast.append(any(flags))
    audit={"method":PROTOCOL,"profile":"vertical","paired_rows":len(pairs)}
    if len(pairs)<6:
        return None,{**audit,"reason":"insufficient_measured_edge_pairs"}
    if sum(contrast)<max(3,int(np.ceil(.25*len(pairs)))):
        return None,{**audit,"reason":"no_foreground_edge_contrast"}
    rr,ll,rt=np.asarray(pairs).T
    left=camera_points(ll,rr,depth[rr,ll],camera)
    right=camera_points(rt,rr,depth[rr,rt],camera)
    lmed,rmed=np.median(left[:,[0,2]],axis=0),np.median(right[:,[0,2]],axis=0)
    axis=rmed-lmed
    span=float(np.linalg.norm(axis))
    if not .12<=span<=5.:
        return None,{**audit,"reason":"edge_span_invalid"}
    normal=np.array([-axis[1],axis[0]])/span
    err=np.maximum(abs((left[:,[0,2]]-lmed)@normal),
                   abs((right[:,[0,2]]-lmed)@normal))
    inlier=err<=.045
    if inlier.sum()<6 or inlier.mean()<.65:
        return None,{**audit,"reason":"inconsistent_edge_plane"}
    edges=np.concatenate([left[inlier],right[inlier]])
    height=float(np.ptp(edges[:,1]))
    if height<.10:
        return None,{**audit,"reason":"insufficient_vertical_support"}
    ids=np.flatnonzero(valid)
    if len(ids)<12:
        return None,{**audit,"reason":"insufficient_measured_returns"}
    xyz=camera_points(u[ids],v[ids],depth[v[ids],u[ids]],camera)
    signed=abs((xyz[:,[0,2]]-lmed)@normal)
    keep=signed<=.045
    if keep.sum()<12:
        return None,{**audit,"reason":"insufficient_plane_returns"}
    q=xyz[keep]
    # Do not expand the edge plane to the unmeasured object interior.
    vox=np.unique(np.floor(q/.025).astype(int),axis=0)
    if len(vox)<12:
        return None,{**audit,"reason":"insufficient_metric_support"}
    out=np.zeros(len(u),bool);out[ids[keep]]=True
    return out,{**audit,"reason":"measured_vertical_edge_surface",
                "surface_voxels":int(len(vox)),"edge_span_m":span,"edge_height_m":height,
                "depth_supported_pixels":int(out.sum()),"depth_supported_fraction":float(out.mean()),
                "median_range_m":float(np.median(np.linalg.norm(q-np.asarray(camera["position"]),axis=1)))}


def foreground_recovery(depth,v,u,valid,camera,max_depth,quality,policy,profile):
    """Use local foreground/background depth discontinuity and native graph.

    A sparse return must be closer than nearby measured exterior background.
    This is deliberately conservative: no foreground contrast, no recovery.
    A single reflective return is never enough to certify an object.
    """
    mask=np.zeros(depth.shape,bool);mask[v,u]=True
    exterior=(~mask)&np.isfinite(depth)&(depth>.15)&(depth<max_depth)
    audit={"method":PROTOCOL,"profile":profile}
    if not exterior.any():
        return None,{**audit,"reason":"no_measured_exterior"}
    distance,nearest=distance_transform_edt(~exterior,return_indices=True)
    rv,ru=nearest[:,v,u]
    z=depth[v,u]
    background=depth[rv,ru]
    # Allow a local ring, not unrelated geometry elsewhere in the image.
    width=max(3,round(.20*max(np.ptp(v),np.ptp(u))))
    margin=np.maximum(.045,3*z/min(camera["fx"],camera["fy"]))+3*quality.sigma(z)
    foreground=valid & (distance[v,u]<=width) & ((background-z)>margin)
    if foreground.sum()<12:
        return None,{**audit,"reason":"insufficient_measured_foreground"}
    # Reuse native 3D neighbor graph, component filter and noise model.
    # Only this geometrically prefiltered risk branch relaxes pixel fraction.
    sparse=replace(quality,min_fraction=1e-6,min_pixels=max(12,quality.min_pixels))
    keep,detail,problem=sparse(depth,v,u,foreground,camera,
                               {**policy,"min_depth_fraction":1e-6})
    if problem or keep.sum()<12:
        return None,{**detail,**audit,"reason":"foreground_component_unresolved"}
    xyz=camera_points(u[keep],v[keep],z[keep],camera)
    vox=np.unique(np.floor(xyz/.025).astype(int),axis=0)
    if len(vox)<8 or np.linalg.norm(np.ptp(xyz,axis=0))<.045:
        return None,{**detail,**audit,"reason":"foreground_metric_support_unresolved"}
    return keep,{**detail,**audit,"reason":"measured_sparse_foreground",
                 "surface_voxels":int(len(vox))}


def recover_material(item,depth,v,u,valid,camera,max_depth,quality,policy):
    profile=item.get("surface_risk_profile")
    if profile=="horizontal":
        return horizontal_recovery(depth,v,u,valid,camera,max_depth)
    if profile=="vertical":
        return vertical_recovery(depth,v,u,valid,camera,max_depth)
    if profile in {"compact","thin"}:
        return foreground_recovery(depth,v,u,valid,camera,max_depth,quality,policy,profile)
    return None,{"method":PROTOCOL,"reason":"unsupported_profile"}


def sparse_support_verified(obs):
    q=obs.get("depth_quality",{})
    return (bool(obs.get("surface_risk_profile")) and q.get("method")==PROTOCOL
            and ((q.get("reason")=="measured_vertical_edge_surface" and q.get("surface_voxels",0)>=12)
                 or (q.get("reason")=="measured_sparse_foreground" and q.get("surface_voxels",0)>=8))
            and obs.get("depth_supported_pixels",0)>=12)

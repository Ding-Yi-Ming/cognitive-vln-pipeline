"""Independent RGB-D threshold localization checks for semantic portal proposals."""
from math import isfinite, dist
import numpy as np
from ..habitat import camera_points
from .evidence_registry import valid_pose

def pose_key(camera):
    pose=valid_pose(camera)
    if not pose:return None
    q=pose["rotation_xyzw"]
    if next((x for x in q if abs(x)>1e-8),1.)<0:q=[-x for x in q]
    return tuple(round(x,4) for x in [*pose["position"],*q])

def threshold_check(record, pixels, views, depth_for, tolerance=.35):
    """Verify annotated floor threshold pixels with measured depth, not just a free ray."""
    if not isfinite(tolerance) or tolerance<=0:raise ValueError("invalid portal tolerance")
    point=record["position"]; support=[]; errors=[]; seen=set(); details={}
    for ref in record["evidence_refs"]:
        row=views.get(ref)
        uv=pixels.get(ref) if isinstance(pixels,dict) else None
        if row is None:
            details[ref]={"status":"missing_view"};continue
        camera=row[3];key=pose_key(camera)
        if key is None or key in seen:
            details[ref]={"status":"missing_or_repeated_pose"};continue
        if (not isinstance(uv,list) or len(uv)!=2 or
                any(type(x) not in (int,float) or not isfinite(x) or not 0<=x<=1 for x in uv)):
            details[ref]={"status":"missing_threshold_pixel"};continue
        depth=depth_for(ref)
        if depth is None or getattr(depth,"ndim",0)!=2:
            details[ref]={"status":"missing_depth"};continue
        h,w=depth.shape
        if (w,h)!=(camera.get("width"),camera.get("height")) or any(
                type(camera.get(k)) not in (int,float) or not isfinite(camera[k])
                for k in ("fx","fy","cx","cy")) or min(camera["fx"],camera["fy"])<=0:
            details[ref]={"status":"invalid_intrinsics"};continue
        u,v=round(uv[0]*(w-1)),round(uv[1]*(h-1))
        # First require proposed ground point to project into this measured view.
        local=np.asarray(point)-np.asarray(camera["position"])
        axis=-np.asarray(camera["rotation_xyzw"][:3]);qw=camera["rotation_xyzw"][3]
        local=local+2*np.cross(axis,np.cross(axis,local)+qw*local)
        z=-local[2]
        if z<=.02:
            details[ref]={"status":"behind_camera"};continue
        pu=camera["fx"]*local[0]/z+camera["cx"]
        pv=camera["cy"]-camera["fy"]*local[1]/z
        if not (0<=pu<w and 0<=pv<h):
            details[ref]={"status":"outside_image"};continue
        value=float(depth[v,u])
        if not isfinite(value) or value<=.12:
            details[ref]={"status":"invalid_depth"};continue
        measured=camera_points(np.array([u]),np.array([v]),np.array([value]),camera)[0].tolist()
        error=dist(measured,point);errors.append(error)
        details[ref]={"status":"supported" if error<=tolerance else "position_mismatch",
                      "measured_xyz":measured,"error_m":round(error,4)}
        if error<=tolerance:
            seen.add(key);support.append(ref)
    sides=sorted({rid for ref in support for rid in views[ref][4] if rid in record["connections"]})
    side_ok=set(record["connections"])<=set(sides)
    ready=len(support)>=2 and side_ok
    return {"image_geometry_consistency":"supported" if len(support)>=2 else "needs_review",
            "camera_side_consistency":"supported" if side_ok else "needs_review",
            "candidate_position_error_m":max(errors) if errors else None,
            "cross_region_edge_support":"unchecked","motion_verification":"unknown",
            "binding_status":"candidate" if ready else "needs_review",
            "supporting_refs":support,"camera_sides":sides,"details":details,
            "tolerance_m":tolerance}

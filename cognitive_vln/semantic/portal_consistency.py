"""Independent RGB-D threshold localization checks for semantic portal proposals."""
from math import isfinite, dist, hypot
import numpy as np
from ..habitat import camera_points
from .evidence_registry import valid_pose

def pose_key(camera):
    pose=valid_pose(camera)
    if not pose:return None
    q=pose["rotation_xyzw"]
    if next((x for x in q if abs(x)>1e-8),1.)<0:q=[-x for x in q]
    return tuple(round(x,4) for x in [*pose["position"],*q])

def threshold_check(record, pixels, views, depth_for, tolerance=.35, *,
                    pixel_tolerance_px=8., depth_tolerance_m=.20,
                    min_distinct_camera_poses=2, min_distinct_camera_sides=2,
                    depth_window_radius=1, min_stable_fraction=.67):
    """Verify annotated floor threshold pixels with measured depth, not just a free ray."""
    if any(type(v) not in (int,float) or not isfinite(v) or v<=0
           for v in (tolerance,pixel_tolerance_px,depth_tolerance_m)):
        raise ValueError("invalid portal tolerance")
    if (type(min_distinct_camera_poses) is not int or min_distinct_camera_poses<2
            or type(min_distinct_camera_sides) is not int or min_distinct_camera_sides<2
            or type(depth_window_radius) is not int or depth_window_radius<1
            or not .5<=min_stable_fraction<=1):
        raise ValueError("invalid portal evidence requirements")
    point=record["position"]; support=[]; errors=[]; pixel_errors=[]; depth_errors=[]
    seen=set(); details={}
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
        pixel_error=hypot(u-pu,v-pv)
        pixel_errors.append(pixel_error)
        detail={"pixel_projection_error_px":round(pixel_error,4),
                "projected_pixel":[float(pu),float(pv)],"label_pixel":[u,v]}
        if pixel_error>pixel_tolerance_px:
            details[ref]={**detail,"status":"pixel_projection_mismatch"};continue
        patch=np.asarray(depth[max(0,v-depth_window_radius):min(h,v+depth_window_radius+1),
                               max(0,u-depth_window_radius):min(w,u+depth_window_radius+1)],dtype=float)
        valid=patch[np.isfinite(patch)&(patch>.12)]
        if valid.size<max(3,patch.size*min_stable_fraction):
            details[ref]={**detail,"status":"insufficient_local_depth"};continue
        median=float(np.median(valid))
        stable=valid[np.abs(valid-median)<=depth_tolerance_m]
        center=float(depth[v,u])
        if (stable.size<patch.size*min_stable_fraction or not isfinite(center)
                or center<=.12 or abs(center-median)>depth_tolerance_m):
            details[ref]={**detail,"status":"unstable_local_depth"};continue
        value=float(np.median(stable))
        depth_error=abs(value-z)
        depth_errors.append(depth_error)
        detail.update(depth_consistency_error_m=round(depth_error,4),
                      local_depth_m=value,expected_depth_m=float(z),
                      stable_depth_fraction=round(stable.size/patch.size,4))
        if depth_error>depth_tolerance_m:
            details[ref]={**detail,"status":"depth_projection_mismatch"};continue
        measured=camera_points(np.array([u]),np.array([v]),np.array([value]),camera)[0].tolist()
        error=dist(measured,point);errors.append(error)
        details[ref]={**detail,"status":"supported" if error<=tolerance else "position_mismatch",
                      "measured_xyz":measured,"error_m":round(error,4)}
        if error<=tolerance:
            seen.add(key);support.append(ref)
    sides=sorted({rid for ref in support for rid in views[ref][4] if rid in record["connections"]})
    required_sides=min(min_distinct_camera_sides,len(set(record["connections"])))
    side_ok=bool(required_sides) and len(sides)>=required_sides and set(record["connections"])<=set(sides)
    ready=len(support)>=min_distinct_camera_poses and side_ok
    return {"image_geometry_consistency":"supported" if ready else "needs_review",
            "camera_side_consistency":"supported" if side_ok else "needs_review",
            "candidate_position_error_m":max(errors) if errors else None,
            "pixel_projection_error_px":max(pixel_errors,default=None),
            "depth_consistency_error_m":max(depth_errors,default=None),
            "cross_region_edge_support":"unchecked","geometric_crossing_support":"unchecked",
            "motion_verification":"unknown","motion_verification_status":"unknown",
            "binding_status":"candidate" if ready else "needs_review",
            "supporting_refs":support,"camera_sides":sides,"details":details,
            "tolerance_m":tolerance,"pixel_tolerance_px":pixel_tolerance_px,
            "depth_tolerance_m":depth_tolerance_m,
            "min_distinct_camera_poses":min_distinct_camera_poses,
            "min_distinct_camera_sides":min_distinct_camera_sides}

def threshold_settings(config):
    """Development starting values; a calibration manifest must precede acceptance."""
    cfg=config.get("spatial_understanding",{})
    return {"tolerance":cfg.get("portal_position_tolerance_m",.35),
            "pixel_tolerance_px":cfg.get("portal_pixel_tolerance_px",8.),
            "depth_tolerance_m":cfg.get("portal_depth_tolerance_m",.20),
            "min_distinct_camera_poses":cfg.get("min_distinct_camera_poses",2),
            "min_distinct_camera_sides":cfg.get("min_distinct_camera_sides",2)}

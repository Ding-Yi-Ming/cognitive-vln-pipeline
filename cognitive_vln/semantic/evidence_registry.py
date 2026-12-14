"""Per-view evidence, with camera and base poses kept independent."""
from math import isfinite, sqrt

def valid_pose(value):
    if not isinstance(value, dict):
        return None
    p, q = value.get("position"), value.get("rotation_xyzw")
    if not isinstance(p, (list, tuple)) or not isinstance(q, (list, tuple)) or len(p)!=3 or len(q)!=4:
        return None
    if any(type(v) not in (int,float) or not isfinite(v) for v in [*p,*q]):
        return None
    if abs(sqrt(sum(v*v for v in q))-1)>.01:
        return None
    return {"position":list(p),"rotation_xyzw":list(q)}

def evidence_registry(frames):
    rows={}
    for fid,frame in sorted(frames.items()):
        for view,item in sorted(frame.get("views",{}).items()):
            ref=f"{fid}:{view}"
            camera=item.get("camera") or {}
            pose=valid_pose(camera)
            keys=("fx","fy","cx","cy","width","height")
            intrinsics={k:camera.get(k) for k in keys}
            if (any(type(v) not in (int,float) or not isfinite(v) for v in intrinsics.values())
                    or min(intrinsics[k] for k in ("fx","fy","width","height"))<=0):
                intrinsics=None
            rows[ref]={"ref":ref,"frame_id":fid,"view":view,"rgb_path":item.get("rgb"),
                       "depth_path":item.get("depth"),"rgb_role":item.get("rgb_role"),
                       "robot_pose_world":valid_pose(frame.get("pose")),"camera_pose_world":pose,
                       "camera_intrinsics":intrinsics,
                       "pose_source":"archived_rgbd_camera" if pose else "missing_camera_pose",
                       "camera_floor_id":None,"camera_grid_cell":None,
                       "geometry_anchor_node":None,"camera_region":None}
    return rows

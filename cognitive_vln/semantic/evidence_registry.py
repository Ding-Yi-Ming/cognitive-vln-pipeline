"""Per-view evidence, with camera and base poses kept independent."""
from math import isfinite, sqrt
from ..io import file_digest, relpath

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

def evidence_registry(frames, *, root=None, verified_hashes=None):
    """Register immutable per-view provenance; optional root verifies file bytes."""
    rows={}; hashes={}
    def checksum(name):
        if root is None or not isinstance(name,str) or not name:
            return None
        if name not in hashes:
            try:
                path=relpath(root,name)
                if verified_hashes is None:hashes[name]=file_digest(path)
                else:
                    from .verified_artifacts import verified_digest
                    hashes[name]=verified_digest(path,verified_hashes)
            except (OSError,ValueError):hashes[name]=None
        return hashes[name]
    for fid,frame in sorted(frames.items()):
        for view,item in sorted(frame.get("views",{}).items()):
            ref=f"{fid}:{view}"
            camera=item.get("camera") or {}
            historical=item.get("source")=="matterport3d_original_rgbd"
            pose=None if historical else valid_pose(camera)
            keys=("fx","fy","cx","cy","width","height")
            intrinsics={k:camera.get(k) for k in keys}
            if (any(type(v) not in (int,float) or not isfinite(v) for v in intrinsics.values())
                    or min(intrinsics[k] for k in ("fx","fy","width","height"))<=0
                    or any(int(intrinsics[k])!=intrinsics[k] for k in ("width","height"))
                    or not 0<=intrinsics["cx"]<intrinsics["width"]
                    or not 0<=intrinsics["cy"]<intrinsics["height"]):
                intrinsics=None
            from ..mapping.processing_ledger import evidence_id
            canonical_ref=f"{frame.get('geometry_reused_from') or fid}:{view}"
            rows[ref]={"ref":ref,"canonical_ref":canonical_ref,"evidence_id":evidence_id(canonical_ref,item.get("source") or "measured_capture"),"frame_id":fid,"view":view,"rgb_path":item.get("rgb"),
                       "depth_path":item.get("depth"),"rgb_role":item.get("rgb_role"),
                       "robot_pose_world":valid_pose(frame.get("pose")),"camera_pose_world":pose,
                       "camera_intrinsics":intrinsics,
                       "source":item.get("source") or "measured_capture",
                       "timestamp":item.get("timestamp",frame.get("timestamp")),
                       "rgb_sha256":checksum(item.get("rgb")),"depth_sha256":checksum(item.get("depth")),
                       "files_checked":root is not None,
                       "pose_source":"historical_photo_visual_only" if historical else
                                     ("archived_rgbd_camera" if pose else "missing_camera_pose"),
                       "camera_floor_id":None,"camera_grid_cell":None,
                       "geometry_anchor_node":None,"camera_region":None}
    return rows

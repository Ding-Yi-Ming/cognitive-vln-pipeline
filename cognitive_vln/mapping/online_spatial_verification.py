"""Native evidence checks of GPT proposals; never infer traversal from pixels."""
from math import dist
from ..io import relpath,file_digest
from ..semantic.candidate_resolver import evidence_matches
from ..semantic.portal_consistency import threshold_settings,pose_key
from ..semantic.spatial_understanding import _measured_threshold
from .room_knowledge_state import physical
from .build import load_depth

def verify_online_spatial(state,request,root,config):
    tool=request["tool"]
    targets=state["working_regions"] if tool=="spatial_understanding" else state["working_portals"]
    ids=request.get("target_region_ids" if tool=="spatial_understanding" else "target_portal_ids",[])
    index=state["evidence_index"];checks={}
    settings=threshold_settings(config)
    for ident in ids:
        proposal=targets[ident];views=[];points=[];seen=set()
        for ref in request["frame_refs"]:
            row=index.get(ref,{})
            if not physical(row) or not evidence_matches(proposal,ref,row):continue
            try:
                if file_digest(relpath(root,row["rgb_path"]))!=row["rgb_sha256"] or file_digest(relpath(root,row["depth_path"]))!=row["depth_sha256"]:continue
                camera={**row["camera_pose_world"],**row["camera_intrinsics"]}
                depth=load_depth(relpath(root,row["depth_path"]))
                key=pose_key(camera)
                if key is None or key in seen:continue
                seen.add(key)
                if tool=="portal_verification":
                    uv=proposal.get("threshold_pixels",{}).get(ref)
                    if uv is None:continue
                    point=_measured_threshold(uv,camera,depth,settings["depth_tolerance_m"])
                    if point is None:continue
                    points.append(point)
                views.append(ref)
            except (OSError,ValueError,TypeError,KeyError):continue
        consistent=bool(points) and all(dist(a,b)<=settings["tolerance"] for a in points for b in points)
        checks[ident]={"evidence_refs":views,"geometry_status":"pending","motion_status":"unknown",
            "status":("measured_candidate" if consistent else "unresolved") if tool=="portal_verification" else ("measured_candidate" if views else "unresolved"),
            "threshold_candidates":points,"distinct_pose_count":len(views)}
    return {"status":"observed" if checks and all(v["status"]=="measured_candidate" for v in checks.values()) else "unresolved",
            "spatial_checks":checks,"views":[]}

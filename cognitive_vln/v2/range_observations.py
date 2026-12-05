"""Replayable range packets, independent of the RGB images used for semantics."""
import numpy as np

from ..io import relpath

EVIDENCE_PROTOCOL = "range_visible_ground_regions_v8"


def make_fusion(cfg):
    from .geometry import Fusion
    m,s=cfg["mapping"],cfg["sensors"]
    return Fusion(m["cell_m"],s["radius_m"],m["safety_margin_m"],
                  m["max_depth_m"],s.get("agent_height_m",1.5))


def capture_clouds(fusion, clouds, folder, root, foot):
    records=[]
    for i,cloud in enumerate(clouds):
        source=cloud["source"]
        if source not in {"lidar","ground_depth"}:
            raise ValueError("unrecognized range source")
        points=np.asarray(cloud["points"],dtype=np.float32).reshape(-1,3)
        points=points[np.isfinite(points).all(axis=1)]
        # Preserve observed endpoints, not voxel centres or fabricated fills.
        if len(points):
            _,idx=np.unique(np.floor(points/.04).astype(np.int64),axis=0,return_index=True)
            points=points[np.sort(idx)]
        origin=np.asarray(cloud["origin"],dtype=float)
        if origin.shape!=(3,) or not np.isfinite(origin).all():
            raise ValueError("invalid range sensor origin")
        path=folder/f"range_{i}.npz"
        packet={"points":points}
        record={"source":source,"origin":origin.tolist(),"points":str(path.relative_to(root)),
                "provenance":"simulated_metric_depth_sector"}
        if source=="ground_depth" and "depth" in cloud:
            packet["depth"]=np.asarray(cloud["depth"],dtype=np.float32)
            record["depth_camera"]=cloud["depth_camera"]
            row=fusion.floor(foot[1])
            row["missing_ground"].observe_depth(packet["depth"],record["depth_camera"],foot)
            fusion.invalidate(row["id"])
        np.savez_compressed(path,**packet)
        records.append(record)
        # Dense range endpoints are sufficient for obstacles and support.
        # Ground-facing RGB-D contributes local body-height ray evidence too.
        fusion.observe_points(points,origin,foot,source=source,raycast=source!="lidar")
    return records


def replay_clouds(fusion, frame, root):
    for record in frame.get("range_observations",[]):
        if record["source"] not in {"lidar","ground_depth"}:
            raise ValueError("unrecognized range source")
        with np.load(relpath(root,record["points"]),allow_pickle=False) as packet:
            points=packet["points"]
            if "depth_camera" in record:
                if record["source"]!="ground_depth" or "depth" not in packet:
                    raise ValueError("ground probe depth and calibrated camera must be paired")
                foot=frame["pose"]["position"]
                row=fusion.floor(foot[1])
                row["missing_ground"].observe_depth(packet["depth"],record["depth_camera"],foot)
                fusion.invalidate(row["id"])
        fusion.observe_points(points,record["origin"],frame["pose"]["position"],
                              source=record["source"],raycast=record["source"]!="lidar")


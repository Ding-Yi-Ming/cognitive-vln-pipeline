"""Only current visual observations can seed a stair inspection."""
from math import dist
from ..io import relpath
from .semantic_cuts import project


def project_reports(reports, state, request, root):
    from .build import load_depth
    result = []
    survey = set((request.get("route_survey") or {}).get("frames", {}).values())
    for report in reports:
        row = state["evidence_index"].get(report.ref, {})
        current = row.get("frame_id") == request["frame"] or (
            row.get("frame_id") in survey and row.get("view") == "front")
        if (report.ref not in request["joint_evidence_refs"] or not current
                or row.get("source") == "matterport3d_original_rgbd" or not row.get("rgb_sha256")
                or not row.get("robot_pose_world")):
            raise ValueError("stair_reports require a current measured RGB ref")
        mark = report.model_dump()
        try:
            if not row.get("depth_sha256"):
                raise ValueError("missing depth")
            depth = load_depth(relpath(root, row["depth_path"])).squeeze()
            x,z = project(row, [report.point], depth)[0]
            mark["position"] = [x, row["robot_pose_world"]["position"][1], z]
        except (OSError, KeyError, TypeError, ValueError):
            mark["pending"] = "unverified landing depth"
        result.append(mark)
    return result


def entrances(state):
    marks = []
    for decision in state["joint_decisions"].values():
        for mark in decision.get("stair_measurements", []):
            if "position" in mark and not any(m["direction"] == mark["direction"] and
                    dist(m["position"], mark["position"]) < .35 for m in marks):
                marks.append(mark)
    return marks


def near_entrance(marks, point, direction):
    return any(m["direction"] == direction and abs(m["position"][1]-point[1]) <= .15
               and dist(m["position"][::2], point[::2]) <= .75 for m in marks)

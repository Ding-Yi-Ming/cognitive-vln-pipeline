"""Offline, instance-level visual review for native SAM/Boxer boxes.

No masks, benchmark annotations, fabricated surfaces or model-written XYZ.
All candidates and decisions survive in the audit; only independently
confirmed, depth-supported candidates enter the navigable object layer.
"""
from collections import Counter, defaultdict
from functools import lru_cache
import json
from math import ceil
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from ..habitat import camera_points
from ..io import read_json, relpath, write_json, append_jsonl
from ..worker import ModelWorker
from ..pipeline.teacher import TeacherError
from ..v2.landmark_tiers import is_core_review_category, core_risk_needs_visual_review, mandatory_gpt_category
from ..v2.object_vocabulary import known_object_category, KNOWN_OBJECTS
from ..v2.teacher_mapping import MappingTeacher
from .boxer_boxes import camera_pose, depth_image, get_view, intrinsics, WORLD
from .review_cache import review_settings
from .semantic_keyframes import pose_signature

PROTOCOL = "boxer_independent_qwen_gpt_box_review_v1"
PROMPT = """Review each proposed physical object independently using its labeled RGB images.
Yellow rectangles are the original SAM 2D detections; cyan wireframe is the projection of the
SAME fused 3D candidate. A rectangle is not a mask. Objects behind/in front of the target,
reflections in television/mirrors, walls and furniture fragments are NOT separate instances.
Multiple yellow boxes may denote different objects incorrectly fused; if mixed, mark uncertain.
Identify the short ordinary English category from actual pixels; detector votes are hypotheses,
not truth. Correct labels when evidence permits (e.g. TV stand, not desk). A single clear
depth-supported view is enough; never reject merely because only one view exists, an object is
partially occluded, or the box is smaller than the entire object. Preserve real independent
objects even if a duplicate is possible. Reject only clearly false/non-object proposals.
Check whether the projected cyan box localizes the same physical object, not a nearby surface
or reflected object. It need not perfectly cover the object. If localization is unsupported,
mark geometry uncertain. Do not invent coordinates, hidden objects or unseen views.
For EACH supplied ID, return exactly one JSON record:
{"objects":{"ID":{"status":"confirmed|uncertain|rejected","category":null,
"geometry":"supported|uncertain|not_applicable","evidence_refs":["frame:view"]}}}
Confirmed requires a specific category from the supplied allowed_categories; use uncertain
when no supported category fits. Uncertain/rejected require null.
Use supported geometry only for a confirmed object. Cite only displayed refs for that ID,
and cite at least one. No other fields or prose."""


def settings(config):
    opt = config.get("mapping", {}).get("boxer", {}).get("review", {})
    cfg = {"enabled": False, "qwen_model": "Qwen3.5-9B", "model_root": "models",
           "model_python": ".model/bin/python", "gpt_model": None,
           "batch_size": 4, "views_per_instance": 5, "qwen_max_new_tokens": 2048,
           "gpt_max_output_tokens": 4096, "timeout_s": 900, "gpt_scope": "core_and_uncertain",
           **opt}
    if type(cfg["enabled"]) is not bool or cfg["gpt_scope"] not in {"all", "core_and_uncertain"}:
        raise ValueError("invalid Boxer review policy")
    if cfg["qwen_model"] not in {"Qwen3.5-9B", "Qwen3.8-27B"}:
        raise ValueError("unsupported Qwen instance review model")
    for key in ("batch_size", "views_per_instance", "qwen_max_new_tokens", "gpt_max_output_tokens", "timeout_s"):
        if type(cfg[key]) is not int or cfg[key] <= 0:
            raise ValueError(f"invalid Boxer review {key}")
    return cfg


def depth_support(depth, camera, rect, box):
    """Count observed RGB-D points consistent with the candidate's true OBB.

    Not a segmentation or a proof of identity: the reviewer still examines RGB.
    Count only measured depth inside the actual source query, with a 10cm
    tolerance for sparse observations, calibration and learned size error.
    """
    if depth.shape != (camera["height"], camera["width"]):
        raise ValueError("registered depth/calibration mismatch")
    h, w = depth.shape
    x1, y1, x2, y2 = np.asarray(rect) * [w, h, w, h]
    u, v = np.meshgrid(np.arange(max(0, int(np.floor(x1))), min(w, int(np.ceil(x2)))),
                       np.arange(max(0, int(np.floor(y1))), min(h, int(np.ceil(y2)))))
    d = depth[v, u]
    valid = np.isfinite(d) & (d > 0)
    total = int(valid.sum())
    if not total:
        return {"valid_pixels": 0, "inside_pixels": 0, "inside_fraction": 0.}
    pts = camera_points(u[valid], v[valid], d[valid], camera)
    corners = np.asarray(box["corners_xyz"], dtype=float)
    if corners.shape != (8, 3) or not np.isfinite(corners).all():
        raise ValueError("invalid OBB corners")
    axes = corners[[1,3,4]] - corners[0]
    dims = np.linalg.norm(axes, axis=1)
    if np.any(dims <= 0):
        raise ValueError("degenerate OBB")
    local = (pts - np.asarray(box["position"])) @ (axes/dims[:,None]).T
    inside = int(np.all(np.abs(local) <= dims/2 + .10, axis=1).sum())
    return {"valid_pixels": total, "inside_pixels": inside, "inside_fraction": inside/total}


def evidence_image(path, dest, eid, ref, camera, box, detections):
    """Draw source rectangles and the same fused OBB on the full native RGB."""
    with Image.open(path) as raw:
        im = raw.convert("RGB")
    draw = ImageDraw.Draw(im)
    r, t = camera_pose(camera)
    fx, fy, cx, cy = intrinsics(camera, im.width, im.height)
    cam = (np.asarray(box["corners_xyz"]) @ WORLD.T - t) @ r
    uv = cam[:, :2] / np.maximum(cam[:, 2:], 1e-6) * [fx, fy] + [cx, cy]
    for a,b in ((0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)):
        if min(cam[a,2], cam[b,2]) > .02:
            draw.line([tuple(uv[a]), tuple(uv[b])], fill="#00ffff", width=3)
    for row in detections:
        draw.rectangle(tuple(np.asarray(row["box2d_xyxy_normalized"])*[im.width,im.height,im.width,im.height]),
                       outline="#ffdd22", width=3)
    draw.text((5,5), f"{eid} {ref}  yellow: SAM / cyan: fused OBB",
              fill="white", stroke_width=2, stroke_fill="black")
    im.save(dest, format="JPEG", quality=95)


def prepare_evidence(data, capture, manifest, boxes_dir, output, cfg):
    fused = read_json(boxes_dir/"fused_boxes.json")["objects"]
    preds = read_json(boxes_dir/"per_view_boxes.json")
    images = read_json(manifest)["images"]
    lookup = {(p["view"], p["job_index"], p["query_index"]):p for p in preds if p["accepted"]}
    seen = set()
    records = {}
    @lru_cache(maxsize=16)
    def load(ref):
        return depth_image(relpath(capture, get_view(data, ref)["depth"]))
    for box in fused:
        eid = box["id"]
        keys = [tuple(k) for k in box["source_queries"]]
        if (eid in records or not keys or len(keys)!=box["support_count"]
                or len(set(keys))!=len(keys) or seen.intersection(keys)):
            raise ValueError("invalid fused candidate provenance")
        seen.update(keys)
        grouped = defaultdict(list)
        for key in keys:
            grouped[key[0]].append(lookup[key])
        if sorted(grouped) != sorted(box["evidence_refs"]):
            raise ValueError("source refs differ from fused candidate")
        stats = {}
        for ref, rows in grouped.items():
            camera = get_view(data, ref)["camera"]
            measurements = [depth_support(load(ref),camera,r["box2d_xyxy_normalized"],box) for r in rows]
            stats[ref] = {"queries": len(rows), "depth": measurements,
                          "best_inside_pixels": max(x["inside_pixels"] for x in measurements),
                          "best_inside_fraction": max(x["inside_fraction"] for x in measurements)}
        # Prioritize real measured support and distinct camera poses, not an
        # arbitrary fixed number of detections. Keep every ref in the audit.
        ranked = sorted(grouped, key=lambda ref: (-stats[ref]["best_inside_pixels"],
                    -max(r["confidence"] for r in grouped[ref]), ref))
        unique, repeated, poses = [], [], set()
        for ref in ranked:
            signature = pose_signature(get_view(data, ref)["camera"])
            (repeated if signature in poses else unique).append(ref)
            poses.add(signature)
        chosen = (unique + repeated)[:cfg["views_per_instance"]]
        paths = {}
        for i, ref in enumerate(chosen):
            path = output/"evidence"/f"{eid}_{i}.jpg"
            path.parent.mkdir(parents=True,exist_ok=True)
            evidence_image(images[ref],path,eid,ref,get_view(data,ref)["camera"],box,grouped[ref])
            paths[ref] = str(path.resolve())
        records[eid] = {"detector_label":box["category"],"detector_votes":box["detector_label_votes"],
                        "support_count":box["support_count"],"independent_views":len(poses),
                        "views":stats,"shown_refs":chosen,"images":paths}
    return records


def batch_input(ids, evidence):
    images, items = [], {}
    for eid in ids:
        row = evidence[eid]
        items[eid] = {k:row[k] for k in ("detector_label","detector_votes","support_count","independent_views")}
        items[eid]["views"] = []
        for ref in row["shown_refs"]:
            images.append(row["images"][ref])
            items[eid]["views"].append({"ref":ref,"image_index":len(images),
                                        **row["views"][ref]})
    return {"phase":"boxer_object_review","allowed_categories":sorted(set(KNOWN_OBJECTS.values())),
            "objects":items}, images


def validate_response(value, ids, evidence):
    """Require complete, exact IDs and real, shown evidence references."""
    if not isinstance(value,dict) or set(value) != {"objects"} or not isinstance(value["objects"],dict):
        raise ValueError("review must be an object dictionary")
    if set(value["objects"]) != set(ids):
        raise ValueError("review omitted or invented instance IDs")
    out = {}
    for eid, row in value["objects"].items():
        if not isinstance(row,dict) or set(row) != {"status","category","geometry","evidence_refs"}:
            raise ValueError(f"invalid review fields: {eid}")
        status, category, geometry, refs = (row[k] for k in ("status","category","geometry","evidence_refs"))
        if (status not in ("confirmed","uncertain","rejected")
                or geometry not in ("supported","uncertain","not_applicable")
                or not isinstance(refs,list) or not refs or any(not isinstance(r,str) for r in refs)
                or len(set(refs))!=len(refs) or not set(refs)<=set(evidence[eid]["shown_refs"])):
            raise ValueError(f"unsupported review: {eid}")
        if status == "confirmed":
            if not isinstance(category,str) or not (category := known_object_category(category)):
                raise ValueError(f"review category must be a known physical noun: {eid}")
            if geometry == "not_applicable":
                raise ValueError(f"confirmed object needs a geometry decision: {eid}")
        elif category is not None or geometry == "supported":
            raise ValueError(f"unconfirmed object cannot claim label/geometry: {eid}")
        out[eid] = {**row,"category":category}
    return out


def needs_gpt(evidence, local, scope):
    # Single-view, disagreement, risky/core labels, all uncertain/rejected
    # candidates get a second chance; a Qwen rejection is NOT definitive.
    labels = set(evidence["detector_votes"]) | {local.get("category")}
    return (scope=="all" or local["status"]!="confirmed" or local["geometry"]!="supported"
            or evidence["independent_views"]<2 or len(labels)>1
            or any(is_core_review_category(c) or mandatory_gpt_category(c) or core_risk_needs_visual_review({"category":c},sam31=True)
                   for c in labels if c))


def final_decision(evidence, qwen, gpt, required):
    verdict = gpt if required else qwen
    if verdict is None:
        return {"status":"pending","reason":"missing_required_review","category":None}
    if verdict["status"] == "rejected":
        if required and qwen and qwen["status"] == "confirmed":
            return {**verdict,"status":"pending","reason":"qwen_gpt_disagreement"}
        return {**verdict,"status":"rejected","reason":"visual_rejection"}
    if verdict["status"] != "confirmed":
        return {**verdict,"status":"pending","reason":"visual_uncertainty"}
    if verdict["geometry"] != "supported" or not any(
            evidence["views"][ref]["best_inside_pixels"] >= 3 for ref in verdict["evidence_refs"]):
        return {**verdict,"status":"pending","reason":"geometry_needs_recovery"}
    return {**verdict,"status":"confirmed","reason":"visual_and_depth_supported",
            "review_stage":"gpt" if required else "qwen"}


def run_box_review(data, capture, config, manifest, boxes_dir, output, *,
                   worker_factory=ModelWorker, teacher_factory=MappingTeacher):
    cfg = settings(config)
    if not cfg["enabled"]:
        return None
    started = perf_counter()
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    audit = {"protocol":PROTOCOL,"status":"running","settings":cfg,
             "qwen":{},"gpt":{},"final":{},"errors":[]}
    path = output/"review.json"
    write_json(path,audit)
    try:
        evidence = prepare_evidence(data,capture,manifest,boxes_dir,output,cfg)
        ids = sorted(evidence)
        audit.update(evidence=evidence,candidate_count=len(ids))
        write_json(path,audit)
        qwen_start = perf_counter()
        if ids:
            with worker_factory(cfg["model_python"],"instance-label",Path(cfg["model_root"])/cfg["qwen_model"],
                                output/"qwen.log",timeout=cfg["timeout_s"]) as worker:
                audit["qwen_model"] = worker.meta
                for i in range(0,len(ids),cfg["batch_size"]):
                    batch = ids[i:i+cfg["batch_size"]]
                    context, images = batch_input(batch,evidence)
                    req = {"images":images,"prompt":PROMPT+"\n"+json.dumps(context,ensure_ascii=False),
                           "max_new_tokens":cfg["qwen_max_new_tokens"],"enable_thinking":False}
                    # Retry malformed output; do not fabricate default verdicts.
                    for retry in range(2):
                        response = worker.call(req)
                        append_jsonl(output/"qwen_responses.jsonl",{"ids":batch,"response":response})
                        try:
                            audit["qwen"].update(validate_response(json.loads(response["text"]),batch,evidence))
                            break
                        except (ValueError,KeyError,TypeError) as error:
                            if retry == 1:
                                audit["errors"].append({"stage":"qwen","ids":batch,"error":str(error)})
                    write_json(path,audit)
                    print(f"Boxer Qwen review {min(i+len(batch),len(ids))}/{len(ids)} candidates",flush=True)
        audit["qwen_seconds"] = perf_counter()-qwen_start
        queue = [eid for eid in ids if eid not in audit["qwen"] or
                 needs_gpt(evidence[eid],audit["qwen"][eid],cfg["gpt_scope"])]
        audit["gpt_required"] = queue
        gpt_start = perf_counter()
        if queue:
            gpt_cfg = {**review_settings(config.get("review",{}),capture),
                       "model":cfg["gpt_model"] or config.get("review",{}).get("model"),
                       "max_calls_total":2*ceil(len(queue)/cfg["batch_size"]),
                       "max_output_tokens":cfg["gpt_max_output_tokens"],"timeout_s":180,
                       "retries":0,"image_detail":"high"}
            (output/"gpt").mkdir(exist_ok=True)
            teacher = teacher_factory("gpt",gpt_cfg,output/"gpt")
            audit["gpt_model"] = teacher.model
            for i in range(0,len(queue),cfg["batch_size"]):
                batch = queue[i:i+cfg["batch_size"]]
                context, images = batch_input(batch,evidence)
                # Blind second review: GPT sees RGB and detector hypotheses,
                # never Qwen's verdict, so Qwen errors cannot anchor GPT.
                for retry in range(2):
                    try:
                        response = teacher.json_request(PROMPT,context,images)
                        verdicts = validate_response(response,batch,evidence)
                    except (ValueError,TypeError,KeyError,TeacherError) as error:
                        teacher.reject_review(PROMPT,context,images)
                        if retry == 1:
                            audit["errors"].append({"stage":"gpt","ids":batch,"error":str(error)})
                    else:
                        teacher.accept_review(PROMPT,context,images,response)
                        audit["gpt"].update(verdicts)
                        break
                write_json(path,audit)
                print(f"Boxer GPT review {min(i+len(batch),len(queue))}/{len(queue)} candidates",flush=True)
            audit.update(gpt_calls=teacher.calls,gpt_cache_hits=teacher.cache_hits)
        audit["gpt_seconds"] = perf_counter()-gpt_start
        required = set(queue)
        audit["final"] = {eid:final_decision(evidence[eid],audit["qwen"].get(eid),
                          audit["gpt"].get(eid),eid in required) for eid in ids}
        counts = Counter(v["status"] for v in audit["final"].values())
        audit["counts"] = {key:counts[key] for key in ("confirmed","pending","rejected")}
        audit["qwen_reviewed"] = len(audit["qwen"])
        audit["gpt_reviewed"] = len(audit["gpt"])
        audit["gpt_required_count"] = len(required)
        audit["status"] = "completed" if all(eid in audit["gpt"] for eid in required) else "incomplete"
    except Exception as error:
        audit["status"] = "failed"
        audit["failure"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        audit["total_seconds"] = perf_counter()-started
        write_json(path,audit)
    if audit["status"] != "completed":
        raise RuntimeError("required Boxer GPT review incomplete; candidates retained in review audit")
    boxes = read_json(boxes_dir/"fused_boxes.json")
    write_json(output/"reviewed_boxes.json",{"scene":boxes["scene"],"objects":[
        {**box,"category":audit["final"][box["id"]]["category"],"visual_review":audit["final"][box["id"]]}
        for box in boxes["objects"] if audit["final"][box["id"]]["status"]=="confirmed"]})
    return audit

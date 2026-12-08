"""Independent no-reconstruction 3D-box experiment using official Meta Boxer.

Only adapters are implemented here. BoxerNet and BoundingBox3DFuser are
imported from an unmodified external checkout. No mesh, global scene point
cloud, surface-voxel graph, Qwen/GPT labels, or navigation changes.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from ..io import append_jsonl, read_json, relpath, write_json

UPSTREAM = "https://github.com/facebookresearch/boxer.git"
REVISION = "3fd6a70594a923dbf72d6b7585a0c05ac34b7019"
CHECKPOINT = "boxernet_hw960in2x6d768-c88128f8.ckpt"
BACKBONE = "dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth"
# Habitat x-right, y-up, z-back -> Boxer right-handed z-up world.
WORLD = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
# OpenCV camera x-right, y-down, z-forward -> Habitat local camera.
OPTICAL = np.diag([1., -1., -1.])


def camera_pose(camera):
    r = Rotation.from_quat(camera["rotation_xyzw"]).as_matrix()
    return (WORLD @ r @ OPTICAL).astype(np.float32), (
        WORLD @ np.asarray(camera["position"], dtype=float)).astype(np.float32)


def intrinsics(camera, width, height):
    """Scale calibrated pixel-center coordinates to a full resized frame."""
    sx, sy = width / camera["width"], height / camera["height"]
    return (camera["fx"] * sx, camera["fy"] * sy,
            (camera["cx"] + .5) * sx - .5, (camera["cy"] + .5) * sy - .5)


def box2d(polygon, width, height):
    """SAM normalized polygon -> Boxer xmin,xmax,ymin,ymax pixel centers."""
    p = np.asarray(polygon, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3 or not np.isfinite(p).all():
        raise ValueError("invalid SAM polygon")
    p = np.clip(p, 0, 1) * [width, height] - .5
    p = np.clip(p, 0, [width-1, height-1])
    lo, hi = p.min(0), p.max(0)
    if np.any(hi <= lo):
        raise ValueError("degenerate 2D box")
    return [float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1])]


def get_view(data, ref):
    fid, view = ref.rsplit(":", 1)
    return data["frames"][fid]["views"][view]


def proposal(v, *, prior=None):
    return {"polygon": v["polygon"],
            # Use detector hint, NOT the reviewed old entity's category.
            "label": str(v.get("proposal_hint") or v.get("raw_category") or
                         v.get("category") or "object"),
            "score2d": float(v["confidence"]),
            **({"mask_id":v["experiment_mask_id"]} if v.get("experiment_mask_id") else {}),
            **({"prior_entity_id": prior} if prior else {})}


def map_proposals(data):
    """Selected stored observations; cannot measure detector recall."""
    by_ref = defaultdict(list)
    for eid, row in sorted(data["semantic"]["entities"].items()):
        if "sam31" not in row.get("source", ""):
            continue
        for obs in row.get("detections", []):
            by_ref[obs["frame"]].append(proposal(obs["values"], prior=eid))
    return dict(by_ref)


def raw_proposals(path, data):
    """Use original SAM replay logs before depth/surface filtering or review."""
    from ..v2.object_vocabulary import sam31_mapping_detections
    from .landmark_mapping import fixed_landmark_prompts
    by_ref = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            ref = row["view"]
            get_view(data, ref)  # only acquired mapping frames
            if ref in by_ref:
                raise ValueError(f"duplicate proposal view {ref}")
            active, _ = sam31_mapping_detections(row, fixed_landmark_prompts())
            by_ref[ref] = [proposal(v) for v in active["detections"]]
    return by_ref


def inference_proposals(path, data):
    """Read the object experiment's pre-geometry SAM response and actual RGB path."""
    saved = read_json(path)
    by_ref, images = {}, {}
    for ref, row in sorted(saved["rows"].items()):
        get_view(data, ref)
        by_ref[ref] = [proposal(v) for v in row["response"]["detections"]]
        images[ref] = Path(saved["images"][ref]).resolve()
    return by_ref, images


def make_jobs(data, capture=None, raw=None, evidence=None, inference=None):
    if evidence:
        # Explicit diagnostic for archived full-frame RGB preview/review images.
        # Missing RGB-D is never silently substituted. No evaluation poses.
        manifest = read_json(evidence)
        if not isinstance(manifest, list):
            raise ValueError("evidence manifest must be a list")
        root = Path(evidence).resolve().parent
        jobs = []
        for row in manifest:
            ref = row["ref"]
            camera = get_view(data, ref)["camera"]
            jobs.append((ref, relpath(root, row["image"]), None, camera, row["proposals"]))
        kind = ("archived_raw_rgb_only" if manifest and
                all(row.get("image_kind") == "unmarked_rgb_preview" for row in manifest)
                else "archived_review_rgb_only")
        return jobs, kind
    # Match the immutable acquisition and enforce the mapping split.
    captured = {f["id"]: f for f in read_json(Path(capture)/"frames.json")}
    mapping_ids = {str(row["id"]) for row in read_json(Path(capture)/"split.json")["mapping"]}
    if any(captured.get(fid) != frame or str(frame["episode_id"]) not in mapping_ids
           for fid, frame in data["frames"].items()):
        raise ValueError("map frames must be original capture mapping observations")
    images = {}
    if inference:
        by_ref, images = inference_proposals(inference, data)
    else:
        by_ref = raw_proposals(raw, data) if raw else map_proposals(data)
    jobs = []
    for ref, props in sorted(by_ref.items()):
        if not props:
            continue
        record = get_view(data, ref)
        rgb = images[ref] if inference else relpath(capture, record["rgb"])
        jobs.append((ref, rgb, relpath(capture, record["depth"]), record["camera"], props))
    return jobs, "raw_sam_rgbd" if raw or inference else "selected_map_observations_rgbd"


def depth_image(path):
    value = np.load(path, allow_pickle=False)
    if isinstance(value, np.lib.npyio.NpzFile):
        with value as data:
            value = data["depth"]
    return np.where(np.isfinite(value) & (value > 0), value, 0).astype(np.float32)


def build_datum(model, image_path, depth_path, camera, props, torch, loader, PoseTW):
    hw = model.hw
    h, w = (int(hw), int(hw)) if isinstance(hw, (int, float)) else map(int, hw)
    with Image.open(image_path) as im:
        if abs(im.width/im.height - camera["width"]/camera["height"]) > .01:
            raise ValueError(f"RGB must be an uncropped calibrated full frame: {image_path}")
        rgb = np.asarray(im.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)).copy()
    fx, fy, cx, cy = intrinsics(camera, w, h)
    rot, pos = camera_pose(camera)
    cam = loader.pinhole_from_K(w, h, fx, fy, cx, cy, valid_radius=(w, h))
    pose = PoseTW.from_Rt(torch.from_numpy(rot), torch.from_numpy(pos))
    if depth_path is not None:
        depth = depth_image(depth_path)
        if depth.shape != (camera["height"], camera["width"]):
            raise ValueError(f"depth/calibration mismatch: {depth_path}: {depth.shape}")
        # Follow official loader's per-frame depth encoding, never accumulate
        # points across frames. This array is ephemeral model input ONLY.
        depth = np.asarray(Image.fromarray(depth).resize((w, h), Image.Resampling.NEAREST))
        sdp = loader.sdp_from_depth(depth, fx, fy, cx, cy, rot, pos)
    else:
        sdp = torch.zeros(0, 3, dtype=torch.float32)
    bb2d = torch.tensor([box2d(p["polygon"], w, h) for p in props], dtype=torch.float32)
    return {"img0": loader.img_to_tensor(rgb), "cam0": cam, "T_world_rig0": pose,
            "sdp_w": sdp, "bb2d": bb2d}, rgb


def export_box(obb):
    """Preserve oriented corners, center, and enclosing AABB in Habitat meters."""
    corners = obb.bb3corners_world.detach().cpu().numpy().reshape(8, 3) @ WORLD
    pos = obb.bb3_center_world.detach().cpu().numpy().reshape(3) @ WORLD
    dims = (obb.bb3_max_object - obb.bb3_min_object).detach().cpu().numpy().reshape(3)
    if not np.isfinite(corners).all() or np.any(dims <= 0):
        raise ValueError("invalid predicted box")
    return {"position": pos.tolist(), "corners_xyz": corners.tolist(),
            "bounds_xyz": [corners.min(0).tolist(), corners.max(0).tolist()],
            "size_xyz_obb_m": dims.tolist(),
            "confidence": float(obb.prob.item()), "category": obb.text_string()}


def overlay(rgb, camera, boxes, output):
    """Render official 3D predictions projected onto the exact model RGB."""
    im = Image.fromarray(rgb)
    draw = ImageDraw.Draw(im)
    r, t = camera_pose(camera)
    fx, fy, cx, cy = intrinsics(camera, im.width, im.height)
    for b in boxes:
        world = np.asarray(b["corners_xyz"]) @ WORLD.T
        cam = (world - t) @ r
        uv = cam[:, :2] / np.maximum(cam[:, 2:], 1e-6) * [fx, fy] + [cx, cy]
        # OBB corners are ordered around lower and upper faces.
        for i, j in [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),
                     (0,4),(1,5),(2,6),(3,7)]:
            if min(cam[i,2], cam[j,2]) > .02:
                draw.line([tuple(uv[i]), tuple(uv[j])], fill="#20facc", width=3)
        x1,x2,y1,y2 = b["box2d"]
        draw.rectangle([x1,y1,x2,y2], outline="#ffce45",width=2)
        draw.text((x1,max(0,y1-18)), f'{b["category"]} {b["score3d"]:.2f}', fill="#ffffff",
                  stroke_width=2, stroke_fill="#000000")
    im.save(output)


def load_upstream(root):
    root = Path(root).resolve()
    rev = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if rev != REVISION:
        raise ValueError(f"expected official Boxer {REVISION}; got {rev}")
    if subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                               text=True).strip():
        raise ValueError("official Boxer tracked files are modified")
    sys.path.insert(0, str(root))
    return root


def run(args):
    started = perf_counter()
    data = read_json(args.map)
    jobs, source = make_jobs(data,args.capture,args.raw_detections,args.evidence_manifest,args.sam_inference)
    if args.max_views is not None:
        jobs = jobs[:args.max_views]
    if not jobs:
        raise ValueError("no eligible 2D proposals")
    missing = [str(p) for _, rgb, depth, _, _ in jobs for p in (rgb,depth) if p is not None and not p.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} RGB/depth files absent; first: {missing[0]}")
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(f"choose a new output directory: {output}")
    if args.capture and Path(args.capture).resolve() in output.parents:
        raise ValueError("do not write experiment files inside the frozen capture")
    root = load_upstream(args.boxer_root)
    import torch
    from boxernet.boxernet import BoxerNet
    from loaders.base_loader import BaseLoader
    from utils.tw.pose import PoseTW
    from utils.tw.obb import ObbTW
    from utils.tw.tensor_utils import pad_string, string2tensor
    from utils.fuse_3d_boxes import BoundingBox3DFuser

    ckpt = root/"ckpts"/CHECKPOINT
    backbone = root/"ckpts"/BACKBONE
    weights = {p.name: {"bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
               for p in (ckpt, backbone)}
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; explicitly choose --device cpu for diagnostics")
    np.random.seed(0)
    torch.manual_seed(0)
    model = BoxerNet.load_from_checkpoint(str(ckpt), device=args.device)
    output.mkdir(parents=True)
    (output/"overlays").mkdir()
    labels = {}
    accepted, accepted_records, records = [], [], []
    elapsed_model = 0.
    for i,(ref, rgb_path, depth_path, camera, props) in enumerate(jobs):
        if not props:
            continue
        datum, rgb = build_datum(model, rgb_path, depth_path, camera, props, torch, BaseLoader, PoseTW)
        amp = torch.autocast("cuda", dtype=torch.bfloat16) if (args.device == "cuda"
            and torch.cuda.is_bf16_supported()) else nullcontext()
        if args.device == "cuda":
            torch.cuda.synchronize()
        t = perf_counter()
        with torch.inference_mode(), amp:
            pred = model(datum)["obbs_pr_w"].cpu()[0]
        if args.device == "cuda":
            torch.cuda.synchronize()
        elapsed_model += perf_counter()-t
        if len(pred) != len(props):
            raise RuntimeError("Boxer output count differs from 2D queries")
        view_boxes=[]
        for j,(obj,p) in enumerate(zip(pred,props)):
            label = p["label"]
            sem = labels.setdefault(label, len(labels))
            obj = obj.clone()
            score3d = float(obj.prob.item())
            obj.set_sem_id(torch.tensor(sem, dtype=torch.int32))
            obj.set_text(string2tensor(pad_string(label, max_len=128)))
            # Official run_boxer convention: average 2D and 3D confidences.
            obj.set_prob(torch.tensor((p["score2d"]+score3d)/2))
            rec = {**export_box(obj), "view":ref, "job_index":i, "query_index":j, "score3d":score3d,
                   "score2d":p["score2d"], "box2d":datum["bb2d"][j].tolist(),
                   "accepted": score3d >= args.thresh3d and float(obj.prob.item()) >= args.fusion_conf,
                   **({"prior_entity_id":p["prior_entity_id"]} if "prior_entity_id" in p else {}),
                   **({"mask_id":p["mask_id"]} if "mask_id" in p else {})}
            records.append(rec)
            view_boxes.append(rec)
            if rec["accepted"]:
                accepted.append(obj)
                accepted_records.append(rec)
        if i < args.overlay_views:
            overlay(rgb, camera, view_boxes, output/"overlays"/f"{i:04d}.png")
        print(f"Boxer {i+1}/{len(jobs)} {ref}: {len(props)} queries, "
              f"{sum(b['accepted'] for b in view_boxes)} accepted", flush=True)
        # Persist actual predictions even if long multi-view fusion is interrupted.
        append_jsonl(output/"per_view_boxes.jsonl", {"view":ref, "job_index":i, "boxes":view_boxes})
    write_json(output/"per_view_boxes.json", records)
    fused=[]
    t=perf_counter()
    if accepted:
        # Pre-filtering above keeps official fusion indices aligned to provenance.
        fuser = BoundingBox3DFuser(iou_threshold=args.fusion_iou,
                                   min_detections=args.min_detections, conf_threshold=0.)
        # Intentionally class-agnostic geometry fusion, as in official default CSV
        # path; label votes remain diagnostic, not a claim of semantic accuracy.
        instances = fuser.fuse(ObbTW(torch.stack([b._data for b in accepted])))
        for i,inst in enumerate(instances):
            evidence=[accepted_records[j] for j in inst.detection_indices]
            votes=Counter(b["category"] for b in evidence)
            fused.append({"id":f"box{i:05d}", **export_box(inst.obb),
                          "evidence_refs":sorted({b["view"] for b in evidence}),
                          "support_count":inst.support_count,"detector_label_votes":dict(votes),
                          "source_queries":[[b["view"],b["job_index"],b["query_index"]] for b in evidence]})
    fusion_seconds=perf_counter()-t
    write_json(output/"fused_boxes.json", {"scene":data["source"]["scene"], "objects":fused})
    # A wireframe-only 3D export: actual model corners, no reconstructed mesh.
    with (output/"fused_boxes.obj").open("w", encoding="utf-8") as f:
        f.write("# Boxer OBBs in Habitat world coordinates, metres\n")
        for i, b in enumerate(fused):
            f.write(f'o {b["id"]}\n')
            for x,y,z in b["corners_xyz"]:
                f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
            for a,c in [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),
                        (0,4),(1,5),(2,6),(3,7)]:
                f.write(f"l {8*i+a+1} {8*i+c+1}\n")
    write_json(output/"summary.json", {"method":"official_boxer", "upstream_revision":REVISION,
              "input":source,"weights":weights,"device":args.device,
              "views":len(jobs),"queries":len(records),"accepted_boxes":len(accepted),
              "fused_boxes":len(fused),"model_seconds":elapsed_model,"fusion_seconds":fusion_seconds,
              "total_seconds":perf_counter()-started,"thresh3d":args.thresh3d,
              "fusion_conf":args.fusion_conf,"fusion_iou":args.fusion_iou,
              "min_detections":args.min_detections,
              "limitations":"No ground truth; box count is not precision/recall. Archived images are compressed (review images may be outlined); RGB-only." if args.evidence_manifest
                  else "No ground truth; box count is not precision/recall. Selected archive proposals are not detector recall."})
    print(f"Boxer complete: {len(records)} predictions, {len(accepted)} accepted, {len(fused)} fused",flush=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map",required=True,help="Frozen scene map, used only for mapping frames and optional SAM proposals")
    files=parser.add_mutually_exclusive_group(required=True)
    files.add_argument("--capture",help="Original mapping capture with calibrated RGB and metric depth")
    files.add_argument("--evidence-manifest",help="Explicit RGB-only archived preview/evidence diagnostic (not end-to-end RGB-D)")
    proposals=parser.add_mutually_exclusive_group()
    proposals.add_argument("--raw-detections",help="Original SAM replay detections.jsonl; default uses stored map detections")
    proposals.add_argument("--sam-inference",help="Object experiment shared/inference.json, with exact pre-geometry proposals and RGB paths")
    parser.add_argument("--boxer-root",required=True,help="Unmodified official Boxer checkout at pinned revision")
    parser.add_argument("--output",required=True)
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    parser.add_argument("--max-views",type=int,help="Explicit smoke-test limit; omit for complete replay")
    parser.add_argument("--overlay-views",type=int,default=20)
    parser.add_argument("--thresh3d",type=float,default=.5)
    parser.add_argument("--fusion-conf",type=float,default=.55)
    parser.add_argument("--fusion-iou",type=float,default=.3)
    parser.add_argument("--min-detections",type=int,default=4)
    args=parser.parse_args(argv)
    if (args.raw_detections or args.sam_inference) and args.evidence_manifest:
        parser.error("raw SAM input requires --capture")
    if (args.max_views is not None and args.max_views<1) or args.min_detections<1 or args.overlay_views<0:
        parser.error("invalid view/detection counts")
    if any(not 0<=v<=1 for v in (args.thresh3d,args.fusion_conf,args.fusion_iou)):
        parser.error("thresholds must be in [0,1]")
    run(args)


if __name__ == "__main__":
    main()

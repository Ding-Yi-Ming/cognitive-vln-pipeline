"""Run the complete official Boxer offline runner on calibrated Habitat RGB-D.

SAM proposals enter via the official --cache2d interface. The only adapters
are the Habitat BaseLoader, read-only provenance hooks and map export.
The pinned upstream run_boxer.py performs all learned inference, confidence
processing, official CSV serialization and offline box fusion itself.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch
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

# All entry points resolve the same defaults from the production configuration.
# Historical upstream thresholds remain available via explicit CLI overrides.
DEFAULT_BOXER_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "main.json"
BOXER_FILTER_KEYS = ("thresh3d", "fusion_conf", "fusion_iou", "min_detections", "overlay_views")


def boxer_filter_settings(overrides=None, *, config_path=None):
    """Shared effective geometry filtering settings, with explicit overrides."""
    defaults = read_json(DEFAULT_BOXER_CONFIG)["mapping"]["boxer"]
    if config_path is not None and Path(config_path).resolve() != DEFAULT_BOXER_CONFIG:
        defaults = {**defaults, **read_json(config_path)["mapping"]["boxer"]}
    overrides = overrides or {}
    settings = {key: overrides[key] if overrides.get(key) is not None else defaults[key]
                for key in BOXER_FILTER_KEYS}
    for key in ("thresh3d", "fusion_conf", "fusion_iou"):
        if (type(settings[key]) not in (int, float) or not 0 <= settings[key] <= 1):
            raise ValueError(f"invalid Boxer {key}: expected confidence/IoU in [0,1]")
    for key, minimum in (("min_detections", 1), ("overlay_views", 0)):
        if type(settings[key]) is not int or settings[key] < minimum:
            raise ValueError(f"invalid Boxer {key}: expected integer >= {minimum}")
    return settings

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


def proposal_box2d(p, width, height):
    """Native normalized box edges, or the legacy mask polygon."""
    if "box2d_xyxy_normalized" not in p:
        return box2d(p["polygon"], width, height)
    b = np.asarray(p["box2d_xyxy_normalized"], dtype=float)
    if b.shape != (4,) or not np.isfinite(b).all() or np.any(b < 0) or np.any(b > 1):
        raise ValueError("invalid normalized native SAM box")
    b = np.clip(b * [width,height,width,height] - .5, 0,
                [width-1,height-1,width-1,height-1])
    if b[2] <= b[0] or b[3] <= b[1]:
        raise ValueError("degenerate native SAM box")
    return b[[0,2,1,3]].tolist()


def get_view(data, ref):
    fid, view = ref.rsplit(":", 1)
    return data["frames"][fid]["views"][view]


def proposal(v, *, prior=None):
    return {**({"box2d_xyxy_normalized": v["box2d_xyxy_normalized"]}
               if "box2d_xyxy_normalized" in v else {"polygon": v["polygon"]}),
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


def validate_mapping_frames(data, capture):
    captured = {f["id"]: f for f in read_json(Path(capture)/"frames.json")}
    mapping_ids = {str(row["id"]) for row in read_json(Path(capture)/"split.json")["mapping"]}
    if any(captured.get(fid) != frame or str(frame["episode_id"]) not in mapping_ids
           for fid, frame in data["frames"].items()):
        raise ValueError("map frames must be original capture mapping observations")


def stream_jobs(data, capture, plan_path):
    """Resolve immutable RGB-D paths before waiting for the SAM producer."""
    validate_mapping_frames(data, capture)
    plan = read_json(plan_path)
    labels = sorted(set(plan["prompt_classes"]))
    if not labels or any(not isinstance(lab, str) or not lab or "," in lab for lab in labels):
        raise ValueError("stream needs a fixed valid SAM prompt vocabulary")
    jobs = []
    for ref, image in sorted(plan["images"].items()):
        view = get_view(data, ref)
        jobs.append((ref, Path(image).resolve(), relpath(capture, view["depth"]),
                     view["camera"], None))
    return jobs, labels


def read_stream_row(stream, ref, labels):
    """Exactly one message per planned view, including zero detections."""
    line = stream.readline()
    if not line:
        raise EOFError(f"SAM stream ended before {ref}")
    row = json.loads(line)
    if row["ref"] != ref:
        raise ValueError(f"SAM stream order mismatch: expected {ref}; got {row['ref']}")
    props = row["proposals"]
    if not isinstance(props, list) or any(p["label"] not in labels for p in props):
        raise ValueError(f"invalid SAM stream proposals: {ref}")
    ready = float(row["sam_ready_monotonic_s"])
    if not np.isfinite(ready):
        raise ValueError(f"invalid SAM stream timing: {ref}")
    return props, ready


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
    validate_mapping_frames(data, capture)
    images = {}
    if inference:
        by_ref, images = inference_proposals(inference, data)
    else:
        by_ref = raw_proposals(raw, data) if raw else map_proposals(data)
    jobs = []
    for ref, props in sorted(by_ref.items()):
        if not props and not inference:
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


def build_datum(model, image_path, depth_path, camera, props, torch, loader, PoseTW, origin=None):
    hw = model.hw
    h, w = (int(hw), int(hw)) if isinstance(hw, (int, float)) else map(int, hw)
    with Image.open(image_path) as im:
        if abs(im.width/im.height - camera["width"]/camera["height"]) > .01:
            raise ValueError(f"RGB must be an uncropped calibrated full frame: {image_path}")
        import cv2
        rgb = cv2.resize(np.asarray(im.convert("RGB")), (w,h), interpolation=cv2.INTER_LINEAR)
    fx, fy, cx, cy = intrinsics(camera, w, h)
    rot, pos = camera_pose(camera)
    if origin is not None:
        pos = (pos-origin).astype(np.float32)
    cam = loader.pinhole_from_K(w, h, fx, fy, cx, cy, valid_radius=(w, h))
    pose = PoseTW.from_Rt(torch.from_numpy(rot), torch.from_numpy(pos))
    if depth_path is not None:
        depth = depth_image(depth_path)
        if depth.shape != (camera["height"], camera["width"]):
            raise ValueError(f"depth/calibration mismatch: {depth_path}: {depth.shape}")
        # Follow official loader's per-frame depth encoding, never accumulate
        # points across frames. This array is ephemeral model input ONLY.
        depth = cv2.resize(depth, (w,h), interpolation=cv2.INTER_NEAREST)
        sdp = loader.sdp_from_depth(depth, fx, fy, cx, cy, rot, pos)
    else:
        sdp = torch.zeros(0, 3, dtype=torch.float32)
    datum = {"img0":loader.img_to_tensor(rgb),"cam0":cam,"T_world_rig0":pose,"sdp_w":sdp}
    if props is not None:
        datum["bb2d"]=torch.tensor([proposal_box2d(p,w,h) for p in props],dtype=torch.float32)
    return datum,rgb


def export_box(obb, origin=None):
    """Preserve oriented corners, center, and enclosing AABB in Habitat meters."""
    corners = obb.bb3corners_world.detach().cpu().numpy().reshape(8, 3) @ WORLD
    pos = obb.bb3_center_world.detach().cpu().numpy().reshape(3) @ WORLD
    if origin is not None:
        corners = corners + origin @ WORLD
        pos = pos + origin @ WORLD
    dims = (obb.bb3_max_object - obb.bb3_min_object).detach().cpu().numpy().reshape(3)
    if not np.isfinite(corners).all() or np.any(dims <= 0):
        raise ValueError("invalid predicted box")
    rotation = WORLD.T @ obb.T_world_object.R.detach().cpu().numpy().reshape(3, 3)
    return {"position": pos.tolist(), "corners_xyz": corners.tolist(),
            "rotation_xyzw": Rotation.from_matrix(rotation).as_quat().tolist(),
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
    streaming = bool(getattr(args, "stream_plan", None))
    if streaming:
        jobs, label_names = stream_jobs(data, args.capture, args.stream_plan)
        source = "raw_sam_rgbd"
    else:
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
    import run_boxer as official
    from loaders.base_loader import BaseLoader
    from utils.tw.pose import PoseTW
    from utils.tw.tensor_utils import pad_string, string2tensor
    from utils.file_io import save_bb2d_csv, load_bb2d_csv, read_obb_csv
    from utils import fuse_3d_boxes

    ckpt=root/"ckpts"/CHECKPOINT
    backbone=root/"ckpts"/BACKBONE
    weights={p.name:{"bytes":p.stat().st_size,"mtime_ns":p.stat().st_mtime_ns}
             for p in (ckpt,backbone)}
    if args.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; explicitly choose --device cpu for diagnostics")
    np.random.seed(0)
    torch.manual_seed(0)
    output.mkdir(parents=True)
    (output/"overlays").mkdir()
    # Official ScanNet-like recentering, undone on every navigation export.
    origin=camera_pose(jobs[0][3])[1]
    # Use unique synthetic timestamps as stable frame IDs, not physical time.
    # Empty query views are audited but never sent to the cache's nearest-time
    # fallback. No 2D result can accidentally be copied to a neighboring frame.
    selected=[(i,job) for i,job in enumerate(jobs) if streaming or job[-1]]
    by_time={} if streaming else {i*100_000_000:(i,job) for i,job in selected}
    seq="habitat_capture"
    official_dir=output/seq
    official_dir.mkdir()
    csv2d=official_dir/"owl_2dbbs.csv"  # official --cache2d filename; content is SAM only
    CSV_SIZE=960
    if not streaming:
        label_names=sorted({p["label"] for _,job in selected for p in job[-1]})
    sem_ids={lab:i for i,lab in enumerate(label_names)}
    def write_input_csv(path, k, i, job, *, append):
        props=job[-1]
        boxes=np.asarray([proposal_box2d(p,CSV_SIZE,CSV_SIZE) for p in props],dtype=np.float32)
        save_bb2d_csv(str(path),k,boxes[:,[0,2,1,3]],
            [p["score2d"] for p in props],[p["label"] for p in props],sem_ids,
            append=append,time_ns=i*100_000_000,img_width=CSV_SIZE,img_height=CSV_SIZE,
            sensor="rgb",device="Habitat")
    if not streaming:
        for k,(i,job) in enumerate(selected):
            write_input_csv(csv2d, k, i, job, append=k>0)
    else:
        # A header-only output is still a valid official CSV if all views
        # have zero detections. Nonempty rows are written by official main.
        save_bb2d_csv(str(csv2d),0,np.empty((0,4),dtype=np.float32),[],[],sem_ids,
                      append=False,img_width=CSV_SIZE,img_height=CSV_SIZE)
    cache=load_bb2d_csv(str(csv2d)) if selected and not streaming else {}
    stream_ready={}
    stream_timing=[]

    class HabitatLoader(BaseLoader):
        # The official runner uses the ScanNet dispatch hook. This replaces
        # just its dataset loader, not its model or fusion. Unlike ScanNet,
        # Habitat captures have no imported annotations, only calibrated inputs.
        scene_id=seq
        camera="rgb"
        device_name="Habitat"
        def __init__(self, **_):
            self.index=0
            self.length=len(selected)
            self.resize=None
        def _init_prefetch(self):
            resize=self.resize
            if isinstance(resize,(list,tuple)):
                hw=tuple(resize)
            else:
                hw=(resize,resize)
            if hw!=(CSV_SIZE,CSV_SIZE):
                raise ValueError("SAM cache dimensions differ from official checkpoint input")
            super()._init_prefetch()
        def load(self, idx):
            i,job=selected[idx]
            ref,rgb_path,depth_path,camera,_=job
            if streaming:
                props,ready=read_stream_row(sys.stdin, ref, sem_ids)
                job=(ref,rgb_path,depth_path,camera,props)
                jobs[i]=job
                stream_ready[i]=ready
                if not props:
                    # Returning False makes the official loop skip this
                    # exact view, never borrowing boxes from a nearby view.
                    return False
                ts=i*100_000_000
                # Use the actual upstream CSV codec (including its numerical
                # rounding), but stage just this row, not a scene-wide cache.
                # Official runner owns its final output CSV independently.
                incoming=output/"incoming_2dbbs.csv"
                write_input_csv(incoming, idx, i, job, append=False)
                cache[ts]=load_bb2d_csv(str(incoming))[ts]
                incoming.unlink()
                by_time[ts]=(i,job)
            datum,_=build_datum(SimpleNamespace(hw=self.resize),rgb_path,depth_path,
                camera,None,torch,BaseLoader,PoseTW,origin=origin)
            datum["time_ns0"]=i*100_000_000
            return datum

    records=[]
    accepted_records=[]
    raw_by_time={}
    fused_instances=[]
    elapsed_model=fusion_seconds=0.
    actual_forward=official.BoxerNet.forward
    actual_fuse=fuse_3d_boxes.fuse_obbs_from_csv
    def record_forward(model,datum):
        # Observe raw predictions before the official runner filters/scores
        # them. Never alter datum, model output, or official thresholds.
        nonlocal elapsed_model
        t=perf_counter()
        outputs=actual_forward(model,datum)
        pred=outputs["obbs_pr_w"].cpu()[0]
        elapsed_model+=perf_counter()-t
        ts=int(datum["time_ns0"]);i,job=by_time[ts]
        ref,_,_,camera,props=job
        row=cache[ts]
        if len(pred)!=len(props) or row["labels"]!=[p["label"] for p in props]:
            raise RuntimeError("official Boxer result count/labels do not match SAM queries")
        view_boxes=[]
        for j,(ob,p) in enumerate(zip(pred,props)):
            obj=ob.clone()
            score3d=float(obj.prob.item())
            score2d=float(row["scores"][j])
            combined=float((torch.tensor(score2d,dtype=torch.float32)+obj.prob.reshape(()))/2)
            obj.set_text(string2tensor(pad_string(p["label"],max_len=128)))
            obj.set_prob(torch.tensor(combined,dtype=torch.float32))
            coords=row["bb2d"][j].tolist()
            rec={**export_box(obj,origin), "view":ref,"job_index":i,"query_index":j,
                  "score3d":score3d,"score2d":score2d,
                  "box2d":[coords[k] for k in (0,2,1,3)],
                  "box2d_xyxy_normalized":[(v+.5)/CSV_SIZE for v in coords],
                  "accepted":score3d>=args.thresh3d and combined>=args.fusion_conf,
                  } # provenance copied below
            for key in ("prior_entity_id","mask_id"):
                if key in p: rec[key]=p[key]
            records.append(rec)
            view_boxes.append(rec)
        raw_by_time[ts]=view_boxes
        if streaming:
            timing={"view":ref,"job_index":i,"sam_ready_monotonic_s":stream_ready[i],
                    "boxer_start_monotonic_s":t,"boxer_finish_monotonic_s":perf_counter()}
            stream_timing.append(timing)
            append_jsonl(output/"stream_timing.jsonl",timing)
            if len(stream_timing)==1 or len(stream_timing)%50==0:
                print(f"Boxer streaming: predicted {len(stream_timing)} nonempty views; latest {ref}",flush=True)
        append_jsonl(output/"raw_predictions.jsonl",{"view":ref,"job_index":i,"boxes":view_boxes})
        if i<args.overlay_views:
            rgb=(datum["img0"][0].permute(1,2,0).cpu().numpy()*255).round().astype(np.uint8)
            overlay(rgb,camera,view_boxes,output/"overlays"/f"{i:04d}.png")
        return outputs

    def record_official_fusion(csv_path, *unused, **unused_kw):
        nonlocal fused_instances,fusion_seconds
        # The official runner has written its own 3D CSV. Re-read it with the
        # official reader and align the kept query indices before fusion.
        # The fuser returns indices into its confidence-filtered input.
        timed=read_obb_csv(csv_path)
        for ts,obbs in timed.items():
            kept=[r for r in raw_by_time[ts] if r["score3d"]>=args.thresh3d]
            if len(obbs)!=len(kept):
                raise RuntimeError("official 3D CSV omitted or changed query order")
            for obj,rec in zip(obbs,kept):
                if obj.text_string()!=rec["category"] or abs(float(obj.prob.item())-rec["confidence"])>1e-6:
                    raise RuntimeError("official CSV prediction/provenance mismatch")
                if float(obj.prob.item())>=args.fusion_conf:
                    accepted_records.append(rec)
        n=sum(len(v) for v in timed.values())
        t=perf_counter()
        # Upstream uses .squeeze() on the confidence mask. A scalar one-row
        # CSV cannot make a multi-support instance, and for a valid singleton
        # the equivalent upstream path is to skip the already applied mask.
        if n==1 and not accepted_records:
            fused_instances=[]
        else:
            fused_instances=actual_fuse(csv_path,iou_threshold=args.fusion_iou,
                min_detections=args.min_detections,
                conf_threshold=0. if n==1 else args.fusion_conf)
        fusion_seconds=perf_counter()-t
        return fused_instances

    if selected:
        official_argv=["run_boxer.py","--input",str(output/"scannet"/seq),
            "--cache2d","--fuse","--skip_viz","--ckpt",str(ckpt),
            "--output_dir",str(output),"--thresh3d",str(args.thresh3d),
            "--labels",",".join(label_names),"--detector_hw",str(CSV_SIZE)]
        if args.device=="cpu":
            official_argv.append("--force_cpu")
        write_json(output/"official_runner.json",{"argv":official_argv,"loader":"HabitatLoader",
            "detector_source":"SAM 3.1 cached 2D; filename owl_2dbbs.csv is upstream convention",
            "fusion_parameters":{"iou_threshold":args.fusion_iou,"min_detections":args.min_detections,
                                 "conf_threshold":args.fusion_conf}})
        # These narrow hooks provide dataset input and non-mutating audit only.
        # All inference/filtering, serialization and fusion run in upstream main().
        with patch.object(official,"ScanNetLoader",HabitatLoader), \
             patch.object(official.BoxerNet,"forward",record_forward), \
             patch.object(fuse_3d_boxes,"fuse_obbs_from_csv",record_official_fusion), \
             (patch.object(official,"load_bb2d_csv",return_value=cache) if streaming else nullcontext()), \
             patch.object(sys,"argv",official_argv):
            official.main()
    else:
        write_json(output/"official_runner.json",{"argv":None,"reason":"zero SAM queries; no model execution"})
    if any(job[-1] is None for job in jobs) or (streaming and len(stream_ready)!=len(jobs)):
        raise RuntimeError("SAM stream did not deliver every planned view")
    if len(raw_by_time)!=sum(bool(job[-1]) for job in jobs) or len(accepted_records)!=sum(r["accepted"] for r in records):
        raise RuntimeError("official runner did not account for every query")
    write_json(output/"frame_index.json",{"coordinate_origin_boxer_m":origin.tolist(),
        "timestamp_note":"synthetic sequence ID, not real sensor time",
        "frames":[{"view":job[0],"job_index":i,"time_ns":i*100_000_000,
                   "query_count":len(job[-1])} for i,job in enumerate(jobs)]})
    for i,job in enumerate(jobs):
        append_jsonl(output/"per_view_boxes.jsonl",{"view":job[0],"job_index":i,
                     "boxes":raw_by_time.get(i*100_000_000,[])})
    write_json(output/"per_view_boxes.json",records)
    fused=[]
    for i,inst in enumerate(fused_instances):
        evidence=[accepted_records[j] for j in inst.detection_indices]
        votes=Counter(b["category"] for b in evidence)
        fused.append({"id":f"box{i:05d}",**export_box(inst.obb,origin),
                      "evidence_refs":sorted({b["view"] for b in evidence}),
                      "support_count":inst.support_count,"detector_label_votes":dict(votes),
                      "source_queries":[[b["view"],b["job_index"],b["query_index"]] for b in evidence]})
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
    last_ready=max(stream_ready.values()) if streaming else None
    write_json(output/"summary.json", {"method":"official_boxer", "runner":"run_boxer.py --cache2d --fuse", "runner_executed":bool(selected), "upstream_revision":REVISION,
              "streaming":streaming,
              **({"streaming_timing":{
                   "first_sam_ready_monotonic_s":min(stream_ready.values()),
                   "last_sam_ready_monotonic_s":last_ready,
                   "first_boxer_start_monotonic_s":stream_timing[0]["boxer_start_monotonic_s"] if stream_timing else None,
                   "last_boxer_finish_monotonic_s":stream_timing[-1]["boxer_finish_monotonic_s"] if stream_timing else None,
                   "predicted_views_before_last_sam_ready":sum(r["boxer_finish_monotonic_s"]<last_ready for r in stream_timing),
                   "nonempty_views":len(stream_timing)}} if streaming else {}),
              "input":source,"object_review_status":"not_run_geometry_only","weights":weights,"device":args.device,
              "fusion_device":"mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu",
              "views":len(jobs),"view_refs":[ref for ref,*_ in jobs],"queries":len(records),"passed_3d_threshold":sum(r["score3d"]>=args.thresh3d for r in records),"accepted_boxes":len(accepted_records),
              "fused_boxes":len(fused),"model_seconds":elapsed_model,"fusion_seconds":fusion_seconds,
              "total_seconds":perf_counter()-started,"thresh3d":args.thresh3d,
              "fusion_conf":args.fusion_conf,"fusion_iou":args.fusion_iou,
              "min_detections":args.min_detections,
              "limitations":"No ground truth; box count is not precision/recall. Archived images are compressed (review images may be outlined); RGB-only." if args.evidence_manifest
                  else "No ground truth; box count is not precision/recall. Results are conditional on SAM proposals and selected view coverage."})
    print(f"Boxer complete: {len(records)} predictions, {len(accepted_records)} accepted, {len(fused)} fused",flush=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map",required=True,help="Frozen scene map, used only for mapping frames and optional SAM proposals")
    files=parser.add_mutually_exclusive_group(required=True)
    files.add_argument("--capture",help="Original mapping capture with calibrated RGB and metric depth")
    files.add_argument("--evidence-manifest",help="Explicit RGB-only archived preview/evidence diagnostic (not end-to-end RGB-D)")
    proposals=parser.add_mutually_exclusive_group()
    proposals.add_argument("--raw-detections",help="Original SAM replay detections.jsonl; default uses stored map detections")
    proposals.add_argument("--sam-inference",help="Object experiment shared/inference.json, with exact pre-geometry proposals and RGB paths")
    proposals.add_argument("--stream-plan",help="Internal live SAM pipeline: fixed image paths/vocabulary and ordered JSONL proposals from stdin")
    parser.add_argument("--boxer-root",required=True,help="Unmodified official Boxer checkout at pinned revision")
    parser.add_argument("--output",required=True)
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    parser.add_argument("--max-views",type=int,help="Explicit smoke-test limit; omit for complete replay")
    parser.add_argument("--config", default=str(DEFAULT_BOXER_CONFIG),
                        help="Mapping configuration for Boxer thresholds; explicit flags override it")
    parser.add_argument("--overlay-views",type=int)
    parser.add_argument("--thresh3d",type=float)
    parser.add_argument("--fusion-conf",type=float)
    parser.add_argument("--fusion-iou",type=float)
    parser.add_argument("--min-detections",type=int)
    args=parser.parse_args(argv)
    if (args.raw_detections or args.sam_inference or args.stream_plan) and args.evidence_manifest:
        parser.error("raw SAM input requires --capture")
    if args.stream_plan and args.max_views is not None:
        parser.error("limit the stream plan itself, not --max-views")
    if args.max_views is not None and args.max_views < 1:
        parser.error("invalid view count")
    try:
        effective = boxer_filter_settings(vars(args), config_path=args.config)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(f"invalid Boxer settings: {error}")
    for key,value in effective.items():
        setattr(args,key,value)
    print(f"Boxer effective filtering: {json.dumps(effective,sort_keys=True)}",flush=True)
    print("Boxer geometry-only runner: visual review is a separate mapping stage.",flush=True)
    run(args)


if __name__ == "__main__":
    main()

"""Small end-to-end offline object experiment on original mapping observations.

No navigation or held-out poses, no old predictions, no GT at inference.
Run the single complete fixed-vocabulary SAM/geometry/Qwen/GPT pipeline.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from ..io import digest, file_digest, read_json, relpath, write_json
from ..habitat import camera_points
from ..pipeline.cli import locked
from ..pipeline.world import World
from ..pipeline.view_pipeline import OrderedViewPipeline, admit_view
from ..pipeline.optical_branch import OpticalBranch, enabled as optical_enabled, review_and_publish
from ..pipeline.depth_quality import DepthQuality
from ..pipeline.object_fusion import evidence_policy
from ..pipeline.mask_graph_fusion import consolidate_mask_graph
from ..worker import ResidentLabelWorker
from ..sam31_detector import IMAGE_SIZE, open_detector, cached_sam_detection, matches_detector_weights
from ..v2.build import load_depth
from ..v2.detector_images import DetectorImages
from ..v2.object_vocabulary import detector_request, sam31_mapping_detections
from .semantic_keyframes import pose_signature
from .landmark_mapping import (FIXED_DETECTION_PROTOCOL, prepare_discovery, prepare_fixed_detection,
    fixed_landmark_prompts, configure_fixed_landmark_mapping, mark_fixed_proposals, landmark_extent)
from .instance_labeler import freeze_instances, annotate, apply_labels, MODELS, settings
from .object_experiment_export import export_instances

PROTOCOL = "object_e2e_experiment_v2"
RESULT_DIR = "quality"


def eligible_views(frames, mapping_ids):
    refs, seen = {}, set()
    for fid, frame in sorted(frames.items()):
        if str(frame["episode_id"]) not in mapping_ids or frame.get("geometry_reused_from"):
            continue
        for view, rec in sorted(frame["views"].items()):
            signature=pose_signature(rec["camera"])
            if signature in seen:
                continue
            seen.add(signature)
            refs[f"{fid}:{view}"]=rec
    return refs


def select_views(views, count, *, centers=(), zones=2, radius=2.5):
    """Choose local overlapping pose neighborhoods, independent of all labels.

    The radius is for selecting a compact test dataset, NOT filtering depth.
    Explicit refs are preferred when a human has selected known hard objects.
    """
    ids=sorted(views)
    if not ids or count<1 or zones<1 or radius<=0:
        raise ValueError("need eligible views and positive subset parameters")
    if len(ids)<=count and not centers:
        return ids
    xyz=np.asarray([views[r]["camera"]["position"] for r in ids])
    # Rotation sign does not matter. Camera forward is -Z in Habitat.
    direction=np.asarray([camera_points(np.array([views[r]["camera"]["cx"]]),
                np.array([views[r]["camera"]["cy"]]),np.array([1.]),views[r]["camera"])[0]-xyz[i]
                for i,r in enumerate(ids)])
    focused=bool(centers)
    centers=[np.asarray(p,float) for p in centers]
    if not centers:
        # Deterministically choose dense local neighborhoods; different
        # neighborhoods must have different centers. Avoid O(N^2) storage.
        from scipy.spatial import cKDTree
        tree=cKDTree(xyz)
        density=tree.query_ball_point(xyz,radius,return_length=True)
        for i in sorted(range(len(ids)),key=lambda j:(-density[j],ids[j])):
            if all(np.linalg.norm(xyz[i]-p)>radius for p in centers):
                centers.append(xyz[i])
                if len(centers)>=zones:
                    break
    chosen=[]
    for j,center in enumerate(centers):
        remaining=count-len(chosen)
        if remaining<=0:
            break
        budget=max(1, int(np.ceil(remaining/(len(centers)-j))))
        dist=np.linalg.norm(xyz-center,axis=1)
        candidates=[i for i in range(len(ids)) if dist[i]<=radius and i not in chosen]
        if focused:
            # Explicit target coordinates select cameras facing that target
            # within their horizontal/vertical frustum, not just nearby rooms.
            facing=[]
            for i in candidates:
                cam=views[ids[i]]["camera"]
                q=np.asarray(cam["rotation_xyzw"],float)
                local=center-xyz[i];axis=-q[:3]
                local=local+2*np.cross(axis,np.cross(axis,local)+q[3]*local)
                z=-local[2]
                if z>0 and abs(local[0])*cam["fx"]<=z*cam["width"]/2 and abs(local[1])*cam["fy"]<=z*cam["height"]/2:
                    facing.append(i)
            candidates=facing
        if not candidates:
            continue
        local=[]
        while candidates and len(local)<budget:
            def score(i):
                if not local:
                    return (-dist[i],ids[i])
                nearest=min(np.linalg.norm(xyz[i]-xyz[k])/radius+
                       .5*(1-float(np.clip(direction[i]@direction[k],-1,1))) for k in local)
                return (nearest,-dist[i],ids[i])
            best=max(candidates,key=score)
            local.append(best)
            candidates.remove(best)
        chosen.extend(local)
    return sorted(ids[i] for i in chosen)


def selected_frames(frames, refs):
    result={}
    for ref in refs:
        fid,view=ref.rsplit(":",1)
        if fid not in result:
            result[fid]={**frames[fid],"views":{}}
        result[fid]["views"][view]=frames[fid]["views"][view]
    return result


def read_refs(path, *, capture_frames_sha256=None):
    import json
    text=Path(path).read_text()
    try:
        val=json.loads(text)
    except ValueError:
        val=[json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(val,dict):
        if (capture_frames_sha256 is not None and val.get("capture_frames_sha256") is not None
                and val["capture_frames_sha256"]!=capture_frames_sha256):
            raise ValueError("explicit view set belongs to a different source capture")
        val=val.get("refs",val.get("views"))
    if not isinstance(val,list):
        raise ValueError("refs file must be a list of frame:view IDs or JSONL records with view/ref")
    refs=[r if isinstance(r,str) else r.get("view",r.get("ref")) for r in val]
    if not all(isinstance(r,str) and ":" in r for r in refs):
        raise ValueError("invalid explicit view IDs")
    return list(dict.fromkeys(refs))


def sheet(paths, dest):
    """Small contact pages to choose/annotate test scenes before running models."""
    items=list(paths.items())
    for page,offset in enumerate(range(0,len(items),24)):
        canvas=Image.new("RGB",(4*240,6*210),"#202020")
        draw=ImageDraw.Draw(canvas)
        for idx,(ref,path) in enumerate(items[offset:offset+24]):
            x,y=(idx%4)*240,(idx//4)*210
            with Image.open(path) as im:
                im=im.convert("RGB");im.thumbnail((238,185))
                canvas.paste(im,(x,y+20))
            draw.text((x+3,y+3),ref,fill="white")
        canvas.save(dest/f"views-{page:02d}.jpg",quality=90)


def experiment_config(config, capture_cfg, args):
    c=deepcopy(config)
    mapping={**capture_cfg["mapping"],**c["mapping"],"sam31_mode":"hybrid",
             "detector_imgsz":IMAGE_SIZE,"detector_expand_observed_cues":False}
    if args.archived_rgb or args.frozen_rgb:
        mapping["detector_rgb_resolution"]=None
    elif getattr(args,"detector_rgb_resolution",None) is not None:
        mapping["detector_rgb_resolution"]=args.detector_rgb_resolution
    if args.detector_python:
        mapping["detector_python"]=args.detector_python
    if args.detector_weights:
        mapping["detector_weights"]=args.detector_weights
    configure_fixed_landmark_mapping(mapping)
    mapping["object_evidence"]=evidence_policy(mapping)
    c["mapping"]=mapping
    c.setdefault("instance_labeling",{}).update(strategy="landmark", review_model=None,
        landmark_local_response="validate", landmark_gpt_review=True, require_gpt_core_review=True)
    if args.model:
        c["instance_labeling"]["model"]=args.model
    if args.model_python:
        c["instance_labeling"]["model_python"]=args.model_python
    if args.model_root:
        c["instance_labeling"]["model_root"]=args.model_root
    c["object_experiment"]={"group_review":True}
    settings(c)
    return c


def prepare(args, output, capture, conf, quality):
    cc=read_json(capture/"config.json")
    frames={f["id"]:f for f in read_json(capture/"frames.json")}
    split=read_json(capture/"split.json")
    mapping_ids={str(t["id"]) for t in split["mapping"]}
    map_file=Path(args.map).resolve() if args.map else None
    map_data=read_json(map_file) if map_file else None
    if map_data:
        if map_data["source"]["scene"]!=cc["scene"]:
            raise ValueError("map and capture refer to different scenes")
        if any(frames.get(k)!=v for k,v in map_data["frames"].items()):
            raise ValueError("map frames do not match acquired capture")
        frames=map_data["frames"]
    if (args.frozen_rgb or conf["mapping"].get("detector_rgb_resolution") is not None) and not map_data:
        raise ValueError("native/frozen detector RGB requires --map for capture identity; otherwise use --archived-rgb")
    all_views=eligible_views(frames,mapping_ids)
    existing=output/"manifest.json"
    capture_sha=file_digest(capture/"frames.json")
    refs=(read_refs(args.refs,capture_frames_sha256=capture_sha) if args.refs else
          read_json(existing)["refs"] if existing.exists() else
          read_json(Path(args.reuse_inference)/"manifest.json")["refs"] if args.reuse_inference else
          select_views(all_views,args.count,centers=args.center,zones=args.zones,radius=args.neighborhood_m))
    if not refs or not set(refs)<=set(all_views):
        raise ValueError(f"empty or non-acquired/duplicate poses: {sorted(set(refs)-set(all_views))[:10]}")
    frame_subset=selected_frames(frames,refs)
    archive={ref:relpath(capture,all_views[ref]["rgb"]) for ref in refs}
    photo_paths={}
    if args.frozen_rgb:
        for ref in refs:
            fid,view=ref.rsplit(":",1)
            image=relpath(args.frozen_rgb,f"{fid}/{view}.jpg")
            if not image.is_file():
                if not args.allow_archived_rgb_fallback:
                    raise FileNotFoundError(f"missing previously rendered RGB: {image}; rerender or explicitly allow archived fallback")
                image=archive[ref]
            with Image.open(image) as im:
                w,h=im.size
                camera=all_views[ref]["camera"]
                if w*camera["height"]!=h*camera["width"]:
                    raise ValueError(f"RGB/depth aspect mismatch: {ref}")
            photo_paths[ref]=image
    inputs={ref:{"camera":all_views[ref]["camera"],
                 "rgb_sha256":file_digest(archive[ref]),
                 "depth_sha256":file_digest(relpath(capture,all_views[ref]["depth"]))}
            for ref in refs}
    for ref,image in photo_paths.items():
        inputs[ref]["selected_rgb_path"]=str(image)
        inputs[ref]["selected_rgb_sha256"]=file_digest(image)
    identity={"protocol":PROTOCOL,"scene":cc["scene"],"capture_frames_sha256":capture_sha,
              "refs":refs,"inputs":inputs,"config_sha256":digest(conf),"quality":asdict(quality),
              "rgb_source":"frozen_detector_rgb" if args.frozen_rgb else "archived" if conf["mapping"].get("detector_rgb_resolution") is None else "native_same_pose",
              "scene_identity":map_data["source"]["scene_identity"] if map_data else None}
    if args.reuse_inference:
        origin=Path(args.reuse_inference).resolve()
        identity["reused_inference_manifest_sha256"]=file_digest(origin/"manifest.json")
        identity["reused_inference_sha256"]=file_digest(origin/"shared/inference.json")
    if existing.exists() and read_json(existing)!=identity:
        raise ValueError("experiment input/config differs from frozen manifest; use a new output or original arguments")
    if not existing.exists():
        if any(p.name!=".run.lock" for p in output.iterdir()):
            raise FileExistsError("choose an empty experiment output directory")
        write_json(existing,identity)
        sheet(photo_paths or archive,output)
        write_json(output/"truth-template.json",{"objects":{},"view_objects":{},"masks":{},
                   "note":"Objects: physical_id -> {category, center_xyz?, footprint_xz?}; view_objects: ref -> [physical_ids]; masks: mask_id -> physical_id or null for false detection. Omit unknown IDs."})
    return identity,frame_subset,all_views,cc


def verify_inference_discovery_policy(data, conf):
    """An old discovery-limited archive cannot stand in for full SAM inference."""
    audit = data["discovery_audit"]
    if (audit.get("detection_protocol") != FIXED_DETECTION_PROTOCOL or
            audit.get("status") != "disabled" or data["inventory"]):
        raise ValueError("recorded detection policy differs; rerun fixed-vocabulary SAM from the same RGB-D capture")
    for ref, row in data["rows"].items():
        if row["classes"] != fixed_landmark_prompts():
            raise ValueError(f"recorded SAM prompt classes differ for {ref}; rerun SAM")
        if any("discovery_category" in item for item in row["response"]["detections"]):
            raise ValueError(f"recorded SAM row includes old Qwen discovery evidence: {ref}")


def reuse_recorded_inference(origin, identity, conf):
    """Explicit reuse of captured model outputs; validate original observation bytes."""
    origin=Path(origin).resolve()
    old=read_json(origin/"manifest.json")
    data=read_json(origin/"shared/inference.json")
    if data["identity_sha256"]!=digest(old):
        raise ValueError("recorded inference differs from its original manifest")
    for key in ("scene","capture_frames_sha256","scene_identity","refs","inputs","rgb_source"):
        if old.get(key)!=identity.get(key):
            raise ValueError(f"recorded inference input mismatch: {key}")
    if set(data["rows"])!=set(identity["refs"]) or set(data["images"])!=set(identity["refs"]):
        raise ValueError("recorded inference has different observation IDs")
    verify_inference_discovery_policy(data, conf)
    meta=data["sam_meta"]
    if meta.get("imgsz")!=IMAGE_SIZE or not meta.get("directed_only") or data["sam_stats"].get("hybrid_auto_masks",0):
        raise ValueError("recorded SAM results are not the directed-only policy")
    weight=Path(conf["mapping"]["detector_weights"])
    if weight.is_file() and not matches_detector_weights(weight, meta, origin/"shared/inference.json"):
        raise ValueError("recorded SAM weights differ from the current checkpoint")
    for ref,old_path in data["images"].items():
        path=Path(old_path)
        if not path.is_file():
            path=origin/"shared/detector_rgb"/(ref.replace(":","/")+".jpg")
        if not path.is_file() or file_digest(path)!=data["image_sha256"][ref]:
            raise ValueError(f"recorded inference RGB missing or changed: {ref}")
        resolution=conf["mapping"].get("detector_rgb_resolution")
        if resolution is not None:
            with Image.open(path) as im:
                if im.width!=resolution:
                    raise ValueError(f"recorded inference RGB resolution differs: {ref}; rerender and rerun SAM")
        data["images"][ref]=str(path)
    data["reused_from"]=str(origin)
    data["identity_sha256"]=digest(identity)
    return data


def run_inference(output,capture,identity,frames,cc,conf, reuse=None, *, discovery_only=False, resident=None, on_view=None):
    shared=output/"shared"
    shared.mkdir(exist_ok=True)
    final=shared/"inference.json"
    if discovery_only and (reuse or final.exists()):
        raise ValueError("discovery-only needs its own output without completed SAM inference or reuse")
    if final.exists():
        data=read_json(final)
        if data["identity_sha256"]!=digest(identity):
            raise ValueError("inference belongs to another experiment")
        verify_inference_discovery_policy(data, conf)
        for ref,path in data["images"].items():
            if not Path(path).is_file() or file_digest(path)!=data["image_sha256"][ref]:
                raise ValueError(f"missing/changed frozen inference image: {path}")
        return data
    if reuse:
        result=reuse_recorded_inference(reuse,identity,conf)
        index={item["experiment_mask_id"]:{"ref":ref,"hint":item.get("proposal_hint"),
               "polygon":item["polygon"],"mask_score":item["confidence"]}
               for ref,row in result["rows"].items() for item in row["response"]["detections"]}
        write_json(shared/"mask-index.json",index)
        write_json(shared/"vlm_discovery.json",result["discovery_audit"])
        write_json(final,result)
        return result
    cfg={**cc,"mapping":conf["mapping"]}
    t=perf_counter()
    class ExperimentImages(DetectorImages):
        def path(self,frame,view,record):
            ref=f"{frame['id']}:{view}"
            frozen=identity["inputs"][ref].get("selected_rgb_path")
            return Path(frozen) if frozen else super().path(frame,view,record)
    with ExperimentImages(cfg,frames,capture,shared,identity.get("scene_identity") or {}) as imgs:
        if discovery_only:
            paths,_=prepare_discovery(conf,frames,imgs,capture,shared,dense=True,depth_loader=load_depth,
                **({"worker_factory":resident.acquire} if resident else {}))
            if set(paths)!=set(identity["refs"]):
                raise ValueError("discovery unexpectedly changed the frozen view subset")
            return read_json(shared/"vlm_discovery.json")
        paths=prepare_fixed_detection(conf,frames,imgs,capture,shared,dense=True,depth_loader=load_depth)
        if set(paths)!=set(identity["refs"]):
            raise ValueError("fixed detection unexpectedly changed the frozen view subset")
        inventory={}
        rows,stats={},Counter()
        classes=fixed_landmark_prompts()
        with open_detector(conf["mapping"],shared/"sam.log",directed_only=True) as detector:
            meta=detector.meta
            for idx,ref in enumerate(identity["refs"],1):
                request=detector_request(paths[ref],meta["weights"],classes,imgsz=imgs.imgsz,hybrid_auto_policy="never")
                raw=cached_sam_detection(detector,request,output/"sam-cache",stats)
                active,removed=sam31_mapping_detections(raw,classes)
                active=mark_fixed_proposals(active)
                for index,item in enumerate(active["detections"]):
                    item["experiment_mask_id"]="m"+digest([ref,index,item["polygon"],item.get("proposal_hint")])[:16]
                rows[ref]={"response":active,"raw":raw,"excluded":removed,
                           "classes":classes,"discovery_status":"disabled"}
                if on_view is not None:
                    on_view(ref,active,paths[ref])
                if idx%10==0 or idx==len(identity["refs"]):
                    print(f"SAM directed masks: {idx}/{len(identity['refs'])} views",flush=True)
        result={"identity_sha256":digest(identity),"images":paths,"inventory":inventory,"rows":rows,
                "image_sha256":{ref:file_digest(path) for ref,path in paths.items()},
                "discovery_audit":read_json(shared/"vlm_discovery.json"),"sam_meta":meta,
                "sam_stats":dict(stats),"wall_seconds":perf_counter()-t}
    index={item["experiment_mask_id"]:{"ref":ref,"hint":item.get("proposal_hint"),
            "polygon":item["polygon"],"mask_score":item["confidence"]}
           for ref,row in rows.items() for item in row["response"]["detections"]}
    write_json(shared/"mask-index.json",index)
    # Annotating a raw mask is easier with a visible stable ID; retain full
    # polygons in the index for custom annotation/reprojection.
    outlines=shared/"mask-overlays";outlines.mkdir(exist_ok=True)
    for ri,(ref,row) in enumerate(rows.items()):
        with Image.open(paths[ref]) as src:
            im=src.convert("RGB")
        im.thumbnail((960,960));draw=ImageDraw.Draw(im);w,h=im.size
        for item in row["response"]["detections"]:
            points=[(x*(w-1),y*(h-1)) for x,y in item["polygon"]]
            if len(points)<3:
                continue
            draw.line(points+[points[0]],fill="#ff4444",width=2)
            draw.text(points[0],item["experiment_mask_id"]+" "+str(item.get("proposal_hint","")),
                      fill="yellow",stroke_width=1,stroke_fill="black")
        im.save(outlines/f"{ri:03d}.jpg",quality=90)
    write_json(final,result)
    return result


def geometry(output, cc, conf, shared, views, *, admitted=None):
    if admitted is None:
        world=World(cc["scene"],conf["mapping"],cc["sensors"])
        admissions={};started=perf_counter()
        for ref,row in shared["rows"].items():
            depth,cam=views[ref]
            admissions[ref],_=admit_view(world,row["response"],ref,depth,cam,shared["images"][ref])
        raw_seconds=perf_counter()-started
    else:
        world,admissions,raw_seconds=admitted
        if list(admissions)!=list(shared["rows"]):
            raise ValueError("pipelined admissions do not match ordered SAM results")
    raw=deepcopy(world.entities)
    write_json(output/"raw-instances.json",raw)
    write_json(output/"admissions.json",admissions)
    write_json(output/"admission-policy.json",world.sam31_range_report())
    started=perf_counter()
    audit=consolidate_mask_graph(world.entities,world.object_policy)
    graph_seconds=perf_counter()-started
    write_json(output/"fusion.json",audit)
    write_json(output/"fused-instances.json",world.entities)
    export_instances(output/"fused-instances.ply",world.entities)
    counts=Counter(r["reason"] for a in admissions.values() for r in a["rejected"])
    return world,raw,{"admission_seconds":raw_seconds,"fusion_seconds":graph_seconds,
                      "raw_instances":len(raw),"fused_instances":len(world.entities),
                      "rejected_area":counts["mask_area_below_threshold"],
                      "rejected_depth":sum(n for k,n in counts.items() if k!="mask_area_below_threshold"),
                      "rejection_reasons":dict(counts)}


def public_objects(rows, verdicts, *, only_verified):
    result={}
    for eid,r in rows.items():
        verdict=verdicts.get(eid,{})
        pending=bool(verdict.get("requires_external_review") or r.get("experimental_geometry_pending"))
        if only_verified and pending:
            continue
        extent=landmark_extent(r)
        if extent is None:
            continue
        result[eid]={"category":r["category"],"position":r["position"],"extent":extent,
                     "observed_from":[{"ref":o["frame"],"camera_xyz":o["values"].get("camera_xyz")}
                                      for o in r["attributes"]],
                     "mask_ids":[o["values"].get("experiment_mask_id") for o in r["attributes"]],
                     "review_status":"pending" if pending else "confirmed","verdict":verdict}
        if r.get("geometry_source"):
            result[eid]["geometry_source"]=r["geometry_source"]
        if r.get("subordinate_details"):
            result[eid]["subordinate_details"]=r["subordinate_details"]
    return result


def render_subset(output,capture,identity,frames,cc,conf):
    """Native same-pose image audit only; never load a detector or label model."""
    cfg={**cc,"mapping":conf["mapping"]}
    shared=output/"shared"
    shared.mkdir(exist_ok=True)
    rows={}
    with DetectorImages(cfg,frames,capture,shared,identity.get("scene_identity") or {}) as imgs:
        for ref in identity["refs"]:
            fid,view=ref.rsplit(":",1)
            frame=frames[fid]
            record=frame["views"][view]
            frozen=identity["inputs"][ref].get("selected_rgb_path")
            path=Path(frozen) if frozen else imgs.path(frame,view,record)
            with Image.open(path) as im:
                rows[ref]={"path":str(path),"width":im.width,"height":im.height}
    write_json(output/"rendered-rgb.json",{"source":identity["rgb_source"],"views":rows})
    sheet({ref:row["path"] for ref,row in rows.items()},output)
    print(f"Rendered {len(rows)} RGB views: {output/'rendered-rgb.json'}",flush=True)


def run(args):
    discovery_only = getattr(args, "discovery_only", False)
    if discovery_only and (args.reuse_inference or args.truth):
        raise ValueError("discovery-only requires fresh discovery, without --reuse-inference or instance --truth")
    if getattr(args,"render_only",False) and (discovery_only or args.reuse_inference or args.truth):
        raise ValueError("render-only cannot reuse inference, run discovery or evaluate truth")
    capture,output=Path(args.capture).resolve(),Path(args.output).resolve()
    if output==capture or capture in output.parents or (args.map and (output==Path(args.map).resolve().parent or Path(args.map).resolve().parent in output.parents)):
        raise ValueError("output must be separate from immutable capture/map")
    output.mkdir(parents=True,exist_ok=True)
    with locked(output), ResidentLabelWorker(output/"qwen-residency.jsonl") as resident, ExitStack() as stack:
        started=perf_counter()
        cc=read_json(capture/"config.json")
        conf=experiment_config(read_json(args.config),cc,args)
        quality=DepthQuality(min_depth_m=max(.15,cc["sensors"].get("depth_min_m",0.)))
        identity,frames,all_views,cc=prepare(args,output,capture,conf,quality)
        print(f"Frozen subset: {len(identity['refs'])} acquired views",flush=True)
        if getattr(args,"render_only",False):
            render_subset(output,capture,identity,frames,cc,conf)
            return
        optical = (stack.enter_context(OpticalBranch(cc["scene"],conf["mapping"],cc["sensors"],output/RESULT_DIR))
                   if optical_enabled(conf["mapping"]) and not discovery_only else None)
        def submit_optical(ref,active,image):
            rec=all_views[ref]
            optical.submit(ref,image,
                lambda path=relpath(capture,rec["depth"]): load_depth(path),rec["camera"],
                sam_response=active)
        # A cached complete inference still follows the original geometry path.
        # Fresh (including per-view cache hits) inference streams exact admission
        # while the resident SAM worker handles the next image.
        views={}
        admissions={}
        admission_world=None if discovery_only else World(cc["scene"],conf["mapping"],cc["sensors"])
        def commit_admission(ref,result):
            admissions[ref]=result[0]
        def admit_experiment_view(ref,active,image):
            rec=all_views[ref]
            depth=np.asarray(load_depth(relpath(capture,rec["depth"]))).squeeze()
            cam=rec["camera"]
            views[ref]=(depth,cam)
            return admit_view(admission_world,active,ref,depth,cam,image)
        with OrderedViewPipeline(commit_admission,enabled=conf["mapping"].get("sam31_pipeline",True)) as pipeline:
            def on_view(ref,active,image):
                if optical:
                    submit_optical(ref,active,image)
                pipeline.drain()
                pipeline.submit(ref,lambda:admit_experiment_view(ref,active,image))
            shared=run_inference(output,capture,identity,frames,cc,conf,reuse=args.reuse_inference,
                                 discovery_only=discovery_only,resident=resident,
                                 on_view=None if discovery_only else on_view)
            if optical:
                # Cached/reused inference has no fresh per-view callback, but
                # must apply the same trigger to its exact stored 2D proposals.
                for ref in identity["refs"]:
                    if ref not in optical.considered_refs:
                        submit_optical(ref,shared["rows"][ref]["response"],shared["images"][ref])
            pipeline.drain()
            pipeline_report=pipeline.report()
        if discovery_only:
            print(f"Discovery-only audit: {output/'shared/vlm_discovery.json'}",flush=True)
            return
        write_json(output/"sam31-pipeline.json",pipeline_report)
        admitted=None
        if admissions:
            admitted=(admission_world,admissions,pipeline_report["cpu_admission_seconds"])
        else:
            views={ref:(np.asarray(load_depth(relpath(capture,all_views[ref]["depth"]))).squeeze(),
                        all_views[ref]["camera"]) for ref in identity["refs"]}
        summary={"protocol":PROTOCOL,"views":len(views),"shared":{k:shared[k] for k in
                ("sam_stats","wall_seconds")},"inventory_failed":None,
                "discovery_status":"disabled","detection_protocol":FIXED_DETECTION_PROTOCOL,
                "reused_inference":shared.get("reused_from"),
                "raw_sam_masks":sum(len(r["response"]["detections"]) for r in shared["rows"].values()),
                "sam_proposals_before_2d_filter":sum(r["raw"].get("raw_proposal_count",0) for r in shared["rows"].values()),
                "variants":{}}
        dest=output/RESULT_DIR;dest.mkdir(exist_ok=True)
        print("Production Quality geometry/review",flush=True)
        world,raw,stats=geometry(dest,cc,conf,shared,views,admitted=admitted)
        summary["sam31_pipeline"]=pipeline_report
        def depth_for(ref):
            return views[ref][0]
        depth_for.depth_paths = {ref:relpath(capture,all_views[ref]["depth"]) for ref in views}
        optical_manifest=optical.freeze(conf,identity) if optical else None
        frozen=freeze_instances(world.entities,lambda ref:shared["images"][ref],dest,conf,
            identity=identity,metadata={"experiment_variant":RESULT_DIR,
                **({"optical_branch":optical_manifest} if optical_manifest else {})},
            view_catalog=({ref:cam for ref,(_,cam) in views.items()},depth_for))
        audit=annotate(frozen,dest/"review",conf,worker_factory=resident.acquire)
        if not optical_manifest:
            resident.close()
        reviewed=apply_labels(read_json(frozen),audit)
        provisional=public_objects(reviewed,audit["objects"],only_verified=False)
        verified=public_objects(reviewed,audit["objects"],only_verified=True)
        write_json(dest/"provisional-objects.json",provisional)
        write_json(dest/"before-group-objects.json",verified)
        from .experimental_group_review import review_groups
        group_started=perf_counter()
        grouped,verdicts,group_audit=review_groups(read_json(frozen),raw,audit,capture,conf,
            dest/"group-review",shared["images"],cc["scene"])
        if optical_manifest:
            world.entities=grouped
            summary["optical_branch"]=review_and_publish(world,dest/optical_manifest["path"],dest,conf,
                identity,worker_factory=resident.acquire)
            resident.close()
            for eid,row in grouped.items():
                if eid.startswith("optical_s"):
                    verdicts[eid]=row["vlm_annotation"]
        else:
            summary["optical_branch"]={"enabled":False,"status":"disabled"}
        verified=public_objects(grouped,verdicts,only_verified=True)
        final_rows=grouped
        stats.update(group_review_status=group_audit["status"],group_review_calls=group_audit["api_attempts"],
                     group_merges=len(group_audit["merged"]),group_pending=len(group_audit["pending_entities"]),
                     group_review_seconds=perf_counter()-group_started)
        write_json(dest/"objects-3d.json",verified)
        export_instances(dest/"objects-3d.ply",{k:final_rows[k] for k in verified})
        stats.update(final_confirmed=len(verified),provisional=len(provisional),
                     local_reviewed=audit.get("local_reviewed_count"),
                     local_status_counts=dict(Counter(v["status"] for v in audit.get("local_verdicts",{}).values())),
                     gpt_status=audit.get("gpt_status"),
                     gpt_required=audit.get("gpt_required_count"),
                     gpt_required_reason_counts=audit.get("gpt_required_reason_counts",{}),
                     pending_confirmed_local=sum(v["status"]=="confirmed" and v.get("requires_external_review",False) for v in audit["objects"].values()),
                     gpt_reviewed=audit.get("gpt_reviewed_count"),unresolved=len(audit["unresolved"]),
                     core_geometry_shape_risks=audit.get("core_geometry_shape_risk_count",0),
                     core_geometry_nested_merges=audit.get("core_geometry_pre_merge_count",0)+audit.get("core_geometry_final_merge_count",0)
                         +sum(p.get("relation")=="identity" for p in group_audit.get("final_core_geometry",{}).get("merges",{}).values()),
                     subordinate_details=sum(len(v.get("subordinate_details",[])) for v in verified.values()),
                     repaired_instance_count=audit.get("repaired_instance_count",0),
                     removed_observation_count=audit.get("removed_observation_count",0),
                     review_seconds=audit.get("seconds"),review_tokens={
                         k:audit.get(k) for k in ("input_tokens","output_tokens")})
        summary["pipeline_wall_seconds"]=perf_counter()-started
        summary["variants"][RESULT_DIR]=stats
        write_json(output/"summary.json",summary)
        if args.truth:
            from .object_experiment_eval import evaluate
            write_json(output/"evaluation.json",evaluate(output,read_json(args.truth)))
        print(f"Experiment summary: {output/'summary.json'}",flush=True)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture",required=True);p.add_argument("--map")
    p.add_argument("--config",default="configs/main.json");p.add_argument("--output",required=True)
    p.add_argument("--count",type=int,default=64);p.add_argument("--zones",type=int,default=2)
    p.add_argument("--center",type=float,nargs=3,action="append",default=[])
    p.add_argument("--neighborhood-m",type=float,default=2.5,help="Subset camera radius only, not a depth limit")
    p.add_argument("--refs",help="Explicit acquired frame:view JSON list or JSONL view/ref records")
    rgb=p.add_mutually_exclusive_group()
    rgb.add_argument("--archived-rgb",action="store_true",help="Use captured RGB; default rerenders same pose at configured native resolution")
    rgb.add_argument("--frozen-rgb",help="Previously rendered detector_rgb directory from the SAME capture (frame/view.jpg)")
    rgb.add_argument("--detector-rgb-resolution",type=int,help="Native RGB render width (same pose/FOV; depth unchanged)")
    p.add_argument("--render-only",action="store_true",help="Export selected RGB images without SAM, Qwen, GPT or fusion")
    p.add_argument("--allow-archived-rgb-fallback",action="store_true",help="Explicitly permit original RGB when a frozen native image is absent")
    p.add_argument("--reuse-inference",help="Reuse verified original Qwen/SAM outputs from a completed experiment; use a new output directory")
    p.add_argument("--model",choices=MODELS,help="One Qwen model for both discovery and review; defaults to configs/main.json")
    p.add_argument("--detector-weights");p.add_argument("--detector-python")
    p.add_argument("--model-python");p.add_argument("--model-root")
    p.add_argument("--truth",help="Manual truth JSON, evaluation only; never passed to models")
    p.add_argument("--discovery-only",action="store_true",help="Historical Qwen discovery-only ablation; no SAM, fusion or review")
    run(p.parse_args(argv))


if __name__=="__main__":
    main()

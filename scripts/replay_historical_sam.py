"""Offline full-scene SAM regression from a dense historical mapping capture.

Reuses the production H3 selector, calibrated original-photo matching,
ordered RGB-D admission, MaskClustering and glass-point deduplication.
No new robot exploration, GPT, Qwen, official semantic labels or eval poses.
The source capture is immutable; all derived files belong to a new run.
"""
import argparse
from collections import Counter
from functools import partial
import os
from pathlib import Path
import shutil
from time import perf_counter

from cognitive_vln.io import file_digest, read_json, write_json
from cognitive_vln.mapping import build
from cognitive_vln.mapping.original_photos import OriginalPhotos, semantic_frames
from cognitive_vln.mapping.original_photo_selection import (finalize_capture_originals,
    select_original_first_window, persist_original_window)
from cognitive_vln.semantic import replay_objects
from cognitive_vln.mapping.global_photo_selection import refine_global_selection
from cognitive_vln.semantic.adaptive_keyframes import AdaptiveCoverageAcquisition
from cognitive_vln.semantic.landmark_mapping import enabled as landmark_enabled
from scripts.audit_adaptive_acquisition import archived_views
from scripts.replay_frozen_rgb_landmarks import FrozenDetectorImages


def select_historical_views(capture, frames, mapping, *, view_source=archived_views):
    """Same window boundaries and H3 implementation as the offline audit.

    Selection metadata is attached only to the copied frame dictionaries;
    acquired RGB-D, sensor poses and raw geometry remain unchanged.
    """
    selector=AdaptiveCoverageAcquisition(mapping)
    index={f["id"]:f for f in frames}
    for f in frames:
        f["semantic_acquisition"]={}
    window={}
    poses=0
    counts=Counter()
    def flush():
        nonlocal poses
        if not window:
            return
        for ref,decision in selector.select_panorama(window).items():
            fid,view=ref.split(":",1)
            index[fid]["semantic_acquisition"][view]=decision
            counts["selected" if decision["selected"] else "discarded"]+=1
        window.clear()
        poses=0
    for event,views in view_source(capture):
        window.update(views)
        poses+=1
        if poses>=selector.cfg["window_poses"] or event in {
            "decision","decision_after_survey","task_end","post_task_end"}:
            flush()
    flush()
    expected=sum(len(f["views"]) for f in frames if not f.get("geometry_reused_from"))
    if sum(counts.values())!=expected:
        raise ValueError("historical RGB-D selection did not cover all independent views")
    if not counts["selected"]:
        raise ValueError("zero selected historical views")
    return {"counts":dict(counts),"independent_input_views":expected,
            "archived_views":sum(len(f["views"]) for f in frames),
            "selector":selector.report()}


def select_joint_historical_views(capture, frames, mapping, scene, *, view_source=archived_views):
    """Replay the production collector on dense archived observations.

    Do not preselect simulator keyframes or append real photos afterward.
    All simulator RGB-D remains available for geometry/navigation; only
    semantic selection records control which images enter SAM.
    """
    photos=OriginalPhotos(mapping,scene,capture)
    if photos.status!="available":
        raise RuntimeError("original calibrated RGB-D unavailable: "+photos.status)
    sampler=AdaptiveCoverageAcquisition(mapping)
    index={f["id"]:f for f in frames}
    for f in frames:
        if f.get("original_views") or f.get("semantic_original_views"):
            raise ValueError("joint replay expects dense simulator-only historical capture")
        f.pop("semantic_original_views",None)
        f["semantic_acquisition"]={}
        f["original_acquisition"]={}
        f["original_views"]={}
    window={}
    poses=0
    processed=0
    counts=Counter()
    sim_surface=set()
    def flush():
        nonlocal poses
        if not window:
            return
        origins={key:index[key[0]] for key in window}
        decisions,originals=select_original_first_window(
            window,sampler,photos,simulator_surface=sim_surface)
        persist_original_window(origins,decisions,originals,photos)
        for key in window:
            fid,view=key
            decision=decisions[key]
            index[fid]["semantic_acquisition"][view]=decision
            counts["selected" if decision["selected"] else "discarded"]+=1
        window.clear()
        poses=0
    for event,views in view_source(capture):
        window.update({tuple(ref.split(":",1)):values for ref,values in views.items()})
        poses+=1
        processed+=len(views)
        if poses>=sampler.cfg["window_poses"] or event in {
            "decision","decision_after_survey","task_end","post_task_end"}:
            flush()
        if processed and processed%400==0:
            print(f"Joint acquisition: {processed} simulator candidates; "
                  f"{counts['selected']} simulator, {len(photos.saved)} original selected",flush=True)
    flush()
    expected=sum(len(f["views"]) for f in frames if not f.get("geometry_reused_from"))
    if sum(counts.values())!=expected:
        raise ValueError("joint selection did not cover all independent historical views")
    originals=len(photos.saved)
    if not originals:
        raise RuntimeError("zero original RGB-D photos selected")
    # Same denominator as the original simulator-only coverage test.
    report={"counts":dict(counts),"independent_input_views":expected,
            "archived_views":sum(len(f["views"]) for f in frames),
            "selector":sampler.report(),
            "simulator_observed_surface_voxels":len(sim_surface),
            "simulator_surface_coverage":sum(k in sampler.first for k in sim_surface)/max(1,len(sim_surface)),
            "simulator_independent_coverage":sum(k in sampler.complete for k in sim_surface)/max(1,len(sim_surface))}
    original_report={**photos.report(),
        "selection_protocol":"online_original_first_h3_v1",
        "planned_unique_originals":originals,
        "planned_simulator_views":counts["selected"],
        "planned_total_views":counts["selected"]+originals,
        "simulator_surface_coverage":report["simulator_surface_coverage"],
        "simulator_independent_coverage":report["simulator_independent_coverage"]}
    return report,original_report


def link_or_copy(src,dst):
    try:
        os.link(src,dst)
    except OSError:
        shutil.copy2(src,dst)
    return dst


def reuse_selection(directory, source, source_raw, source_hash):
    """Consume a finished semantic selection without re-running photo matching."""
    root=Path(directory).resolve()
    summary=read_json(root/"summary.json")
    if (summary.get("status") not in {"selection_only_complete","ready_for_instance_review"}
            or summary.get("historical_frames_sha256")!=source_hash):
        raise ValueError("selection is incomplete or belongs to a different historical capture")
    capture=root/"capture"
    if Path(summary["historical_capture"]).resolve()!=source:
        raise ValueError("selection source path differs")
    digest=file_digest(capture/"frames.json")
    if summary.get("selection_manifest_sha256",digest)!=digest:
        raise ValueError("selection manifest changed")
    raw=read_json(capture/"frames.json")
    excluded={"semantic_acquisition","original_acquisition","original_views",
              "semantic_original_views","semantic_global_selection"}
    def geometry(frame):
        return {k:v for k,v in frame.items() if k not in excluded}
    if len(raw)!=len(source_raw) or any(geometry(a)!=geometry(b)
                                      for a,b in zip(raw,source_raw)):
        raise ValueError("frozen selection altered original robot observations")
    for name in ("config.json","split.json","teacher_trajectories.jsonl"):
        if file_digest(capture/name)!=file_digest(source/name):
            raise ValueError("frozen capture differs from source: "+name)
    report=read_json(root/"acquisition-audit.json")
    originals=read_json(root/"original-photo-audit.json")
    from cognitive_vln.mapping.original_photos import is_original
    from cognitive_vln.semantic.coverage_acquisition import acquisition_decision
    from cognitive_vln.io import relpath
    counts=Counter()
    for frame in semantic_frames(raw).values():
        if frame.get("geometry_reused_from"):
            continue
        for name,record in frame["views"].items():
            decision=acquisition_decision(frame,name)
            if (decision is not None and not decision["selected"]) or record.get("semantic_replaced_by"):
                continue
            if not is_original(record) and decision is None:
                raise ValueError("frozen joint selection lacks simulator decision")
            for field in ("rgb","depth"):
                if not relpath(capture,record[field]).is_file():
                    raise FileNotFoundError(record[field])
            counts["original" if is_original(record) else "simulator"]+=1
    if (counts["original"]!=originals["planned_unique_originals"]
            or counts["simulator"]!=originals["planned_simulator_views"]
            or sum(counts.values())!=originals["planned_total_views"]):
        raise ValueError(f"frozen photo count disagrees with audit: {counts}")
    return capture,raw,report,originals,digest


def run(args):
    source=Path(args.capture).resolve()
    out=Path(args.output).resolve()
    if source==out or source in out.parents or out in source.parents:
        raise ValueError("output must be independent of source capture")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("choose a fresh experiment output directory")
    from cognitive_vln.run_identity import require_current_revision
    require_current_revision(read_json(source/"capture.json"))
    config=read_json(args.config)
    historical=read_json(source/"config.json")
    raw=read_json(source/"frames.json")
    if not landmark_enabled(config):
        raise ValueError("current fixed-vocabulary landmark profile required")
    if not raw:
        raise ValueError("empty historical capture")
    if not all((source/name).is_file() for name in (
        "capture.json","frames.json","config.json","split.json",
        "teacher_trajectories.jsonl","coverage_progress.json")):
        raise ValueError("incomplete historical capture")
    out.mkdir(parents=True,exist_ok=True)
    started=perf_counter()
    timings={}
    source_hash=file_digest(source/"frames.json")
    config["mapping"].setdefault("original_photos",{}).update(
        enabled=True,require_dataset=True)
    # Keep the requested production settings and original archived RGB bytes.
    # The standard replay uses the copied image files for later GPT evidence.
    effective=out/"effective-config.json"
    write_json(effective,config)
    print(f"Historical capture: {source}; {len(raw)} frames",flush=True)
    if args.reuse_selection:
        if args.selection_only or args.selection_mode!="joint":
            raise ValueError("--reuse-selection runs the frozen joint plan through SAM")
        selected=Path(args.reuse_selection).resolve()
        if selected==out or selected in out.parents or out in selected.parents:
            raise ValueError("output must be independent of frozen selection")
        t=perf_counter()
        capture,raw,report,original_report,selection_hash=reuse_selection(
            selected,source,raw,source_hash)
        timings["selection_reuse_validation_seconds"]=perf_counter()-t
        print(f"[1-2/4] Reusing {original_report['planned_total_views']} frozen photos; no re-selection",flush=True)
        for name in ("global-photo-audit.json","acquisition-audit.json","original-photo-audit.json"):
            if (selected/name).is_file():
                shutil.copy2(selected/name,out/name)
    else:
        # Immutable history, hard-linked files; manifests are atomically replaced.
        capture=out/"capture"
        t=perf_counter()
        shutil.copytree(source,capture,copy_function=link_or_copy)
        if args.selection_mode=="joint":
            print("[1/4] Joint native-first H3 selection on archived RGB-D",flush=True)
            report,original_report=select_joint_historical_views(
                capture,raw,config["mapping"],historical["scene"])
            timings["joint_selection_and_copy_seconds"]=perf_counter()-t
            print("[2/4] Joint selection complete",flush=True)
        else:
            print("[1/4] H3 selection on archived simulator RGB-D",flush=True)
            report=select_historical_views(source,raw,config["mapping"])
            timings["historical_selection_and_copy_seconds"]=perf_counter()-t
            print("[2/4] Original calibrated RGB-D matching and coverage selection",flush=True)
            t=perf_counter()
            if (capture/"semantic_original_selection").exists():
                raise ValueError("expected a dense historical capture before final original-photo selection")
            original_report=finalize_capture_originals(raw,capture,config["mapping"],
                                                       historical["scene"],build.load_depth)
            timings["original_selection_seconds"]=perf_counter()-t
        if args.selection_mode=="joint" and not args.no_global_refine:
            t=perf_counter()
            reference=None
            if args.compare_simulator_baseline:
                print("Replaying pure simulator H3 reference for same-target audit",flush=True)
                reference=[{**frame,"original_views":{},"original_acquisition":{}}
                           for frame in raw]
                select_historical_views(source,reference,config["mapping"])
            print("Global photo refinement before SAM",flush=True)
            global_report=refine_global_selection(raw,capture,config["mapping"],
                                                  build.load_depth,reference_frames=reference)
            write_json(out/"global-photo-audit.json",global_report)
            if global_report.get("status")=="complete":
                original_report["before_global_refine"]={
                    k:original_report[k] for k in ("planned_unique_originals",
                            "planned_simulator_views","planned_total_views")}
                final=global_report["after_counts"]
                original_report.update(planned_unique_originals=final["original"],
                    planned_simulator_views=final["simulator"],planned_total_views=final["total"])
                report["online_counts"]=dict(report["counts"])
                report["counts"]={"selected":final["simulator"],
                                  "discarded":report["independent_input_views"]-final["simulator"]}
                report["global_projected_coverage"]=global_report["after_coverage"]
                original_report["global_refinement"]={k:v for k,v in global_report.items()
                                                      if k!="decisions"}
            timings["global_selection_and_reference_seconds"]=perf_counter()-t
            print({k:v for k,v in global_report.items() if k!="decisions"},flush=True)
        if not original_report.get("planned_unique_originals"):
            raise RuntimeError("no usable original RGB-D photos selected")
        write_json(capture/"frames.json",raw)
        write_json(out/"acquisition-audit.json",report)
        write_json(out/"original-photo-audit.json",original_report)
        selection_hash=file_digest(capture/"frames.json")
    print(report,flush=True)
    print({k:v for k,v in original_report.items() if k!="supplementary_selection"},flush=True)
    if args.selection_only:
        summary={"historical_capture":str(source),"historical_frames_sha256":source_hash,
                 "selection_manifest_sha256":selection_hash,
                 "selection_mode":args.selection_mode,"selection":report["counts"],
                 "original_photo_selection":original_report,"qwen_calls":0,"gpt_calls":0,
                 "timings":{**timings,"total_seconds":perf_counter()-started},
                 "status":"selection_only_complete"}
        write_json(out/"summary.json",summary)
        print({**summary,"original_photo_selection":{
            k:v for k,v in original_report.items() if k!="supplementary_selection"}},flush=True)
        return
    print("[3/4] Reuse original geometry checkpoint and validate graph (no detector)",flush=True)
    t=perf_counter()
    # The checkpoint is bound to the original manifest. Validate it against
    # that immutable source, not the new semantic photo overlay.
    geometry=out/"geometry"
    if args.reuse_geometry:
        base_path=Path(args.reuse_geometry).resolve()
        baseline=read_json(base_path)
        meta=baseline["source"]
        if (meta.get("object_detector") is not None
                or meta.get("teacher_trace_sha256")!=file_digest(source/"teacher_trajectories.jsonl")
                or meta.get("scene_identity")!=read_json(source/"capture.json")["scene_identity"]
                or not baseline.get("exploration_audit",{}).get("ready")
                or Path(baseline["capture_root"]).resolve()!=source):
            raise ValueError("geometry cache is not the validated no-detector export of this source")
        print(f"Reusing validated no-detector geometry: {base_path}",flush=True)
    else:
        build.main(["--config",str(source/"config.json"),"--capture",str(source),
                    "--output",str(geometry),"--no-detector"])
        baseline=read_json(geometry/"map.json")
    if baseline["source"].get("frames_sha256")!=source_hash:
        raise ValueError("geometry export does not bind to historical capture")
    baseline["frames"]=semantic_frames(raw)
    baseline["capture_root"]=str(capture)
    baseline["source"]["frames_sha256"]=file_digest(capture/"frames.json")
    baseline["source"]["historical_geometry_frames_sha256"]=source_hash
    baseline_path=out/"replay-baseline.json"
    write_json(baseline_path,baseline)
    timings["geometry_validation_seconds"]=perf_counter()-t
    print("[4/4] Production SAM, 3D fusion, glass dedup, frozen evidence; no VLM review",flush=True)
    t=perf_counter()
    cache=Path(args.sam31_cache_dir).resolve() if args.sam31_cache_dir else out/"sam-cache"
    if cache==source or source in cache.parents:
        raise ValueError("cache must not write into historical source")
    objects=out/"objects"
    # Use existing archived-image adapter, with no pre-rendered override.
    # This copies selected source images into the usual detector_rgb paths
    # and never starts Habitat or renders new robot observations.
    archived_only=out/"no-rendered-overrides"
    original_adapter=replay_objects.DetectorImages
    try:
        replay_objects.DetectorImages=partial(FrozenDetectorImages,
            frozen_rgb=archived_only,allow_capture_rgb=True)
        replay_objects.main(["--map",str(baseline_path),"--capture",str(capture),
            "--config",str(effective),"--output",str(objects),"--sam31-mode","hybrid",
            "--current-vocabulary","--freeze-only","--sam31-cache-dir",str(cache)])
    finally:
        replay_objects.DetectorImages=original_adapter
    frozen=read_json(objects/"frozen_instances.json")
    if file_digest(source/"frames.json")!=source_hash or file_digest(capture/"frames.json")!=selection_hash:
        raise RuntimeError("source or selected manifest unexpectedly changed")
    timings["sam_fusion_evidence_seconds"]=perf_counter()-t
    timings["total_seconds"]=perf_counter()-started
    summary={"historical_capture":str(source),"historical_frames_sha256":source_hash,
                 "selection_manifest_sha256":selection_hash,
             "selection_mode":args.selection_mode,
             "selection":report["counts"],"original_photo_selection":original_report,
             "frozen_instances":len(frozen["instances"]),
             "frozen_instance_file":str(objects/"frozen_instances.json"),
             "qwen_calls":0,"gpt_calls":0,"timings":timings,
             "status":"ready_for_instance_review"}
    write_json(out/"summary.json",summary)
    print(summary,flush=True)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--config",default="configs/main.json")
    p.add_argument("--sam31-cache-dir",help="Optional exact-image cache for a retry")
    p.add_argument("--reuse-selection",help="Completed joint selection output directory; read-only")
    p.add_argument("--reuse-geometry",help="Validated prior no-detector geometry/map.json for the exact source")
    p.add_argument("--selection-mode",choices=("joint","legacy"),default="joint",
                   help="Joint original-first production policy, or historical two-stage comparison")
    p.add_argument("--no-global-refine",action="store_true",help="Joint H3 only, without global pruning")
    p.add_argument("--compare-simulator-baseline",action="store_true",help="Audit pure simulator H3 on the same measured target")
    p.add_argument("--selection-only",action="store_true",
                   help="Stop after CPU photo selection; no geometry, SAM or VLM")
    run(p.parse_args(argv))


if __name__=="__main__":
    main()

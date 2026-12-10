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
from cognitive_vln.v2 import build
from cognitive_vln.v2.original_photos import semantic_frames
from cognitive_vln.v2.original_photo_selection import finalize_capture_originals
from cognitive_vln.v3 import replay_objects
from cognitive_vln.v3.adaptive_keyframes import AdaptiveCoverageAcquisition
from cognitive_vln.v3.landmark_mapping import enabled as landmark_enabled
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


def link_or_copy(src,dst):
    try:
        os.link(src,dst)
    except OSError:
        shutil.copy2(src,dst)
    return dst


def run(args):
    source=Path(args.capture).resolve()
    out=Path(args.output).resolve()
    if source==out or source in out.parents or out in source.parents:
        raise ValueError("output must be independent of source capture")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("choose a fresh experiment output directory")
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
    print("[1/4] H3 selection on archived simulator RGB-D",flush=True)
    t=perf_counter()
    report=select_historical_views(source,raw,config["mapping"])
    timings["historical_selection_seconds"]=perf_counter()-t
    write_json(out/"acquisition-audit.json",report)
    print(report,flush=True)
    print("[2/4] Original calibrated RGB-D matching and coverage selection",flush=True)
    t=perf_counter()
    # All source files are read-only in this pipeline. JSON manifests are
    # replaced atomically, never edited in place; new photos are written
    # to a new folder in the private capture copy.
    capture=out/"capture"
    shutil.copytree(source,capture,copy_function=link_or_copy)
    selection_dir=capture/"semantic_original_selection"
    if selection_dir.exists():
        raise ValueError("expected a dense historical capture before final original-photo selection")
    original_report=finalize_capture_originals(raw,capture,config["mapping"],
                                               historical["scene"],build.load_depth)
    if not original_report.get("planned_unique_originals"):
        raise RuntimeError("no usable original RGB-D photos selected")
    write_json(capture/"frames.json",raw)
    timings["original_selection_and_copy_seconds"]=perf_counter()-t
    write_json(out/"original-photo-audit.json",original_report)
    print(original_report,flush=True)
    print("[3/4] Reuse original geometry checkpoint and validate graph (no detector)",flush=True)
    t=perf_counter()
    # The checkpoint is bound to the original manifest. Validate it against
    # that immutable source, not the new semantic photo overlay.
    geometry=out/"geometry"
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
    if file_digest(source/"frames.json")!=source_hash:
        raise RuntimeError("historical source manifest unexpectedly changed")
    timings["sam_fusion_evidence_seconds"]=perf_counter()-t
    timings["total_seconds"]=perf_counter()-started
    summary={"historical_capture":str(source),"historical_frames_sha256":source_hash,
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
    run(p.parse_args(argv))


if __name__=="__main__":
    main()

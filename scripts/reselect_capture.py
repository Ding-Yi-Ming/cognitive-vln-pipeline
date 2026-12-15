"""Re-select semantic photos on an immutable historical Habitat capture.

Restore missing simulator RGB at the recorded pose with the existing calibrated
renderer. Reuse recorded depth, trajectories and task split. No exploration,
new robot positions, SAM, GPT or official annotations are used in preparation.
Run the standard rebuild-map command on the prepared capture afterwards.
"""
import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path
import shutil
from time import perf_counter

from cognitive_vln.io import read_json, relpath, write_json
from cognitive_vln.mapping.build import load_depth
from cognitive_vln.mapping.detector_images import DetectorImages
from cognitive_vln.mapping.fusion_checkpoint import NAME as CHECKPOINT_NAME, validate_aliases
from cognitive_vln.mapping.global_photo_selection import refine_global_selection
from cognitive_vln.mapping.original_photos import is_original
from scripts.replay_historical_sam import (
    link_or_copy, select_historical_views, select_joint_historical_views)


def prepare_frames(frames, capture, historical, meta, *, renderer=DetectorImages):
    """Restore only missing RGB. The original camera and metric depth stay fixed."""
    validate_aliases(frames)
    index={f["id"]:f for f in frames}
    cfg=deepcopy(historical)
    cfg["sensors"]=deepcopy(meta.get("capture_sensors") or historical["sensors"])
    size=cfg["sensors"].get("rgb_resolution",224)
    cfg["mapping"]["detector_rgb_resolution"]=size if isinstance(size,int) else size[0]
    stats=Counter()
    with renderer(cfg,index,capture,capture/"reselected-rgb",meta["scene_identity"]) as images:
        for frame in frames:
            if frame.get("geometry_reused_from"):
                continue
            for name,record in frame["views"].items():
                if is_original(record):
                    raise ValueError("expected raw robot views, not a semantic map overlay")
                if not relpath(capture,record["depth"]).is_file():
                    raise FileNotFoundError(record["depth"])
                rgb=record.get("rgb")
                if rgb and relpath(capture,rgb).is_file():
                    stats["reused_rgb"]+=1
                else:
                    path=Path(images.path(frame,name,record))
                    record["rgb"]=str(path.relative_to(capture))
                    record["rgb_role"]="replayed_candidate"
                    stats["rendered_rgb"]+=1
                # Remove only previous semantic eligibility, not sensor data.
                record.pop("semantic_replaced_by",None)
                if record.get("rgb_role")=="geometry_only":
                    record["rgb_role"]="replayed_candidate"
                if sum(stats.values())%250==0:
                    print("RGB restoration:",dict(stats),flush=True)
    for frame in frames:
        if frame.get("geometry_reused_from"):
            frame["views"]=deepcopy(index[frame["geometry_reused_from"]]["views"])
        for key in ("semantic_acquisition","original_acquisition","original_views",
                    "semantic_original_views","semantic_global_selection"):
            frame.pop(key,None)
    validate_aliases(frames)
    return dict(stats)


def retained_h3_report(raw, reference, originals):
    """Exact retained simulator IDs, not just equal aggregate coverage."""
    def selected(frames):
        return {(f["id"],name) for f in frames if not f.get("geometry_reused_from")
                for name,d in f.get("semantic_acquisition",{}).items() if d["selected"]}
    actual,expected=selected(raw),selected(reference)
    native=sum(len(f.get("original_views",{})) for f in raw
               if not f.get("geometry_reused_from"))
    if native!=originals["planned_unique_originals"]:
        raise ValueError("original selection count mismatch")
    if any(r.get("replaces_simulator") for f in raw for r in f.get("original_views",{}).values()):
        raise ValueError("a native photo replaced a simulator keyframe")
    counts={"simulator":len(actual),"original":native,"total":len(actual)+native}
    return {"protocol":"retained_simulator_h3_v1","status":"complete",
            "refinement_disabled":True,"before_counts":counts,"after_counts":counts,
            "removed_counts":{"simulator":0,"original":0,"total":0},
            "surface_retained":1.,"independent_retained":1.,
            "reference_coverage_pass":actual==expected,
            "reference_check":"exact_simulator_keyframe_ids",
            "missing_reference_views":sorted(expected-actual),
            "extra_simulator_views":sorted(actual-expected)}


def run(args):
    source=Path(args.capture).resolve()
    out=Path(args.output).resolve()
    if source==out or source in out.parents or out in source.parents:
        raise ValueError("choose a new output outside the source capture")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("choose a fresh preparation directory")
    for name in ("capture.json","frames.json","config.json","split.json",
                 "teacher_trajectories.jsonl","coverage_progress.json"):
        if not (source/name).is_file():
            raise FileNotFoundError(source/name)
    historical=read_json(source/"config.json")
    current=read_json(args.config)
    meta=read_json(source/"capture.json")
    from cognitive_vln.run_identity import require_current_revision
    require_current_revision(meta)
    raw=read_json(source/"frames.json")
    if not raw or meta.get("mapping_coverage_ready") is not True:
        raise ValueError("requires a completed historical mapping capture")
    if current["scene"]!=historical["scene"]:
        raise ValueError("current config and historical capture must use the same scene")
    mapping=historical["mapping"]
    for key in ("coverage_acquisition","global_photo_selection","original_photos"):
        mapping[key]=deepcopy(current["mapping"][key])
    mapping["render_primary_instances"]=current["mapping"].get("render_primary_instances",False)
    if not mapping["coverage_acquisition"].get("independent_source_ledgers"):
        raise ValueError("use the current independent-source photo selection config")
    mapping["original_photos"].update(enabled=True,require_dataset=True)
    started=perf_counter()
    out.mkdir(parents=True,exist_ok=True)
    capture=out/"capture"
    def copy_input(src,dst):
        # Native RGB-D materialization can overwrite paths, so never hard-link
        # those writable files to the original capture.
        if "original_rgbd" in Path(src).relative_to(source).parts:
            return shutil.copy2(src,dst)
        return link_or_copy(src,dst)
    shutil.copytree(source,capture,copy_function=copy_input)
    # The checkpoint is bound to the old manifest; do not use a stale binding.
    # Standard rebuild-map safely reconstructs geometry from the same raw rays.
    (capture/CHECKPOINT_NAME).unlink(missing_ok=True)
    t=perf_counter()
    restored=prepare_frames(raw,capture,historical,meta)
    render_seconds=perf_counter()-t
    print("RGB restoration complete:",restored,flush=True)
    write_json(capture/"frames.json",raw)
    t=perf_counter()
    report,originals=select_joint_historical_views(
        capture,raw,mapping,historical["scene"])
    write_json(out/"acquisition-audit.json",report)
    write_json(out/"original-photo-audit.json",originals)
    reference=[{**f,"original_views":{},"original_acquisition":{}} for f in raw]
    select_historical_views(capture,reference,mapping)
    if mapping["global_photo_selection"].get("enabled",True):
        global_report=refine_global_selection(raw,capture,mapping,load_depth,
                                             reference_frames=reference)
    else:
        global_report=retained_h3_report(raw,reference,originals)
    if global_report.get("status")!="complete":
        raise RuntimeError("global selection did not complete: "+str(global_report.get("status")))
    counts=global_report["after_counts"]
    originals["before_global_refine"]={k:originals[k] for k in (
        "planned_unique_originals","planned_simulator_views","planned_total_views")}
    originals.update(planned_unique_originals=counts["original"],
                     planned_simulator_views=counts["simulator"],
                     planned_total_views=counts["total"])
    write_json(out/"original-photo-audit.json",originals)
    write_json(out/"global-photo-audit.json",global_report)
    write_json(capture/"global-photo-audit.json",global_report)
    write_json(capture/"semantic_acquisition.json",report["selector"])
    write_json(capture/"original_photo_audit.json",originals)
    validate_aliases(raw)
    write_json(capture/"frames.json",raw)
    # The copy retains the historical physical sensor config; only the
    # semantic photo settings were replaced. Never allow continuation of
    # exploration from this derived capture.
    write_json(capture/"config.json",historical)
    meta.update(semantic_acquisition=report["selector"],original_photos=originals,
                historical_capture_reselection={"source":str(source),"rgb_restoration":restored,
                                                "selected_counts":counts})
    write_json(capture/"capture.json",meta)
    budget_pass=args.max_photos is None or counts["total"]<=args.max_photos
    reference_pass=global_report.get("reference_coverage_pass") is True
    summary={"status":("selection_only_complete" if budget_pass and reference_pass else
                       "selection_requires_review"),"source_capture":str(source),
             "photo_budget":args.max_photos,"photo_budget_pass":budget_pass,
             "prepared_capture":str(capture),"rgb_restoration":restored,
             "before_global":global_report["before_counts"],"after_global":counts,
             "surface_retained":global_report["surface_retained"],
             "independent_retained":global_report["independent_retained"],
             "reference_coverage_pass":global_report.get("reference_coverage_pass"),
             "render_seconds":render_seconds,"selection_seconds":perf_counter()-t,
             "total_seconds":perf_counter()-started,"gpt_calls":0,"sam_calls":0}
    write_json(out/"summary.json",summary)
    print(summary,flush=True)
    if not budget_pass or not reference_pass:
        raise RuntimeError("Photo selection exceeds budget or fails reference coverage; inspect summary.json before SAM")
    return summary


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture",required=True)
    p.add_argument("--config",default="configs/gpt_only.json")
    p.add_argument("--output",required=True)
    p.add_argument("--max-photos",type=int,default=None,
                   help="Optional review gate; no default photo-count limit or truncation")
    args=p.parse_args(argv)
    if args.max_photos is not None and args.max_photos<1:
        p.error("--max-photos must be positive")
    run(args)


if __name__=="__main__":
    main()

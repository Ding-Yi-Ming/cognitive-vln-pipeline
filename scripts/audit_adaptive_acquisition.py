"""Replay the production collector on a *dense* historical RGB-D capture.
No Habitat, labels, SAM, GPT, or official camera index is used for selection.
Run from repository root with: python -m scripts.audit_adaptive_acquisition ...
"""
import argparse
from collections import Counter
import io
import json
from pathlib import Path
from time import perf_counter
import zipfile

import numpy as np
from PIL import Image

from cognitive_vln.io import read_json, relpath, write_json
from cognitive_vln.v2.build import load_depth
from cognitive_vln.v3.adaptive_keyframes import AdaptiveCoverageAcquisition
from cognitive_vln.v3.coverage_acquisition import CoverageAcquisition


def archived_views(capture):
    for frame in read_json(capture/"frames.json"):
        if frame.get("geometry_reused_from"):
            continue
        views={}
        for name, record in frame["views"].items():
            if not record.get("rgb"):
                raise ValueError("A dense historical capture with paired RGB-D is required")
            with Image.open(relpath(capture,record["rgb"])) as im:
                rgb=np.asarray(im.convert("RGB"))
            ref=frame["id"]+":"+name
            views[ref]=(record["camera"],load_depth(relpath(capture,record["depth"])),rgb)
        yield frame["event"], views


def historical_zip(path, rgb_size):
    with zipfile.ZipFile(path) as archive:
        rows=sorted(json.loads(archive.read("inputs/input-sources.json"))["frames"],key=lambda r:r["ref"])
        for row in rows:
            with Image.open(io.BytesIO(archive.read(row["rgb_in_archive"]))) as im:
                rgb=np.asarray(im.convert("RGB").resize((rgb_size,rgb_size),Image.Resampling.BOX))
            with np.load(io.BytesIO(archive.read(row["depth_in_archive"])),allow_pickle=False) as packet:
                depth=packet["depth"]
            yield "forward",{row["ref"]:(row["camera"],depth,rgb)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sources=parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--capture",type=Path)
    sources.add_argument("--historical-zip",type=Path)
    parser.add_argument("--config",type=Path,default=Path("configs/main.json"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--repeat",type=int,default=1,help="Synthetic repeated replay, not independent new observations")
    args=parser.parse_args()
    if args.repeat<1: parser.error("--repeat must be positive")
    config=read_json(args.config)
    new=AdaptiveCoverageAcquisition(config["mapping"])
    old=CoverageAcquisition({"coverage_acquisition":{"enabled":True}})
    if args.historical_zip:
        counts={r["ref"]:r["detections"] for r in json.loads(zipfile.ZipFile(args.historical_zip).read("inputs/input-sources.json"))["frames"]}
    else:
        counts={}
    result=[];passes=[];window={};poses=0;secs=Counter()
    def flush():
        nonlocal poses
        start=perf_counter()
        decisions=new.select_panorama(window)
        secs["adaptive_selection"]+=perf_counter()-start
        result.extend({"ref":ref,**d} for ref,d in decisions.items())
        window.clear();poses=0
    for repeat in range(args.repeat):
        begin=len(result); old_begin=old.report()["selected_views"]
        source=archived_views(args.capture) if args.capture else historical_zip(args.historical_zip,config["sensors"]["rgb_resolution"])
        for event,views in source:
            for ref,values in views.items():
                start=perf_counter()
                old.select(*values)
                secs["legacy_selection"]+=perf_counter()-start
                window[ref]=values
            poses+=1
            if poses>=new.cfg["window_poses"] or event in {"decision","decision_after_survey","task_end","post_task_end"}:
                flush()
        if window: flush()
        chosen=[d["ref"] for d in result[begin:] if d["selected"]]
        passes.append({"pass":repeat+1,"selected":len(chosen),"legacy_selected":old.report()["selected_views"]-old_begin,
                       "selected_refs":chosen,"historical_mask_observations_retained":sum(counts.get(r,0) for r in chosen) if counts else None})
    report={"source":str(args.capture or args.historical_zip),"synthetic_repeat_passes":args.repeat,
            "passes":passes,"adaptive":new.report(),"legacy":old.report(),
            "selection_seconds":dict(secs),"decisions":result,
            "historical_mask_observations":sum(counts.values()) if counts else None,
            "limitations":"Sampled surface coverage and cached mask-observation counts are not instance recall or full mapping runtime."}
    write_json(args.out,report)
    print(json.dumps({k:v for k,v in report.items() if k!="decisions"},indent=2))


if __name__=="__main__":
    main()

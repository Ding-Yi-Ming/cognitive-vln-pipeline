"""Read-only passage search benchmark on archived sensor packets.

Compare the production incremental scan to a fresh full scan at each
snapshot, optionally also to the previous implementation from Git. No
NavMesh, ground truth, GPT, SAM or replayed speculative movements.
"""
import argparse
from collections import Counter
import io
import json
from pathlib import Path
import subprocess
import types
from time import perf_counter
from unittest.mock import patch
import zipfile

import numpy as np

from cognitive_vln.io import read_json, relpath, write_json
from cognitive_vln.mapping.build import load_depth
from cognitive_vln.mapping.coverage import assess
from cognitive_vln.mapping.fusion_checkpoint import load_checkpoint
from cognitive_vln.mapping.multilevel import elevation_passages
from cognitive_vln.mapping.range_observations import make_fusion, replay_clouds


def historical_zip(path, cfg):
    with zipfile.ZipFile(path) as z:
        rows=sorted(json.loads(z.read("inputs/input-sources.json"))["frames"],key=lambda r:r["ref"])
        for row in rows:
            camera=row["camera"]
            foot=np.asarray(camera["position"])-[0,cfg["sensors"]["height_m"],0]
            with np.load(io.BytesIO(z.read(row["depth_in_archive"])),allow_pickle=False) as packet:
                depth=packet["depth"]
            yield row["ref"],foot.tolist(),[(camera,depth)],None


def archived_capture(path):
    for row in read_json(path/"frames.json"):
        views=[] if row.get("geometry_reused_from") else [
            (record["camera"],load_depth(relpath(path,record["depth"])))
            for record in row["views"].values()]
        yield row["id"],row["pose"]["position"],views,row


def baseline(revision):
    source=subprocess.check_output(["git","show",revision+":cognitive_vln/mapping/multilevel.py"])
    mod=types.ModuleType("cognitive_vln.mapping._baseline_multilevel")
    exec(compile(source,"baseline_multilevel.py","exec"),mod.__dict__)
    return mod.elevation_passages


def run(fn, fusion, floors, history, **kwargs):
    # Equal cold support caches across implementations; the incremental
    # passage index itself survives between successive snapshots.
    fusion.elevation._support_cache.clear()
    with patch.object(fusion.elevation,"step",wraps=fusion.elevation.step) as step:
        begin=perf_counter()
        rows=fn(fusion,floors,history,**kwargs)
        seconds=perf_counter()-begin
    return rows,{"seconds":seconds,"swept_step_calls":step.call_count,
                 "passages":len(rows),
                 "isolated_steps":sum(len(r["elevation_path"])==2 for r in rows),
                 "multi_tread":sum(len(r["elevation_path"])>=3 for r in rows)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sources=parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--capture",type=Path)
    sources.add_argument("--historical-zip",type=Path)
    sources.add_argument("--final-checkpoint",type=Path,
                         help="Compare both updated searches on the saved final online fusion state")
    parser.add_argument("--config",type=Path,default=Path("configs/main.json"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--baseline-revision")
    parser.add_argument("--audit-every",type=int,default=1)
    parser.add_argument("--unchanged-repeats",type=int,default=1)
    args=parser.parse_args()
    if args.audit_every<1 or args.unchanged_repeats<0:
        parser.error("invalid audit interval or repeat count")
    if args.final_checkpoint:
        capture=args.final_checkpoint
        cfg=read_json(capture/"config.json")
        frames=read_json(capture/"frames.json")
        meta=read_json(capture/"capture.json")
        fusion=load_checkpoint(capture,cfg,meta["scene_identity"],frames)
        if fusion is None:
            raise ValueError("saved fusion checkpoint is absent or incompatible")
        with (capture/"teacher_trajectories.jsonl").open() as trace:
            initial=json.loads(next(trace))["steps"][0]["position"]
        history_path=capture/"frontier_history.json"
        history=read_json(history_path).get("records",{}).values() if history_path.is_file() else ()
        source=[("saved_final_fusion",initial,[],None)]
    else:
        cfg=read_json(args.config)
        fusion=make_fusion(cfg)
        history=()
        source=archived_capture(args.capture) if args.capture else historical_zip(args.historical_zip,cfg)
    mapping={**cfg["mapping"],"robot_clearance_m":fusion.safety}
    old=baseline(args.baseline_revision) if args.baseline_revision else None
    initial=None; previous=list(history); previous_old=list(history); snapshots=[]; totals={}
    for i,(ref,foot,views,frame) in enumerate(source,1):
        if initial is None: initial=foot
        if not args.final_checkpoint:
            fusion.visit(foot)
        for camera,depth in views:
            fusion.observe(depth,camera,foot)
        if frame is not None and not frame.get("geometry_reused_from"):
            replay_clouds(fusion,frame,args.capture)
        if not args.final_checkpoint and i%args.audit_every: continue
        floors,_,_=assess(fusion.finalize(),initial,mapping,search_elevation=False)
        for repetition in range(1+args.unchanged_repeats):
            rows,new=run(elevation_passages,fusion,floors,previous)
            new.update(fusion._passage_index.last_stats)
            full,reference=run(elevation_passages,fusion,floors,previous,incremental=False)
            if rows!=full: raise AssertionError(f"incremental passage mismatch at {ref}")
            result={"ref":ref,"unchanged_repeat":bool(repetition),"incremental":new,"full":reference,
                    "changed_tile_xz":list(fusion._passage_index.last_changed_tiles)}
            previous=rows
            if old:
                previous_old,stats=run(old,fusion,floors,previous_old)
                result["legacy"]=stats
            for key in ("incremental","full","legacy"):
                if key in result:
                    totals.setdefault(key,Counter()).update(result[key])
            snapshots.append(result)
        print(f"{i} {ref}: {new['passages']} passages; "
              f"incremental {new['seconds']:.4f}s / full {reference['seconds']:.4f}s",flush=True)
    report={"sensor_snapshots":len(snapshots)//(1+args.unchanged_repeats),
            "exact_incremental_full_agreement":True,"totals":totals,"snapshots":snapshots,
            "source_mode":"saved_final_fusion" if args.final_checkpoint else "raw_sensor_replay",
            "limitations":("Final saved online fusion includes recorded links, hazards and repairs. "
                           "Unchanged repeats are microbenchmarks." if args.final_checkpoint else
                           "Raw replay omits inter-frame motion links, hazard detections and GPT repairs. "
                           "Unchanged repeats are microbenchmarks.")}
    write_json(args.out,report)
    print(json.dumps({k:v for k,v in report.items() if k!="snapshots"},indent=2))


if __name__=="__main__":
    main()

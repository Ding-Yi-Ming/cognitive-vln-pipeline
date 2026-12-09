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
from cognitive_vln.v2.build import load_depth
from cognitive_vln.v2.coverage import assess
from cognitive_vln.v2.multilevel import elevation_passages
from cognitive_vln.v2.range_observations import make_fusion, replay_clouds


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
    source=subprocess.check_output(["git","show",revision+":cognitive_vln/v2/multilevel.py"])
    mod=types.ModuleType("cognitive_vln.v2._baseline_multilevel")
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
    parser.add_argument("--config",type=Path,default=Path("configs/main.json"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--baseline-revision")
    parser.add_argument("--audit-every",type=int,default=1)
    parser.add_argument("--unchanged-repeats",type=int,default=1)
    args=parser.parse_args()
    if args.audit_every<1 or args.unchanged_repeats<0:
        parser.error("invalid audit interval or repeat count")
    cfg=read_json(args.config); fusion=make_fusion(cfg)
    mapping={**cfg["mapping"],"robot_clearance_m":fusion.safety}
    old=baseline(args.baseline_revision) if args.baseline_revision else None
    source=archived_capture(args.capture) if args.capture else historical_zip(args.historical_zip,cfg)
    initial=None; previous=[]; previous_old=[]; snapshots=[]; totals={}
    for i,(ref,foot,views,frame) in enumerate(source,1):
        if initial is None: initial=foot
        fusion.visit(foot)
        for camera,depth in views:
            fusion.observe(depth,camera,foot)
        if frame is not None and not frame.get("geometry_reused_from"):
            replay_clouds(fusion,frame,args.capture)
        if i%args.audit_every: continue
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
        print(f"{i} {ref}: {new['passages']} passages; repeated scan {new['seconds']:.4f}s",flush=True)
    report={"sensor_snapshots":len(snapshots)//(1+args.unchanged_repeats),
            "exact_incremental_full_agreement":True,"totals":totals,"snapshots":snapshots,
            "limitations":"RGB-D and recorded range packets only; visits are recorded, but omitted inter-frame action links, hazard detections and GPT repairs are not recreated. Unchanged repeats are deliberate microbenchmarks, not end-to-end runtime."}
    write_json(args.out,report)
    print(json.dumps({k:v for k,v in report.items() if k!="snapshots"},indent=2))


if __name__=="__main__":
    main()

#!/usr/bin/env python3
"""Fresh full-vocabulary SAM throughput and polygon regression on fixed photos.

Run in the simulator environment with the existing separate SAM Python.
No SAM result cache, GPT, geometry or file rendering. Warmup is excluded
from measured throughput and separately reported. Use a previous Git
worktree as PYTHONPATH to generate the baseline with this same script.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
import os

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment

from cognitive_vln.io import file_digest, read_json, write_json
from cognitive_vln.sam31_detector import SAM31Worker, IMAGE_SIZE
from cognitive_vln.reasoning.landmark_mapping import fixed_landmark_prompts


def masks(rows, shape=(648,648)):
    result=[]
    for row in rows:
        m=Image.new("1",shape)
        ImageDraw.Draw(m).polygon([(x*(shape[0]-1),y*(shape[1]-1))
                                   for x,y in row["polygon"]],fill=1)
        result.append(np.asarray(m,dtype=bool))
    return result


def compare(reference, current):
    if reference["classes"]!=current["classes"]:
        raise ValueError("baseline vocabulary differs")
    a={r["sha256"]:r for r in reference["images"]}
    b={r["sha256"]:r for r in current["images"]}
    if set(a)!=set(b):
        raise ValueError("baseline image bytes differ")
    counts=Counter()
    ious=[];scores=[]; changes=[]
    for key in a:
        left,right=a[key],b[key]
        def proposals(row):
            return row["response"]["detections"]+row["response"].get("max_detections_excluded",[])
        l,r=proposals(left),proposals(right)
        counts.update(baseline=len(l),current=len(r))
        m1,m2=masks(l),masks(r)
        for category in sorted({x["category"] for x in l+r}):
            u=[i for i,x in enumerate(l) if x["category"]==category]
            v=[i for i,x in enumerate(r) if x["category"]==category]
            matrix=np.array([[np.count_nonzero(m1[i]&m2[j])/max(1,np.count_nonzero(m1[i]|m2[j]))
                              for j in v] for i in u]).reshape(len(u),len(v))
            uu,vv=linear_sum_assignment(-matrix)
            matched=0
            for i,j in zip(uu,vv):
                iou=float(matrix[i,j])
                if iou<.5:
                    continue
                matched+=1;ious.append(iou)
                scores.append(abs(l[u[i]]["confidence"]-r[v[j]]["confidence"]))
                counts["matched_iou_50"]+=1
                counts["matched_iou_90"]+=int(iou>=.9)
                counts["matched_iou_95"]+=int(iou>=.95)
            if matched!=len(u) or matched!=len(v):
                changes.append({"image":left["image"],"category":category,
                                "baseline":len(u),"current":len(v),"matched":matched})
    return {"counts":dict(counts),"mean_polygon_iou":float(np.mean(ious)) if ious else None,
            "max_confidence_delta":max(scores,default=None),
            "unmatched_categories":changes,
            "note":"Polygon IoU is not raw mask IoU or official 3D recall."}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images",type=Path,required=True,help="Directory of existing detector RGB JPGs")
    p.add_argument("--count",type=int,default=24)
    p.add_argument("--workers",type=int,choices=(1,2,4),default=1)
    p.add_argument("--batch",type=int,choices=(8,16,32),default=16)
    p.add_argument("--python",default=".sam31/bin/python")
    p.add_argument("--weights",default="models/sam3.1_multiplex.pt")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--baseline",type=Path)
    args=p.parse_args()
    os.environ["SAM31_PROMPT_BATCH"]=str(args.batch)
    unique={}
    for path in sorted(args.images.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".jpg",".jpeg",".png"}:
            unique.setdefault(file_digest(path),str(path.resolve()))
            if len(unique)>=args.count:
                break
    jobs=list(unique.items())
    if len(jobs)<args.workers or args.count<1:
        raise ValueError("not enough distinct input images")
    classes=fixed_landmark_prompts()
    assert len(classes)==240
    args.output.parent.mkdir(parents=True,exist_ok=True)
    def request(path):
        return {"image":path,"classes":classes,"imgsz":IMAGE_SIZE}
    with ExitStack() as stack:
        started=perf_counter()
        workers=[stack.enter_context(SAM31Worker(args.python,args.weights,
                      args.output.with_name(args.output.stem+f"-worker{i}.log")))
                 for i in range(args.workers)]
        load_seconds=perf_counter()-started
        def run(w,part):
            result=[]
            for key,path in part:
                start=perf_counter()
                response=w.call(request(path))
                result.append({"image":path,"sha256":key,"wall_seconds":perf_counter()-start,
                               "response":response})
            return result
        # Initial CUDA workspaces can peak simultaneously when both workers
        # warm up on the same image. Warmup is outside the timed experiment.
        t=perf_counter()
        for worker in workers:
            worker.call(request(jobs[0][1]))
            if len(workers)>1 and worker.meta.get("inference_protocol")=="lazy_query_masks_v1":
                worker.call({"control":"release_cuda_cache"})
        warm_seconds=perf_counter()-t
        with ThreadPoolExecutor(max_workers=len(workers)) as ex:
            t=perf_counter()
            tasks=[ex.submit(run,w,jobs[i::len(workers)]) for i,w in enumerate(workers)]
            rows=[r for f in tasks for r in f.result()]
            wall=perf_counter()-t
        report={"classes":classes,"workers":args.workers,"requested_batch":args.batch,
                "model_metadata":workers[0].meta,"load_seconds":load_seconds,
                "warmup_seconds":warm_seconds,"warmup_mode":"sequential","wall_seconds":wall,
                "images_per_second":len(rows)/wall,"throughput_seconds_per_image":wall/len(rows),
                "mean_latency_seconds":float(np.mean([r["wall_seconds"] for r in rows])),
                "images":rows}
        if args.baseline:
            report["regression"]=compare(read_json(args.baseline),report)
        write_json(args.output,report)
        print({k:v for k,v in report.items() if k not in ("images","classes","model_metadata")},flush=True)

if __name__=="__main__":
    main()

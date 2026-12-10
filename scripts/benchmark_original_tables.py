"""Targeted original Matterport3D RGB-D regression for four glass tables.

This is an oracle-selected visual stress test, not an exploration or H3 test.
Uses unchanged full-vocabulary SAM and native RGB-D admission/MaskClustering.
No Qwen/GPT, no map edits. Run infer with RGB only, fuse with official RGB-D.
"""
import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw
from cognitive_vln.io import read_json, write_json, file_digest
from cognitive_vln.sam31_detector import open_detector, cached_sam_detection
from cognitive_vln.mapping.object_vocabulary import detector_request, sam31_mapping_detections
from cognitive_vln.reasoning.landmark_mapping import fixed_landmark_prompts, mark_fixed_proposals

SCENE = "17DRP5sb8fy"
DINING = (
"701f7128272a4bb2acd9dbd89b5cdf6f_i2_0", "abe20dd6e5194f579dfc6b63a612c150_i2_0",
"d65b6505904448d1940e679c9a098047_i2_4", "abe20dd6e5194f579dfc6b63a612c150_i2_1",
"1a41339ece1846eda6a924cdb4c417dd_i1_0", "c429b363fd3145fe8a7631bbe9644066_i1_5",
"08c774f20c984008882da2b8547850eb_i2_1", "08c774f20c984008882da2b8547850eb_i1_1",
"c429b363fd3145fe8a7631bbe9644066_i2_5", "1a41339ece1846eda6a924cdb4c417dd_i2_0",
"5e9f4f8654574e699480e90ecdd150c8_i1_1", "5e9f4f8654574e699480e90ecdd150c8_i2_1",
"da5fa65c13e643719a20cbb818c9a85d_i1_3", "0e92a69a50414253a23043758f111cec_i1_1",
"c8112f69d34d476fbb29e6b3909deba2_i1_3")
COFFEE = (
"77a1a11978b04e9cbf74914c98578ab8_i2_5", "10c252c90fa24ef3b698c6f54d984c5c_i2_5",
"b185432bf33645aca813ac2a961b4140_i2_0", "6800f98e9e67463e9928a4253253bc2f_i1_1",
"b185432bf33645aca813ac2a961b4140_i2_5", "5e9f4f8654574e699480e90ecdd150c8_i2_0",
"0f37bd0737e349de9d536263a4bdd60d_i2_5", "0f37bd0737e349de9d536263a4bdd60d_i1_5",
"5e9f4f8654574e699480e90ecdd150c8_i1_0", "e34dcf54d26a4a95869cc8a0c01cd2be_i1_1",
"e34dcf54d26a4a95869cc8a0c01cd2be_i2_1", "08c774f20c984008882da2b8547850eb_i2_0",
"0e92a69a50414253a23043758f111cec_i1_0", "1a41339ece1846eda6a924cdb4c417dd_i1_5")
SMOKE = (DINING[1], DINING[8], DINING[9], *COFFEE[:3])

def is_table(row):
    hints = [row.get("proposal_hint"), row.get("category")]
    hints += [a.get("category") for key in ("proposal_alternatives","alternative_categories")
              for a in row.get(key, []) if isinstance(a,dict)]
    return any(x and "table" in x.split() and x not in ("bedside table", "pool table") for x in hints)

def outline(image, rows, dest):
    with Image.open(image) as source:
        pic=source.convert("RGB")
    draw=ImageDraw.Draw(pic)
    w,h=pic.size
    for i,r in enumerate(rows):
        xy=[(x*(w-1),y*(h-1)) for x,y in r["polygon"]]
        if len(xy)<3: continue
        color=("#ff3020","#22b8ff","#65e050","#ffce30")[i%4]
        draw.line(xy+[xy[0]],fill=color,width=4)
        label=f"{r.get('experiment_mask_id','')} {r.get('proposal_hint') or r.get('category')} {r['confidence']:.2f}"
        x,y=min(xy,key=lambda p:p[1])
        x=max(0,min(x,w-260));y=max(0,y-18)
        draw.rectangle((x,y,x+260,y+16),fill="black")
        draw.text((x+2,y+1),label,fill=color)
    dest.parent.mkdir(parents=True,exist_ok=True)
    pic.save(dest,quality=95)

def manifest(args, cfg):
    root=args.scene_dir.resolve()
    conf=root/"undistorted_camera_parameters"/(SCENE+".conf")
    scans={}
    for line in conf.read_text().splitlines():
        p=line.split()
        if p and p[0]=="scan":
            if len(p)!=19: raise ValueError("Invalid official scan")
            scans[Path(p[2]).stem]=(p[2],p[1])
    ids=SMOKE if args.smoke else (*DINING,*COFFEE)
    rows=[]
    for ident in ids:
        rgb,depth=scans[ident]
        path=root/"undistorted_color_images"/rgb
        with Image.open(path) as im:
            if im.size!=(1280,1024): raise ValueError(f"Unexpected original size: {path}")
        rows.append({"id":ident,"group":"dining" if ident in DINING else "coffee",
                     "rgb":str(path),"depth_filename":depth,"sha256":file_digest(path)})
    return {"scene":SCENE,"config_sha256":file_digest(args.config),
            "conf_sha256":file_digest(conf),"classes":fixed_landmark_prompts(),
            "imgsz":cfg["mapping"]["detector_imgsz"],"samples":rows}

def infer(args, cfg):
    from cognitive_vln.reasoning.landmark_mapping import enabled
    if not enabled(cfg): raise ValueError("Experiment requires current production landmark/hybrid profile")
    out=args.out
    m=manifest(args,cfg)
    target=out/"manifest.json"
    if target.exists() and read_json(target)!=m:
        raise ValueError("Input/config changed: use a fresh output directory")
    write_json(target,m)
    cache=out/"sam-cache"; cache.mkdir(exist_ok=True)
    stats=Counter(); result=[]
    with open_detector(cfg["mapping"],out/"detector.log",directed_only=True) as detector:
        meta=out/"detector-meta.json"
        if meta.exists() and read_json(meta)!=detector.meta:
            raise ValueError("Detector identity changed: use a fresh output directory")
        write_json(meta,detector.meta)
        for i,row in enumerate(m["samples"],1):
            t=perf_counter()
            request=detector_request(Path(row["rgb"]),detector.meta["weights"],m["classes"],
                                     imgsz=m["imgsz"],hybrid_auto_policy="never")
            response=cached_sam_detection(detector,request,cache,stats)
            active,excluded=sam31_mapping_detections(response,m["classes"])
            active=mark_fixed_proposals(active)
            for j,r in enumerate(active["detections"]):
                r["experiment_mask_id"]=f"{i:02d}-{j:03d}"
            hits=[r for r in active["detections"] if is_table(r)]
            write_json(out/"predictions"/(row["id"]+".json"),
                       {"raw":response,"active":active,"excluded":excluded})
            outline(row["rgb"],hits,out/"table-overlays"/(row["id"]+".jpg"))
            outline(row["rgb"],active["detections"],out/"all-overlays"/(row["id"]+".jpg"))
            result.append({"id":row["id"],"group":row["group"],"all_masks":len(active["detections"]),
                           "table_hint_masks":len(hits),"seconds":perf_counter()-t})
            print(f"{i}/{len(m['samples'])} {row['id']}: {len(hits)} table hypotheses",flush=True)
    write_json(out/"detection-summary.json",{"samples":result,"counts":dict(stats),
                "note":"Prompt hypotheses only; inspect masks, not a measured table recall."})

def fuse(args,cfg):
    from cognitive_vln.mapping.original_photos import parse_conf, SIZE
    from cognitive_vln.pipeline.world import World
    from cognitive_vln.pipeline.view_pipeline import admit_view
    from cognitive_vln.pipeline.mask_graph_fusion import consolidate_mask_graph
    from cognitive_vln.reasoning.instance_labeler import freeze_instances
    out=args.out
    m=manifest(args,cfg)
    if not (out/"manifest.json").exists() or read_json(out/"manifest.json")!=m:
        raise ValueError("Run infer with the same dataset, config and subset first")
    root=args.scene_dir.resolve()
    missing=[r["depth_filename"] for r in m["samples"] if not
             (root/"undistorted_depth_images"/r["depth_filename"]).is_file()]
    if missing:
        write_json(out/"missing-depth.json",missing)
        raise FileNotFoundError(f"{len(missing)} paired official depths missing; see missing-depth.json")
    # Reuse native calibration parser for the selected scans only, permitting
    # an official depth subset rather than requiring all 864 depth images.
    conf=root/"undistorted_camera_parameters"/(SCENE+".conf")
    wanted={r["id"] for r in m["samples"]}
    lines=conf.read_text().splitlines()
    selected=[]
    for line in lines:
        p=line.split()
        if not p or p[0]=="n_images": continue
        if p[0]=="scan" and Path(p[2]).stem not in wanted: continue
        selected.append(line)
    subset=out/"selected.conf"
    subset.write_text(f"n_images {len(wanted)}\n"+"\n".join(selected)+"\n")
    calibrated={r["photo_id"]:r for r in parse_conf(subset,root)}
    world=World(SCENE,cfg["mapping"],cfg["sensors"])
    paths={}; audit=[]
    for i,row in enumerate(m["samples"],1):
        ident=row["id"]
        r=calibrated[ident]
        with Image.open(r["depth"]) as im: raw=np.asarray(im)
        if raw.shape!=SIZE[::-1] or raw.dtype.kind not in "ui" or raw.max()>65535:
            raise ValueError(f"Invalid calibrated official depth: {r['depth']}")
        depth=raw.astype(np.float32)/4000.
        pred=read_json(out/"predictions"/(ident+".json"))["active"]
        ref=f"f{i:05}:original"
        paths[ref]=str(r["rgb"])
        before=set(world.entities)
        admission,_=admit_view(world,pred,ref,depth,r["camera"],r["rgb"],source="sam31_rgbd")
        admitted=[v["attributes"][0]["values"].get("experiment_mask_id")
                  for k,v in world.entities.items() if k not in before]
        audit.append({"id":ident,"ref":ref,"depth_valid_fraction":float((depth>0).mean()),
                      "admitted_mask_ids":admitted,**admission})
        print(f"Admission {i}/{len(m['samples'])}: {len(admitted)} masks",flush=True)
    write_json(out/"admission.json",audit)
    write_json(out/"range-audit.json",world.sam31_range_report())
    write_json(out/"pre-fusion-instances.json",world.entities)
    fusion=consolidate_mask_graph(world.entities,world.object_policy)
    write_json(out/"spatial-merge-audit.json",fusion)
    write_json(out/"fused-instances.json",world.entities)
    summary=[]
    for eid,r in sorted(world.entities.items()):
        attrs=[a["values"] for a in r["attributes"]]
        summary.append({"id":eid,"position":r["position"],"views":r["views"],
                        "table_hint":any(is_table(a) for a in attrs),
                        "mask_ids":[a.get("experiment_mask_id") for a in attrs],
                        "bounds":[a.get("bounds_xyz") for a in attrs],
                        "depth_support":[a["depth_supported_pixels"]/max(1,a["mask_pixels"]) for a in attrs]})
    write_json(out/"fusion-summary.json",{"before":fusion["before"],"after":fusion["after"],
              "instances":summary,"table_hint_instances":sum(r["table_hint"] for r in summary),
              "note":"Counts are hypotheses, not verified physical instances; inspect native evidence."})
    freeze_instances(world.entities,lambda ref:paths[ref],out,cfg,
                     identity={"scene":SCENE,"experiment":"original_table_regression"},
                     metadata={"manifest":m,"spatial_audit":fusion,"object_policy":world.object_policy})
    print("Fusion",fusion["before"],"->",fusion["after"],"instances; inspect fusion-summary.json and evidence",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["infer","fuse"])
    p.add_argument("--scene-dir",type=Path,default=Path("data/mp3d_photographs")/SCENE)
    p.add_argument("--config",type=Path,default=Path("configs/main.json"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--smoke",action="store_true",help="Six clear views for the first short test")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    cfg=read_json(a.config)
    globals()[a.stage](a,cfg)

if __name__=="__main__":
    main()

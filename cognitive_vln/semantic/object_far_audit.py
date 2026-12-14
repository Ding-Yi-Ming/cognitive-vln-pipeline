"""Audit distant SAM proposals before 3D admission on the frozen object experiment.

No model calls, no ground truth used in inference, no production gates changed.
Distance/size bins are analysis strata, not empirical acceptance thresholds.
"""
import argparse
from collections import defaultdict, Counter
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw

from ..io import read_json, write_json, file_digest, digest, relpath
from ..mapping.build import load_depth
from ..mapping.object_vocabulary import object_category

CATEGORY = {"correct", "incorrect", "unclear"}
REGION = {"whole_visible", "valid_partial", "mixed_or_wrong", "not_physical", "unclear"}


def range_bin(distance):
    if distance is None:
        return "unknown"
    return "0-3m" if distance <= 3 else "3-5m" if distance <= 5 else "over-5m"


def size_bin(edge_648):
    if edge_648 is None:
        return "unknown"
    return "under-24px" if edge_648 < 24 else "24-64px" if edge_648 < 64 else "64px-plus"


def measure(polygon, depth, camera, image_size, sensor_max, sensor_min=.15):
    """Use original optical Z and calibrated ray length, before *any* 3m cut."""
    h,w = depth.shape
    iw,ih = image_size
    if (w,h) != (camera["width"],camera["height"]) or iw*h != ih*w:
        raise ValueError("unregistered RGB/depth or camera dimensions")
    points = np.asarray(polygon, dtype=float)
    if len(points)<3 or points.shape!=(len(points),2) or not np.isfinite(points).all():
        raise ValueError("invalid proposal polygon")
    points=np.clip(points,0,1)
    def raster(width,height):
        mask=Image.new("1",(width,height))
        ImageDraw.Draw(mask).polygon([(x*(width-1),y*(height-1)) for x,y in points],fill=1)
        return np.asarray(mask,dtype=bool)
    v,u=np.where(raster(w,h))
    z=depth[v,u].astype(float)
    good=np.isfinite(z)&(z>sensor_min)&(z<sensor_max)
    rad=z[good]*np.sqrt(1+((u[good]-camera["cx"])/camera["fx"])**2+
                        ((v[good]-camera["cy"])/camera["fy"])**2)
    px=np.ptp(points,axis=0)*[iw-1,ih-1]+1
    short=float(min(px))
    # Do not count display upsampling as acquired resolution. The normalized
    # equivalent is only a comparable stratification label across image sizes.
    eq=short*648/min(iw,ih)
    area=int(raster(iw,ih).sum())
    q=np.quantile(rad,[.1,.5,.9]).tolist() if len(rad) else [None]*3
    return {"rgb_width":iw,"rgb_height":ih,"mask_rgb_pixels":area,
            "mask_rgb_area_fraction":area/(iw*ih),"bbox_short_rgb_px":short,
            "bbox_short_648_equivalent_px":eq,"size_bin":size_bin(eq),
            "border_touched":bool((points<=0).any() or (points>=1).any()),
            "depth_mask_pixels":len(u),"valid_depth_pixels":len(rad),
            "valid_depth_fraction":len(rad)/max(len(u),1),
            "range_p10_m":q[0],"range_median_m":q[1],"range_p90_m":q[2],
            "range_bin":range_bin(q[1]),"fraction_beyond_3m":float(np.mean(rad>3)) if len(rad) else None}


def stratified_sample(rows, per_bin=12, seed=20261206):
    if per_bin<1:
        raise ValueError("per-bin sample count must be positive")
    groups=defaultdict(list)
    for mid,r in sorted(rows.items()):
        groups[(r["range_bin"],r["size_bin"])].append(mid)
    rng=random.Random(seed)
    return [m for _,ids in sorted(groups.items()) for m in rng.sample(ids,min(per_bin,len(ids)))]


def render_panel(path, polygon, destination, label):
    with Image.open(path) as src:
        im=src.convert("RGB")
    w,h=im.size
    pts=[(max(0,min(1,x))*(w-1),max(0,min(1,y))*(h-1)) for x,y in polygon]
    outlined=im.copy()
    ImageDraw.Draw(outlined).line(pts+[pts[0]],fill="#ff3333",width=max(1,round(min(w,h)/324)))
    x0,y0=np.floor(np.min(pts,axis=0)).astype(int)
    x1,y1=np.ceil(np.max(pts,axis=0)).astype(int)
    pad=max(8,int(max(x1-x0,y1-y0)*.15))
    crop=outlined.crop((max(0,x0-pad),max(0,y0-pad),min(w,x1+pad+1),min(h,y1+pad+1)))
    crop.thumbnail((480,648))
    if max(crop.size)<240:
        crop=crop.resize(tuple(max(1,round(d*240/max(crop.size))) for d in crop.size))
    outlined.thumbnail((648,648))
    panel=Image.new("RGB",(outlined.width+crop.width+12,max(outlined.height,crop.height)+42),"#222222")
    panel.paste(outlined,(0,42));panel.paste(crop,(outlined.width+12,42))
    ImageDraw.Draw(panel).text((5,4),label,fill="white")
    panel.save(destination,quality=94)


def admission_sets(output):
    result={}
    for path in sorted(output.iterdir()):
        variant=path.name
        f=path/"raw-instances.json"
        if f.is_file():
            result[variant]={o["values"]["experiment_mask_id"] for e in read_json(f).values()
                             for o in e["attributes"] if "experiment_mask_id" in o["values"]}
    return result


def collect(capture, output):
    manifest=read_json(output/"manifest.json")
    shared=read_json(output/"shared/inference.json")
    if shared["identity_sha256"]!=digest(manifest) or file_digest(capture/"frames.json")!=manifest["capture_frames_sha256"]:
        raise ValueError("capture/inference differs from frozen experiment")
    frames={f["id"]:f for f in read_json(capture/"frames.json")}
    sensor=read_json(capture/"config.json")["sensors"]
    rows={}
    if set(shared["rows"])!=set(manifest["refs"]):
        raise ValueError("inference subset differs from manifest")
    for ref in manifest["refs"]:
        fid,view=ref.rsplit(":",1)
        record=frames[fid]["views"][view]
        camera=manifest["inputs"][ref]["camera"]
        depth_path=relpath(capture,record["depth"])
        image_path=Path(shared["images"][ref])
        if (record["camera"]!=camera or file_digest(depth_path)!=manifest["inputs"][ref]["depth_sha256"]
                or file_digest(image_path)!=shared["image_sha256"][ref]):
            raise ValueError(f"changed input for {ref}")
        depth=np.asarray(load_depth(depth_path)).squeeze()
        with Image.open(image_path) as im:
            size=im.size
        for item in shared["rows"][ref]["response"]["detections"]:
            mid=item["experiment_mask_id"]
            if mid in rows:
                raise ValueError(f"duplicate mask {mid}")
            rows[mid]=dict(ref=ref,hint=item.get("proposal_hint"),mask_score=item["confidence"],
                           **measure(item["polygon"],depth,camera,size,sensor.get("depth_max_m",10.),
                                     max(.15,sensor.get("depth_min_m",0.))))
    return shared,rows


def summarize(rows, sample, review, admissions):
    """Unreviewed/uncertain cases are never counted as label or mask successes."""
    if set(review)-set(sample):
        raise ValueError("review refers to masks outside frozen sample")
    for mid,r in review.items():
        if ((r.get("category") is not None and r["category"] not in CATEGORY) or
                (r.get("region") is not None and r["region"] not in REGION)):
            raise ValueError(f"invalid review verdict {mid}")
    groups=defaultdict(list)
    for mid,r in rows.items():
        groups[(r["range_bin"],r["size_bin"])].append(mid)
    sample=set(sample)
    report={}
    for key,ids in sorted(groups.items()):
        chosen=[m for m in ids if m in sample]
        labels=Counter(review.get(m,{}).get("category") or "unreviewed" for m in chosen)
        regions=Counter(review.get(m,{}).get("region") or "unreviewed" for m in chosen)
        known_label=labels["correct"]+labels["incorrect"]
        known_regions=sum(regions[k] for k in REGION-{"unclear"})
        report[" / ".join(key)]={"proposals":len(ids),"sample":len(chosen),
            "label_counts":dict(labels),"region_counts":dict(regions),
            "label_correct_fraction_assessed":labels["correct"]/known_label if known_label else None,
            "usable_region_fraction_assessed":(regions["whole_visible"]+regions["valid_partial"])/known_regions if known_regions else None,
            "admissions":{arm:{"all":sum(m in admitted for m in ids),
                              "sample_wrong_regions_admitted":sum(m in admitted and review.get(m,{}).get("region") in ("mixed_or_wrong","not_physical") for m in chosen),
                              "sample_wrong_labels_admitted":sum(m in admitted and review.get(m,{}).get("category")=="incorrect" for m in chosen),
                              "sample_usable_regions_rejected":sum(m not in admitted and review.get(m,{}).get("region") in ("whole_visible","valid_partial") for m in chosen)}
                           for arm,admitted in admissions.items()}}
    return report


def visible_recall(shared, rows, truth):
    """Evaluate independently measured true visible objects, including misses.

    Only complete view annotations are evaluable for SAM recall. Ranges are
    independent human measurements of a visible object surface (not selected
    from the prediction). Unknown ranges are a separate stratum.
    """
    assignments=truth.get("masks",{})
    objects=truth["objects"]
    if set(assignments)-set(rows) or any(k not in objects and k is not None and k!="" for k in assignments.values()):
        raise ValueError("unknown mask or object in truth")
    by_view=defaultdict(list)
    for mid,row in rows.items():
        by_view[row["ref"]].append(mid)
    bins=defaultdict(Counter)
    discovery_disabled=shared.get("discovery_audit",{}).get("status")=="disabled"
    skipped=0
    for ref,visible in truth.get("view_objects",{}).items():
        if ref not in shared["rows"] or any(k not in objects for k in visible):
            raise ValueError("unknown truth view or object")
        # Unannotated masks could cover a true object. Do not score an
        # incomplete view as missed merely because annotations are missing.
        if any(m not in assignments or assignments[m]=="" for m in by_view[ref]):
            skipped+=1
            continue
        inv=shared["inventory"].get(ref,[])
        inv={object_category(c) for c in inv}
        found={assignments[m] for m in by_view[ref]}
        for k in set(visible):
            distance=truth.get("view_object_range_m",{}).get(ref,{}).get(k)
            if distance is not None and (not np.isfinite(distance) or distance<=0):
                raise ValueError("true visible surface range must be positive and finite")
            b=bins[range_bin(distance)]
            b["true_visible"]+=1
            discovered=object_category(objects[k]["category"]) in inv
            b["object_mask_found"]+=k in found
            if not discovery_disabled:
                b["inventory_failed"]+=ref not in shared["inventory"]
                b["category_discovered"]+=discovered
                b["sam_miss_after_discovery"]+=discovered and k not in found
                b["no_category_discovered"]+=not discovered
    return {"incomplete_truth_views_skipped":skipped,
            "discovery_status":"disabled" if discovery_disabled else "enabled",
            "scope":"Complete independently annotated views only. Ground truth ranges are optional; unknown is separate. Not scene-wide recall.",
            "bins":{key:{**dict(v),"inventory_recall":None if discovery_disabled else v["category_discovered"]/v["true_visible"],
                         "sam_object_recall":v["object_mask_found"]/v["true_visible"]}
                    for key,v in sorted(bins.items())}}


def run(capture,output,per_bin,seed,review_path=None,truth_path=None):
    shared,rows=collect(capture,output)
    dest=output/"far-audit"
    dest.mkdir(exist_ok=True)
    sample=stratified_sample(rows,per_bin,seed)
    identity={"seed":seed,"per_bin":per_bin,"rows_sha256":digest(rows),"sample":sample}
    sample_file=dest/"sample.json"
    if sample_file.exists() and read_json(sample_file)!=identity:
        raise ValueError("audit sample already frozen, use original seed/count")
    write_json(sample_file,identity)
    write_json(dest/"measurements.json",rows)
    by_id={i["experiment_mask_id"]:i for row in shared["rows"].values() for i in row["response"]["detections"]}
    panels=dest/"panels";panels.mkdir(exist_ok=True)
    for mid in sample:
        p=panels/f"{mid}.jpg"
        if not p.exists():
            row=rows[mid]
            # No distance/score/admission result printed in the review panel,
            # so independent reviewers can describe visual evidence blind.
            render_panel(shared["images"][row["ref"]],by_id[mid]["polygon"],p,f"{mid} | SAM prompt: {row['hint']}")
    template=dest/"review-template.json"
    if not template.exists():
        write_json(template,{m:{"category":None,"region":None,"physical_id":None,"note":""} for m in sample})
    review=read_json(review_path) if review_path else {}
    summary={"scope":"Post-2D-dedup, pre-depth proposals. Binned by measured mask ranges, not verified object ranges. Stratified diagnostic, not whole-scene accuracy or recall. Repeated views are correlated.",
             "proposals":len(rows),"sample":len(sample),"reviewed":sum(bool(r.get("category") or r.get("region")) for r in review.values()),
             "bins":summarize(rows,sample,review,admission_sets(output))}
    if truth_path:
        summary["visible_recall"]=visible_recall(shared,rows,read_json(truth_path))
    write_json(dest/"summary.json",summary)
    print(dest/"summary.json")


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path,help="Existing object experiment output")
    p.add_argument("--per-bin",type=int,default=12)
    p.add_argument("--seed",type=int,default=20261206)
    p.add_argument("--review",type=Path,help="Filled review template; optional")
    p.add_argument("--truth",type=Path,help="Complete human view/mask truth, optionally including visible surface ranges")
    a=p.parse_args(argv)
    run(a.capture,a.output,a.per_bin,a.seed,a.review,a.truth)


if __name__=="__main__":
    main()

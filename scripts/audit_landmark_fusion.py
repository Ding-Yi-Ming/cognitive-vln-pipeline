"""Measure full-scene geometry regressions on fixed historical surfaces.

No reference points are passed to SAM, admission, or MaskClustering. These
are historical comparison surfaces, not official ground-truth annotations.
Before-VLM geometry metrics must not be confused with final semantic recall.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from scripts import audit_sofa_fusion as audit

FAMILIES = (
    {"sofa","chair","armchair","bench","stool","ottoman","bed"},
    {"table","coffee table","dining table","desk","side table","nightstand"},
    {"cabinet","shelf","bookshelf","dresser","wardrobe","rack","stand","counter"},
    {"curtain","blind","shower curtain"}, {"television","monitor"},
    {"picture","painting","poster","picture frame"},
    {"lamp","table lamp","wall lamp","light fixture"}, {"rug","mat","runner carpet"},
)


def compatible(hints, category):
    # Diagnostic hint family only; never an identity or a fusion rule.
    return category in hints or any(category in family and family & hints for family in FAMILIES)


def load_reference(path):
    data=json.loads(Path(path).read_text())
    if (data.get("schema")!="historical_landmark_surface_reference_v1"
            or data.get("scene")!="17DRP5sb8fy" or data.get("voxel_m")!=.025):
        raise ValueError("invalid scene/grid/reference schema")
    targets=data.get("targets")
    if not isinstance(targets,dict) or not targets:
        raise ValueError("empty historical reference")
    for key,row in targets.items():
        cells=row.get("cells")
        if not isinstance(cells,list) or not cells or any(type(c) is not int for c in cells):
            raise ValueError(f"{key}: invalid cells")
        if len(cells)!=len(set(cells)) or not isinstance(row.get("category"),str):
            raise ValueError(f"{key}: duplicate cells or missing category")
    return data


def prepare(rows):
    from cognitive_vln.pipeline.surface_voxels import voxel_centers
    items=[]
    for eid,row in rows.items():
        cells=audit.points(row)
        if not cells: continue
        xyz=voxel_centers(cells,.025)
        items.append((eid,row,cells,xyz,xyz.min(0),xyz.max(0),dict(audit.hints(row))))
    return items


def metrics(target, prepared, *, rejected=()):
    from cognitive_vln.pipeline.surface_voxels import voxel_centers
    ref=set(target["cells"]); xyz=voxel_centers(ref,.025)
    ref_tree=cKDTree(xyz)
    lo,hi=xyz.min(0),xyz.max(0)
    candidates=[]; union_exact=set()
    union_near=np.zeros(len(xyz),dtype=bool)
    union_near10=np.zeros(len(xyz),dtype=bool)
    dropped=[]
    for eid,row,cells,p,a,b,hints in prepared:
        if np.any(a>hi+.100001) or np.any(b<lo-.100001): continue
        shared=len(cells&ref)
        distances=ref_tree.query(p,k=1)[0]
        near=distances<=.050001; near10=distances<=.100001
        if shared<20 and near10.sum()<20: continue
        reverse=cKDTree(p).query(xyz,k=1)[0]
        cover5=reverse<=.050001; cover10=reverse<=.100001
        same=compatible(set(hints),target["category"])
        sources=Counter("original" if a["frame"].partition(":")[2].startswith("original_")
                        else "simulator" for a in row.get("attributes",[]))
        c={"id":eid,"hints":hints,"compatible_hint":same,"cells":len(cells),
           "exact_shared":shared,"exact_coverage":shared/len(ref),"exact_purity":shared/len(cells),
           "coverage_5cm":float(cover5.mean()),"purity_5cm":float(near.mean()),
           "coverage_10cm":float(cover10.mean()),"purity_10cm":float(near10.mean()),
           "views":len({a["frame"] for a in row.get("attributes",[])}),
           "mask_members":len(row.get("merged_entity_ids",[eid])),
           "sources":dict(sources)}
        candidates.append(c)
        if eid in rejected and same and near.sum()>=80 and c["purity_5cm"]>=.7:
            dropped.append(eid)
        if same and near.sum()>=80 and c["purity_5cm"]>=.7:
            union_exact.update(cells&ref)
            union_near |= cover5
            union_near10 |= cover10
    ordered=sorted(candidates,key=lambda c:(-c["coverage_5cm"],-c["exact_coverage"],c["id"]))
    exact=sorted(candidates,key=lambda c:(-c["exact_coverage"],-c["exact_purity"],c["id"]))
    matched=[c for c in ordered if c["compatible_hint"] and
             c["purity_5cm"]>=.7 and c["purity_5cm"]*c["cells"]>=80]
    old_style=[c for c in exact if c["compatible_hint"] and
               c["exact_shared"]>=80 and c["exact_purity"]>=.7]
    return {"category":target["category"],"priority":target["priority"],
            "reference_cells":len(ref),"candidate_count_exact":len(old_style),
            "candidate_count_5cm":len(matched),"best_exact_any":exact[0] if exact else None,
            "best_5cm_any":ordered[0] if ordered else None,
            "best_5cm_pure":next((c for c in matched if c["purity_5cm"]>=.8),None),
            "best_compatible_5cm":matched[0] if matched else None,
            "union_exact_coverage":len(union_exact)/len(ref),
            "union_5cm_coverage":float(union_near.mean()),
            "union_10cm_coverage":float(union_near10.mean()),
            "undersegment_candidate_ids":sorted(dropped),
            "candidates":ordered}


def evaluate(raw_path,reference_path,output,*,render_only=True):
    from cognitive_vln.io import write_json
    from cognitive_vln.pipeline.point_landmarks import point_only
    data=load_reference(reference_path)
    rows,policy,render_primary=audit.read_raw(raw_path)
    if policy is None:
        raise ValueError("raw experiment must include its geometry policy")
    if render_primary is None:
        raise ValueError("raw experiment must include its source policy")
    point_count=sum(point_only(row) for row in rows.values())
    rows={eid:row for eid,row in rows.items() if not point_only(row)}
    cases=[("current",rows)]
    if render_only:
        render={eid:row for eid,row in rows.items()
                if not row["attributes"][0]["frame"].partition(":")[2].startswith("original_")}
        if render and len(render)<len(rows):
            cases.append(("render_only",render))
    result={"reference_source":data["geometry_source"],"label_source":data["label_source"],
            "reference_count":len(data["targets"]),"raw_path":str(raw_path),
            "point_only_excluded_from_surface_metrics":point_count,
            "render_primary":render_primary,"variants":{}}
    for name,group in cases:
        # Same core graph implementation and geometry policy as sofa audit;
        # do not apply historical reference data to any association decision.
        start=perf_counter()
        fused,reports,graph_seconds=audit.run_graph(group,{},"current",policy,render_primary)
        rejected={entry["id"] for report in reports
                  for entry in report.get("undersegment_observations",[])}
        raw_prepared=prepare(group); fused_prepared=prepare(fused)
        targets={}
        for eid,target in data["targets"].items():
            raw=metrics(target,raw_prepared,rejected=rejected)
            after=metrics(target,fused_prepared)
            targets[eid]={"raw":raw,"fused":after,"old_381_reviewed":target.get("old_381_reviewed")}
            best=after["best_5cm_pure"]
            print(name,eid,target["category"],
                  f"raw union5={raw['union_5cm_coverage']:.3f}",
                  f"fused best5={best['coverage_5cm']:.3f}" if best else "no pure fused candidate",
                  f"candidates={after['candidate_count_5cm']}",flush=True)
        result["variants"][name]={"raw_masks":len(group),"fused_instances":len(fused),
            "undersegment_removed":len(rejected),"graph_seconds":graph_seconds,
            "total_seconds":perf_counter()-start,"targets":targets}
    write_json(Path(output),result)
    print("Saved",output,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",required=True)
    p.add_argument("--reference",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--skip-render-only",action="store_true")
    args=p.parse_args()
    evaluate(args.raw,args.reference,args.output,render_only=not args.skip_render_only)


if __name__=="__main__":
    main()

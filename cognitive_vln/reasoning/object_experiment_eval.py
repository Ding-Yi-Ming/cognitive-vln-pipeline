"""Evaluate raw, fused and reviewed instances using independent human truth."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

from ..io import read_json, write_json
from ..mapping.object_vocabulary import object_category


def ratio(a,b):
    return a/b if b else None


def choose2(n):
    return n*(n-1)//2


def clusters(rows):
    return {eid:[o["values"].get("experiment_mask_id") for o in row["attributes"]]
            for eid,row in rows.items()}


def metrics(groups, assignments, objects, predictions=None):
    # Unknown masks are not classified as wrong or correct. Null is an explicit
    # false-mask annotation, and omitted IDs are unassessed.
    target=Counter(v for v in assignments.values() if v is not None)
    hist={eid:Counter(assignments[m] for m in set(ms) if m in assignments)
          for eid,ms in groups.items()}
    assessed={eid:h for eid,h in hist.items() if h}
    known=[m for ms in groups.values() for m in set(ms) if m in assignments]
    if len(known)!=len(set(known)):
        raise ValueError("one measured mask assigned to multiple instances")
    true_pairs=sum(sum(choose2(n) for k,n in h.items() if k is not None) for h in assessed.values())
    all_pairs=sum(choose2(sum(h.values())) for h in assessed.values())
    target_pairs=sum(choose2(n) for n in target.values())
    true_ids=sorted(objects)
    rows=sorted(assessed)
    matrix=np.array([[assessed[e].get(k,0) for k in true_ids] for e in rows],dtype=int)
    matches={}
    if len(rows) and len(true_ids):
        i,j=linear_sum_assignment(matrix,maximize=True)
        matches={true_ids[b]:rows[a] for a,b in zip(i,j) if matrix[a,b]}
    per_object={}
    for k in true_ids:
        related={eid:h[k] for eid,h in assessed.items() if h[k]}
        count=sum(related.values())
        row={"clusters":len(related),"retained":count,"annotated_masks":target[k],
             "retention":ratio(count,target[k]),"dominant_coverage":ratio(max(related.values(),default=0),target[k]),
             "matched":matches.get(k)}
        matched=matches.get(k)
        row["strict_identity_correct"]=bool(matched and len(related)==1 and
            set(assessed[matched])=={k} and row["dominant_coverage"] is not None and row["dominant_coverage"]>=.90)
        if predictions and k in matches:
            p=predictions[matches[k]];t=objects[k]
            row["label_correct"]=object_category(p["category"])==object_category(t["category"])
            if "center_xyz" in t:
                row["center_error_m"]=float(np.linalg.norm(np.asarray(t["center_xyz"])-p["position"]))
            if "footprint_xz" in t and p.get("extent"):
                a,b=np.asarray(t["footprint_xz"]),np.asarray(p["extent"]["footprint_xz"])
                area=lambda q: float(np.prod(np.maximum(q[1]-q[0],0)))
                intersection=float(np.prod(np.maximum(np.minimum(a[1],b[1])-np.maximum(a[0],b[0]),0)))
                row["footprint_iou"]=ratio(intersection,area(a)+area(b)-intersection)
        per_object[k]=row
    precision, recall=ratio(true_pairs,all_pairs),ratio(true_pairs,target_pairs)
    return {"predicted_clusters":len(groups),"assessed_clusters":len(assessed),"unassessed_clusters":len(groups)-len(assessed),
            "overmerged_clusters":sum(sum(k is not None for k in h)>1 for h in assessed.values()),
            "clusters_with_false_mask":sum(None in h for h in assessed.values()),
            "undermerged_objects":sum(r["clusters"]>1 for r in per_object.values()),
            "missing_objects":sum(r["clusters"]==0 for r in per_object.values()),
            "pair_precision":precision,"pair_recall_including_dropped":recall,
            "pair_f1":(2*precision*recall/(precision+recall) if precision is not None and recall is not None and precision+recall else
                       0. if precision is not None and recall is not None else None),
            "one_to_one_identity_precision_assessed":ratio(len(matches),len(assessed)),
            "one_to_one_identity_recall":ratio(len(matches),len(objects)),
            "strict_identity_recall_90pct_mask_coverage":ratio(sum(r["strict_identity_correct"] for r in per_object.values()),len(objects)),
            "strict_identity_and_label_recall":ratio(sum(r["strict_identity_correct"] and r.get("label_correct",False) for r in per_object.values()),len(objects)) if predictions is not None else None,
            "one_to_one_correct_label_recall":ratio(sum(r.get("label_correct",False) for r in per_object.values()),len(objects)) if predictions is not None else None,
            "per_object":per_object}


def evaluate(output, truth):
    output=Path(output)
    index=read_json(output/"shared/mask-index.json")
    shared=read_json(output/"shared/inference.json")
    objects=truth["objects"]
    assignments={m:k for m,k in truth["masks"].items() if k!=""}
    if set(assignments)-set(index) or any(k is not None and k not in objects for k in assignments.values()):
        raise ValueError("truth contains unknown mask or physical ID")
    for k,v in objects.items():
        if not isinstance(v.get("category"),str) or not object_category(v["category"]):
            raise ValueError(f"physical object {k} needs a category")
    view_objects=truth.get("view_objects",{})
    if set(view_objects)-set(shared["rows"]) or any(k not in objects for v in view_objects.values() for k in v):
        raise ValueError("unknown truth view/object")
    correct,expected,predicted,detected,visible=0,0,0,0,0
    for ref,obj_ids in view_objects.items():
        obj_ids=set(obj_ids)
        gt={object_category(objects[k]["category"]) for k in obj_ids}
        pred={object_category(c) for c in shared["inventory"].get(ref,[])}
        correct+=len(gt&pred);expected+=len(gt);predicted+=len(pred)
        found={assignments[m] for m in assignments if index[m]["ref"]==ref}
        detected+=len(obj_ids&found);visible+=len(obj_ids)
    discovery_disabled=shared.get("discovery_audit",{}).get("status")=="disabled"
    report={"scope":"Human-annotated views/masks/objects only; not whole-scene accuracy.",
            "annotated_masks":len(assignments),"unannotated_masks":len(index)-len(assignments),
            "physical_objects":len(objects),"annotated_views":len(view_objects),
            "inventory_precision":None if discovery_disabled else ratio(correct,predicted),
            "inventory_recall":None if discovery_disabled else ratio(correct,expected),
            "discovery_status":"disabled" if discovery_disabled else "enabled",
            "sam_visible_object_recall":ratio(detected,visible),
            "variants":{}}
    for dest in sorted(output.iterdir()):
        if not (dest/"fused-instances.json").is_file():
            continue
        arm={"raw":metrics(clusters(read_json(dest/"raw-instances.json")),assignments,objects),
             "fused":metrics(clusters(read_json(dest/"fused-instances.json")),assignments,objects)}
        for name,file in (("provisional","provisional-objects.json"),("before_group","before-group-objects.json"),("final","objects-3d.json")):
            if (dest/file).exists():
                p=read_json(dest/file)
                arm[name]=metrics({k:r["mask_ids"] for k,r in p.items()},assignments,objects,p)
        report["variants"][dest.name]=arm
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True);p.add_argument("--truth",required=True)
    a=p.parse_args(argv)
    path=Path(a.output)/"evaluation.json"
    write_json(path,evaluate(a.output,read_json(a.truth)))
    print(path)


if __name__=="__main__":
    main()

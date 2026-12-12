"""Evaluation only: compare inferred portals to authorized MP3D .house annotations.

Official region portals are narrower than the project's broad VLN entrances.
Do not use this script or the official portal locations during map generation.
See matterport/3d-dataset-tools/data_organization.md, house_segmentations.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment


def load_house_portals(path, frame):
    rows=[]
    regions={}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        fields=line.split()
        if not fields:
            continue
        if fields[0]=="R" and len(fields)>=9:
            try:regions[int(fields[1])]=fields[5]
            except ValueError:pass
        # Both portal and panorama records use P in the published format.
        # Only portal rows have numeric index, two region IDs and six bbox
        # coordinates, with 15 fields in the documented layout.
        if fields[0]!="P" or len(fields)!=15:
            continue
        try:
            ident,ra,rb=map(int,fields[1:4])
            lo,hi=np.asarray(list(map(float,fields[5:11]))).reshape(2,3)
        except ValueError:
            continue
        if not np.isfinite([lo,hi]).all() or np.any(lo>hi):
            continue
        center=(lo+hi)/2
        # MP3D native Z-up -> Habitat Y-up, rotation -90 deg about X.
        if frame=="mp3d_z_up":
            point=[float(center[0]),float(lo[2]),float(-center[1])]
        else:
            point=[float(center[0]),float(lo[1]),float(center[2])]
        rows.append({"official_portal":ident,"official_regions":[ra,rb],
                     "label":fields[4],"position":point,"bbox_native":[lo.tolist(),hi.tolist()]})
    for r in rows:
        r["region_labels"]=[regions.get(k) for k in r["official_regions"]]
    return rows


def match_portals(official,predictions,radius,height_tolerance):
    if not official or not predictions:
        return [],list(official),list(predictions)
    a=np.array([p["position"] for p in official])
    b=np.array([p["position"] for p in predictions])
    d=np.linalg.norm(a[:,None,[0,2]]-b[None,:,[0,2]],axis=2)
    h=np.abs(a[:,None,1]-b[None,:,1])
    valid=(d<=radius)&(h<=height_tolerance)
    # Dummy columns permit unmatched truth entries. Prioritize maximum
    # cardinality, then minimum distance; never double count a prediction.
    penalty=len(official)+len(predictions)+1.
    cost=np.concatenate([np.where(valid,d/max(radius,1e-9),1e9),
                         np.full((len(official),len(official)),penalty)],axis=1)
    rr,cc=linear_sum_assignment(cost)
    matched=[]
    ai=set();bi=set()
    for i,j in zip(rr,cc):
        if j<len(predictions) and valid[i,j]:
            ai.add(i);bi.add(j)
            matched.append({"official":official[i],"prediction":predictions[j],
                            "xz_error_m":float(d[i,j]),"height_error_m":float(h[i,j])})
    return matched,[p for i,p in enumerate(official) if i not in ai],[p for j,p in enumerate(predictions) if j not in bi]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--house",required=True,type=Path)
    ap.add_argument("--map",required=True,type=Path)
    ap.add_argument("--output",required=True,type=Path)
    ap.add_argument("--frame",required=True,choices=("mp3d_z_up","habitat_y_up"),
                    help="Explicit coordinate convention of the .house file")
    ap.add_argument("--match-radius",type=float,default=.75)
    ap.add_argument("--coverage-radius",type=float,default=1.)
    ap.add_argument("--height-tolerance",type=float,default=.75)
    args=ap.parse_args()
    if min(args.match_radius,args.coverage_radius,args.height_tolerance)<=0:
        ap.error("distance thresholds must be positive")
    data=json.loads(args.map.read_text(encoding="utf-8"))
    official=load_house_portals(args.house,args.frame)
    if not official:
        ap.error("no documented portal records found; check .house format")
    nodes=np.array([n["position"] for n in data["geometry"]["nodes"].values()])
    if not nodes.size:
        ap.error("map has no geometry nodes")
    covered=[];outside=[]
    for r in official:
        p=np.asarray(r["position"])
        near=(np.linalg.norm(nodes[:,[0,2]]-p[[0,2]],axis=1)<=args.coverage_radius)&(
               np.abs(nodes[:,1]-p[1])<=args.height_tolerance)
        (covered if near.any() else outside).append(r)
    sem=data["semantic"]
    confirmed=[{"id":k,"position":v["position"],"description":v.get("description","")}
               for k,v in sem.get("portals",{}).items()]
    pending=[{"id":k,"position":v["position"],"description":v.get("description","")}
             for k,v in sem.get("portal_pending_reviews",{}).items() if "position" in v]
    matches,missing,extra=match_portals(covered,confirmed,args.match_radius,args.height_tolerance)
    all_matches,all_missing,_=match_portals(covered,confirmed+pending,args.match_radius,args.height_tolerance)
    result={"scene":data.get("source",{}).get("scene"),"house":str(args.house),
            "coordinate_frame":args.frame,"match_radius_m":args.match_radius,
            "coverage_radius_m":args.coverage_radius,"height_tolerance_m":args.height_tolerance,
            "official_count":len(official),"near_mapped_nodes":len(covered),
            "official_outside_coverage":outside,"matches":matches,"missing_official":missing,
            "unmatched_predictions_not_necessarily_false":extra,
            "official_recall_in_coverage":len(matches)/len(covered) if covered else None,
            "recall_including_pending":len(all_matches)/len(covered) if covered else None,
            "missing_even_including_pending":all_missing,
            "warning":"Coverage is proximity to mapped nodes, not complete visibility. Official portals are not an exhaustive truth set for broad indoor VLN entrances. Verify coordinate alignment visually."}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps({k:result[k] for k in ("official_count","near_mapped_nodes","official_recall_in_coverage","recall_including_pending")},indent=2))


if __name__=="__main__":
    main()

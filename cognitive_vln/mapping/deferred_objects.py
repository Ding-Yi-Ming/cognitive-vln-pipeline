"""Lightweight object observations: raw masks stay durable; no online fusion."""
from collections import defaultdict
from math import dist
import numpy as np
from .landmark_measurement import canonical_ref,distinct_view_refs
from .landmark_discovery import online_detection_category
from ..semantic.online_identity import _contains

def coarse_observations(state,ref,response,depth,camera):
    index=state.get("evidence_index",{})
    ref=canonical_ref(ref,index)
    depth=np.asarray(depth).squeeze()
    if depth.ndim!=2:return {}
    h,w=depth.shape
    if (w,h)!=(camera["width"],camera["height"]):return {}
    masks=[]
    for mask in response.get("detections",[]):
        polygon=mask.get("polygon",[])
        key=mask.get("raw_mask_id")
        if not key or len(polygon)<3:continue
        labels=[mask.get(k) for k in ("proposal_hint","category","discovery_category")]
        labels.extend(x.get("category") for k in ("proposal_alternatives","alternative_categories")
                      for x in mask.get(k,[]) if isinstance(x,dict))
        masks.append((key,polygon,{online_detection_category(x) for x in labels}-{None}))
    candidates={};claims=defaultdict(set)
    for lid,row in state.get("working_landmarks",{}).items():
        if row.get("semantic_status")!="gpt_assessed":continue
        cat=row.get("detector_category")
        if not cat:continue
        for source,point in row.get("image_points",{}).items():
            if canonical_ref(source,index)!=ref:continue
            hits=[(key,poly) for key,poly,labels in masks if cat in labels and _contains(point,poly)]
            if len(hits)!=1:continue
            key,poly=hits[0]
            candidates.setdefault(lid,[]).append((source,point,cat,key,poly))
            claims[key].add(lid)
    output={}
    from ..habitat import camera_points
    for lid,items in candidates.items():
        if len({x[3] for x in items})!=1:continue
        source,point,cat,key,poly=items[0]
        # One mask claiming two independently proposed objects is ambiguous.
        if len(claims[key])!=1:continue
        u=int(round(point[0]*(w-1)));v=int(round(point[1]*(h-1)))
        pixels=[(x,y) for y in range(max(0,v-2),min(h,v+3))
                for x in range(max(0,u-2),min(w,u+3))
                if _contains((x/max(1,w-1),y/max(1,h-1)),poly)]
        if not pixels:continue
        xs,ys=np.asarray(pixels).T
        z=depth[ys,xs];ok=np.isfinite(z)&(z>.15)&(z<10.)
        position=None
        # Reflection/transmission can measure background; retain visual evidence.
        risky=any(word in cat for word in ("mirror","glass","transparent"))
        if not risky and int(ok.sum())>=3:
            median=float(np.median(z[ok]))
            ok &= np.abs(z-median)<max(.08,.05*median)
            if int(ok.sum())>=3:
                xyz=camera_points(xs[ok],ys[ok],z[ok],camera)
                if np.isfinite(xyz).all():position=np.median(xyz,axis=0).tolist()
        output[lid]={"ref":source,"point":list(point),"category":cat,"raw_mask_id":key,"position":position}
    return output

def valid_observations(row,index):
    points=row.get("image_points",{})
    return {ref:obs for ref,obs in row.get("coarse_observations",{}).items()
            if ref in points and obs.get("point")==points[ref] and obs.get("category")==row.get("detector_category")
            and ref in index and obs.get("raw_mask_id")}

def apply_coarse_observations(row,lid,result,index):
    for view in result.get("views",[]):
        obs=view.get("coarse_observations",{}).get(lid)
        if not obs:continue
        ref=obs["ref"]
        if ref not in index or row.get("image_points",{}).get(ref)!=obs["point"] or row.get("detector_category")!=obs["category"]:continue
        row.setdefault("coarse_observations",{})[ref]=dict(obs)

def _hint(row,index):
    valid=valid_observations(row,index)
    locations=[v["position"] for v in valid.values() if v.get("position") is not None]
    position=None
    if locations:
        median=np.median(locations,axis=0).tolist()
        if all(dist(p,median)<=.60 for p in locations):position=[round(x,2) for x in median]
    return {"coarse_position":position,"coarse_measurement_view_count":len(distinct_view_refs(valid,index)),
            "identity_status":"provisional_observation"}

def _distinct_same_view(a,b,index):
    points={canonical_ref(r,index):p for r,p in a.get("image_points",{}).items()}
    return any(canonical_ref(r,index) in points and points[canonical_ref(r,index)]!=p
               for r,p in b.get("image_points",{}).items())

def provisional_context(state,room_ids,selected):
    """Presence-only category summaries and bounded, non-binding identity hints."""
    index=state.get("evidence_index",{})
    all_rows=state.get("working_landmarks",{})
    by_region=defaultdict(set)
    for r in all_rows.values():
        cat=r.get("detector_category") or r.get("proposed_category")
        if cat and r.get("region_binding_status")=="established" and r.get("semantic_status")=="gpt_assessed":
            by_region[r.get("region_id")].add(cat)
    categories={rid:sorted(by_region.get(state.get("room_knowledge",{}).get(rid,{}).get("region_id"),set()))
                for rid in sorted(room_ids)}
    hints={lid:_hint(all_rows[lid],index) for lid in selected if lid in all_rows}
    for lid,hint in hints.items():
        a=all_rows[lid];p=hint["coarse_position"]
        if p is None or not a.get("region_id") or a.get("region_binding_status")!="established" or not a.get("detector_category"):continue
        close=[]
        for other,h in hints.items():
            b=all_rows[other];q=h["coarse_position"]
            if other==lid or q is None or b.get("region_binding_status")!="established":continue
            if a.get("region_id")!=b.get("region_id") or a.get("detector_category")!=b.get("detector_category"):continue
            if _distinct_same_view(a,b,index):continue
            d=dist(p,q)
            if d<=.40:close.append((d,other))
        if close:hint["possible_same_as"]=[k for _,k in sorted(close)[:3]]
    return categories,hints

def final_landmark_lineage(state,canonical):
    """Join only uniquely surviving raw-mask evidence after canonical fusion."""
    from ..semantic.instance_lineage import observation_keys
    postings=defaultdict(set)
    for eid,row in canonical.items():
        if row.get("status")=="rejected":continue
        for key in observation_keys(row):postings[key].add(eid)
    output={};claims=defaultdict(list)
    index=state.get("evidence_index",{})
    for lid,row in state.get("working_landmarks",{}).items():
        if row.get("semantic_status")!="gpt_assessed":continue
        keys={v["raw_mask_id"] for v in valid_observations(row,index).values()}
        if not keys:continue
        groups=[postings.get(k,set()) for k in keys]
        matches=set().union(*groups)
        target=next(iter(matches)) if len(matches)==1 and all(g==matches for g in groups) else None
        output[lid]={"canonical_id":target,"candidate_canonical_ids":sorted(matches),
                     "raw_mask_count":len(keys),"status":"unique_raw_mask_lineage" if target else "unresolved"}
        if target:claims[target].append(lid)
    for target,lids in claims.items():
        if len(lids)>1:
            for lid in lids:output[lid].update(canonical_id=None,status="ambiguous_semantic_claims")
    return output

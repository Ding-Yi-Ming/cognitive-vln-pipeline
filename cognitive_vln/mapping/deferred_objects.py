"""Lightweight object observations: raw masks stay durable; no online fusion."""
from collections import defaultdict
from math import dist
import numpy as np
from .landmark_measurement import canonical_ref,distinct_view_refs
from .landmark_discovery import online_detection_category
from ..semantic.online_identity import _contains

def coarse_observations(state,ref,response,depth,camera,*,point_index=None):
    index=state.get("evidence_index",{})
    ref=canonical_ref(ref,index)
    depth=np.asarray(depth).squeeze()
    if depth.ndim!=2:return {}
    h,w=depth.shape
    if (w,h)!=(camera["width"],camera["height"]):return {}
    masks=defaultdict(list)
    for mask in response.get("detections",[]):
        polygon=mask.get("polygon",[])
        key=mask.get("raw_mask_id")
        if not key or len(polygon)<3:continue
        labels=[mask.get(k) for k in ("proposal_hint","category","discovery_category")]
        labels.extend(x.get("category") for k in ("proposal_alternatives","alternative_categories")
                      for x in mask.get(k,[]) if isinstance(x,dict))
        for label in {online_detection_category(x) for x in labels}-{None}:
            masks[label].append((key,polygon))
    candidates={};claims=defaultdict(set)
    if point_index is None:
        from .observation_index import ObservationIndex
        point_index=ObservationIndex().sync(state)
    for lid,source,point,cat in point_index.points.get(ref,{}).values():
        hits=[(key,poly) for key,poly in masks.get(cat,[]) if _contains(point,poly)]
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
    """Native final masks determine identity; never merge final instances.

    Exact surviving mask keys take priority. For missing coarse observations
    match the original GPT pixel against final masks in the *same* photo.
    A unique compatible instance is required; any conflicting/ambiguous
    observed identity remains unresolved instead of borrowing a nearby object.
    """
    from ..semantic.instance_lineage import observation_keys,mask_observations
    postings=defaultdict(set)
    by_view=defaultdict(list)
    index=state.get("evidence_index",{})
    for eid,row in canonical.items():
        if row.get("status")=="rejected":continue
        for key in observation_keys(row):postings[key].add(eid)
        categories={online_detection_category(c) for c in
                    [row.get("category"),row.get("name"),*row.get("aliases",[])]}-{None}
        for obs in mask_observations(row):
            ref=canonical_ref(obs["frame"],index)
            polygon=obs["values"]["polygon"]
            if len(polygon)>=3:
                by_view[ref].append((eid,categories,polygon))
    output={}
    for lid,row in state.get("working_landmarks",{}).items():
        if row.get("semantic_status")!="gpt_assessed":continue
        keys={v["raw_mask_id"] for v in valid_observations(row,index).values()}
        groups=[postings.get(k,set()) for k in keys]
        matches=set().union(*groups) if groups else set()
        target=next(iter(matches)) if len(matches)==1 else None
        status=("unique_raw_mask_lineage" if all(g==matches for g in groups)
                else "unique_surviving_raw_mask_lineage") if target else "unresolved"
        # A split/multiple mask match must never be overridden by a pixel.
        if not matches:
            cat=online_detection_category(row.get("detector_category") or row.get("proposed_category"))
            point_groups=[]
            for ref,point in row.get("image_points",{}).items():
                if ref not in index or not cat:continue
                hits={eid for eid,categories,poly in by_view.get(canonical_ref(ref,index),[])
                      if cat in categories and _contains(point,poly)}
                if hits:point_groups.append(hits)
            if point_groups:
                matches=set().union(*point_groups)
                if len(matches)==1:
                    target=next(iter(matches));status="unique_final_mask_pixel_lineage"
        output[lid]={"canonical_id":target,"candidate_canonical_ids":sorted(matches),
                     "raw_mask_count":len(keys),"status":status}
    return output

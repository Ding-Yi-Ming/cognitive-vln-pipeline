"""Object-centric offline view selection on acquired RGB-D only.

Projection is contextual evidence, never an additional SAM observation, a
filled 3D box, or permission to modify geometry. No ground truth is used.
"""
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from ..pipeline.instance_view_geometry import world_to_camera, visible_projection, spherical_bins, novel_surface
from ..pipeline.surface_voxels import GRAPH_FIELD, GRAPH_VOXEL_M, decode_surface, voxel_centers
from ..io import file_digest

PROTOCOL = "openmask3d_ovimap_instance_views_v1"
# OVI-MAP's Replica view-overlap gate; used on spherical occupied bins, not meters.
OVERLAP_THRESHOLD = .85


def surface_by_ref(row):
    result = defaultdict(set)
    for o in row.get("attributes", []):
        v = o["values"]
        if not v.get("possible_reflection"):
            result[o["frame"]].update(decode_surface(v.get(GRAPH_FIELD) or ""))
    return dict(result)


def measured_view_weights(row, labels_by_ref):
    """Coverage-weighted, non-redundant category evidence.

    Keep independent competing hypotheses. Repetitions of the same surface
    cannot outvote a clearer view. No scene-level inventory label is attributed
    to a particular instance without an actual measured SAM mask.
    """
    by_ref = surface_by_ref(row)
    union = set().union(*by_ref.values()) if by_ref else set()
    if not union:
        return {}
    points = voxel_centers(union, GRAPH_VOXEL_M)
    center = (points.min(axis=0) + points.max(axis=0)) / 2
    # OVI-MAP uses depth H/8,W/8. Our standard archived depth is 256px;
    # preserve a fixed 32x32 angular grid across resolutions for comparable
    # votes (this is a coverage discretization, not a distance threshold).
    grid = (32, 32)
    all_bins = spherical_bins(points, center, grid)
    if not all_bins:
        return {}
    candidates = defaultdict(list)
    from .verified_instance_labeling import _category
    by_observation = defaultdict(list)
    for o in row.get("attributes", []):
        ref,v=o["frame"],o["values"]
        label=_category(v.get("discovery_category")) or _category(v.get("proposal_hint"))
        if label in labels_by_ref.get(ref,set()) and not v.get("possible_reflection"):
            by_observation[ref,label].append(v)
    for (ref,label), observations in sorted(by_observation.items()):
        cells=set().union(*(decode_surface(v.get(GRAPH_FIELD) or "") for v in observations))
        if not cells:
            continue
        bins=spherical_bins(voxel_centers(cells, GRAPH_VOXEL_M),center,grid)
        if not bins:
            continue
        quality=0.
        for v in observations:
            polygon=v.get("polygon",[])
            clipped=any(x<=.01 or x>=.99 or y<=.01 or y>=.99 for x,y in polygon)
            n=v.get("depth_supported_pixels",0)
            depth_support=min(1.,n/max(1,v.get("mask_pixels",n))) if n else 1.
            quality=max(quality,depth_support*(.7 if clipped else 1.))
        score=len(cells)/len(union)*quality
        candidates[label].append((score,ref,bins))
    weights = {}
    for label, views in candidates.items():
        seen = set()
        contribution = 0.
        for score, ref, bins in sorted(views, key=lambda t: (-t[0], t[1])):
            if not novel_surface(bins, seen, OVERLAP_THRESHOLD):
                continue
            # Weight novel observed surface by quality, not frame count.
            contribution += score * len(bins - seen) / len(bins)
            seen.update(bins)
        weights[label] = float(contribution)
    return weights


def acquired_catalog(frames, paths, capture, depth_loader):
    """Use all selected acquired frames, even failed/empty Qwen inventories."""
    from ..io import relpath
    by_ref = {f"{f['id']}:{view}": record for f in frames.values() for view,record in f["views"].items()}
    cameras = {r: by_ref[r]["camera"] for r in paths if r in by_ref}
    def depth_for(ref):
        return depth_loader(relpath(capture, by_ref[ref]["depth"]))
    depth_for.depth_paths = {ref:relpath(capture, by_ref[ref]["depth"]) for ref in cameras}
    return cameras, depth_for


def best_projected_contexts(entities, cameras, depth_for, *, sigma_constant=0., sigma_quadratic=0.):
    """Stream OpenMask3D view projection on measured sparse surfaces.

    Pre-filter by conservative bounding-sphere/frustum intersection (not range).
    Select a new view only when it competes with the best already observed
    view, using actual in-frame, depth-consistent coverage and pixel support.
    At most one extra full context per instance. Other views remain untouched.
    """
    started=perf_counter()
    models=[]
    context_needed=set()
    for eid,row in sorted(entities.items()):
        per_view=surface_by_ref(row)
        cells=set().union(*per_view.values()) if per_view else set()
        if len(cells)<3:
            continue
        pts=voxel_centers(cells, GRAPH_VOXEL_M)
        center=(pts.min(axis=0)+pts.max(axis=0))/2
        radius=float(np.linalg.norm(pts-center,axis=1).max())
        models.append((eid,pts,center,radius,set(row["views"])))
        # An equally high-scoring new view is worthwhile for clipped or
        # semantically conflicting masks, not for every already clear object.
        values=[o["values"] for o in row.get("attributes",[])]
        hints={v.get("discovery_category") or v.get("proposal_hint") for v in values}
        hints.discard(None)
        if len(hints)>1 or any(any(x<=.01 or x>=.99 or y<=.01 or y>=.99
                                   for x,y in v.get("polygon",[])) for v in values):
            context_needed.add(eid)
    if not models:
        return {}, {"protocol":PROTOCOL,"frames":0,"instances":0,"selected":0,"seconds":perf_counter()-started}
    centers=np.array([m[2] for m in models]);radii=np.array([m[3] for m in models])
    best_new={};best_observed={};failed=[];processed=0
    for ref,camera in cameras.items():
        # Frustum plane test with sphere radius; conservative even for huge objects.
        local=world_to_camera(centers,camera);z=-local[:,2]
        h,w=int(camera["height"]),int(camera["width"])
        x,y=local[:,0],-local[:,1]
        fx,fy,cx,cy=map(float,(camera["fx"],camera["fy"],camera["cx"],camera["cy"]))
        # Plane equations in local coordinates (camera forward is positive z).
        candidates=(z+radii>0)
        for coordinate,focal,offset,bound in ((x,fx,cx,w),(y,fy,cy,h)):
            # Norm of each plane is used for a true sphere-plane test.
            candidates &= (focal*coordinate+offset*z >= -radii*np.hypot(focal,offset))
            candidates &= (-focal*coordinate+(bound-offset)*z >= -radii*np.hypot(focal,bound-offset))
        if not candidates.any():
            continue
        try:
            depth=np.asarray(depth_for(ref)).squeeze()
            if depth.shape!=(h,w):
                raise ValueError("depth shape differs from captured camera calibration")
        except (OSError,ValueError,KeyError,TypeError) as exc:
            failed.append({"ref":ref,"reason":str(exc)})
            continue
        processed+=1
        for idx in np.flatnonzero(candidates):
            eid,pts,center,radius,observed=models[idx]
            ids,uv=visible_projection(pts,camera,depth,voxel_m=GRAPH_VOXEL_M,
                sigma_constant=sigma_constant,sigma_quadratic=sigma_quadratic)
            if len(ids)<3:
                continue
            uv=np.unique(uv,axis=0)
            if len(uv)<3:
                continue
            coverage=len(ids)/len(pts)
            # Coverage protects large objects from cropped near views; projected
            # resolution protects tiny objects from unrecognizable distant views.
            clipped=bool((uv[:,0]<=.01*w).any() or (uv[:,0]>=.99*w).any() or
                         (uv[:,1]<=.01*h).any() or (uv[:,1]>=.99*h).any())
            rank=coverage * min(1.,np.sqrt(len(uv)/9.)) * (.7 if clipped else 1.)
            if ref in observed:
                best_observed[eid]=max(best_observed.get(eid,0.),rank)
                continue
            if eid not in best_new or (rank,len(uv),ref) > best_new[eid]["rank_key"]:
                best_new[eid]={"ref":ref,"coverage":coverage,"visible_pixels":len(uv),
                    "visible_voxels":len(ids),"total_voxels":len(pts),"rank":rank,
                    "rank_key":(rank,len(uv),ref),"uv":uv,"size":(w,h)}
    # Select a similarly informative independent original view, never from a
    # tiny glimpse when the original mask has much better measured coverage.
    selected={eid:rec for eid,rec in best_new.items()
              if rec["rank"]>best_observed.get(eid,0.) or
              (eid in context_needed and rec["rank"]>=best_observed.get(eid,0.))}
    return selected,{"protocol":PROTOCOL,"frames":processed,"instances":len(models),
        "selected":len(selected),"failed_depth_views":failed,"seconds":perf_counter()-started}


def save_projected_context(eid, rec, image_for, root, size):
    """Render only depth-supported projected points, no filled contour/mask."""
    source=Path(image_for(rec["ref"]))
    with Image.open(source) as src:
        image=src.convert("RGB")
    w,h=rec["size"]
    if abs(image.width/image.height-w/h)>1e-3:
        raise ValueError("RGB and calibrated depth aspect ratios differ")
    # Native full context, letterboxed exactly like normal context panels.
    scale=min(size/image.width,size/image.height)
    image=image.resize((max(1,round(image.width*scale)),max(1,round(image.height*scale))),Image.Resampling.LANCZOS)
    panel=Image.new("RGB",(size,size),"#202020")
    left,top=(size-image.width)//2,(size-image.height)//2
    panel.paste(image,(left,top))
    draw=ImageDraw.Draw(panel,"RGBA")
    # One translucent marker per 4px output grid cell.
    shown=set()
    for u,v in rec["uv"]:
        x=left+float(u)*image.width/w;y=top+float(v)*image.height/h
        # Tiny dots keep appearance and neighboring physical context visible.
        key=(int(x)//4,int(y)//4)
        if key not in shown:
            shown.add(key)
            draw.ellipse((x-1,y-1,x+1,y+1),fill=(0,229,255,140))
    path=root/f"{eid}-reprojected-context.jpg"
    panel.save(path,quality=95)
    return {k:v for k,v in rec.items() if k not in {"uv","rank_key","size"}} | {
        "path":path.name,"sha256":file_digest(path),"source_sha256":file_digest(source),
        "kind":"depth_supported_projection_context_only"}

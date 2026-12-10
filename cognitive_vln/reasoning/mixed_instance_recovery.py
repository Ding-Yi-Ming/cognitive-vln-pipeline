"""One conservative, measured recovery attempt for GPT-flagged core landmarks.

No ground truth, new masks, synthetic surface or guessed category is used.
Every independently supported cluster can be proposed, without dominance.
Ambiguous observations and unsupported residuals stay in the frozen audit.
Each proposal requires its own real RGB-D projection and semantic verdict.
"""
from collections import defaultdict
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ..pipeline.surface_voxels import (FIELD, GRAPH_FIELD, GRAPH_VOXEL_M,
                                       encode_surface, decode_surface, voxel_centers)
from .observation_repair import observation_key, trim_observations

PROTOCOL = "mixed_landmark_independent_pose_surface_v3_multiple_projected"
PREVIOUS_PROTOCOL = "mixed_landmark_independent_pose_surface_v2_projected"
LEGACY_PROTOCOL = "mixed_landmark_independent_pose_surface_v1"
POSE_SEPARATION_M = .25
SURFACE_LINK_M = .15
MIN_COMPONENT_FRACTION = .15
MIN_POSES = 3
MIN_CELLS = 12
MIN_MASK_FRACTION = .35
# Packed 21-bit world voxel coordinates; +/- one axial cell (25 mm).
NEIGHBORS = (0, -1, 1, -(1 << 21), 1 << 21, -(1 << 42), 1 << 42)


def camera_position(obs):
    """Actual calibrated acquisition position (not a rounded spatial bin)."""
    try:
        p = np.asarray(obs["values"].get("camera_xyz"), dtype=float)
        if p.shape == (3,) and np.isfinite(p).all():
            return tuple(map(float, p))
    except (TypeError, ValueError):
        pass
    return None


@lru_cache(maxsize=8192)
def independent_count(positions):
    """Conservative deterministic maximum-separation subset lower bound.

    Every counted position is >=25cm from all other counted positions.
    Repeated camera poses and jitter across grid boundaries cannot count.
    Greedy selection can undercount, which safely leaves a candidate pending.
    """
    independent = []
    for p in sorted(positions):
        if all(sum((a-b)**2 for a,b in zip(p,q)) >= POSE_SEPARATION_M**2 - 1e-12
               for q in independent):
            independent.append(p)
    return len(independent)


def pose_count(positions):
    return independent_count(frozenset(p for p in positions if p is not None))


def separated_surface_check(cells):
    """Reject sizable disconnected measured components rather than guess identity.

    Loose/occluded real furniture can also be disconnected; this is a
    conservative abstention only for already mixed candidates, not a split
    or removal rule for confirmed objects.
    """
    xyz = voxel_centers(cells, GRAPH_VOXEL_M)
    if len(xyz) < 2*MIN_CELLS:
        raise ValueError("too little coherent measured surface")
    # Contract each 3x3x3 voxel block (diameter < link distance) before
    # building connectivity. Exact inter-block distances still determine
    # links. This avoids materializing millions of dense point-pair edges.
    block_m = 3*GRAPH_VOXEL_M
    keys, inverse = np.unique(np.floor(xyz/block_m).astype(np.int64),axis=0,return_inverse=True)
    order=np.argsort(inverse,kind="stable")
    sizes0=np.bincount(inverse)
    groups=np.split(xyz[order],np.cumsum(sizes0)[:-1])
    parents=list(range(len(keys)))
    def root(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]]
            i=parents[i]
        return i
    tree=cKDTree((keys+.5)*block_m)
    for i,j in tree.query_pairs(SURFACE_LINK_M+np.sqrt(3.)*block_m+1e-9,output_type="ndarray"):
        a,b=root(i),root(j)
        if a==b:
            continue
        delta=groups[i][:,None,:]-groups[j][None,:,:]
        if np.any(np.sum(delta*delta,axis=2) <= SURFACE_LINK_M**2+1e-12):
            parents[b]=a
    weights=defaultdict(int)
    for i,size in enumerate(sizes0):
        weights[root(i)]+=int(size)
    sizes=sorted(weights.values(),reverse=True)
    if len(sizes)>1 and sizes[1] >= max(MIN_CELLS, MIN_COMPONENT_FRACTION*len(xyz)):
        raise ValueError("multiple substantial separated 3D surfaces remain")
    return sizes


def _coherent_groups(points, poses, radius):
    """Density-connected observation centers; count camera stations, not masks."""
    neighbors = cKDTree(points).query_ball_point(points, radius)
    core = {i for i, ns in enumerate(neighbors)
            if pose_count(poses[j] for j in ns) >= MIN_POSES}
    groups = []
    while core:
        seed = min(core)
        core.remove(seed)
        group, stack = {seed}, [seed]
        while stack:
            linked = core.intersection(neighbors[stack.pop()])
            core.difference_update(linked)
            group.update(linked)
            stack.extend(linked)
        groups.append(set(j for i in group for j in neighbors[i]))
    # An ambiguous border observation is not assigned to the largest group.
    counts=defaultdict(int)
    for g in groups:
        for j in g: counts[j]+=1
    groups=[sorted(j for j in g if counts[j]==1) for g in groups]
    groups=[g for g in groups if pose_count(poses[j] for j in g)>=MIN_POSES]
    if not groups:
        raise ValueError("no independently supported spatial cluster")
    return sorted(groups,key=lambda g:(tuple(np.median(points[g],axis=0)),tuple(g)))


def prepare_candidates(row, failures=None):
    """Return all independently supportable measured subsets; no ranking by size."""
    obs = row["attributes"]
    eligible, points, poses, centers, widths = [], [], [], [], []
    for i, o in enumerate(obs):
        v = o["values"]
        cells = decode_surface(v.get(GRAPH_FIELD) or "")
        pose = camera_position(o)
        if v.get("possible_reflection") or pose is None or len(cells) < MIN_CELLS:
            continue
        xyz = voxel_centers(cells, GRAPH_VOXEL_M)
        box = np.quantile(xyz, [.05, .95], axis=0)
        eligible.append(i)
        points.append(cells)
        poses.append(pose)
        centers.append(np.median(xyz, axis=0))
        widths.append(max(box[1] - box[0]))
    if pose_count(poses) < MIN_POSES:
        raise ValueError("insufficient independent camera positions")
    radius = float(np.clip(.35 * np.median(widths), .15, .35))
    groups = _coherent_groups(np.asarray(centers), poses, radius)
    clusters=[{"independent_positions":pose_count(poses[j] for j in g),
               "observation_indices":[eligible[j] for j in g]} for g in groups]
    result=[]
    for index,group in enumerate(groups):
        try:
            plan,repaired=_prepare_group(row,obs,eligible,points,poses,radius,group,clusters)
            plan["candidate_index"]=index
            result.append((plan,repaired))
        except ValueError as error:
            if failures is not None: failures[str(index)]=str(error)
    if not result:
        raise ValueError("no independently supported clean surface candidate")
    return result


def prepare(row):
    """Compatibility helper for callers requiring exactly one recovered row."""
    candidates=prepare_candidates(row)
    if len(candidates)!=1:
        raise ValueError("multiple independent candidates; use prepare_candidates")
    return candidates[0]


def _prepare_group(row,obs,eligible,points,poses,radius,group,clusters):
    votes = defaultdict(set)
    for j in group:
        for cell in points[j]:
            votes[cell].add(poses[j])
    stable = set()
    for cell, support in votes.items():
        nearby = support.copy()
        for offset in NEIGHBORS[1:]:
            nearby.update(votes.get(cell + offset, ()))
        if pose_count(nearby) >= MIN_POSES:
            stable.add(cell)
    retained = []
    for j in group:
        cells = points[j] & stable
        fraction = len(cells) / len(points[j])
        if len(cells) < MIN_CELLS or fraction < MIN_MASK_FRACTION:
            continue
        i = eligible[j]
        retained.append({"index": i, "ref": obs[i]["frame"], "key": observation_key(obs[i]),
                         GRAPH_FIELD: encode_surface(voxel_centers(cells, GRAPH_VOXEL_M), GRAPH_VOXEL_M),
                         "before_voxels": len(points[j]), "after_voxels": len(cells),
                         "fraction": fraction})
    if pose_count(camera_position(obs[r["index"]]) for r in retained) < MIN_POSES:
        raise ValueError("clean surface not supported by independent retained views")
    # Re-vote using ONLY the masks actually retained. No points backed only
    # by removed observations may survive.
    while True:
        votes = defaultdict(set)
        for r in retained:
            for c in decode_surface(r[GRAPH_FIELD]):
                votes[c].add(camera_position(obs[r["index"]]))
        stable = {c for c in votes if pose_count(set().union(*(votes.get(c+d, ()) for d in NEIGHBORS))) >= MIN_POSES}
        next_retained = []
        for r in retained:
            cells = decode_surface(r[GRAPH_FIELD]) & stable
            fraction = len(cells) / r["before_voxels"]
            if len(cells) >= MIN_CELLS and fraction >= MIN_MASK_FRACTION:
                next_retained.append({**r, GRAPH_FIELD: encode_surface(voxel_centers(cells, GRAPH_VOXEL_M), GRAPH_VOXEL_M),
                                      "after_voxels": len(cells), "fraction": fraction})
        if pose_count(camera_position(obs[r["index"]]) for r in next_retained) < MIN_POSES:
            raise ValueError("insufficient stable surface after removing outlier masks")
        if next_retained == retained:
            break
        retained = next_retained
    components = separated_surface_check(set().union(*(decode_surface(r[GRAPH_FIELD]) for r in retained)))
    indices = {r["index"] for r in retained}
    removed = [{"index": i, "ref": o["frame"], "key": observation_key(o),
                "reason": "outside supported clean observation group"}
               for i, o in enumerate(obs) if i not in indices]
    if not removed and all(r["before_voxels"] == r["after_voxels"] for r in retained):
        raise ValueError("mixed instance geometry did not change")
    plan = {"protocol": PROTOCOL, "removed": removed, "retained_surfaces": retained,
            "center_radius_m": radius, "pose_separation_m": POSE_SEPARATION_M,
            "surface_component_sizes": components,
            "spatial_clusters": clusters,
            "min_independent_positions": MIN_POSES, "before_position": row["position"],
            "before_count": len(obs), "after_count": len(retained)}
    repaired = apply(row, plan)
    plan["after_position"] = repaired["position"]
    return plan, repaired


def apply(row, plan):
    """Replay only verified subsets; preserve original raw masks and geometry."""
    if plan.get("protocol") not in (PROTOCOL, PREVIOUS_PROTOCOL, LEGACY_PROTOCOL):
        raise ValueError("unknown mixed instance recovery protocol")
    out = deepcopy(row)
    obs = out["attributes"]
    by_index = {r["index"]: r for r in plan["retained_surfaces"]}
    removed = {r["index"] for r in plan["removed"]}
    if (len(by_index) != len(plan["retained_surfaces"]) or
            by_index.keys() & removed or by_index.keys() | removed != set(range(len(obs)))):
        raise ValueError("invalid mixed recovery observation partition")
    for i, r in by_index.items():
        o = obs[i]
        v = o["values"]
        cells = decode_surface(r[GRAPH_FIELD])
        if (o["frame"] != r["ref"] or observation_key(o) != r["key"] or
                v.get("possible_reflection") or not cells or
                not cells <= decode_surface(v.get(GRAPH_FIELD) or "")):
            raise ValueError("mixed recovery surface is not original measured evidence")
        xyz = voxel_centers(cells, GRAPH_VOXEL_M)
        bounds = np.quantile(xyz, [.05, .95], axis=0)
        v.update({GRAPH_FIELD: r[GRAPH_FIELD], FIELD: encode_surface(xyz),
                  "center_xyz": bounds.mean(axis=0).tolist(), "bounds_xyz": bounds.tolist(),
                  "mixed_recovery_surface_fraction": r["fraction"]})
    out = trim_observations(out, plan["removed"])
    out["observation_repair"]["protocol"] = plan["protocol"]
    return out


def evidence_records(row, record, plan, limit):
    """Use exact frozen outlines, favoring high support and distinct positions."""
    from .observation_repair import observation_key
    entries = {**record.get("survey_views", {}), **record.get("view_images", {})}
    candidates = []
    for r in plan["retained_surfaces"]:
        i, ref = r["index"], r["ref"]
        entry = entries.get(ref, {})
        if entry.get("observation_index") == i and entry.get("observation_key") == observation_key(row["attributes"][i]):
            candidates.append(r)
    candidates.sort(key=lambda r: (-r["fraction"], -r["after_voxels"], r["index"]))
    chosen, poses, refs = [], set(), set()
    for distinct in (True, False):
        for r in candidates:
            pos = camera_position(row["attributes"][r["index"]])
            if r["ref"] in refs or (distinct and pose_count(poses | {pos}) <= pose_count(poses)):
                continue
            if len(chosen) >= max(MIN_POSES, limit):
                break
            chosen.append(r)
            poses.add(pos)
            refs.add(r["ref"])
    if pose_count(poses) < MIN_POSES:
        raise ValueError("insufficient independent frozen visual evidence for recovery")
    return chosen


def surface_image(repaired, path):
    """Orthographic XZ and XY views of measured surviving voxels, not a mask."""
    from PIL import Image, ImageDraw
    cells = set().union(*(decode_surface(o["values"][GRAPH_FIELD]) for o in repaired["attributes"]))
    xyz = voxel_centers(cells, GRAPH_VOXEL_M)
    image = Image.new("RGB", (720, 400), "#f4f4f4")
    draw = ImageDraw.Draw(image)
    scale = 300 / max(float(np.ptp(xyz, axis=0).max()), GRAPH_VOXEL_M)
    center = (xyz.min(axis=0) + xyz.max(axis=0)) / 2
    for i, (axes, label) in enumerate((((0, 2), "XZ top view"), ((0, 1), "XY elevation"))):
        cx, cy = 180 + i * 360, 200
        draw.text((i * 360 + 16, 12), label, fill="black")
        xy = (xyz[:, axes] - center[list(axes)]) * scale
        xy[:, 1] *= -1
        for x, y in xy + [cx, cy]:
            draw.ellipse((x-1, y-1, x+1, y+1), fill="#006b92")
    draw.text((16, 380), "Retained measured 25 mm cells only; no filled or inferred surface.", fill="black")
    image.save(path)


def file_record(path):
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def verified_path(record):
    current = file_record(record["path"])
    if current != record:
        raise ValueError("original RGB-D projection source changed")
    return Path(current["path"])


def capture_recovery_views(catalog, image_for, refs):
    """Keep references to existing acquired RGB-D files, not extra depth copies."""
    cameras, depth_for = catalog
    depth_paths = getattr(depth_for, "depth_paths", {})
    records = {}
    for ref in sorted(set(refs) & cameras.keys() & depth_paths.keys()):
        try:
            records[ref] = {"camera": cameras[ref],
                            "rgb": file_record(image_for(ref)),
                            "depth": file_record(depth_paths[ref])}
        except (OSError, KeyError, ValueError):
            continue
    return records


def projected_evidence(row, retained, source, dest, eid, cfg):
    """Depth-check the exact retained cells on their original RGB-D observation.

    Cyan dots are projected cell centers, not a new SAM mask or a filled
    silhouette. The original mask is used only as a pixel admission gate.
    """
    from PIL import Image, ImageDraw
    from ..pipeline.instance_view_geometry import visible_projection
    from ..mapping.build import load_depth
    obs = row["attributes"][retained["index"]]
    camera = source["camera"]
    if np.linalg.norm(np.asarray(camera["position"])-np.asarray(camera_position(obs))) > 1e-5:
        raise ValueError("recovery camera differs from retained observation")
    rgb = verified_path(source["rgb"])
    depth = np.asarray(load_depth(verified_path(source["depth"]))).squeeze()
    h,w = int(camera["height"]),int(camera["width"])
    if depth.shape != (h,w):
        raise ValueError("recovery depth calibration mismatch")
    xyz = voxel_centers(decode_surface(retained[GRAPH_FIELD]), GRAPH_VOXEL_M)
    indices, uv = visible_projection(xyz,camera,depth,voxel_m=GRAPH_VOXEL_M)
    # No projection through a neighboring mask or outside the captured mask.
    mask = Image.new("1",(w,h))
    poly = obs["values"]["polygon"]
    ImageDraw.Draw(mask).polygon([(x*(w-1),y*(h-1)) for x,y in poly],fill=1)
    inside=np.asarray(mask)[uv[:,1],uv[:,0]]
    ordered_cells=sorted(decode_surface(retained[GRAPH_FIELD]))
    visible_cells={ordered_cells[i] for i in indices[inside]}
    uv = np.unique(uv[inside],axis=0)
    if len(uv) < MIN_CELLS:
        raise ValueError("insufficient depth-consistent retained projection pixels")
    with Image.open(rgb) as src:
        image = src.convert("RGB")
    if abs(image.width/image.height-w/h)>1e-3:
        raise ValueError("recovery RGB and depth calibration aspect ratios differ")
    pts = (uv + .5) * np.array([image.width/w,image.height/h]) - .5
    lo,hi = pts.min(axis=0),pts.max(axis=0)
    pad = max(8., .15*float(max(hi-lo)))
    crop = (max(0,int(lo[0]-pad)),max(0,int(lo[1]-pad)),
            min(image.width,int(hi[0]+pad+1)),min(image.height,int(hi[1]+pad+1)))
    dest.mkdir(parents=True,exist_ok=True)
    def render(box,size,role):
        im = image.crop(box)
        scale = min(size/im.width,size/im.height)
        im = im.resize((max(1,round(im.width*scale)),max(1,round(im.height*scale))),Image.Resampling.LANCZOS)
        panel = Image.new("RGB",(size,size),"#202020")
        left,top = (size-im.width)//2,(size-im.height)//2
        panel.paste(im,(left,top))
        draw = ImageDraw.Draw(panel,"RGBA")
        for x,y in (pts-np.asarray(box[:2]))*scale+[left,top]:
            draw.ellipse((x-1.5,y-1.5,x+1.5,y+1.5),fill=(0,229,255,205))
        path = dest/f"{eid}-{retained['index']}-{role}.jpg"
        panel.save(path,quality=95)
        return str(path)
    return {"ref":retained["ref"], "visible_pixels":len(uv), "visible_cells":visible_cells,
            "context":render((0,0,image.width,image.height),cfg["context_resolution"],"retained_context"),
            "crop":render(crop,cfg["crop_resolution"],"retained_crop")}

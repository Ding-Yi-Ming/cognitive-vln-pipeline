"""Complete GPT-labelled semantic room footprints without changing navigation geometry.

The seed partition labels traversable cells only. Known occupied and narrow
non-traversable cells can nevertheless be inside those rooms. Propagate ownership
through known cells, not through unknown space or hazard/support boundaries.
Keep competing surface ownership explicitly reviewable, rather than guessing
which side of a wall a broad occupied component belongs to.
"""
from collections import defaultdict
from hashlib import sha256
import json
from heapq import heappop, heappush
from math import sqrt

import numpy as np

PROTOCOL = "gpt_region_physical_footprints_v3"
BOUNDARY_PROTOCOL = "connected_region_boundary_review_v1"
BOUNDARY_MARGIN_M = .15
# When an occupied surface is well outside the navigable interior, proximity
# to the safety-eroded navigable cells is weak evidence of its room ownership.
# Preserve plausible competitors instead of extending a nearest-room guess.
WEAK_NAV_SUPPORT_M = 1.2
WEAK_SURFACE_MARGIN_M = 1.0


def _distances(floor, domain, seeds):
    """Geodesic distance from a room's existing nav cells into known non-nav.

    No propagation through the navigable cells of another labelled room.
    Diagonal moves cannot cut through unknown or excluded corners.
    """
    distance = np.full(domain.shape, np.inf, dtype=float)
    queue = []
    h, w = domain.shape
    orthogonal = ((1,0),(-1,0),(0,1),(0,-1))
    diagonal = ((1,1),(1,-1),(-1,1),(-1,-1))
    def inside(x,z):
        return 0 <= x < h and 0 <= z < w
    for x,z in seeds:
        for dx,dz in orthogonal:
            a,b=x+dx,z+dz
            if inside(a,b) and domain[a,b] and distance[a,b] > floor.cell/2:
                distance[a,b]=floor.cell/2
                heappush(queue,(floor.cell/2,a,b))
    while queue:
        cost,x,z=heappop(queue)
        if cost > distance[x,z]+1e-9:
            continue
        for dx,dz in (*orthogonal,*diagonal):
            a,b=x+dx,z+dz
            if not inside(a,b) or not domain[a,b]:
                continue
            if dx and dz and not (domain[a,z] and domain[x,b]):
                continue
            new=cost+floor.cell*(sqrt(2) if dx and dz else 1.)
            if new+1e-9 < distance[a,b]:
                distance[a,b]=new
                heappush(queue,(new,a,b))
    return distance


def boundary_groups(floor, seeds, boundary_cells, dual_faces=()):
    """Four-connected contested cells with identical candidate rooms.

    A stable identity includes the partition and measured domain, not objects.
    Review can thus be reused by later observations/replays but never after a
    change in the underlying geometry or GPT partition.
    """
    claims = defaultdict(set)
    for rid, cells in boundary_cells.items():
        for cell in cells:
            claims[cell].add(rid)
    digest = sha256(json.dumps([floor.id, floor.y, floor.cell, list(map(int,floor.origin)),list(floor.nav.shape),
                               seeds], sort_keys=True).encode())
    for mask in (floor.nav, floor.free, floor.occupied, floor.hazard,
                 floor.suspected_hazard, floor.support_boundary):
        digest.update(mask.tobytes())
    if floor.heights is not None:
        digest.update(floor.heights.tobytes())
    signature = digest.hexdigest()
    groups = {}
    remaining = set(claims)
    while remaining:
        start = min(remaining)
        candidates = sorted(claims[start])
        cells = [start]
        remaining.remove(start)
        for x,z in cells:
            for neighbor in ((x+1,z),(x-1,z),(x,z+1),(x,z-1)):
                if neighbor in remaining and claims[neighbor] == claims[start]:
                    remaining.remove(neighbor)
                    cells.append(neighbor)
        cells = sorted(cells)
        dual=sorted(set(cells)&set(dual_faces))
        # Keep old identities for ordinary seams, invalidate any old one-sided
        # decision only where independent evidence now supports opposite faces.
        identity=[signature,candidates,cells]+([dual] if dual else [])
        ident = "boundary_" + sha256(json.dumps(identity).encode()).hexdigest()[:24]
        groups[ident] = {"floor":floor.id,"candidates":candidates,
                         "cells":[list(c) for c in cells],
                         "dual_face_cells":[list(c) for c in dual]}
    return groups


def validated_ownership(group, assignments):
    """Reject invented, overlapping or non-candidate physical cell ownership."""
    if not isinstance(assignments,dict) or not set(assignments)<=set(group["candidates"]):
        raise ValueError("invalid region boundary candidates")
    allowed = {tuple(c) for c in group["cells"]}-{tuple(c) for c in group.get("dual_face_cells",[])}
    owners = {}
    for rid,cells in assignments.items():
        if not isinstance(cells,list):
            raise ValueError("invalid region boundary cells")
        for cell in cells:
            if (not isinstance(cell,list) or len(cell)!=2 or
                    any(type(v) is not int for v in cell) or tuple(cell) not in allowed or
                    tuple(cell) in owners):
                raise ValueError("invalid or duplicate boundary cell")
            owners[tuple(cell)] = rid
    return owners


def observed_surface_sides(regions, floors, entities):
    """Independent depth-mask rays can contest ownership on a wall surface.

    Last labelled navigable cell along the ray, NOT the camera room, supplies
    a side hypothesis. Require multiple separated camera poses; a hypothesis
    only opens a boundary for review, it never assigns a room by itself.
    """
    votes=defaultdict(lambda: defaultdict(set))
    for floor in floors:
        labels={tuple(c):rid for rid,r in regions.items() if r.get("floor")==floor.id
                for c in r.get("cells",[]) if floor.contains(tuple(c))}
        if not labels:
            continue
        for eid,obj in entities.items():
            if obj.get("status")=="rejected" or obj.get("position") is None or obj.get("localization_mode") == "semantic_point_only_v1":
                continue
            pos=np.asarray(obj["position"],dtype=float)
            if pos.shape!=(3,) or not np.isfinite(pos).all() or not -.2<=pos[1]-floor.y<=3.2:
                continue
            cell=floor.index(pos)
            if not floor.contains(cell,floor.occupied) or floor.contains(cell):
                continue
            # One vote per spatially independent camera pose. Conflicting
            # observations at the same pose are ties, not duplicate votes.
            poses=defaultdict(set)
            for obs in obj.get("detections",[]):
                v=obs.get("values",{})
                if (v.get("possible_reflection") or v.get("confidence",0)<.45 or
                    v.get("depth_supported_pixels",0)<5 or
                    v.get("depth_supported_pixels",0)/max(1,v.get("mask_pixels",0))<.25):
                    continue
                a=np.asarray(v.get("camera_xyz"),dtype=float)
                b=np.asarray(v.get("center_xyz"),dtype=float)
                if a.shape!=(3,) or b.shape!=(3,) or not np.isfinite([a,b]).all():
                    continue
                if not .3<=a[1]-floor.y<=2.2 or np.linalg.norm((b-pos)[[0,2]])>.60:
                    continue
                length=float(np.linalg.norm((a-b)[[0,2]]))
                if not .10<=length<=3.5:
                    continue
                # Traverse from the measured surface towards the camera;
                # the first labelled walkable cell is local to the surface.
                for point in np.linspace(b,a,max(2,int(length/(floor.cell/2))+1)):
                    if np.linalg.norm((point-b)[[0,2]])>1.5:
                        break
                    rid=labels.get(floor.index(point))
                    if rid is not None:
                        pose=tuple(np.floor(a[[0,2]]/.15).astype(int))
                        poses[pose].add(rid)
                        break
            counts=defaultdict(int)
            for sides in poses.values():
                if len(sides)==1:
                    counts[next(iter(sides))]+=1
            for rid,n in counts.items():
                if n>=2 and n*3>=len(poses)*2:
                    votes[(floor.id,cell)][rid].add(eid)
    return votes


def build_region_footprints(regions, floors, groups=None, *, reviews=None, surface_votes=None):
    """Attach an independent semantic footprint and ambiguous boundary layer.

    A physical cell has exactly one owner, except boundary cells with explicit
    candidate owners. Navigation cells, room IDs, graph nodes, occupancy masks
    and the GPT seed partition are never modified. Unknown and excluded hazard
    cells are never filled by a geometric room guess.
    """
    by_floor=defaultdict(list)
    for rid,region in sorted(regions.items()):
        by_floor[region.get("floor")].append((rid,region))
        region.update(physical_cells=[],physical_boundary_cells=[],
                      physical_area_m2=0.,physical_footprint_protocol=PROTOCOL)
    audit={"protocol":PROTOCOL,"boundary_protocol":BOUNDARY_PROTOCOL,"floors":{},
           "boundary_groups":{}, "resolved_boundary_cells":0, "invalid_reviews":[],
           "observation_side_conflicts":[]}
    for floor in floors:
        leaves=by_floor.get(floor.id,[])
        if not leaves:
            continue
        seeds={}
        all_seeds=np.zeros_like(floor.nav)
        for rid,region in leaves:
            cells=sorted({tuple(int(v) for v in c) for c in region.get("cells",[])
                          if floor.contains(tuple(c))})
            if cells:
                all_seeds[tuple(np.asarray(cells).T)]=True
            seeds[rid]=cells
        known=(floor.free|floor.occupied)&~(floor.hazard|floor.suspected_hazard|floor.support_boundary)
        # Unlabelled traversable cells must not be assigned as obstructed room
        # interiors; their absence belongs to the navigation partition audit.
        domain=known&~floor.nav&~all_seeds
        owner_cells={rid:list(cells) for rid,cells in seeds.items()}
        boundary_cells={rid:[] for rid in seeds}
        active=[rid for rid,cells in seeds.items() if cells]
        assigned=ambiguous=0
        dual_faces=set()
        if active and domain.any():
            stack=np.stack([_distances(floor,domain,seeds[rid]) for rid in active])
            for x,z in np.argwhere(domain):
                distances=stack[:,x,z]
                best=float(np.min(distances))
                if not np.isfinite(best):
                    continue
                margin=(WEAK_SURFACE_MARGIN_M if floor.occupied[x,z] and
                        best>WEAK_NAV_SUPPORT_M else BOUNDARY_MARGIN_M)
                contenders=set(map(int,np.flatnonzero(distances<=best+margin+1e-9)))
                cell=(int(x),int(z))
                observed=(surface_votes or {}).get((floor.id,cell),{})
                original=set(contenders)
                for rid in observed:
                    if rid in active and np.isfinite(distances[active.index(rid)]):
                        contenders.add(active.index(rid))
                if len(observed)>1:
                    dual_faces.add(cell)
                if contenders!=original or len(observed)>1:
                    audit["observation_side_conflicts"].append({
                        "floor":floor.id,"cell":list(cell),
                        "regions":sorted(active[i] for i in contenders),
                        "observed_regions":sorted(observed),
                        "entity_ids":sorted(set().union(*observed.values()))})
                contenders=sorted(contenders)
                if len(contenders)==1:
                    owner_cells[active[int(contenders[0])]].append(cell)
                    assigned+=1
                else:
                    for i in contenders:
                        boundary_cells[active[int(i)]].append(cell)
                    ambiguous+=1
        # Apply only evidence-validated ownership recorded against this exact
        # physical partition. Non-reviewed contested cells stay explicit.
        resolved=0
        for ident, group in boundary_groups(floor,seeds,boundary_cells,dual_faces).items():
            record=(reviews or {}).get(ident)
            owners={}
            if record:
                try:
                    if not record.get("evidence_refs"):
                        raise ValueError("missing boundary evidence")
                    owners=validated_ownership(group,record["assignments"])
                except (ValueError,TypeError,KeyError):
                    audit["invalid_reviews"].append(ident)
            for cell,rid in owners.items():
                owner_cells[rid].append(cell)
                resolved+=1
            group["resolved_cells"]=len(owners)
            group["cells"]=[c for c in group["cells"] if tuple(c) not in owners]
            audit["boundary_groups"][ident]=group
            if owners:
                for rid in group["candidates"]:
                    boundary_cells[rid]=[c for c in boundary_cells[rid] if c not in owners]
        audit["resolved_boundary_cells"]+=resolved
        assigned+=resolved
        ambiguous-=resolved
        for rid,region in leaves:
            region["physical_cells"]=[list(c) for c in sorted(owner_cells[rid])]
            region["physical_boundary_cells"]=[list(c) for c in sorted(boundary_cells[rid])]
            region["physical_area_m2"]=round(len(owner_cells[rid])*floor.cell**2,3)
        audit["floors"][str(floor.id)]={"navigation_seed_cells":int(all_seeds.sum()),
                    "known_non_navigable_cells":int(domain.sum()),
                    "assigned_non_navigable_cells":assigned,
                    "ambiguous_non_navigable_cells":ambiguous,
                    "unassigned_non_navigable_cells":int(domain.sum())-assigned-ambiguous}
    # Parent footprints are a union of confirmed descendant ownership, never
    # a new partition. A seam entirely within the parent is not an outer seam.
    by_boundary=defaultdict(set)
    for rid,r in regions.items():
        for c in r["physical_boundary_cells"]:
            by_boundary[(r["floor"],tuple(c))].add(rid)
    by_id={f.id:f for f in floors}
    for group in (groups or {}).values():
        ids={r for r in group.get("leaf_regions",[]) if r in regions}
        descendants=[regions[r] for r in ids]
        owned={tuple(c) for r in descendants for c in r["physical_cells"]}
        boundary=set()
        for (fid,c),candidates in by_boundary.items():
            if fid!=group.get("floor") or not (ids&candidates):
                continue
            (owned if candidates<=ids else boundary).add(c)
        group["physical_cells"]=[list(c) for c in sorted(owned)]
        group["physical_boundary_cells"]=[list(c) for c in sorted(boundary)]
        floor=by_id.get(group.get("floor"))
        group["physical_area_m2"]=round(len(owned)*floor.cell**2,3) if floor else 0.
        group["physical_footprint_protocol"]=PROTOCOL
    return audit


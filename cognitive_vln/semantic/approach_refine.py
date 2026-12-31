"""Offline proximity refinement without enlarging the observed free-space map."""
from collections import Counter, defaultdict
from heapq import heappop, heappush
from math import dist

import numpy as np

from ..mapping.navigation import line_checked
from ..pipeline.point_landmarks import (point_only, captured_poses, glass_distance_groups,
                                        GLASS_SPACE_PROTOCOL, GLASS_SPACE_M)
from ..mapping.coverage import pose_floor
from .annotation import approach_fact, crosses_binding_wall
from .large_physical_approaches import (physical_candidates, physical_landings,
                                        PHYSICAL_STATUS)
from .evidence_trust import object_trust
from .navigation_attachment_policy import DETAIL_CARRIERS, CARRIER_CATEGORIES
from ..mapping.object_vocabulary import known_object_category
from ..pipeline.surface_voxels import GRAPH_FIELD, GRAPH_VOXEL_M, decode_surface, voxel_centers

NEAR_M = 1.10
POINT_PREFERRED_M = 3.0
POINT_RAY = "approximate_point_no_intervening_wall_v2"
POINT_PROXIMITY = "approximate_point_same_region_v1"
POINT_BINDING_PROTOCOL = "measured_point_same_layer_no_wall_v3"
PROTOCOL = "geometry_first_multiview_landing_v10_wall_only"
ATTACHMENT_PROTOCOL = "measured_semantic_carrier_shared_landing_v2"
ATTACHMENT_CONTAINMENT = .80
ATTACHMENT_SUPPORT = .25
ATTACHMENT_SUPPORT_GAP_CELLS = 3  # 7.5 cm in the measured 2.5 cm grid
TRUSTED_DETAIL = {"verified", "reliable"}


def _surface_columns(surface):
    """Measured heights in each world-grid XZ column, without filling gaps."""
    points = np.floor(voxel_centers(surface, GRAPH_VOXEL_M) / GRAPH_VOXEL_M).astype(int)
    columns = defaultdict(set)
    for x, y, z in points:
        columns[(x, z)].add(y)
    return columns


def _measured_support(detail, carrier):
    """Require real surface below the detail, not mere bounding-box proximity."""
    if not detail or not carrier:
        return 0, 0.
    xs, zs = zip(*carrier)
    x0, x1, z0, z1 = min(xs), max(xs), min(zs), max(zs)
    if sum(x0 <= x <= x1 and z0 <= z <= z1 for x, z in detail) < ATTACHMENT_CONTAINMENT * len(detail):
        return 0, 0.
    supported = 0
    for column, heights in detail.items():
        bottom = min(heights)
        below = carrier.get(column, ())
        if any(bottom - delta in below for delta in range(1, ATTACHMENT_SUPPORT_GAP_CELLS+1)):
            supported += 1
    return supported, supported / len(detail)


def navigation_attachment_candidates(entities, regions):
    """Find one measured carrier, without equating the two physical objects.

    Use surviving RGB-D surface cells, not merely AABB or center proximity.
    The detail remains an independent labeled entity and keeps its own XYZ.
    """
    children, carriers = {}, defaultdict(list)
    for eid, obj in entities.items():
        category = known_object_category(obj.get("category", ""), strip_modifiers=False)
        if category not in DETAIL_CARRIERS and category not in CARRIER_CATEGORIES:
            continue
        if (object_trust(obj) not in TRUSTED_DETAIL or obj.get("position") is None
                or obj.get("region") not in regions or obj.get("threshold")):
            continue
        values = [d.get("values", {}) for d in obj.get("detections", [])]
        if any(v.get("possible_reflection") or v.get("possible_reflection_hint") for v in values):
            continue
        surface = set().union(*(decode_surface(v.get(GRAPH_FIELD) or "") for v in values))
        if len(surface) < 12:
            continue
        if category in DETAIL_CARRIERS:
            children[eid] = (category, obj["region"], surface)
        if category in CARRIER_CATEGORIES:
            carriers[obj["region"], category].append((eid, surface))
    out, columns = {}, {}
    for eid, (category, region, surface) in children.items():
        choices = []
        possible = (row for c in DETAIL_CARRIERS[category] for row in carriers.get((region, c), ()))
        for parent, carrier_surface in possible:
            # Strictly increasing measured surface count prevents cycles even
            # when a carrier is itself supported by another instance.
            if parent == eid or len(carrier_surface) <= len(surface):
                continue
            shared = len(surface & carrier_surface)
            relation = {"parent_entity": parent, "shared_voxels": shared,
                        "detail_surface_fraction": round(shared/len(surface), 4)}
            if shared >= 12 and shared >= ATTACHMENT_CONTAINMENT * len(surface):
                choices.append({**relation, "geometry_method": "surface_containment"})
                continue
            # Correctly separated masks of a pillow and its chair need not
            # overlap. Allow measured support immediately beneath the detail.
            if eid not in columns:
                columns[eid] = _surface_columns(surface)
            if parent not in columns:
                columns[parent] = _surface_columns(carrier_surface)
            count, fraction = _measured_support(columns[eid], columns[parent])
            if count >= 12 and fraction >= ATTACHMENT_SUPPORT:
                choices.append({**relation, "geometry_method": "measured_support",
                                "supported_columns": count, "support_fraction": round(fraction, 4)})
        if len(choices) == 1:
            out[eid] = choices[0]
    return out


def _attachment_order(entities, attachments):
    """Process root carriers first, then supported objects in dependency order."""
    depths = {}
    for eid in entities:
        chain, cursor = [], eid
        while cursor in attachments and cursor not in depths:
            chain.append(cursor)
            cursor = attachments[cursor]["parent_entity"]
        depth = depths.setdefault(cursor, 0)
        for child in reversed(chain):
            depth += 1
            depths[child] = depth
    return sorted(entities.items(), key=lambda item: (depths[item[0]], item[0]))


def verified_near_target(target):
    gap = target.get("approach_range_m")
    if target.get("geometry_verified") is True:
        return target.get("kind")=="near_landmark" and isinstance(gap,(int,float)) and 0<=gap<=NEAR_M
    return (target.get("kind") == "near_landmark" and target.get("approach_quality") == "near"
            and isinstance(gap, (int, float)) and 0 <= gap <= NEAR_M
            and target.get("status") in {"observation_supported_landing", "verified_landing_near_observed_object"}
            and bool(target.get("evidence_ref"))
            and target.get("visibility_method") in {"registered_observation", "rgbd_sightline", "rgbd_multiview_sightline"})


def footprint(obj):
    center = np.asarray(obj["position"], dtype=float)[[0, 2]]
    if (obj.get("vlm_annotation") or {}).get("protocol") == "vlm_discovery_metric_landmarks_v1":
        from .landmark_mapping import landmark_extent
        extent = landmark_extent(obj)
        if extent is not None:
            return tuple(np.asarray(extent["footprint_xz"], dtype=float))
    bounds = []
    for d in obj.get("detections", []):
        box = np.asarray(d.get("values", {}).get("bounds_xyz"), dtype=float)
        if box.shape == (2, 3) and np.all(np.isfinite(box)) and np.all(box[0] <= box[1]):
            bounds.append(box[:, [0, 2]])
    if bounds:
        lo = np.quantile([b[0] for b in bounds], .10, axis=0)
        hi = np.quantile([b[1] for b in bounds], .90, axis=0)
        if np.max(hi-lo) >= 1.5:
            return lo, hi
    return center, center


def approach_range(point, bounds):
    xz = np.asarray(point, dtype=float)[[0, 2]]
    return dist(xz, np.clip(xz, *bounds))


def _center_range(nodes, position, target):
    x, _, z = position
    u, _, v = nodes[target["node"]]["position"]
    return (u - x)**2 + (v - z)**2


def align_primary(obj, nodes):
    """Choose a provisional route anchor without excluding any fallback."""
    near = [t for t in obj["targets"] if t["kind"] == "near_landmark"]
    if not near or obj.get("navigation_attachment"):
        return
    primary = min(near, key=lambda t: (_center_range(nodes, obj["position"], t), t["node"]))
    for t in obj["targets"]:
        if t["kind"] in {"near_landmark", "observe_landmark", "candidate_landmark"}:
            t["approach_role"] = "primary" if t is primary else "alternative"
    obj["anchor"] = primary["node"]


def is_point_approach(target):
    return (target.get("kind") == "near_landmark"
            and target.get("physical_proximity_method") in (POINT_RAY, POINT_PROXIMITY))


def _point_samples(position, detections, refs):
    """Try the fused representative first, then retained samples by depth support."""
    samples = {}
    for obs in detections:
        v = obs["values"]
        xyz = v.get("center_xyz")
        if (xyz is None or v.get("possible_reflection") or obs["frame"] not in refs
                or len(xyz) != 3 or not np.isfinite(xyz).all()):
            continue
        count = v.get("depth_quality", {}).get("point_depth_pixels", 0)
        key = tuple(xyz)
        rank = (-count, obs["frame"])
        if key not in samples or rank < samples[key]:
            samples[key] = rank
    if position is not None:
        yield position, samples.pop(tuple(position), (0, None))[1]
    for xyz in sorted(samples, key=lambda p: (samples[p], p)):
        yield list(xyz), samples[xyz][1]


def point_approach(nodes, views, position, *, region=None, safe=None, poses=(), refs=(), floors=None,
                   detections=()):
    """Select one existing safe node, with a soft point-centre distance
    preference instead of the measured object's 1.1 m surface gate.
    Never invent object coordinates or claim a fallback is a verified sightline.
    """
    blocked = {fid: floor.blocked for fid, floor in (floors or {}).items()}

    def eligible(n):
        row=nodes[n]
        attrs=row.get("navigation_attributes",{})
        if floors is not None:
            floor = floors.get(row["floor"])
            if floor is None:
                return False
            cell = floor.index(row["position"])
            if not floor.contains(cell) or blocked[row["floor"]][cell]:
                return False
        return (bool(row.get("adjacent")) and attrs.get("can_stop",True)
                and attrs.get("can_traverse",True) and (safe is None or safe(n)))
    valid={n for n in nodes if eligible(n)}
    observed={v["node"]:v["frame"] for v in views if v.get("node") in valid}
    observed_floors={nodes[v["node"]].get("floor") for v in views if v.get("node") in nodes}
    for ref,pose in poses:
        same_height=[n for n in valid if abs(nodes[n]["position"][1]-pose[1])<=.45]
        if same_height:
            near=min(same_height,key=lambda n:(dist(nodes[n]["position"],pose),n))
            observed_floors.add(nodes[near].get("floor"))
    region_nodes=[n for n in valid if region is not None and region in nodes[n].get("regions",[])
                  and (not observed_floors or nodes[n].get("floor") in observed_floors)]
    def gap(n):
        p=nodes[n]["position"]
        return float(np.hypot(p[0]-position[0],p[2]-position[2])) if position is not None else 0.
    def pose_gap(n):
        p=nodes[n]["position"]
        return min((dist(p,q) for _,q in poses if abs(p[1]-q[1])<=.45),default=float("inf"))
    def clear(n, xyz):
        row = nodes[n]
        floor = floors[row["floor"]]
        # A hanging landmark can be high above its observed floor. Check the
        # horizontal footprint while keeping the observed floor restriction.
        return not crosses_binding_wall(floor, row["position"], xyz)

    # A point can lie behind its own surface. The node must still be safe.
    # The segment to the estimate is never added to the navigation graph.
    proximity = point_ref = None
    if floors is not None:
        candidates = region_nodes if region is not None else list(observed)
        for xyz, sample_ref in _point_samples(position, detections, refs):
            nearby = [n for n in candidates if clear(n, xyz)]
            if nearby:
                position, point_ref = xyz, sample_ref
                candidates, proximity = nearby, POINT_RAY
                break
        if proximity:
            method = "approximate_point_proximity"
        elif observed:
            n = min(observed, key=lambda n: (pose_gap(n), gap(n), n))
            return [{"node": n, "kind": "observe_landmark", "status": "archived_point_viewpoint",
                     "approach_quality": "observation_only", "approach_role": "primary",
                     "evidence_ref": observed[n], "visibility_method": "registered_observation",
                     "localization_quality": "approximate" if position is not None else "view_only",
                     "requires_visual_confirmation": True}]
        else:
            return []
    elif position is not None and region_nodes:
        candidates=region_nodes
        method="approximate_point_proximity"
    elif observed:
        candidates=list(observed)
        method="registered_observation"
    elif region_nodes:
        candidates=region_nodes
        method="region_safe_fallback"
    elif observed_floors:
        candidates=[n for n in valid if nodes[n].get("floor") in observed_floors]
        method="recorded_pose_safe_fallback"
    else:
        return []
    if not candidates:
        return []
    if position is not None and method=="approximate_point_proximity":
        n=min(candidates,key=lambda n:(gap(n)>POINT_PREFERRED_M,gap(n),n not in observed,
                                       pose_gap(n),-nodes[n].get("clearance_m",0.),n))
    elif method=="registered_observation":
        n=min(candidates,key=lambda n:(gap(n),pose_gap(n),-nodes[n].get("clearance_m",0.),n))
    else:
        n=min(candidates,key=lambda n:(pose_gap(n),gap(n),-nodes[n].get("clearance_m",0.),n))
    ref=observed.get(n)
    if ref is None and poses:
        ref=min(poses,key=lambda v:(dist(nodes[n]["position"],v[1]),v[0]))[0]
    if ref is None and observed:
        closest=min(observed,key=lambda o:(dist(nodes[o]["position"],nodes[n]["position"]),o))
        ref=observed[closest]
    if ref is None:
        ref=next(iter(sorted(set(refs))),None)
    if ref is None:
        return []
    return [{"node":n,"kind":"near_landmark","status":"existing_safe_point_approach",
             "approach_quality":"near","approach_role":"primary","evidence_ref":ref,
             "visibility_method":"registered_observation" if n in observed else method,
             "localization_quality":"approximate" if position is not None else "view_only",
             "requires_visual_confirmation":True,
             **({"physical_proximity_method":proximity} if proximity else {}),
             **({"point_xyz":position,"point_ref":point_ref} if point_ref else {}),
             **({"approximate_range_m":round(gap(n),3),
                 "outside_preferred_radius":gap(n)>POINT_PREFERRED_M} if position is not None else {})}]


def bind_point(obj, nodes, floors, frames):
    refs = obj.get("evidence_refs", [])
    targets = point_approach(nodes, obj.get("views", []), obj.get("position"),
                             region=obj.get("region"), floors=floors,
                             poses=captured_poses(refs, frames), refs=refs, detections=obj.get("detections", ()))
    if targets and "point_xyz" in targets[0]:
        obj["position"] = targets[0]["point_xyz"]
        obj["localization_quality"] = "approximate"
    obj["targets"] = targets
    obj["anchor"] = targets[0]["node"] if targets else None
    obj["approach_state"] = ("no_visible_landing" if not targets else
                             "observation_only" if targets[0]["kind"] == "observe_landmark"
                             else "point_approach")


def deduplicate_glass_regions(data):
    """Distance-limited final deduplication of confirmed glass point landmarks.

    Keep the historical entry point but do not group by entire semantic room.
    Same class, same floor and complete-link 3 m distance are mandatory.
    """
    entities=data["semantic"]["entities"]
    groups=glass_distance_groups(entities,data.get("frames",{}),
        data.get("geometry",{}).get("nodes",{}),regions=data["semantic"]["regions"],confirmed_only=True)
    records=[]
    for group in groups:
        ids=group["ids"]
        keep=ids[0]
        obj=entities[keep]
        members=[]
        for eid in ids:
            other=entities[eid]
            members.extend(other.get("point_space_member_ids",[eid]))
            if eid==keep:
                continue
            for field in ("evidence_refs","review_evidence","merged_entity_ids"):
                obj[field]=sorted(set(obj.get(field,[]))|set(other.get(field,[])))
            present={(v["node"],v["frame"]) for v in obj.get("views",[])}
            obj.setdefault("views",[]).extend(v for v in other.get("views",[]) if (v["node"],v["frame"]) not in present)
            obj.setdefault("detections",[]).extend(other.get("detections",[]))
            del entities[eid]
        obj["point_space_member_ids"]=sorted(set(members))
        obj["glass_distance_supports"]=group["supports"]
        obj["instance_observations"]=len(set(obj.get("evidence_refs",[])))
        records.append({"retained_id":keep,"member_ids":ids,"floor":group["floor"],
                        "category":group["category"],"distance_supports":group["supports"]})
    data.setdefault("semantic_observation_audit",{})["glass_region_dedup"]={
        "protocol":GLASS_SPACE_PROTOCOL,"max_distance_m":GLASS_SPACE_M,"groups":records,
        "removed":sum(len(r["member_ids"])-1 for r in records)}
    return records


def refine_object_approaches(data, floors, observer):
    """Prefer visible, <=1.1m landings; add at most one missing landing per
    trusted entity. Only existing verified floor cells and links may be used.
    Geometry-only recovery candidates remain explicitly unverified until visibility
    is established; remote sightings are never semantic arrival goals. A separate
    final pass completes directional alternatives for all measured objects
    and aligns the primary before high-level routing on the existing graph.
    """
    nodes, edges = data["geometry"]["nodes"], data["geometry"]["edges"]
    regions = data["semantic"]["regions"]
    floors = {f.id: f for f in floors}
    cells, stations, region_cells, blocked = {}, defaultdict(list), defaultdict(list), {}
    for f in floors.values():
        blocked[f.id] = f.blocked
    for rid, r in regions.items():
        f = floors[r["floor"]]
        for p in r.get("cells", []):
            c = tuple(p)
            if f.contains(c) and not blocked[f.id][c]:
                key = f.id, c
                # Ambiguous cell ownership cannot justify a new node.
                cells[key] = rid if key not in cells else None
    for (fid, c), rid in cells.items():
        if rid is not None:
            region_cells[fid].append(c)
    for n, row in nodes.items():
        f = floors[row["floor"]]
        stations[f.id, f.index(row["position"])].append(n)
    # Precompute which safe cells can reach an original graph station within
    # their own semantic leaf. This avoids repeatedly trying isolated cells
    # and guarantees the nearest fallback is actually reachable.
    reachable=defaultdict(set)
    for f in floors.values():
        if f.links is None:
            continue
        queue=[]
        for (fid,c),ids in stations.items():
            rid=cells.get((fid,c))
            if fid==f.id and rid is not None and any(
                    nodes[n].get("regions")==[rid] and not nodes[n].get("generated_for_approach")
                    for n in ids):
                if c not in reachable[f.id]:
                    queue.append(c);reachable[f.id].add(c)
        while queue:
            c=queue.pop()
            rid=cells[f.id,c]
            for other,_ in f.neighbors(c):
                if other not in reachable[f.id] and cells.get((f.id,other))==rid:
                    reachable[f.id].add(other);queue.append(other)
        region_cells[f.id]=[c for c in region_cells[f.id] if c in reachable[f.id]]
    audit = Counter()
    revisits = defaultdict(list)
    next_id = len(nodes)

    def connect(f, start, rid, ref):
        nonlocal next_id
        # Find an existing node through verified links wholly in the same leaf.
        # This preserves both geometry connectivity and the reviewed region graph.
        queue = [(0., start)]
        costs, parents = {start: 0.}, {}
        while queue:
            cost, c = heappop(queue)
            if cost != costs[c]:
                continue
            anchor = next((n for n in stations[f.id, c]
                           if nodes[n].get("regions") == [rid]
                           and not nodes[n].get("generated_for_approach")), None)
            if anchor is not None:
                if c == start:
                    return anchor, False
                chain = [c]
                while chain[-1] != start:
                    chain.append(parents[chain[-1]])
                chain.reverse()
                points = [f.xyz(p) for p in chain]
                points[-1] = nodes[anchor]["position"]
                if not line_checked(f, f.xyz(c), points[-1]):
                    continue
                while f"g{next_id:05}" in nodes:
                    next_id += 1
                ident = f"g{next_id:05}"
                next_id += 1
                nodes[ident] = {"position": points[0], "floor": f.id,
                    "cell": list(start), "clearance_m": float(f.clearance[start]),
                    "adjacent": [], "regions": [rid], "roles": [], "entities": [],
                    "generated_for_approach": True, "evidence_refs": [ref] if ref else []}
                radius = float(min(f.clearance[p] for p in chain))
                length = sum(dist(a, b) for a, b in zip(points, points[1:]))
                for a, b, path, route in ((ident, anchor, points, chain),
                                          (anchor, ident, points[::-1], chain[::-1])):
                    eid = f"{a}>{b}"
                    edges[eid] = {"from": a, "to": b, "path": path,
                        "cells": [list(p) for p in route], "length_m": length,
                        "clearance_m": radius, "width_estimate_m": 2*radius,
                        "status": "geometry_verified", "evidence": "verified floor links for object approach"}
                    nodes[a]["adjacent"].append(eid)
                stations[f.id, start].append(ident)
                regions[rid]["nodes"].append(ident)
                for group in data["semantic"].get("region_groups", {}).values():
                    if rid in group["leaf_regions"]:
                        group["nodes"] = sorted(set(group["nodes"]) | {ident})
                return ident, True
            for p, delta in f.neighbors(c):
                if cells.get((f.id, p)) != rid:
                    continue
                total = cost + delta
                if total < costs.get(p, float("inf")):
                    costs[p], parents[p] = total, c
                    heappush(queue, (total, p))
        return None, False

    def recover(obj, bounds, *, preferred_node=None):
        views = defaultdict(list)
        evidence_views=[]
        surfaces = defaultdict(list)
        for d in obj.get("detections", []):
            p = d.get("values", {}).get("center_xyz")
            if p is not None and d.get("frame") and len(p) == 3 and np.all(np.isfinite(p)):
                surfaces[d["frame"]].append(p)
        refs = dict.fromkeys([v["frame"] for v in obj.get("views", [])] +
                             [r for r in obj.get("evidence_refs", []) if ":" in r])
        owner_id = obj.get("region")
        owner = regions.get(owner_id, {})
        for ref in refs:
            try:
                pose = observer.pose(ref)
            except KeyError:
                continue
            evidence_views.append((ref,pose))
            f = pose_floor(list(floors.values()), pose)
            if (f is not None and (not owner or owner["floor"] == f.id)
                    and abs(f.xyz(f.index(pose))[1]-pose[1]) <= .22):
                views[f.id].append((ref, pose))

        # Candidate generation uses object proximity and navigable cells only.
        # Historical observation position affects evidence ordering, never
        # whether a safe candidate exists.
        candidates, fallback = [], []
        floor_ids = [owner["floor"]] if owner else sorted(views)
        for fid in floor_ids:
            f = floors[fid]
            pool = region_cells[fid]
            if not pool or f.links is None:
                continue
            xz = (np.asarray(pool) + f.origin + .5)*f.cell
            if f.offsets is not None:
                xz += f.offsets[tuple(np.asarray(pool).T)]
            gaps = np.linalg.norm(xz - np.clip(xz, *bounds), axis=1)
            for i in np.argsort(gaps):
                c = pool[i]
                rid = cells[fid,c]
                same_region = owner_id is None or rid == owner_id
                if gaps[i] > NEAR_M + 1e-8 and not same_region:
                    continue
                choices = stations.get((fid,c), [])
                node = min(choices) if choices else None
                point = nodes[node]["position"] if node else f.xyz(c)
                gap = approach_range(point,bounds)
                near = gap <= NEAR_M + 1e-8
                if not near and not same_region:
                    continue
                if node is not None:
                    attrs = nodes[node].get("navigation_attributes", {})
                    if not attrs.get("can_stop", True) or not attrs.get("can_traverse", True):
                        continue
                if crosses_binding_wall(f, point, obj["position"]):
                    continue
                # A direct proof is only a real observation of this object
                # from the same cell, not a shifted camera pose.
                registered = [(dist(p,point),ref,p) for ref,p in views[fid]
                              if f.index(p)==c and dist(p,point)<=min(.15,f.cell*1.5)]
                order = (not same_region, node is None and not registered,
                         node is None, gap, fid, c)
                row=(order,fid,c,node,point,registered,gap,same_region)
                if near:
                    candidates.append(row)
                elif same_region:
                    # Only retain a short ordered list of nearest safe backups.
                    fallback.append(row)
                    if len(fallback)>=32:
                        break
        candidates.sort(key=lambda row:row[0])
        fallback.sort(key=lambda row:(row[6],row[3] is None,row[1],row[2]))

        def landing(row, proof=None):
            _,fid,c,node,point,_,gap,_=row
            f=floors[fid]
            if proof is not None:
                ref,pose,method,evidence=proof
            else:
                ref,pose,method,evidence=None,None,"unverified",[]
            generated=False
            if node is None:
                node,generated=connect(f,c,cells[fid,c],ref)
            if node is None:
                return None
            audit["generated_nodes" if generated else "reused_existing_nodes"]+=1
            close=gap<=NEAR_M+1e-8
            quality=("near" if close else "fallback_visible") if proof else ("candidate_near" if close else "candidate_fallback")
            kind="near_landmark" if quality=="near" else "observe_landmark" if proof else "candidate_landmark"
            return approach_fact(nodes,obj["position"],node,kind,
                evidence_ref=ref,visibility_evidence_refs=evidence,visibility_method=method,
                approach_role="primary",approach_quality=quality,
                approach_range_m=round(approach_range(nodes[node]["position"],bounds),3),
                observation_offset_m=round(dist(pose,nodes[node]["position"]),3) if pose is not None else None,
                status="observation_supported_landing" if proof else "geometry_candidate_requires_visibility",
                same_region_no_wall=bool(row[7] and owner_id is not None))

        def verify(row, allow_ray=True):
            _,fid,c,node,point,registered,_,_=row
            f=floors[fid]
            for _,ref,p in sorted(registered):
                if line_checked(f,p,point):
                    return ref,p,"registered_observation",[ref]
            if not allow_ray:
                return None
            # Rank evidence by distance, but don't reject any because it was
            # captured farther than 0.95 m from the proposed landing.
            ordered=sorted(evidence_views,key=lambda v:(dist(v[1],point),v[0]))
            # Repeated images from the same pose should not exhaust the budget.
            selected=set()
            for ref,p in ordered:
                key=(tuple(round(float(x),2) for x in p),ref.split(":")[-1])
                if key in selected:
                    continue
                selected.add(key)
                for surface in surfaces.get(ref,[obj["position"]]):
                    if hasattr(observer,"multi_view_sightline"):
                        evidence=observer.multi_view_sightline(ref,point,surface)
                        if evidence:
                            method="rgbd_sightline" if len(evidence)==1 else "rgbd_multiview_sightline"
                            return ref,p,method,evidence
                    elif observer.depth_visible_at(ref,point,surface):
                        return ref,p,"rgbd_sightline",[ref]
                if len(selected)>=12:
                    break
            return None

        if preferred_node is not None:
            # For a shared landmark, never manufacture visibility, a new
            # station, or a pending arrival from the carrier's evidence.
            # Fall back to the normal independent search if this fails.
            for row in candidates:
                if row[3] == preferred_node and row[7]:
                    if proof := verify(row):
                        return landing(row, proof)
            return None

        # Try existing stations first, then real camera cells, then
        # other candidate sightlines. Never generate merely because the old
        # observation station was far away from a usable existing node.
        existing=[r for r in candidates if r[3] is not None]
        new=[r for r in candidates if r[3] is None]
        for row in existing[:64]:
            if (proof:=verify(row)) and (target:=landing(row,proof)):
                return target
        for row in new:
            if row[5] and (proof:=verify(row,False)):
                if (target:=landing(row,proof)):
                    return target
        for row in new[:max(0,64-len(existing))]:
            if (proof:=verify(row)) and (target:=landing(row,proof)):
                return target
        # When the original sensor data cannot prove visibility, preserve a
        # reachable same-room waypoint and explicitly request verification.
        # Prefer reusing a near station instead of multiplying graph nodes.
        pending=sorted((r for r in candidates if r[7]),
                       key=lambda r:(r[3] is None,r[6],r[1],r[2]))
        for row in pending:
            if (target:=landing(row)):
                return target
        # No safe near-cell in the object's region: use the nearest safe
        # connected backup, never pretend that the 1.1 m standard was met.
        for row in fallback:
            proof=verify(row)
            if (target:=landing(row,proof)):
                return target
        return None

    deduplicate_glass_regions(data)
    entities = data["semantic"]["entities"]
    unbound_points=[]
    for obj in entities.values():
        obj.pop("navigation_attachment", None)
        # Recompute the physical overlay from the frozen geometry, not from its
        # previous output. Never feed these alternatives into visual refinement.
        obj["targets"] = [t for t in obj.get("targets", []) if t.get("status") != PHYSICAL_STATUS]
    attachments = navigation_attachment_candidates(entities, regions)
    shared_links = {}
    # Refine carriers before their details, including a tray/vase which itself
    # shares a larger furniture landing. Preserve independent entities' order.
    for eid, obj in _attachment_order(entities, attachments):
        if object_trust(obj) == "rejected":
            continue
        if point_only(obj):
            bind_point(obj, nodes, floors, data.get("frames", {}))
            audit["point_approach_entities"]+=obj["approach_state"] == "point_approach"
            audit["point_observation_only"]+=obj["approach_state"] == "observation_only"
            audit["point_without_approach"]+=not obj["targets"]
            if not obj["targets"]:
                unbound_points.append(eid)
            continue
        if obj.get("position") is None:
            continue
        bounds = footprint(obj)
        owner = regions.get(obj.get("region"), {})
        others, near, far = [], [], []
        for t in obj.get("targets", []):
            if t["kind"]=="candidate_landmark" or t.get("approach_quality") in {"candidate_near","candidate_fallback"}:
                continue  # re-evaluate geometry-only proposals on every rebuild
            if t["kind"] not in {"near_landmark", "observe_landmark"}:
                others.append(t)
                continue
            if t["node"] not in nodes:
                continue
            station = nodes[t["node"]]
            attrs = station.get("navigation_attributes", {})
            if not attrs.get("can_stop", True) or not attrs.get("can_traverse", True):
                continue
            f = floors[station["floor"]]
            cell = f.index(station["position"])
            if not f.contains(cell) or blocked[f.id][cell]:
                continue
            if crosses_binding_wall(f, station["position"], obj["position"]):
                continue
            gap = approach_range(station["position"], bounds)
            t["approach_range_m"] = round(gap, 3)
            same_floor = not owner or owner["floor"] == f.id
            t["approach_quality"] = "near" if same_floor and gap <= NEAR_M + 1e-8 else "observation_only"
            t["kind"] = "near_landmark" if t["approach_quality"] == "near" else "observe_landmark"
            (near if t["approach_quality"] == "near" else far).append(t)
        # Retain the original observed landing. Additional camera stations
        # must qualify for the same physical approach as an unobserved node.
        # In particular, seeing over furniture cannot create a new approach.
        if len(near) > 1:
            seed = min(near, key=lambda t: (_center_range(nodes, obj["position"], t), t["node"]))
            station = nodes[seed["node"]]
            floor = floors[station["floor"]]
            rooms = station.get("regions", [])
            rid = obj["region"] if owner else rooms[0] if len(rooms) == 1 else None
            additional = {t["node"]: nodes[t["node"]] for t in near if t is not seed}
            valid = {t["node"] for t in physical_landings(
                dict(obj, targets=[]), additional, floor, rid, reachable[floor.id], near_m=NEAR_M)}
            near = [t for t in near if t is seed or t["node"] in valid]
        trusted = object_trust(obj) in {"verified", "reliable"}
        audit["localized_entities"] += 1
        audit["trusted_entities"] += trusted
        audit["near_before"] += bool(near)
        audit["trusted_near_before"] += trusted and bool(near)
        recovered = None
        shared = None
        if eid in attachments:
            relation = attachments[eid]
            carrier = entities[relation["parent_entity"]]
            station = carrier.get("anchor")
            attrs = nodes.get(station, {}).get("navigation_attributes", {})
            if (station in nodes and obj["region"] in nodes[station].get("regions", [])
                    and nodes[station].get("floor") == regions[obj["region"]]["floor"]
                    and attrs.get("can_stop", True) and attrs.get("can_traverse", True)
                    and any(t.get("node") == station and verified_near_target(t) for t in carrier.get("targets", []))):
                shared = next((t for t in near if t.get("node") == station and verified_near_target(t)), None)
                if shared is None:
                    shared = recover(obj, bounds, preferred_node=station)
                    if shared:
                        near = [t for t in near if t.get("node") != station] + [shared]
                if shared:
                    link = {**relation, "node": station, "parent_category": carrier["category"],
                            "detail_category": obj["category"], "evidence_ref": shared["evidence_ref"]}
                    obj["navigation_attachment"] = link
                    shared_links[eid] = link
        if trusted and not near:
            recovered = recover(obj,bounds)
            if recovered is not None and recovered["approach_quality"]=="near":
                near.append(recovered)
        if near:
            obj.pop("approach_refinement_reason", None)
            near.sort(key=lambda t: (t is not shared if shared is not None else False,
                                     t["approach_range_m"], t["node"]))
            for i, t in enumerate(near):
                t["approach_role"] = "primary" if i == 0 else "alternative"
            obj["targets"] = near + others
            obj["anchor"] = near[0]["node"]
            audit["near_after"] += 1
            audit["trusted_near_after"] += trusted
            obj["approach_state"] = "near"
        elif recovered is not None:
            alternatives=[recovered]+[t for t in far if t["node"] != recovered["node"]]
            for t in alternatives[1:]:
                t["approach_role"]="alternative"
            obj["targets"]=alternatives+others
            obj["anchor"]=recovered["node"]
            obj["approach_state"]=recovered["approach_quality"]
            obj["approach_refinement_reason"]="visibility_requires_observation" if recovered["kind"]=="candidate_landmark" else "nearest_safe_visible_fallback"
            audit[obj["approach_state"]]+=1
            if recovered["kind"]=="candidate_landmark":
                revisits[recovered["node"]].append({"entity":eid,"category":obj["category"],
                    "position":obj["position"],"approach_range_m":recovered["approach_range_m"]})
        else:
            far.sort(key=lambda t: (t["approach_range_m"], t["node"]))
            for i, t in enumerate(far):
                t["approach_role"] = "primary" if i == 0 else "alternative"
            obj["targets"] = far + others
            obj["anchor"] = far[0]["node"] if far else (others[0]["node"] if others else None)
            obj["approach_state"] = "observation_only" if far else "no_visible_landing"
            obj["approach_refinement_reason"] = "no_supported_near_landing" if trusted else "unconfirmed_entity_no_new_node"
            audit[obj["approach_state"]] += 1
    # Complete physical approaches before the route graph picks its anchors.
    for eid, obj, extra in physical_candidates(entities, nodes, regions, floors, reachable, near_m=NEAR_M):
        if obj["approach_state"] != "near":
            audit[obj["approach_state"]] -= 1
            audit["near_after"] += 1
            audit["trusted_near_after"] += 1
            obj["approach_state"] = "near"
            obj.pop("approach_refinement_reason", None)
            audit["physical_new_primary"] += 1
        obj.setdefault("targets", []).extend(extra)
        align_primary(obj, nodes)
        audit["physical_entities"] += 1
        audit["physical_added"] += len(extra)
    for n, rows in revisits.items():
        revisits[n] = [row for row in rows if entities[row["entity"]]["approach_state"] != "near"]
    data["approach_revisit_requests"]=[{"node":n,"position":nodes[n]["position"],
        "region":nodes[n]["regions"][0],"entities":rows,"reason":"verify_object_visibility"}
        for n,rows in sorted(revisits.items()) if rows]
    data["source"]["object_approach_protocol"] = PROTOCOL
    data.setdefault("semantic_observation_audit", {})["navigation_attachments"] = {
        "protocol": ATTACHMENT_PROTOCOL, "containment": ATTACHMENT_CONTAINMENT,
        "eligible_detail_categories": len(DETAIL_CARRIERS), "eligible_carrier_categories": len(CARRIER_CATEGORIES),
        "support_fraction": ATTACHMENT_SUPPORT, "support_gap_m": ATTACHMENT_SUPPORT_GAP_CELLS * GRAPH_VOXEL_M,
        "candidate_count": len(attachments), "shared_count": len(shared_links),
        "retained_independent_count": len(attachments)-len(shared_links),
        "links": shared_links}
    data.setdefault("semantic_observation_audit", {})["approach_refinement"] = {
        "near_threshold_m": NEAR_M, **{k: audit[k] for k in (
            "localized_entities", "trusted_entities", "near_before", "near_after",
            "trusted_near_before", "trusted_near_after",
            "generated_nodes", "reused_existing_nodes", "observation_only", "no_visible_landing",
            "candidate_near", "candidate_fallback", "fallback_visible")},
        "trusted_with_approach":audit["trusted_near_after"]+audit["candidate_near"]+audit["candidate_fallback"]+audit["fallback_visible"],
        "trusted_within_preferred_radius":audit["trusted_near_after"]+audit["candidate_near"],
        "trusted_verified_visibility":audit["trusted_near_after"]-audit["physical_new_primary"]+audit["fallback_visible"],
        "trusted_pending_visibility":audit["candidate_near"]+audit["candidate_fallback"],
        "trusted_without_safe_candidate":audit["trusted_entities"]-audit["trusted_near_after"]-audit["candidate_near"]-audit["candidate_fallback"]-audit["fallback_visible"],
        "point_approach_entities":audit["point_approach_entities"],
        "point_observation_only":audit["point_observation_only"],
        "point_without_approach":audit["point_without_approach"],
        "point_without_approach_ids":unbound_points,
        "point_preferred_center_radius_m":POINT_PREFERRED_M,
        "physical_entities": audit["physical_entities"],
        "physical_added": audit["physical_added"],
        "physical_new_primary": audit["physical_new_primary"],
        "revisit_stations":len(data["approach_revisit_requests"])}
    return data

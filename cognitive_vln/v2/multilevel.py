"""Sensor-only multi-level exploration, independent of benchmark geometry.

Height bands are geometric storage, not storeys. A remote stair candidate is a
sequence of positively supported native steps, never a hole in a depth image.
An actual connected path, or positive blocking evidence, resolves a candidate.
"""
from collections import defaultdict
from math import cos, sin, pi, dist

import numpy as np
from scipy.ndimage import binary_erosion, label
from scipy.spatial import cKDTree

from ..io import digest
from .elevation import HEIGHT_QUANTUM_M

STEP_DISTANCE = .25
MIN_FLIGHT_RISE = .25
MIN_STOREY_SEPARATION = 1.5
DIRECTIONS = tuple(np.array([cos(a*pi/6), 0., sin(a*pi/6)]) for a in range(12))
PASSAGE = "elevation_passage"


def elevation_forbidden(fusion, floors, source_id):
    """Same positive hazard/collision/dropout veto as the live motion guard."""
    rows = {row["id"]:row for row in fusion.floors}
    layers = {f.id: f for f in floors}

    def forbidden(point):
        from .geometry import LAYER_HEIGHT_M
        level = int(np.floor(point[1]/LAYER_HEIGHT_M+.5))
        xz = fusion.elevation.key(point)
        for ident in {level,source_id}:
            row=rows.get(ident)
            if row is not None and xz not in row["walk"] and (
                    xz in row["collision"] or fusion.hazards.blocks_cell(ident,xz)):
                return True
        f = layers.get(level)
        return f is not None and f.contains(f.index(point), f.support_boundary)
    return forbidden


def connected_point(floors, point):
    return any(f.contains(f.index(point)) and
               abs(f.xyz(f.index(point))[1]-point[1]) <= .075+1e-8 for f in floors)


class ConnectedTreads:
    """Match an already traversed flight across its observed tread width.

    The same staircase may have several parallel native action paths. A walked
    centre can certify an adjacent tread only through positive same-height,
    unobstructed support, never through a wall or across a void.
    """
    def __init__(self, fusion, floors):
        self.fusion, self.floors = fusion, floors
        self.points = np.array([f.xyz(tuple(c)) for f in floors for c in np.argwhere(f.walk)])
        self.scale = np.array([1., 5., 1.])
        self.tree = cKDTree(self.points*self.scale) if len(self.points) else None
        self.cache = {}

    def contains(self, p, forbidden):
        if connected_point(self.floors,p):
            return True
        if self.tree is None:
            return False
        p = np.asarray(p)
        key = (forbidden,tuple(np.round(p,3)))
        if key in self.cache:
            return self.cache[key]
        result = False
        for i in self.tree.query_ball_point(p*self.scale,.85):
            q = self.points[i]
            if abs(q[1]-p[1]) > .085:
                continue
            # A direct lateral link across measured tread support, at the
            # same elevation, and not through explicit blocked regions.
            if all(not forbidden(r) and any(abs(y-r[1])<=.075+1e-8
                    for y in self.fusion.elevation.supports(r,r[1]))
                    for r in np.linspace(p,q,max(2,int(np.ceil(dist(p,q)/(.5*self.fusion.cell)))+1))):
                result = True
                break
        self.cache[key] = result
        return result

    def covers(self, path, forbidden):
        return all(self.contains(p,forbidden) for p in path)


def passage_resolved(fusion, treads, row, forbidden):
    path = row["elevation_path"]
    if treads.covers(path,forbidden):
        return True
    # Newly measured hazards or positive obstacle returns may close an entrance.
    # A lack of more returns or a failed survey alone cannot close it.
    return any(forbidden(p) or fusion.elevation.obstructed(p, p[1], tolerance=.10)
               for p in path[1:])


def _row(fusion, f, path):
    a, b, end = path[0], path[1], path[-1]
    xz = fusion.elevation.key(a)
    sign = 1 if end[1] > a[1] else -1
    # Local signature: remote map growth must not reset failed attempts.
    # Incorporate actual nearby XYZ returns and connected tread progress.
    keys = {fusion.elevation.key(p) for p in path}
    nearby = {(x+dx, z+dz) for x,z in keys for dx in range(-2,3) for dz in range(-2,3)}
    local = [(list(map(int,k)), sorted(map(int,fusion.elevation.columns.get(k, ())))) for k in sorted(nearby)]
    walks = [(row["id"],sorted([list(map(int,k)) for k in nearby & row["walk"]]))
             for row in sorted(fusion.floors,key=lambda r:r["id"])
             if min(p[1] for p in path)-.5<=row["y"]<=max(p[1] for p in path)+.5]
    return {"classification": PASSAGE, "floor_id": f.id,
            "frontier_position": list(b), "approach_position": list(a),
            "approach_positions": [list(a)], "boundary_xz_cells": [list(map(int,xz))],
            "boundary_cells": 1, "approach_distance_m": STEP_DISTANCE,
            "expected_gain_cells": len(keys), "elevation_path": [list(p) for p in path],
            "elevation_direction": "up" if sign > 0 else "down",
            "observed_height_change_m": round(abs(end[1]-a[1]),3),
            "local_evidence_signature": digest([local,walks,[[round(float(x),3) for x in p] for p in path]])}


def same_passage(a, b):
    if a["floor_id"] != b["floor_id"] or a["elevation_direction"] != b["elevation_direction"]:
        return False
    da = np.subtract(a["frontier_position"], a["approach_position"])[[0,2]]
    db = np.subtract(b["frontier_position"], b["approach_position"])[[0,2]]
    return (dist(a["approach_position"], b["approach_position"]) <= .42 and
            np.dot(da, db) > .5*np.linalg.norm(da)*np.linalg.norm(db))


def elevation_passages(fusion, floors, previous=()):
    """Discover remote supported flights and retain unresolved prior observations.

    A single supported unconnected tread is an inspection target; a two-step
    monotone rise/fall is stronger evidence for a possible additional level. The programme routes only to the known approach; each native step
    must independently pass the existing live guard.
    """
    if fusion is None:
        return []
    evidence = fusion.elevation
    rows = []
    forbidden = {f.id: elevation_forbidden(fusion, floors, f.id) for f in floors}
    by_id = {f.id:f for f in floors}
    treads = ConnectedTreads(fusion,floors)
    # Index positive returns by height once, then prefilter candidate endpoints
    # by cell membership before invoking the expensive swept-footprint test.
    index = defaultdict(set)
    for key,heights in evidence.columns.items():
        for h in heights:
            index[int(h)].add(key)
    cache = {}
    endpoint_support_cache={}
    def endpoint_can_change(key, y, sign):
        # A stair action must terminate on a locally supported measured
        # surface. Reject unsupported wall/furniture-side returns before
        # running the expensive swept-body test. Keep coarse grids on the
        # full original path to allow starting-footprint overlap.
        if fusion.cell>.15:
            return True
        ck=(tuple(key),float(y),sign)
        if ck not in endpoint_support_cache:
            x,z=(np.asarray(key)+.5)*fusion.cell
            endpoint_support_cache[ck]=any(
                sign*(h*HEIGHT_QUANTUM_M-y)>=.074-1e-8 and
                any(abs(v-h*HEIGHT_QUANTUM_M)<1e-8 for v in
                    evidence.supports((x,h*HEIGHT_QUANTUM_M,z),h*HEIGHT_QUANTUM_M))
                for h in evidence.columns.get(tuple(key),()))
        return endpoint_support_cache[ck]

    def possible_cells(y, low, high):
        key=(y,low,high)
        if key not in cache:
            cache[key]=set().union(*(index.get(h,()) for h in range(y+low,y+high+1)))
        return cache[key]

    for f in floors:
        if not f.nav.any():
            continue
        veto = forbidden[f.id]
        points=np.asarray([f.xyz(tuple(cell)) for cell in np.argwhere(f.nav)])
        heights=np.rint(points[:,1]/HEIGHT_QUANTUM_M).astype(int)
        for h in np.unique(heights):
            origins=points[heights==h]
            for sign in (1,-1):
                low, high = (3,15) if sign>0 else (-15,-3)
                first_cells=possible_cells(int(h),low,high)
                low, high = (10,30) if sign>0 else (-30,-10)
                second_cells=possible_cells(int(h),low,high)
                if not first_cells:
                    continue
                for direction in DIRECTIONS:
                    targets=origins+STEP_DISTANCE*direction
                    ends=targets+STEP_DISTANCE*direction
                    first_keys=np.floor(targets[:,[0,2]]/fusion.cell).astype(int)
                    end_keys=np.floor(ends[:,[0,2]]/fusion.cell).astype(int)
                    for a,b,k,k2 in zip(origins,targets,first_keys,end_keys):
                        if tuple(k) not in first_cells or not endpoint_can_change(k,a[1],sign):
                            continue
                        first=evidence.step(a,b,veto)
                        if first is None or sign*(first[-1][1]-a[1]) < .074:
                            continue
                        mid=first[-1]
                        path=[a.tolist(),mid.tolist()]
                        if tuple(k2) in second_cells:
                            second=evidence.step(mid,mid+STEP_DISTANCE*direction,veto)
                            if (second is not None and sign*(second[-1][1]-mid[1])>=.074 and
                                    sign*(second[-1][1]-a[1])>=MIN_FLIGHT_RISE-1e-8):
                                path.append(second[-1].tolist())
                        if treads.covers(path,veto):
                            continue
                        # An isolated tread is an unresolved route inspection,
                        # but is not evidence for a separate architectural floor.
                        rows.append(_row(fusion,f,path))
    # Collapse nearby approaches in the same direction (not opposite sides or
    # different floors); prefer larger measured change and stable coordinates.
    selected = []
    for row in sorted(rows,key=lambda r:(-r["observed_height_change_m"],r["floor_id"],
                                          r["approach_position"],r["frontier_position"])):
        if not any(same_passage(row,other) for other in selected):
            selected.append(row)
    for old in previous:
        if old.get("classification") != PASSAGE or not old.get("elevation_path"):
            continue
        if passage_resolved(fusion,treads,old,
                            forbidden.get(old["floor_id"]) or elevation_forbidden(fusion,floors,old["floor_id"])):
            continue
        if any(same_passage(old,row) for row in selected):
            continue
        # Preserve failed/lost approaches as unresolved even if a changing
        # raster temporarily hides the original entrance.
        f = by_id.get(old["floor_id"])
        if f is not None:
            row = _row(fusion,f,old["elevation_path"])
        else:
            row = {k:old[k] for k in ("classification","floor_id","frontier_position","approach_position",
                    "approach_positions","boundary_xz_cells","boundary_cells","approach_distance_m",
                    "expected_gain_cells","elevation_path","elevation_direction","observed_height_change_m",
                    "local_evidence_signature")}
        selected.append(row)
    return selected


def multilevel_audit(floors, layer_audits, passages):
    """Report floor-like plateaus separately from the .48m geometry layers."""
    plateaus = []
    for f in floors:
        if not f.nav.any():
            continue
        # A wide, approximately horizontal, connected patch; a thin stair
        # tread or one walked cell is not a storey. Require actual foot visits.
        h = f.heights if f.heights is not None else np.full(f.nav.shape,f.y)
        for y in np.unique(np.round(h[f.nav]/.10)*.10):
            mask = f.nav & (abs(h-y)<=.10)
            groups, count = label(mask)
            for i in range(1,count+1):
                patch = groups==i
                if (patch.sum()*f.cell**2 < 1.-1e-8 or not (patch&f.walk).any()
                        or not binary_erosion(patch,iterations=max(1,int(np.ceil(.30/f.cell)))).any()):
                    continue
                plateaus.append((float(np.median(h[patch])), float(patch.sum()*f.cell**2), f.id))
    # Merge neighboring elevations; choose larger plateaus as representatives.
    levels = []
    for y,area,fid in sorted(plateaus,key=lambda p:(-p[1],p[0])):
        nearest = min(levels,key=lambda r:abs(r["height_m"]-y),default=None)
        if nearest is not None and abs(nearest["height_m"]-y)<MIN_STOREY_SEPARATION:
            continue
        levels.append({"height_m":round(y,3),"representative_plateau_m2":round(area,2),
                       "representative_height_layer":fid,"height_layer_ids":[]})
    levels.sort(key=lambda r:r["height_m"])
    bands = []
    for f,a in zip(floors,layer_audits):
        pending = sum(r["floor_id"]==f.id for r in passages)
        row = {"height_layer_id":f.id,"height_m":f.y,"connected_cells":a["active_cells"],
               "remaining_planar_frontiers":a["actionable_frontier_groups"],
               "remaining_elevation_passages":pending,"unattached_visited_cells":a["unattached_visited_cells"],
               "other_unconfirmed_boundary_cells":a["other_unconfirmed_boundary_cells"],
               "status":"not_connected" if not a["active_cells"] else
                        "unresolved" if pending or a["actionable_frontier_groups"] or a["unattached_visited_cells"]
                        else "observed_frontiers_resolved"}
        bands.append(row)
        if levels and a["active_cells"]:
            min(levels,key=lambda r:abs(r["height_m"]-f.y))["height_layer_ids"].append(f.id)
    for i,r in enumerate(levels,1):
        own = [b for b in bands if b["height_layer_id"] in r["height_layer_ids"]]
        r.update({"observed_level_id":i,
                  "connected_area_m2":round(sum(b["connected_cells"] for b in own)*floors[0].cell**2,2),
                  "remaining_planar_frontiers":sum(b["remaining_planar_frontiers"] for b in own),
                  "remaining_elevation_passages":sum(b["remaining_elevation_passages"] for b in own),
                  "status":"observed_frontiers_resolved" if all(b["status"]=="observed_frontiers_resolved" for b in own)
                           else "unresolved"})
    status = ("multiple_connected_floor_like_levels" if len(levels)>1 else
              "additional_level_possible" if any(len(r["elevation_path"])>=3 and r.get("observed_height_change_m",0)>=.30 for r in passages) else "no_additional_level_confirmed")
    return {"level_detection_status":status,"connected_floor_like_levels":levels,
            "estimated_connected_storeys":len(levels) if levels else None,
            "remaining_elevation_passages":len(passages),
            "remaining_local_step_inspections":sum(r.get("observed_height_change_m",0)<.30 or
                    len(r.get("elevation_path",[]))<3 for r in passages),
            "remaining_substantial_elevation_passages":sum(r.get("observed_height_change_m",0)>=.30 and
                    len(r.get("elevation_path",[]))>=3 for r in passages),
            "elevation_passage_digest":digest(sorted((r["floor_id"],r["elevation_direction"],
                tuple(round(float(x),3) for x in r["approach_position"]),
                tuple(round(float(x),3) for x in r["elevation_path"][-1])) for r in passages)),
            "height_layer_coverage":bands,
            "all_connected_levels_observed_frontiers_resolved":
                bool(any(b["connected_cells"] for b in bands) and not passages and
                     not any(b["remaining_planar_frontiers"] or b["unattached_visited_cells"] for b in bands)),
            "scope":"observed_sensor_evidence_only; unseen_storeys_are_not_excluded"}


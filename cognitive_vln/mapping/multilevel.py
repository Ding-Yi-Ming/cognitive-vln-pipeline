"""Sensor-only multi-level exploration, independent of benchmark geometry.

Height bands are geometric storage, not storeys. A remote stair candidate is a
sequence of positively supported native steps, never a hole in a depth image.
An actual connected path, or positive blocking evidence, resolves a candidate.
"""
from collections import defaultdict
from math import cos, sin, pi, dist, ceil

import numpy as np
from scipy.ndimage import binary_erosion, label
from scipy.spatial import cKDTree

from ..io import digest
from .passage_changes import PassageChanges
from .elevation import HEIGHT_QUANTUM_M, GROUND_TOLERANCE_M, GROUND_RETURN_TOLERANCE_M

STEP_DISTANCE = .25
MIN_FLIGHT_RISE = .25
MIN_LANDING_RUN_M = 2 * STEP_DISTANCE
MIN_STOREY_SEPARATION = 2.0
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


def connected_point(floors, point, tolerance=GROUND_TOLERANCE_M):
    return any(f.contains(f.index(point)) and
               abs(f.support_xyz(f.index(point))[1]-point[1]) <= tolerance+1e-8 for f in floors)


class ConnectedTreads:
    """Match an already traversed flight across its observed tread width.

    The same staircase may have several parallel native action paths. A walked
    centre can certify an adjacent tread only through positive same-height,
    unobstructed support, never through a wall or across a void.
    """
    def __init__(self, fusion, floors):
        self.fusion, self.floors = fusion, floors
        self.points = np.array([f.support_xyz(tuple(c)) for f in floors for c in np.argwhere(f.walk)])
        self.scale = np.array([1., 5., 1.])
        self.tree = cKDTree(self.points*self.scale) if len(self.points) else None
        self.cache = {}

    def contains(self, p, forbidden, tolerance=GROUND_TOLERANCE_M):
        if connected_point(self.floors,p,tolerance):
            return True
        if self.tree is None:
            return False
        p = np.asarray(p)
        key = (forbidden,tuple(p),tolerance)
        if key in self.cache:
            return self.cache[key]
        result = False
        for i in self.tree.query_ball_point(p*self.scale,.85):
            q = self.points[i]
            if abs(q[1]-p[1]) > max(.085,tolerance):
                continue
            # A direct lateral link across measured tread support, at the
            # same elevation, and not through explicit blocked regions.
            if all(not forbidden(r) and any(abs(y-r[1])<=tolerance+1e-8
                    for y in self.fusion.elevation.supports(r,r[1]))
                    for r in np.linspace(p,q,max(2,int(np.ceil(dist(p,q)/(.5*self.fusion.cell)))+1))):
                result = True
                break
        self.cache[key] = result
        return result

    def covers(self, path, forbidden):
        tolerance=(GROUND_RETURN_TOLERANCE_M if len(path)==2 and
                   abs(path[-1][1]-path[0][1])<=GROUND_RETURN_TOLERANCE_M+1e-8
                   else GROUND_TOLERANCE_M)
        return all(self.contains(p,forbidden,tolerance) for p in path)


def connected_local_step(floors, path):
    """An isolated small height hypothesis inside known connected ground.

    The fusion already labels returns within 10.5 cm of the foot as ground.
    Do not use a stricter 7.5 cm hypothesis test to invent another entrance on
    that same connected surface. This is only an exploration veto, never a
    movement permission, and never applies to a multi-tread flight or a
    destination outside the observed connected navigation patch.
    """
    if len(path) != 2:
        return False
    a, b = path
    if abs(b[1]-a[1]) > GROUND_RETURN_TOLERANCE_M+1e-8:
        return False
    for f in floors:
        if f.contains(f.index(a)) and all(f.contains(f.index(p)) and
               abs(f.support_xyz(f.index(p))[1]-p[1])<=GROUND_RETURN_TOLERANCE_M+1e-8
               for p in np.linspace(a,b,5)):
            return True
    return False


def landing_run_m(evidence):
    return max(MIN_LANDING_RUN_M, 2 * evidence.radius)


def supported_landing(evidence, a, b, forbidden):
    """Require measured continuation beyond an isolated step.

    This is a remote exploration admission test, not motion permission.
    Sample the same-height support strip for two native step lengths (or
    one body diameter), including both sides and the final body footprint.
    Missing returns do not prove a wall and cannot certify a landing.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    direction = b-a
    direction[1] = 0.
    length = np.linalg.norm(direction)
    if length < 1e-8:
        return False
    direction /= length
    lateral = np.array([-direction[2], 0., direction[0]])
    run = landing_run_m(evidence)
    spacing = evidence.cell * .5

    def supported(point):
        q = np.array(point, dtype=float)
        levels = evidence.supports(q, b[1])
        for y in levels:
            if abs(y-b[1]) <= GROUND_TOLERANCE_M+1e-8:
                q[1] = y
                if not forbidden(q):
                    return True
        return False

    for s in np.linspace(0., run, max(2, ceil(run/spacing)+1)):
        center = b+s*direction
        for offset in (-evidence.radius, 0., evidence.radius):
            if not supported(center+offset*lateral):
                return False
    end = b+run*direction
    return all(supported(end+evidence.radius*(cos(angle)*direction+sin(angle)*lateral))
               for angle in np.linspace(0.,2*pi,8,endpoint=False))


def passage_resolved(fusion, treads, row, forbidden):
    path = row["elevation_path"]
    # An isolated hypothesis saved before calibration may have used the
    # navigation pose as its first elevation. Recheck on the observed plane.
    if len(path) == 2:
        for f in treads.floors:
            cell = f.index(path[0])
            if (f.id == row["floor_id"] and f.contains(cell) and
                    fusion.elevation.key(path[0]) in f.support_heights and
                    connected_local_step([f], [f.support_xyz(cell), path[1]])):
                return True
    if connected_local_step(treads.floors,path) or treads.covers(path,forbidden):
        return True
    # Newly measured hazards or positive obstacle returns may close an entrance.
    # A lack of more returns or a failed survey alone cannot close it.
    return any(forbidden(p) or fusion.elevation.obstructed(p, p[1], tolerance=.10)
               for p in path[1:])


def _row(fusion, f, path):
    a, b, end = path[0], path[1], path[-1]
    xz = fusion.elevation.key(a)
    sign = 1 if end[1] > a[1] else -1
    # Use the actual supported transition, not every nearby raw return.
    # Quantize to the existing evidence resolution, so small differences in
    # measured robot centres/ground medians do not reset failed inspections.
    # A new tread/landing, changed cell, or changed measured rise still reopens.
    keys = {fusion.elevation.key(p) for p in path}
    signature = [(tuple(map(int,fusion.elevation.key(p))), int(round(p[1]/HEIGHT_QUANTUM_M))) for p in path]
    state = [(f.contains(f.index(p)),f.contains(f.index(p),f.free),f.contains(f.index(p),f.walk),
              f.contains(f.index(p),f.support_boundary)) for p in path]
    signature = [signature,state]
    approach = f.xyz(f.index(a)) if xz in f.support_heights else list(a)
    return {"classification": PASSAGE, "floor_id": f.id,
            "frontier_position": list(b), "approach_position": approach,
            "approach_positions": [approach], "boundary_xz_cells": [list(map(int,xz))],
            "boundary_cells": 1, "approach_distance_m": STEP_DISTANCE,
            "expected_gain_cells": len(keys), "elevation_path": [list(p) for p in path],
            "elevation_direction": "up" if sign > 0 else "down",
            "observed_height_change_m": round(abs(end[1]-a[1]),3),
            "elevation_evidence_kind": "multi_tread" if len(path)>=3 else "isolated_local_step",
            "local_evidence_signature": digest(signature)}


def same_passage(a, b):
    if a["floor_id"] != b["floor_id"] or a["elevation_direction"] != b["elevation_direction"]:
        return False
    da = np.subtract(a["frontier_position"], a["approach_position"])[[0,2]]
    db = np.subtract(b["frontier_position"], b["approach_position"])[[0,2]]
    return (dist(a["approach_position"], b["approach_position"]) <= .42 and
            np.dot(da, db) > .5*np.linalg.norm(da)*np.linalg.norm(db))


class ElevationPassageIndex:
    """Incremental local passage candidates (FUEL active-area update).

    Fixed world-coordinate tiles index candidate *origins*. Each cached
    tile result depends on the observed height columns, connected/nav and
    walked centres, and safety vetoes in an inflated neighborhood. The
    dependency radius covers two native steps or the isolated-step landing
    continuation, swept footprint, lateral ConnectedTreads search and the
    support query's adjacent columns.
    A changed tile invalidates all intersecting candidate neighborhoods;
    unchanged and empty results are retained. Global dedup and previous
    unresolved observations are still evaluated after the local update.
    No file hashes, no assumed pose/step budget and no stale graph decisions.
    """
    def __init__(self, fusion):
        self.tile_cells=max(1,ceil(1./fusion.cell))
        # Cover third tread and landing after the second step as well as the
        # original ConnectedTreads lateral search. Keep the previous
        # conservative dependency bound where it is already larger.
        reach=max(max(2*STEP_DISTANCE,STEP_DISTANCE+landing_run_m(fusion.elevation))+.85,
                  3*STEP_DISTANCE,2*STEP_DISTANCE+landing_run_m(fusion.elevation))+fusion.elevation.radius+2*fusion.cell
        self.halo=ceil(reach/(self.tile_cells*fusion.cell))
        self.snapshot={}
        self.changes=PassageChanges(self.tile_cells)
        self.candidates={}
        self.last_stats={}
        self.last_changed_tiles=()
        self.resolved={}
        from .elevation import SweptStepCache
        self.step_cache=SweptStepCache()

    def tile(self, key):
        return tuple(int(v)//self.tile_cells for v in key)

    def update(self, fusion, floors):
        # Raw height updates come directly from fusion. Connected raster
        # changes must also be checked: a new bridge can activate distant cells.
        raw, columns_examined=self.changes.update_columns(fusion.elevation)
        veto=self.changes.update_vetoes(fusion)
        raster, raster_tiles=self.changes.update_rasters(floors)
        dirty=raw|veto|raster
        todo=self._invalidate(fusion,self.changes.origins,dirty)
        self.last_changed_tiles=tuple(sorted(dirty))
        self.last_stats.update(changed_height_tiles=len(raw),
            changed_veto_tiles=len(veto),changed_connected_tiles=len(raster),
            height_columns_examined=columns_examined,connected_tiles_compared=raster_tiles)
        return todo

    def update_full(self, fusion, floors):
        # Independent cold reference: reconstruct the original per-cell snapshot.
        # Only facts read by the detector; changes to raw ray/hit counts
        # which leave these facts identical need not rerun a swept test.
        tiles=defaultdict(dict)
        origins=defaultdict(list)
        def put(key, kind, value):
            tiles[self.tile(key)][kind,tuple(key)]=value
        for key,heights in fusion.elevation.columns.items():
            if heights:
                put(key,("returns",),frozenset(heights))
        for row in fusion.floors:
            ident=row["id"]
            for key in (row["collision"] | fusion.hazards.keys(ident)) - row["walk"]:
                put(key,("veto",ident),True)
        for f in floors:
            for cell in np.argwhere(f.free|f.nav|f.walk):
                idx=tuple(cell); key=tuple(cell+f.origin)
                point=tuple(f.support_xyz(idx))
                put(key,("nav",f.id),(bool(f.free[idx]),bool(f.nav[idx]),bool(f.walk[idx]),point,tuple(f.xyz(idx))))
                if f.nav[idx]:
                    origins[f.id,self.tile(key)].append(point)
            for cell in np.argwhere(f.support_boundary):
                put(tuple(cell+f.origin),("support_boundary",f.id),True)
        dirty={t for t in self.snapshot.keys()|tiles.keys()
               if self.snapshot.get(t)!=tiles.get(t)}
        self.snapshot=dict(tiles)
        return self._invalidate(fusion,origins,dirty)

    def _invalidate(self,fusion,origins,dirty):
        # Range of all geometry read by a candidate, not the camera position.
        affected={(x+dx,z+dz) for x,z in dirty
                  for dx in range(-self.halo,self.halo+1)
                  for dz in range(-self.halo,self.halo+1)}
        self.resolved={k:v for k,v in self.resolved.items()
                       if self.tile(fusion.elevation.key(k[1][0])) not in affected}
        self.candidates={key:rows for key,rows in self.candidates.items()
                         if key in origins and key[1] not in affected}
        todo={key:p for key,p in origins.items() if key not in self.candidates}
        self.last_stats={"changed_tiles":len(dirty),"affected_tiles":len(affected),"origin_tiles":len(origins),
                         "searched_tiles":len(todo),"reused_tiles":len(origins)-len(todo),
                         "searched_origins":sum(map(len,todo.values())),
                         "reused_origins":sum(len(p) for k,p in origins.items() if k not in todo)}
        return todo


def elevation_passages(fusion, floors, previous=(), *, incremental=True, entrances=None):
    """Discover remote supported flights and retain unresolved prior observations.

    Require two supported monotone transitions for a flight hypothesis.
    A single transition is a local-step inspection only if the measured
    destination has a continuous, unobstructed landing. The programme routes
    only to the known approach; each native step still passes the live guard.
    Unadmitted remote hypotheses do not modify occupancy or the native guard.
    """
    from .stair_reports import near_entrance
    if fusion is None or (entrances is not None and not entrances):
        return []
    scope = None if entrances is None else tuple(sorted(
        (m["direction"], tuple(m["position"])) for m in entrances))
    evidence = fusion.elevation
    if incremental:
        tracker=getattr(fusion,"_passage_index",None)
        if tracker is None or getattr(tracker,"scope",None) != scope:
            tracker=fusion._passage_index=ElevationPassageIndex(fusion)
            tracker.scope=scope
        todo=tracker.update(fusion,floors)
    else:
        tracker=ElevationPassageIndex(fusion)
        todo=tracker.update_full(fusion,floors)
    rows = []
    forbidden = {f.id: elevation_forbidden(fusion, floors, f.id) for f in floors}
    start_hits,start_misses=tracker.step_cache.hits,tracker.step_cache.misses
    def sweep(fid,a,b,veto):
        if incremental:return tracker.step_cache.step(evidence,fid,a,b,veto)
        return evidence.step(a,b,veto)
    by_id = {f.id:f for f in floors}
    treads = None
    def get_treads():
        nonlocal treads
        if treads is None:
            treads=ConnectedTreads(fusion,floors)
        return treads
    # Reuse the recorded height index; the cold reference builds its own.
    index = tracker.changes.height_index if incremental else defaultdict(set)
    if todo and not incremental:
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
        k=tuple(key)
        if k not in endpoint_support_cache:
            endpoint_support_cache[k]=evidence.supported_surfaces(k)
        return any(sign*(h-y)>=.074-1e-8 for h in endpoint_support_cache[k])

    def possible_cells(y, low, high):
        key=(y,low,high)
        if key not in cache:
            cache[key]=set().union(*(index.get(h,()) for h in range(y+low,y+high+1)))
        return cache[key]

    for tile_key,points in todo.items():
        f=by_id[tile_key[0]]
        veto = forbidden[f.id]
        local_rows=[]
        points=np.asarray(points)
        heights=np.rint(points[:,1]/HEIGHT_QUANTUM_M).astype(int)
        for h in np.unique(heights):
            for sign in (1,-1):
                origins=points[heights==h]
                if entrances is not None:
                    direction_name="up" if sign>0 else "down"
                    origins=origins[[near_entrance(entrances,p,direction_name) for p in origins]]
                    if not len(origins):
                        continue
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
                        # The ETH traversability pipeline distinguishes a
                        # traversable local ground-height variation from a
                        # staircase. If all measured possible first endpoints
                        # remain on the already mapped free floor and no second
                        # monotone tread is supported, avoid sweeping the robot
                        # 3-D body at all. Retain every case with a possible
                        # second tread, higher rise, or unconnected destination
                        # for the full support and landing checks below.
                        if tuple(k2) not in second_cells:
                            candidates=[y for y in endpoint_support_cache.get(tuple(k),())
                                        if sign*(y-a[1])>=.074-1e-8]
                            if candidates and all(connected_local_step(floors,
                                    [a.tolist(),[float(b[0]),float(y),float(b[2])]])
                                    for y in candidates):
                                continue
                        first=sweep(f.id,a,b,veto)
                        if first is None or sign*(first[-1][1]-a[1]) < .074:
                            continue
                        mid=first[-1]
                        path=[a.tolist(),mid.tolist()]
                        if tuple(k2) in second_cells:
                            second=sweep(f.id,mid,mid+STEP_DISTANCE*direction,veto)
                            if (second is not None and sign*(second[-1][1]-mid[1])>=.074 and
                                    sign*(second[-1][1]-a[1])>=MIN_FLIGHT_RISE-1e-8):
                                path.append(second[-1].tolist())
                        if connected_local_step(floors,path) or get_treads().covers(path,veto):
                            continue
                        # One raised surface is not a staircase. Only retain
                        # an isolated local step if a measured landing extends
                        # beyond it. Do not change the local motion guard or
                        # planar frontier evidence when a remote candidate
                        # lacks sufficient support.
                        if len(path)==2 and not supported_landing(evidence,a,mid,veto):
                            continue
                        candidate=_row(fusion,f,path)
                        # Two rising returns may be furniture or a short ledge.
                        # A remote flight becomes a dispatchable target only
                        # with a third coherent tread or a full supported landing.
                        continuation=len(path)==2
                        if not continuation:
                            end=np.asarray(path[-1])
                            third_key=evidence.key(end+STEP_DISTANCE*direction)
                            if endpoint_can_change(third_key,end[1],sign):
                                third=sweep(f.id,end,end+STEP_DISTANCE*direction,veto)
                                continuation=bool(third is not None and sign*(third[-1][1]-end[1])>=.074)
                            if not continuation:
                                continuation=supported_landing(evidence,path[-2],end,veto)
                        candidate["continuation_supported"]=bool(continuation)
                        local_rows.append(candidate)
        tracker.candidates[tile_key]=local_rows
    rows=[row for group in tracker.candidates.values() for row in group]
    # Collapse nearby approaches in the same direction (not opposite sides or
    # different floors); prefer larger measured change and stable coordinates.
    selected = []
    bins=defaultdict(list)
    def bucket(row):
        p=row["approach_position"]
        return row["floor_id"],row["elevation_direction"],int(np.floor(p[0]/.42)),int(np.floor(p[2]/.42))
    def overlaps(row):
        fid,sign,x,z=bucket(row)
        return any(same_passage(row,other) for dx in (-1,0,1) for dz in (-1,0,1)
                   for other in bins.get((fid,sign,x+dx,z+dz),()))
    def add(row):
        selected.append(row)
        bins[bucket(row)].append(row)
    for row in sorted(rows,key=lambda r:(not r.get("continuation_supported",False),-r["observed_height_change_m"],r["floor_id"],
                                          r["approach_position"],r["frontier_position"])):
        if not overlaps(row):
            add(row.copy())
    retained_cache={}
    for old in previous:
        if old.get("classification") != PASSAGE or not old.get("elevation_path"):
            continue
        if entrances is not None and not near_entrance(entrances,old["elevation_path"][0],old["elevation_direction"]):
            continue
        if overlaps(old):
            continue
        # History can be large. Resolve old hypotheses against relevant
        # changes only, including ones whose original origin is no longer nav.
        key=(old["floor_id"],tuple(tuple(p) for p in old["elevation_path"]))
        bounded=all(np.linalg.norm(np.subtract(key[1][0],p)[[0,2]])<=2*STEP_DISTANCE+1e-8 for p in key[1])
        resolved=tracker.resolved.get(key) if bounded else None
        if resolved is None:
            resolved=passage_resolved(fusion,get_treads(),old,
                            forbidden.get(old["floor_id"]) or elevation_forbidden(fusion,floors,old["floor_id"]))
        if bounded:
            retained_cache[key]=resolved
        if resolved:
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
        row.setdefault("elevation_evidence_kind","multi_tread" if len(row["elevation_path"])>=3 else "isolated_local_step")
        # A historical hypothesis cannot inherit a stale continuation proof
        # after the supporting local evidence changed. Newly detected rows
        # above will be preferred, including a newly confirmed continuation.
        row["continuation_supported"]=bool(old.get("continuation_supported",False) and
            bounded and key in tracker.resolved and tracker.resolved[key] is False)
        add(row)
    tracker.resolved=retained_cache
    tracker.last_stats.update(raw_candidates=len(rows),selected_passages=len(selected),
        swept_step_cache_hits=tracker.step_cache.hits-start_hits,
        swept_step_cache_misses=tracker.step_cache.misses-start_misses,
        swept_step_cache_entries=len(tracker.step_cache.entries))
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


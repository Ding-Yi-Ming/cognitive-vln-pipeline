"""Closed-loop planner, objective history, and Qwen goal selection."""
from collections import Counter
from copy import deepcopy
from itertools import zip_longest
import json
from math import dist, isfinite
from time import perf_counter

import numpy as np

from ..habitat import MOVES, direction, heading_vector, signed_turn
from ..pipeline.planning import yaw_from_forward
from ..pipeline.point_landmarks import point_only
from ..pipeline.world import clearance, length, vector
from ..mapping.geometry import edge_route, extend_floor, floor_edges, graph_distances
from ..mapping.manual import safe
from ..mapping.navigation import Live, line_checked, smooth_path, cross_layer_checked
from ..mapping.coverage import pose_floor
from ..mapping.elevation import MAX_STEP_M, walked_transition
from ..mapping.stair_graph import (elevation_summary, route_elevation_summary, verified_elevation_direction,
                              qualified_flight_connections, qualified_flight_edges)
from ..mapping.semantic import (describe_topology, route_points, LANDMARK_HIERARCHY_PROTOCOL,
                           LOCAL_OBJECT_ACTIVATION_M)
from .map import horizontal, nearest, project_on_path, route_evidence
from .retrieval import decision_input
from . import map_only_policy, map_only_retrieval
from .decision_limits import DecisionGuard
from .candidate_ranker import select_candidates
from .candidate_supplement import propose, ACTION_LABELS, PROTOCOL as SUPPLEMENT_PROTOCOL
from .live_semantics import LiveSemantic
from .annotation import approach_clear
from .approach_refine import POINT_RAY
from .task_query import region_matches, matches_target, target_approaches
from .visual_evidence import save_current, decision_visual
from .evidence_trust import usable_object, semantic_hint, object_trust
from .entity_proximity import prefer_closer_verified_bindings
from .portal_review import portal_event
from .nav2_recovery import PositionGoalChecker, SmacLattice, recover, forward_endpoint


DEFAULT_START_SNAP_M = .94
ANCHOR_SEARCH_M = .94
TEMPORARY_START = "temporary:start"


def resolution(distance_to_target, has_region_target, recover=False):
    """Choose a retrieval scale from current map evidence, without retaining a phase."""
    if recover:
        return "region_topology"
    if distance_to_target <= 2.3:
        return "fine"
    if has_region_target and distance_to_target > 4.1:
        return "region_topology"
    return "topology"


def traversed_trace(points,nodes):
    """Observed nearest map nodes and their chronological executed arc lengths."""
    trace=[]
    arc=0.
    for i,point in enumerate(points):
        if i:
            arc+=dist(points[i-1],point)
        if ident:=nearest(nodes,point,.35):
            trace.append((ident,arc))
    return trace


def traversed_nodes(points,nodes):
    ordered=[]
    for ident,_ in traversed_trace(points,nodes):
        if not ordered or ident!=ordered[-1]:
            ordered.append(ident)
    return ordered


def executed_portal_events(data, points, trace):
    """Infer crossings from actual movement, never from the proposed route.

    A verified portal must be near the executed path and bracketed by
    observations in opposite connected regions. Approaching a doorway,
    terminating there, or passing near it on the same side is insufficient.
    """
    if len(points)<2:
        return []
    nodes=data["geometry"]["nodes"]
    total=length(points)
    events=[]
    previous=None
    portals=data["semantic"].get("portals",{})
    for ident,arc in trace:
        regions=set(nodes[ident]["regions"])
        if not regions:
            continue
        if previous:
            old,old_arc=previous
            left,entered=old-regions,regions-old
            for pid,portal in portals.items():
                if not portal.get("geometry_edges"):
                    continue
                connections=portal.get("bound_regions",portal.get("connections",[]))
                if len(connections)!=2 or not any(a in left and b in entered
                        for a,b in (connections,connections[::-1])):
                    continue
                point=portal.get("threshold_position",portal["position"])
                where=project_on_path(points,point,height_aware=True,
                                      min_s=max(0.,old_arc-.25),max_s=min(total,arc+.25))
                if (where and where[0]<=.30 and abs(where[2][1]-point[1])<=.25
                        and .07<where[1]<total-.07):
                    events.append(portal_event(pid,portal,round(where[1],4),
                                               confidence="executed_region_transition"))
        previous=(regions,arc)
    for pid,portal in portals.items():
        if portal.get("scope")!="within_region" or not portal.get("geometry_edges"):
            continue
        point=np.asarray(portal.get("threshold_position",portal["position"]))
        axis=np.asarray(portal["normal_xz"])
        arc=0.
        previous_side=None
        for i,p in enumerate(points):
            end=np.asarray(p)
            if i:
                arc+=dist(points[i-1],p)
            v=float((end-point)[[0,2]] @ axis)
            if abs(v)<1e-7:
                continue
            if previous_side is not None and (u:=previous_side[0])*v<0:
                _,start,start_arc=previous_side
                t=float(u/(u-v))
                cross=start+(end-start)*t
                along=start_arc+t*(arc-start_arc)
                if horizontal(point,cross)<=.30 and abs(cross[1]-point[1])<=.25 and .07<along<total-.07:
                    side="a" if u<v else "b"
                    travel=next((r for r in portal["directions"].values() if r["from_side"]==side),None)
                    if travel and not any(e["portal"]==pid and abs(e["s_m"]-along)<.20 for e in events):
                        events.append(portal_event(pid,portal,round(along,4),travel,
                                                   confidence="executed_portal_threshold"))
            previous_side=(v,end,arc)
    return events


def record_history(data, steps, result, goal, *, observed_portal_history=True):
    points=[]
    yaw=travel=0.
    turns=[]
    for step in steps:
        p=step["position"]
        action=step.get("action")
        if points and dist(p,points[-1])>.02:
            if abs(yaw)>=30:
                turns.append({"type":"turn","label":direction(yaw),"s_m":round(travel,3),
                              "confidence":"executed_actions"})
            yaw=0.
            travel+=dist(points[-1],p)
            points.append(p)
        elif not points:
            points.append(p)
        elif action in {"turn_left","turn_right"}:
            yaw+=15. if action=="turn_left" else -15.
    if abs(yaw)>=30:
        turns.append({"type":"turn","label":direction(yaw),"s_m":round(travel,3),
                      "confidence":"executed_actions"})
    trace=traversed_trace(points,data["geometry"]["nodes"])
    ids=[ident for ident,_ in trace]
    ids=[ident for i,ident in enumerate(ids) if i==0 or ident!=ids[i-1]]
    # Native actions may skip a short graph seam, so match the actual executed
    # polyline to verified cross-layer edges instead of relying on nearest IDs.
    nodes,edges=data["geometry"]["nodes"],data["geometry"]["edges"]
    traversed_edges=[];flight_edges=set()
    if elevation_summary(points):
        flight_edges=qualified_flight_edges(nodes,edges)
        for eid in sorted(flight_edges):
            edge=edges[eid]
            travel_direction=verified_elevation_direction(nodes,edge)
            if not travel_direction:
                continue
            start,end=edge["path"][0],edge["path"][-1]
            a=project_on_path(points,start,height_aware=True)
            b=project_on_path(points,end,height_aware=True)
            if (a and b and a[1]+1e-6<b[1] and max(dist(a[2],start),dist(b[2],end))<=.15
                    and (b[2][1]-a[2][1])*(1 if travel_direction=="up" else -1)>1e-6):
                traversed_edges.append(eid)
    events=[e for e in route_evidence(data,points,ids,traversed_edges,flight_edges=flight_edges)
            if e["type"] not in {"turn","visible_landmark"}]
    if observed_portal_history:
        for event in executed_portal_events(data,points,trace):
            if not any(e.get("portal")==event["portal"] and abs(e["s_m"]-event["s_m"])<.25 for e in events):
                events.append(event)
    for event in events:
        if event["type"]=="elevation_transition": event["confidence"]="executed_actions"
    events=sorted([*events,*turns],key=lambda event:event["s_m"])
    regions=list(dict.fromkeys(r for n in ids for r in data["geometry"]["nodes"][n]["regions"]))
    return {"nodes":ids,"regions":regions,"events":events,
            "result":result,"target":goal,"moved_m":round(length(points),3)}


def smooth_route(planner, points, local):
    """Drop a folded attachment only when the rejoin itself is traversable."""
    floor = planner.floor(points[0])
    if floor is None or any(abs(p[1] - points[0][1]) > .15 for p in points):
        return points
    path = smooth_path(floor, points)
    if len(path) < 3 or local is None:
        return path
    start, anchor, rejoin = path[:3]
    # The first failed raster link in smooth_path need not lie on the
    # straight line to the next bend, especially after a backwards snap.
    if (horizontal(start, rejoin) < max(horizontal(start, anchor), horizontal(anchor, rejoin))
            and not elevation_summary(points) and planner.floor(rejoin) is floor
            and line_checked(floor, start, rejoin)
            and planner.steerable(start, rejoin, local)):
        return [start, *path[2:]]
    return path


def tracking_projection(path, point, best, *, height_aware=False):
    # Locate real and proposed steps in the same arc window. On a folded
    # route the globally nearest segment can already be behind the agent.
    return project_on_path(path, point, height_aware=height_aware,
                           min_s=max(0., best-.04), max_s=best+.65)


def route_step_candidates(path,p,forward,best,projection):
    """Native 25-cm actions tracking the current 3-D path prefix."""
    remaining=dist(p,path[-1])
    yaw=yaw_from_forward(forward)
    options=[]
    for i in range(-11,13):
        point=(np.asarray(p)+heading_vector(yaw+i*15)*MOVES["move_forward"]).tolist()
        where=tracking_projection(path,point,best)
        if where is None: continue
        point[1]=where[2][1]  # validation only, never set simulator height
        end=dist(point,path[-1]);advance=where[1]-best
        if where[0]<=max(.29,projection[0]+.04) and (advance>.045 or end<remaining-.085):
            priority=1.75*advance-1.5*where[0]+.65*(remaining-end)-.026*abs(i)
            options.append((priority,i,point))
    return sorted(options,key=lambda x:-x[0])


def verified_step(planner,p,options,local):
    """Prefer a verified step that won't strand the agent between height bins."""
    floors=getattr(planner,"floors",())
    first=None
    for _,turn,q in options:
        if not planner.steerable(p,q,local):
            continue
        if first is None:
            first=turn,q
        # Only actual overlapping navigation cells count. The nearest-floor
        # fallback for an unmapped column is not a second support surface.
        flat=[q[0],p[1],q[2]]
        if pose_floor(floors,flat) is pose_floor(floors,q) or planner.steerable(p,flat,local):
            return turn,q
    return first


class Planner:
    def __init__(self,data,floors,cfg,*,policy="extended",candidate_ranker=None,candidate_supplement=None):
        if policy not in {"map_only","extended"}:
            raise ValueError("unknown navigation policy")
        if (candidate_ranker is not None or candidate_supplement is not None) and policy != "map_only":
            raise ValueError("learned candidate selection requires map_only")
        if candidate_ranker is not None and candidate_supplement is not None:
            raise ValueError("candidate replacement and supplementation are mutually exclusive")
        self.candidate_ranker=candidate_ranker
        self.candidate_supplement=candidate_supplement
        self.candidate_ranking=None
        self.policy=policy
        self.floors,self.cfg=list(floors),cfg["evidence"]
        geometry = data["geometry"]
        self.mapped_nodes = geometry["nodes"]
        self.nodes, self.edges = dict(self.mapped_nodes), dict(geometry["edges"])
        self.data = {**data, "geometry": {**geometry, "nodes": self.nodes, "edges": self.edges}}
        self.flight_connections=qualified_flight_connections(self.nodes,self.edges)
        self.flight_edges={eid for connections in self.flight_connections.values()
                           for c in connections for eid in c["geometry_edges"]}
        self.start_attachment = None
        self.start_snap_m = self.cfg.get("start_snap_m", DEFAULT_START_SNAP_M)
        if not isfinite(self.start_snap_m) or self.start_snap_m < 0:
            raise ValueError("start_snap_m must be a finite nonnegative distance")
        # map_only never writes nested instance evidence; only extended live
        # perception may mutate it. Avoid copying millions of archived mask /
        # observation values at every episode, but isolate the row dictionaries.
        entities=data["semantic"]["entities"]
        self.entities=({eid:dict(row) for eid,row in entities.items()} if policy=="map_only"
                       else deepcopy(entities))
        from .compact_map import PROTOCOL as COMPACT_MAP
        self.compact_map=data.get("source",{}).get("navigation_map_protocol")==COMPACT_MAP
        if self.compact_map:
            for obj in self.entities.values():obj["_navigation_only"]=True
        self.data["semantic"]={**data["semantic"],"entities":self.entities}
        self.search_state=None
        self.task_queries=None
        self.scan_available=False
        self.regions=data["semantic"]["regions"]
        self.high=set(data["decision_graph"]["nodes"])
        self.safety=data["settings"]["robot_clearance_m"]
        self.live_free,self.live_occupied=set(),set()
        self.live_elevation=None
        self.collisions=set()
        self.blocked=set()
        self.layered_landmarks=(policy=="map_only" and
            data.get("source",{}).get("landmark_hierarchy_protocol")==LANDMARK_HIERARCHY_PROTOCOL)
        # Change only the primary of trusted, observation-supported landings.
        # Keep all historical semantic clues and the frozen graph intact.
        if policy == "map_only" and self.compact_map:self.entity_proximity_audit={}
        if policy == "map_only" and not self.compact_map:
            self.entity_proximity_audit=prefer_closer_verified_bindings(
                self.nodes,self.edges,self.entities,self.high)
        self.targets={}
        for eid,e in self.entities.items():
            if point_only(e):
                # Historical proximity-only records lack a checked ray. Do
                # not reinstate them when loading a map before it is rebound.
                e["targets"] = [t for t in e["targets"] if t["kind"] != "near_landmark"
                                or t.get("physical_proximity_method") == POINT_RAY]
                if not e["targets"]:
                    e["anchor"] = e["decision_anchor"] = e["coarse_anchor"] = None
            for target in e["targets"]:
                self.targets.setdefault(target["node"],[]).append((eid,target["kind"]))
        self.local_object_activation_m=self.cfg.get("local_object_activation_m",LOCAL_OBJECT_ACTIVATION_M)
        if self.layered_landmarks and (not isfinite(self.local_object_activation_m) or
                                         self.local_object_activation_m<=0):
            raise ValueError("local_object_activation_m must be a finite positive distance")
        self.coarse_object_hints={}
        self.possible_target_ids=set()
        self.update_target_scope({})
        self.adjoining={}
        for eid,e in self.entities.items():
            if e["threshold"] and (self.policy!="map_only" or object_trust(e) not in {"possible","rejected"}):
                self.adjoining.setdefault(e["threshold"],[]).append(eid)

    def update_target_scope(self, distances, current=None):
        """Recompute visible approach nodes from verified travel distance each decision."""
        if not self.layered_landmarks and self.policy!="map_only":
            self.decision_targets=self.targets
            return
        self.decision_targets={}
        for n,approaches in self.targets.items():
            near=not self.layered_landmarks or distances.get(n,float("inf"))<=self.local_object_activation_m
            active=[]
            for eid,kind in approaches:
                obj=self.entities[eid]
                if not usable_object(obj,self.possible_target_ids,eid):
                    continue
                if kind=="candidate_landmark" and eid not in self.possible_target_ids:
                    continue
                if near or (object_trust(obj)!="possible" and obj.get("decision_anchor")==n):
                    active.append((eid,kind))
            if active:
                self.decision_targets[n]=active
        self.active_entity_ids={eid for rows in self.decision_targets.values() for eid,_ in rows}

    def floor(self,p):
        measured=pose_floor(self.floors,p)
        if measured is not None and abs(measured.xyz(measured.index(p))[1]-p[1])<=.24:
            return measured
        f=min(self.floors,key=lambda row:abs(p[1]-row.y),default=None)
        return f if f is not None and abs(p[1]-f.y)<.48 else None

    def steerable(self,a,b,local,*,strict_start=False):
        if local.key(b) in self.collisions:
            return False
        f=self.floor(a)
        transition=walked_transition(self.floors,a,b)
        if transition is not None and abs(transition[-1][1]-b[1])<=.12:
            # Walked stair geometry is stronger than old flat raster riser hits.
            # Keep explicit hazards and fresh body-height obstacles as vetoes.
            for p,q in zip(transition,transition[1:]):
                for r in clearance(p,q,self.safety):
                    layer=self.floor(r)
                    if layer is not None and layer.contains(layer.index(r),layer.hazard|layer.suspected_hazard|layer.support_boundary):
                        return False
                    if local.key(r) in self.collisions:
                        return False
                    if self.live_elevation is not None and self.live_elevation.obstructed(r,r[1],MAX_STEP_M):
                        return False
                    if self.live_elevation is None and local.key(r) in self.live_occupied:
                        return False
            return True
        swept=clearance(a,b,self.safety)
        beyond=[p for p in swept if horizontal(p,a)>(0 if strict_start else .17)]
        g=self.floor(b)
        if f and any((row:=self.floor(p)) is not None and row.contains(row.index(p),row.blocked)
                     for p in beyond):
            return False
        if any(local.key(p) in self.live_occupied for p in beyond):
            return False
        if f is not None and f.links is not None:
            # Never let local-only candidates reinstate an unconnected observed patch or an unverified crossing.
            if g is not None and g.id!=f.id:
                return cross_layer_checked(f,g,a,b)
            return line_checked(f,a,b)
        if any(row.links is not None for row in self.floors):
            return False
        # Clearance is baked into navigation cells. Depth can fill a short live-only segment.
        return bool(f and line_checked(f,a,b,skip=0 if strict_start else .16)
                    or safe(local,self.live_free,self.live_occupied,a,b))

    def nearby_nodes(self,p,nodes):
        floor = self.floor(p)
        return sorted((dist(p,row["position"]),n) for n,row in nodes.items()
                      if floor is not None and row["floor"] == floor.id)

    def anchor_list(self,p,local):
        return [(d,n) for d,n in self.nearby_nodes(p,self.nodes)[:9] if d<=ANCHOR_SEARCH_M
                and ((d<=.21 and not any(f.links is not None for f in self.floors)) or self.steerable(p,self.nodes[n]["position"],local))][:3]

    def add_start_node(self, point, local):
        floor = self.floor(point)
        self.nodes[TEMPORARY_START] = {
            "position": point, "floor": floor.id if floor else None, "cell": None,
            "clearance_m": 0., "adjacent": [], "roles": ["transit"], "regions": [],
            "entities": [], "evidence_refs": [],
        }
        if floor is None:
            return []

        level = local.key(point)[1]

        def cells(keys):
            return {(int((x+.5)*local.cell_m//floor.cell), int((z+.5)*local.cell_m//floor.cell))
                    for x,y,z in keys if y == level}

        merged = extend_floor(floor,cells(self.live_free | local.traversed),cells(self.live_occupied),self.safety)
        cell = merged.index(point)
        row = self.nodes[TEMPORARY_START]
        row["cell"] = [int(v) for v in cell]
        if not merged.contains(cell):
            return []
        row["clearance_m"] = float(merged.clearance[cell])
        self.floors[self.floors.index(floor)] = merged
        for n, other in self.mapped_nodes.items():
            if other["floor"] == floor.id:
                self.nodes[n] = {**other, "cell": [int(v) for v in merged.index(other["position"])]}
        index = {n: merged.index(other["position"]) for n,other in self.mapped_nodes.items()
                 if other["floor"] == floor.id}
        index = {n: c for n,c in index.items() if merged.contains(c)}
        if cell in index.values():
            # A grid cell already has a seed. Splitting it would invent a second geometric location.
            return []
        index[TEMPORARY_START] = cell
        new_edges = floor_edges(merged,index)
        links = [edge for edge in new_edges.values() if edge["from"] == TEMPORARY_START]

        for edge in links:
            destination = edge["to"]
            if merged.links is not None and not line_checked(merged,point,edge["path"][0]):
                continue
            path = [point, *edge["path"]]
            cost = length(path)
            forward = {**edge, "path": path, "length_m": cost}
            reverse = {**forward, "from": destination, "to": TEMPORARY_START,
                       "path": path[::-1], "cells": edge["cells"][::-1]}
            for link in (forward,reverse):
                eid = f'{link["from"]}>{link["to"]}'
                self.edges[eid] = link
                src = self.nodes[link["from"]]
                self.nodes[link["from"]] = {**src, "adjacent": [*src["adjacent"],eid]}
        row = self.nodes[TEMPORARY_START]
        describe_topology(row,self.nodes,[self.edges[e] for e in row["adjacent"]])
        reachable,_ = graph_distances(self.nodes,self.edges,TEMPORARY_START)
        if row["adjacent"] and all(dist(point,self.nodes[n]["position"]) >= 1.28
                                              for n in self.high & reachable.keys()):
            self.high.add(TEMPORARY_START)
        return row["adjacent"]

    def add_live_approach(self, position, anchors, local, evidence_ref, limit=1.10):
        """Add one temporary landing only on verified, connected sensor-map floor.

        The object itself may be on furniture; the node is a safe floor cell.
        Never extend frozen traversability or mutate frozen nodes/edges.
        """
        reachable=set()
        for anchor in anchors:
            costs,_=graph_distances(self.nodes,self.edges,anchor,self.blocked)
            reachable.update(costs)
        candidates=[]
        viewed_floors={self.nodes[n]["floor"] for n in anchors}
        for floor in self.floors:
            if floor.id not in viewed_floors:
                continue
            on_floor=[n for n in reachable if self.nodes[n]["floor"]==floor.id]
            all_points=np.asarray([n["position"] for n in self.nodes.values() if n["floor"]==floor.id])
            if not on_floor or abs(position[1]-floor.y)>2.:
                continue
            i,j=floor.index(position)
            radius=int(np.ceil(limit/floor.cell))
            for x in range(max(0,i-radius),min(floor.nav.shape[0],i+radius+1)):
                for z in range(max(0,j-radius),min(floor.nav.shape[1],j+radius+1)):
                    cell=(x,z)
                    if not floor.contains(cell) or float(floor.clearance[cell])+1e-8<self.safety:
                        continue
                    point=floor.xyz(cell)
                    gap=horizontal(position,point)
                    if gap<max(.25,self.safety) or not approach_clear(floor,position,point,limit):
                        continue
                    if np.any(np.linalg.norm(all_points-np.asarray(point),axis=1)<.30):
                        continue
                    if local.key(point) in self.live_occupied or local.key(point) in self.collisions:
                        continue
                    candidates.append((gap,-float(floor.clearance[cell]),floor.id,cell,point))
        for _,neg_clear,fid,cell,point in sorted(candidates,key=lambda c:c[:4]):
            floor=next(f for f in self.floors if f.id==fid)
            possible=[(d,n) for d,n in self.nearby_nodes(point,self.nodes)
                      if n in reachable and .30<=d<=2.5]
            links=[]
            for distance,n in possible:
                src=self.nodes[n]["position"]
                if line_checked(floor,src,point) and self.steerable(src,point,local,strict_start=True):
                    links.append((distance,n,src))
                    if len(links)==2:
                        break
            if not links:
                continue
            ident=f"temporary:live:{sum(n.startswith('temporary:live:') for n in self.nodes):04d}"
            regions=self.nodes[links[0][1]]["regions"]
            if any(self.nodes[n]["regions"]!=regions for _,n,_ in links):
                regions=[]
            self.nodes[ident]={"position":point,"floor":fid,"cell":[int(v) for v in cell],
                               "clearance_m":-neg_clear,"adjacent":[],"roles":["transit"],
                               "regions":list(regions),"entities":[],"evidence_refs":[evidence_ref],
                               "source":"live_verified_approach"}
            for distance,n,src in links:
                for a,b,path in ((n,ident,[src,point]),(ident,n,[point,src])):
                    eid=f"{a}>{b}"
                    self.edges[eid]={"from":a,"to":b,"path":path,"length_m":distance,
                                     "clearance_m":min(self.nodes[a]["clearance_m"],self.nodes[b]["clearance_m"]),
                                     "status":"geometry_verified","evidence":"sensor floor links + current collision checks"}
                    node=self.nodes[a]
                    self.nodes[a]={**node,"adjacent":[*node["adjacent"],eid]}
            row=self.nodes[ident]
            describe_topology(row,self.nodes,[self.edges[e] for e in row["adjacent"]])
            return ident
        return None

    def attach_start(self,p,local):
        point = list(p)
        for distance, node in self.nearby_nodes(point,self.mapped_nodes):
            if distance > self.start_snap_m:
                break
            target = self.mapped_nodes[node]["position"]
            if distance <= 1e-6 or self.steerable(point,target,local,strict_start=True):
                self.start_attachment = {"kind": "mapped", "node": node, "position": point,
                                         "node_position": target, "distance_m": distance}
                return self.start_attachment
        links = self.add_start_node(point,local)
        if not links and any(f.links is not None for f in self.floors):
            self.nodes.pop(TEMPORARY_START,None)
            self.start_attachment={"kind":"unattached","node":None,"position":point,"links":[],
                                   "reason":"no verified route to frozen map"}
            return self.start_attachment
        self.start_attachment = {"kind": "temporary", "node": TEMPORARY_START, "position": point,
                                 "node_position": point, "distance_m": 0., "links": links}
        return self.start_attachment

    def planning_position(self,p,history):
        start = self.start_attachment
        if start and dist(p,start["position"]) <= .02 and not any(
                row.get("moved_m",0.) > .02 for row in history["movements"]):
            return start["node_position"]
        return p

    def map_target(self, eid, kind, node):
        """Existing map evidence schema, also used by semantic recall."""
        obj=self.entities[eid]
        item={"entity":eid,"name":obj["name"],"kind":kind,**semantic_hint(obj)}
        if point_only(obj):
            item.update(requires_visual_confirmation=True,
                        approach_quality="observation_only" if kind=="observe_landmark" else "near")
        if kind=="candidate_landmark":
            approach=next((t for t in obj["targets"] if t["node"]==node and t["kind"]==kind),{})
            item.update(requires_visual_confirmation=True,
                        approach_quality=approach.get("approach_quality"),
                        approach_range_m=approach.get("approach_range_m"))
        return item

    def place(self,n):
        row=self.nodes[n]
        roles=[role for role in row["roles"] if role!="transit" and
               (n in self.flight_connections or role not in {"lower_elevation_anchor","upper_elevation_anchor"})]
        if self.policy=="map_only":
            approaches=self.decision_targets.get(n,[])
            targets=[self.map_target(e,k,n) for e,k in approaches]
            return {"node":n,"roles":roles,
                    "regions":row["regions"],"targets":targets}
        return {"node":n,"roles":roles,
                "regions":row["regions"],"elevation_connections":[{k:c[k] for k in ("to","direction","height_change_m","kind")}
                    for c in self.flight_connections.get(n,[])],"targets":[{"entity":e,"name":self.entities[e]["name"],"kind":k,
                                                       "status":self.entities[e].get("status","mapped"),
                                                       "approach":next((t for t in self.entities[e]["targets"] if t["node"]==n and t["kind"]==k),{})}
                                                      for e,k in self.targets.get(n,[])]}

    def access(self,n):
        result=[]
        place=self.nodes[n]
        seen=set(place["regions"])
        dist_,parents=graph_distances(self.nodes,self.edges,n,self.blocked)
        for end,cost in sorted(dist_.items(),key=lambda item:item[1]):
            if not .3<=cost<=5.0:
                continue
            for r in self.nodes[end]["regions"]:
                if r in seen:
                    continue
                seen.add(r)
                route=edge_route(self.edges,parents,end)
                ev=[name for key in route for name in self.adjoining.get(self.edges[key]["to"],[])]
                ev.extend(pid for pid,portal in self.data["semantic"].get("portals",{}).items()
                          if set(route)&set(portal["geometry_edges"]))
                info={"region":r,"label":self.regions[r]["label"],"m":round(cost,2),
                      "via_doors":list(dict.fromkeys(ev))}
                vertical=route_elevation_summary(self.nodes,self.edges,route,route_points(self.edges,route),
                                                 flight_edges=self.flight_edges)
                if vertical: info["elevation"]=vertical
                result.append(info)
        return result

    def candidate(self, p, forward, goal, path, geometry_edges, via, kind, *, include_onward=True):
        start = next((q for q in path[1:] if horizontal(p, q) > .24), path[-1])
        angle = signed_turn(forward, vector(p, start))
        info = self.place(goal) if goal in self.nodes else {"node": None, "roles": [], "regions": [], "targets": []}
        return {"goal": goal, "kind": kind, "path": path, "edges": geometry_edges, "distance_m": length(path),
                "direction": direction(angle), "angle_deg": angle, "destination": info,
                "evidence": route_evidence(self.data,path,via,geometry_edges,flight_edges=self.flight_edges,
                                            prepare_projection=self.policy=="map_only"),
                "onward": self.access(goal) if include_onward and goal in self.nodes else [], "regions": info["regions"],
                "elevation":route_elevation_summary(self.nodes,self.edges,geometry_edges,path,
                                                    flight_edges=self.flight_edges)}

    def nearby_approaches(self, p, anchor):
        if anchor is None:
            return []
        current = self.nodes[anchor]
        walked, _ = graph_distances(self.nodes, self.edges, anchor, self.blocked)
        arrival_distance = dist(p, current["position"])
        limit = self.cfg["nearby_approach_m"]
        facts = [{"current_region": r, "name": self.regions[r]["label"]} for r in current["regions"]]
        targets = []
        for node, approaches in self.targets.items():
            route_distance = arrival_distance + walked.get(node, float("inf"))
            if route_distance <= limit:
                for eid, kind in approaches:
                    if kind in {"observe_landmark","candidate_landmark"}:
                        continue
                    if self.policy=="map_only" and not usable_object(self.entities[eid],self.possible_target_ids,eid):
                        continue
                    targets.append({"entity": eid, "name": self.entities[eid]["name"], "near": kind,
                                    "status":self.entities[eid].get("status","mapped"),
                                    "node": node, "distance_m": round(route_distance, 2),
                                     "approach":next((t for t in self.entities[eid]["targets"] if
                                                      t["node"]==node and t["kind"]==kind),{})})
        if self.policy=="map_only":
            targets=[{**{k:v for k,v in t.items() if k not in {"approach","status"}},
                      **semantic_hint(self.entities[t["entity"]])} for t in targets]
        return facts + sorted(targets, key=lambda item: (item["distance_m"], item["entity"], item["near"]))

    def query_anchors(self):
        """Retrieve final-destination anchors. Candidate grouping and policy are unchanged."""
        queries=(self.task_queries or {}).get("goal_targets",[])
        regions=set(); nodes=set()
        for q in queries:
            if q["kind"]=="region":
                regions.update(rid for rid,r in self.regions.items() if region_matches(q["category"],r))
                continue
            objects=[e for e in self.entities.values() if e["targets"] and
                     matches_target(q,e,self.regions,relaxed=True)]
            exact=[e for e in objects if matches_target(q,e,self.regions)]
            # Keep category alternatives when attributes are not mapped. Visual decision
            # evidence can disambiguate them; a missing property is not a negative fact.
            for obj in exact or objects:
                nodes.update(t["node"] for t in target_approaches(q,obj))
                if obj.get("region"):
                    regions.add(obj["region"])
            if q["region"]:
                regions.update(rid for rid,r in self.regions.items() if region_matches(q["region"],r))
        if not nodes:
            nodes.update(n for rid in regions for n in self.regions[rid]["anchors"])
        return regions,nodes

    def mapped_routes(self, p, forward, local, current, goals, objective_nodes, level, *, expand=None,
                      route_check=None):
        if expand is None:
            expand = self.candidate_ranker is not None
        check = route_check if route_check is not None else lambda a,b: self.steerable(a,b,local)
        # A height band (or a possible unexplored staircase) is not a storey.
        # Reserve cross-storey choices only between confirmed floor-like
        # levels, and only if the proposed route actually crosses them.
        # Frozen maps carry the audit; a geometry-only planner (e.g. CPU
        # stair tests) still requires an explicit walked cross-layer edge.
        storeys=self.data.get("source",{}).get("multilevel",{}).get("connected_floor_like_levels")
        # Mid-flight, both landings of a real cross-storey connector remain
        # available, even when the nearest remaining seam is in the same
        # audited storey. Never grant this exception to a remote landmark.
        flight_exits={}
        if storeys and len(storeys)>1:
            for connector in self.data["geometry"].get("elevation_connectors",{}).values():
                chain=connector["up_geometry_edges"]
                if (any(e in self.blocked for e in chain) or not any(
                        c["geometry_edges"]==chain for c in self.flight_connections.get(connector["lower_node"],[]))):
                    continue
                flight=route_points(self.edges,chain)
                if not route_elevation_summary(self.nodes,self.edges,chain,flight,storey_levels=storeys,
                                               flight_edges=self.flight_edges):
                    continue
                where=project_on_path(flight,p,height_aware=True)
                if where and dist(p,where[2])<=.15 and .02<where[1]<length(flight)-.02:
                    flight_exits[connector["lower_node"]]="down"
                    flight_exits[connector["upper_node"]]="up"
        by_distance = sorted(goals, key=lambda n: (goals[n][0], n))
        topology = [n for n in by_distance if n in self.high]
        landmarks = [n for n in by_distance if n in self.decision_targets]
        matched = [n for n in by_distance if n in objective_nodes]
        if self.policy=="map_only":
            priority={n:i for i,n in enumerate(getattr(self,"objective_node_priority",[]))}
            matched.sort(key=lambda n:(priority.get(n,len(priority)),goals[n][0],n))
        fine = [n for n in by_distance if not self.layered_landmarks or
                goals[n][0]<=self.local_object_activation_m] if level == "fine" else []
        proposals = {}
        for node in by_distance:
            distance, anchor, parents = goals[node]
            other_region = self.nodes[node]["regions"] and (
                not current or self.nodes[node]["regions"] != self.nodes[current]["regions"])
            gateway = level == "region_topology" and other_region and (
                      not self.layered_landmarks or node in self.high)
            if (not expand and node not in self.high and node not in self.decision_targets
                    and node not in objective_nodes and not gateway):
                if self.layered_landmarks:
                    if level!="fine" or distance>self.local_object_activation_m:
                        continue
                elif (level != "fine" and self.cfg.get("allow_local_candidates",True)) or distance > 4.1:
                    continue
            route = edge_route(self.edges, parents, node)
            # When standing at an end anchor, prefer that exact opposite end
            # via the verified stair flight, not an unrelated shortcut.
            direct=next((c["geometry_edges"] for c in self.flight_connections.get(anchor,[])
                         if c["to"]==node and not set(c["geometry_edges"])&self.blocked),None)
            if direct: route=direct
            path = route_points(self.edges, route, p)
            # If this pose is partway up a flight, the destination may itself
            # be a directly reachable attachment anchor. The graph chain is
            # empty in that case, but the checked physical approach is real.
            if not route and anchor==node and node in self.flight_connections:
                path=[list(p),self.nodes[node]["position"]]
            if len(path)<2:
                continue
            vertical=elevation_summary(path)
            if not route and not vertical:
                continue
            if vertical:
                # Cross-layer graph edges can be much shorter than a native
                # action. Validate an executable action, not a tiny seam.
                projection=project_on_path(path,p,height_aware=True)
                if projection is None or not any(check(p,q) for _,_,q in
                        route_step_candidates(path,p,forward,projection[1],projection)):
                    continue
            elif not check(p,path[1]):
                continue
            if dist(p,path[-1]) < (.18 if vertical else .34) or length(path) < (.20 if vertical else .38):
                continue
            priority=route_elevation_summary(self.nodes,self.edges,route,path,storey_levels=storeys,
                                             flight_edges=self.flight_edges)
            if not priority and vertical and node in flight_exits:
                priority={**vertical,"direction":flight_exits[node]}
            row = {"node": node, "anchor": anchor, "route": route, "path": path, "gateway": gateway,
                   "physical_elevation":vertical,"elevation":priority}
            start = next((q for q in path[1:] if horizontal(p, q) > .24), path[-1])
            row["direction"] = direction(signed_turn(forward, vector(p, start)))
            proposals[node] = row

        gateways = {}
        for node, route in proposals.items():
            if route["gateway"]:
                for region in self.nodes[node]["regions"]:
                    gateways.setdefault(region, node)
        vertical_groups=[]
        for direction_ in ("up","down","up_and_down"):
            candidates=[n for n,row in proposals.items() if row["elevation"] and row["elevation"]["direction"]==direction_]
            candidates.sort(key=lambda n:(n not in self.flight_connections,goals[n][0],n))
            if candidates: vertical_groups.append(candidates)
        if self.policy=="map_only":
            late=[n for n in getattr(self,"late_mention_nodes",[]) if n in proposals]
            preferred=[n for n in getattr(self,"region_hint_preferred",[]) if n in proposals]
            alternatives=[n for n in getattr(self,"region_hint_alternatives",[]) if n in proposals]
            group_nodes = [list(dict.fromkeys(gateways.values())), topology, matched, *vertical_groups,
                           *([preferred] if preferred else []), *([alternatives] if alternatives else []),
                           *([late] if late else []),
                           landmarks, fine, list(proposals)]
        else:
            group_nodes = [matched,*vertical_groups, list(dict.fromkeys(gateways.values())), topology, landmarks, fine, list(proposals)]
        return proposals, [[proposals[n] for n in nodes if n in proposals] for nodes in group_nodes]

    def options(self, p, forward, local, instruction, history, previous_options, *, supplement_previous_options=()):
        anchors = self.anchor_list(p,local)
        current = anchors[0][1] if anchors else None
        goals = {}
        scope_distances={}
        for initial, anchor in anchors:
            costs, parents = graph_distances(self.nodes, self.edges, anchor, self.blocked)
            for n, cost in costs.items():
                distance = initial + cost
                if self.layered_landmarks or self.policy=="map_only":
                    scope_distances[n]=min(distance,scope_distances.get(n,float("inf")))
                minimum=.20 if n in self.flight_connections and abs(self.nodes[n]["position"][1]-p[1])>=.12 else .60
                if minimum <= distance <= self.cfg["max_route_m"] and distance < goals.get(n, (float("inf"),))[0]:
                    goals[n] = (distance, anchor, parents)
        if self.policy=="map_only":
            self.possible_target_ids={eid for m in map_only_policy.cached_mentions(self,instruction) for eid in m["objects"]}
        self.update_target_scope(scope_distances,current)
        objective_regions, objective_nodes = (map_only_policy.query_anchors(self,instruction,goals=goals,
                                                                             distances=scope_distances,current=current,history=history)
                                              if self.policy=="map_only" else self.query_anchors())
        resolution_nodes=self.pending_objective_nodes if self.policy=="map_only" else objective_nodes
        aligned = [goals[n][0] for n in resolution_nodes if n in goals]
        aligned.extend(dist(p, self.nodes[n]["position"]) for n in resolution_nodes
                       if n == current or n not in goals and dist(p, self.nodes[n]["position"]) < .60)
        last = history["movements"][-2:]
        recover = bool(previous_options) or bool(len(last) == 2 and all(x["result"] not in {"arrived","scanned","target_observed"} for x in last))
        level = resolution(min(aligned, default=float("inf")), bool(objective_regions), recover)
        # Many destinations share an initial physical segment; the base and
        # expanded candidate pools also repeat it. Cache only inside this one
        # decision, before any motor action or obstacle/graph update.
        route_kwargs = {}
        if self.policy=="map_only":
            checks = {}
            def route_check(a,b):
                key = (tuple(a),tuple(b))
                if key not in checks:
                    checks[key] = self.steerable(a,b,local)
                return checks[key]
            route_kwargs["route_check"] = route_check
        proposals, groups = self.mapped_routes(p, forward, local, current, goals, objective_nodes, level,**route_kwargs)

        short = []
        yaw = yaw_from_forward(forward)
        for angle in (0, -30, 30, -60, 60, -90, 90, 180) if self.cfg.get("allow_local_candidates",True) else ():
            for distance in (self.cfg["low_step_m"], .50, .25):
                end = (np.asarray(p)+heading_vector(yaw+angle)*distance).tolist()
                if self.steerable(p, end, local):
                    key = "local:"+",".join(map(str, local.key(end)))
                    short.append({"node": key, "path": [p, end], "direction": direction(angle)})
                    break
        def materialize(row, *, ranking=False, mapped=None):
            node, path = row["node"], row["path"]
            if node in (proposals if mapped is None else mapped):
                route = row["route"]
                if not ranking and not row.get("physical_elevation"):
                    path = smooth_route(self, path, local)
                via = [row["anchor"], *[self.edges[e]["to"] for e in route]]
                option = self.candidate(p, forward, node, path, route, via, "known", include_onward=not ranking)
                if row["gateway"]:
                    option["region_goal"] = option["regions"]
            else:
                nd = nearest(self.nodes, path[-1], .29)
                option = self.candidate(p, forward, node, path, [], [n for n in (current, nd) if n], "local", include_onward=not ranking)
                if nd:
                    option["destination"] = self.place(nd)
                    option["regions"] = option["destination"]["regions"]
            return option

        self.candidate_ranking=None
        if self.candidate_ranker is not None:
            # Rank before any semantic grouping, heading cap or top-K truncation.
            pool={row["node"]:row for row in [*proposals.values(), *short]}
            candidates=[materialize(row,ranking=True) for row in pool.values()]
            selected,self.candidate_ranking=select_candidates(self.candidate_ranker,self,current,instruction,
                history,candidates,previous_options,self.cfg["max_moves"])
            kept=[pool[option["goal"]] for option in selected]
        else:
            # Historical rules remain unchanged for controlled A/B experiments.
            local_groups = [[r for r in short if r["direction"] == sector]
                            for sector in ("straight", "left", "right", "back")]
            groups = [*groups[:3], *local_groups, *groups[3:]]
            fresh = [[r for r in group if r["node"] not in previous_options] for group in groups]
            kept, sectors = [], Counter()
            for group_set in (fresh, groups):
                for round_ in zip_longest(*group_set):
                    for row in round_:
                        if row is None or len(kept) >= self.cfg["max_moves"]:
                            continue
                        sector = row["direction"]
                        if sectors[sector] >= 3 or any(dist(r["path"][-1], row["path"][-1]) < .31 for r in kept):
                            continue
                        kept.append(row)
                        sectors[sector] += 1
                    if len(kept) >= self.cfg["max_moves"]:
                        break
                if not previous_options or len(kept) >= self.cfg["max_moves"]:
                    break

        options = [materialize(row) for row in kept]
        for kind in (("stop", "replan", "scan") if self.policy=="extended" and self.scan_available else ("stop", "replan")):
            choice = {"goal": kind.upper(), "kind": kind, "distance_m": 0., "path": [p],
                      "edges": [], "evidence": [], "onward": [], "regions": [], "destination": {}}
            if kind == "stop":
                choice["stop_evidence"] = self.nearby_approaches(p, current)
            options.append(choice)
        for i, row in enumerate(options):
            row["id"] = chr(65+i)
        if self.candidate_supplement is not None:
            # Original route-only additive Blink: preserve all rule options,
            # their ordering and action letters, including STOP and REPLAN.
            started = perf_counter()
            try:
                expanded,_ = self.mapped_routes(p,forward,local,current,goals,objective_nodes,level,expand=True,**route_kwargs)
                pool = {row["node"]:row for row in [*expanded.values(), *short]}
                descriptions = [materialize(row,ranking=True,mapped=expanded) for row in pool.values()]
                pool_seconds=perf_counter()-started
                extra_ids,info = propose(self.candidate_supplement,self,current,instruction,history,
                                         descriptions,options,supplement_previous_options)
                selected_started=perf_counter()
                added = [materialize(pool[node],mapped=expanded) for node in extra_ids]
                for i,row in enumerate(added,len(options)):
                    row["id"] = chr(65+i)
                options.extend(added)
                self.candidate_ranking = {**info,"pool_prepare_seconds":pool_seconds,
                                          "selected_prepare_seconds":perf_counter()-selected_started,
                                          "seconds":perf_counter()-started}
            except Exception as error:
                # A failed optional model must not remove an executable rule
                # candidate. Record it so failure isn't mistaken for abstention.
                self.candidate_ranking = {"protocol":SUPPLEMENT_PROTOCOL,"pool_size":0,
                    "base_action_count":len(options),"base_action_ids":[o["id"] for o in options],
                    "base_goals":[o["goal"] for o in options],"supplement_goals":[],
                    "seconds":perf_counter()-started,"error":f"{type(error).__name__}: {error}"}
        if self.policy == "map_only":
            # The alternative is already an existing high-level proposal.
            # Never displace a rule or Blink option or renumber any action.
            # Reuse the same cap as the additive candidate supplement.
            offered={row["goal"] for row in options}
            for node in getattr(self,"dynamic_coarse_candidates",[]):
                if node in offered:
                    break  # best available alternative is already shown
                if (len(options)>=len(ACTION_LABELS) or node not in proposals
                        or node in previous_options or node in supplement_previous_options):
                    continue
                row=proposals[node]
                if any(o["kind"] in {"known","local"} and
                       dist(o["path"][-1],row["path"][-1])<.31 for o in options):
                    continue
                added=materialize(row)
                added["id"]=ACTION_LABELS[len(options)]
                options.append(added)
                break
        return current, options, level

    def block(self,selected,point):
        edges=selected["edges"]
        if edges:
            key=min(edges,key=lambda e:horizontal(point,self.nodes[self.edges[e]["from"]]["position"]))
            self.blocked.add(key)


class Motor:
    def __init__(self,sim,planner,live,cfg):
        self.sim,self.planner,self.live=sim,planner,live
        self.config=cfg["execution"]
        self.arrival=cfg["evidence"]["arrival_m"]
        self.steps=[]
        self.distance=0.
        self.supplement=None
        self.reached_goal=None
        self.recovery=None

    def reset(self,task):
        self.reached_goal=None
        self.recovery=None
        raw=self.sim.reset(task.start,task.rotation)
        self.steps=[self.sim.pose()]
        return self.live.capture(raw)

    def available(self):
        return len(self.steps)-1<self.config["max_actions"] and self.distance<self.config["max_travel_m"]

    def action(self,key):
        if not self.available():
            return "budget"
        previous=self.steps[-1]["position"]
        obs=self.sim.step(key)
        row=self.sim.steps[-1]
        move=dist(previous,row["position"])
        self.steps.append(row)
        self.distance+=move
        if key in {"turn_left","turn_right"}:
            if not self.live.capture(obs,key,row["collided"]):
                return "invalid_observation"
        if key=="move_forward":
            if not self.live.capture(obs,key,row["collided"]):
                return "invalid_observation"
            if row["collided"] or move<.06:
                point=(np.asarray(previous)+self.sim.forward()*MOVES["move_forward"]).tolist()
                self.planner.collisions.add(self.live.local.key(point))
                return "collision"
        if self.supplement and self.supplement.inspect(self.live):
            return "target_observed"
        return None

    def execute(self,route):
        path=route["path"]
        goal=tuple(path[-1])
        initial=dist(self.sim.pose()["position"],goal)
        # A new, very short command can still request a full forward step.
        # Use Habitat's 0.75-step acceptance radius for it. Preserve the
        # configured arrival radius when the same destination is reissued.
        radius=self.arrival
        if initial<=radius and goal!=self.reached_goal:
            radius=min(radius,.75*MOVES["move_forward"])
        checker=PositionGoalChecker(radius)
        self.recovery=None
        self.route_arc=0.
        result=recover(lambda:self._track(path,checker,radius),
                       lambda failure:self._rejoin(path,failure))
        self.reached_goal=goal if result=="arrived" else None
        return result

    def _rejoin(self,path,failure):
        p=self.sim.pose()["position"]
        floor=pose_floor(getattr(self.planner,"floors",()),p)
        if floor is None or floor.links is None or self.planner.floor(p) is not floor:
            return failure
        # Plan to a point one local-plan window ahead on the original
        # route, never to a different graph node or across floors.
        arc=min(length(path),self.route_arc+1.)
        projection=project_on_path(path,p,min_s=arc,max_s=arc)
        if projection is None or self.planner.floor(projection[2]) is not floor:
            return failure
        target=projection[2]
        def verified(a,b):
            return (self.planner.floor(a) is floor and self.planner.floor(b) is floor
                    and line_checked(floor,a,b) and self.planner.steerable(a,b,self.live.local))
        lattice=SmacLattice(floor,self.sim.forward(),verified)
        tolerance=min(.75*MOVES["move_forward"],self.arrival)
        plan=lattice.create_path(p,target,tolerance)
        self.recovery={"trigger":failure,"target":target,"planned_actions":len(plan),"executed":0}
        if not plan:
            return failure
        if (len(self.steps)-1+len(plan)>self.config["max_actions"]
                or self.distance+plan.count("move_forward")*MOVES["move_forward"]>self.config["max_travel_m"]):
            return "budget"
        for key in plan:
            if key=="move_forward":
                # Rotations update live depth. Recheck the actual ray from
                # the current pose, even if planning passed before the turn.
                p=self.sim.pose()["position"]
                dest=forward_endpoint(floor,p,np.asarray(self.sim.forward())*MOVES["move_forward"])
                if dest is None or not verified(p,dest):
                    return "local_unverified"
            status=self.action(key)
            self.recovery["executed"]+=1
            if status:
                return status
            if key=="move_forward":
                # End the detour as soon as we regain the verified path
                # past the blockage. Discard the unused suffix.
                p=self.sim.pose()["position"]
                on_path=project_on_path(path,p,height_aware=True,min_s=self.route_arc,max_s=arc)
                if (on_path and on_path[1]>=self.route_arc+MOVES["move_forward"]
                        and dist(p,on_path[2])<=tolerance and verified(p,on_path[2])):
                    self.route_arc=on_path[1]
                    return None
        p=self.sim.pose()["position"]
        if dist(p,target)>tolerance or not verified(p,target):
            return failure
        self.route_arc=arc
        return None

    def _track(self,path,checker,radius):
        best=self.route_arc
        progress_mark=best
        visited=[]
        total=length(path)
        while self.available():
            p=self.sim.pose()["position"]
            projection=tracking_projection(path,p,best,height_aware=True)
            if projection is not None:
                best=max(best,projection[1])
                self.route_arc=best
            gap=dist(p,path[-1])
            # A short command may start inside tolerance on the other
            # side of a barrier. Never skip a detour on proximity alone.
            if (gap<=radius and (gap<=.02 or (best>0 and total-best<=radius)
                    or self.planner.steerable(p,path[-1],self.live.local))
                    and checker.is_goal_reached(p,path[-1],total-best)):
                return "arrived"
            if projection is None or projection[0]>.65:
                return "left_route"
            # Only compare positions reached by forward actions in this leg.
            # Revisiting a crossing later along the route is legitimate.
            if best-progress_mark > .045:
                progress_mark=best
                visited.clear()
            if any(dist(p,old)<.04 for old in visited):
                return "route_stalled"
            visited.append(p)
            options=route_step_candidates(path,p,self.sim.forward(),best,projection)
            valid=verified_step(self.planner,p,options,self.live.local)
            if not valid:
                return "local_unverified"
            steps,target=valid
            for _ in range(abs(steps)):
                status=self.action("turn_left" if steps>0 else "turn_right")
                if status:
                    return status
            if not self.planner.steerable(self.sim.pose()["position"],target,self.live.local):
                return "local_unverified"
            status=self.action("move_forward")
            if status:
                return status
        return "budget"


def rank(worker, payload, options, image=None):
    ids = [row["id"] for row in options]
    request = {
        "ids": ids,
        "system": ("Select one action letter to follow the indoor instruction. Use the current context, "
                   "chronological executed history, and routes. Infer what remains from the original instruction and actual evidence, not planned movements. When a current RGB image is provided, use it together with map evidence "
                   "to distinguish object instances and verify the current scene. "
                   "Choose STOP if you judge that the instruction is complete "
                   "at the current position, REPLAN for alternatives, or SCAN if offered to inspect another real view."),
        "prompt": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))+"\nBest letter:",
    }
    if image:
        request["image"]=image
    out = worker.call(request)
    logits = out["scores"]
    if set(logits) != set(ids) or not all(map(isfinite, logits.values())):
        raise ValueError("invalid Qwen response")
    selected = max(ids, key=logits.__getitem__)
    return selected, {"mode": "qwen_logits", "input": request, "rule": "raw_logit_argmax", **out}


def navigate(sim,task,data,floors,cfg,worker,mode,detector=None,live_dir=None,*,search=None,policy="extended",candidate_ranker=None,candidate_supplement=None,progress_aware=False):
    started=perf_counter()
    planner=Planner(data,floors,cfg,policy=policy,candidate_ranker=candidate_ranker,candidate_supplement=candidate_supplement)
    extended=policy=="extended"
    if extended and search is None:
        raise ValueError("extended navigation requires an embedding search")
    live=Live(sim,planner,cfg)
    motor=Motor(sim,planner,live,cfg)
    supplement=LiveSemantic(planner,cfg,detector,live_dir,search=search) if extended else None
    from pathlib import Path
    from tempfile import TemporaryDirectory
    # Evaluation always supplies a persistent log directory. Direct callers get
    # an ephemeral directory solely for the current model input.
    visual_tmp=TemporaryDirectory(prefix="vln-current-") if live_dir is None and not extended else None
    visual_dir=Path(live_dir).parent.parent/"rgb"/Path(live_dir).name if live_dir else Path(visual_tmp.name) if visual_tmp else None
    query_log=None
    encoder_start=(search.calls, search.tokens, search.model_seconds) if extended else (0,0,0.)
    motor.supplement=supplement
    ready=motor.reset(task)
    if ready:
        planner.attach_start(motor.steps[0]["position"],live.local)
    history={"movements":[],"replans":0}
    previous_options=set()
    supplement_previous_options=set()
    logs=[]
    stopped=False
    unattached=ready and planner.start_attachment["kind"]=="unattached"
    terminal="start_unattached" if unattached else "decision_budget" if ready else "invalid_observation"
    guard=DecisionGuard(cfg["decision"])
    for index in range(guard.budget if ready and not unattached else 0):
        if not motor.available():
            terminal="action_or_distance_budget"
            break
        pose=sim.pose()
        point=planner.planning_position(pose["position"],history)
        image_error=None
        try:
            current_image=save_current(live,visual_dir,index) if visual_dir else None
        except (OSError,ValueError,KeyError) as error:
            current_image=None;image_error=error
        if extended and query_log is None:
            try:
                planner.task_queries,query_log=search.search(task.instruction)
            except (RuntimeError,TimeoutError,OSError,ValueError) as error:
                terminal="embedding_error"
                query_log={"status":"error","error":str(error)}
                break
            supplement.set_queries([*planner.task_queries["route_targets"],*planner.task_queries["goal_targets"],
                                    *[hit["query"] for hit in query_log["matches"]]])
        if extended:
            supplement.inspect(live)
            planner.search_state=supplement.state()
            planner.scan_available=supplement.can_scan(pose["position"])
        anchor,options,level=planner.options(point,sim.forward(),live.local,task.instruction,history,previous_options,
                                            **({"supplement_previous_options":supplement_previous_options} if candidate_supplement is not None else {}))
        pack=decision_input if extended else map_only_retrieval.decision_input
        payload=pack(planner,anchor,point,sim.forward(),options,history,task.instruction,mode,level)
        travel_pending = False
        if progress_aware:
            from .instruction_progress import add_progress
            travel_pending = add_progress(payload, options, planner, sim.forward(), history)
        image,manifest=decision_visual(current_image) if current_image else (None,[])
        payload["environment"]["visual_evidence"]=manifest
        try:
            if not image and not extended:
                raise ValueError("missing current RGB; refusing a silent text-only decision") from image_error
            selected,scoring=(rank(worker,payload,options,image) if extended else map_only_policy.rank(worker,payload,options,image))
        except (RuntimeError,TimeoutError,OSError,ValueError) as error:
            terminal="model_error"
            logs.append({"index":index,"position":pose["position"],"decision_input":payload,"candidates":options,
                         "masked_ids":[],"selected_id":None,"result":terminal,
                         "rgb_frame_at_decision":current_image,"visual_input":image,"scoring":{"mode":"error","error":type(error).__name__},
                         **({"target_retrieval":planner.target_retrieval} if not extended else {}),
                         **({"candidate_ranking":planner.candidate_ranking} if candidate_ranker is not None or candidate_supplement is not None else {})})
            break
        masked = []
        if travel_pending and any(o["kind"] in ("known", "local") for o in options):
            masked = [o["id"] for o in options if o["kind"] == "stop"]
            if selected in masked:
                scoring["unconstrained"] = selected
                selected = max((o["id"] for o in options if o["id"] not in masked),
                               key=scoring["scores"].__getitem__)
                scoring["rule"] = "requires_executed_travel"
        chosen=next(r for r in options if r["id"]==selected)
        log={"index":index,"position":pose["position"],"decision_input":payload,"candidates":options,"resolution":level,
             "masked_ids":masked,"selected_id":chosen["id"],"scoring":scoring,"scores":scoring["scores"],
             "action_index_start":len(motor.steps)-1,
             "rgb_frame_at_decision":current_image,"visual_input":image}
        if not extended:
            log["target_retrieval"]=planner.target_retrieval
        if candidate_ranker is not None or candidate_supplement is not None:
            log["candidate_ranking"]=planner.candidate_ranking
        logs.append(log)
        if chosen["kind"]=="stop":
            terminal,stopped="stop",True
            log["result"]="stop"
            log["action_index_end"]=len(motor.steps)-1
            break
        if chosen["kind"]=="replan":
            base_goals = set(planner.candidate_ranking["base_goals"]) if candidate_supplement is not None else {o["goal"] for o in options}
            previous_options.update(o["goal"] for o in options if o["goal"] in base_goals and o["kind"] in {"known","local"})
            supplement_previous_options.update(o["goal"] for o in options if o["goal"] not in base_goals and o["kind"] in {"known","local"})
            history["replans"]+=1
            history["movements"].append({"result":"requested_replan","nodes":[],"regions":[],"events":[],
                                         "target":"REPLAN","moved_m":0.})
            log["result"]="replan"
            log["action_index_end"]=len(motor.steps)-1
            failure=guard.observe(log)
            if failure:
                terminal=failure
                break
            continue
        if chosen["kind"]=="scan":
            result="scanned"
            for _ in range(max(1,round(cfg["execution"].get("scan_deg",60)/15))):
                status=motor.action("turn_left")
                if status:
                    result=status;break
            log["result"]=result
            log["action_index_end"]=len(motor.steps)-1
            history["movements"].append(record_history(planner.data,motor.steps[log["action_index_start"]:],result,"SCAN"))
            guard.observe(log)
            if result not in {"scanned","target_observed"}:
                terminal=result;break
            continue
        execution = chosen
        if dist(pose["position"],point) > 1e-6:
            path = [pose["position"], *chosen["path"]]
            log["execution_path"] = path
            execution = {**chosen,"path":path}
        result=motor.execute(execution)
        if motor.recovery is not None:
            log["motor_recovery"]=motor.recovery
        log["result"]=result
        log["action_index_end"]=len(motor.steps)-1
        receipt=record_history(planner.data,motor.steps[log["action_index_start"]:],result,chosen["goal"],
                               observed_portal_history=progress_aware or policy!="map_only")
        history["movements"].append(receipt)
        log["executed"]=receipt
        if result=="budget":
            terminal="action_or_distance_budget"
            break
        if result=="invalid_observation":
            terminal=result
            break
        failure=guard.observe(log,chosen["goal"])
        if failure:
            terminal=failure
            break
        if result not in {"arrived","target_observed"}:
            planner.block(chosen,sim.pose()["position"])
        if receipt["moved_m"]>.24:
            previous_options.clear()
            supplement_previous_options.clear()
    calls=[r["scoring"] for r in logs if r["scoring"]["mode"]=="qwen_logits"]
    values={"calls":sum(x.get("calls",1) for x in calls),"input_tokens":sum(x["input_tokens"] for x in calls),
            "output_tokens":sum(x["output_tokens"] for x in calls),"compute_seconds":sum(x["seconds"] for x in calls),
            "bypasses":0}
    fails=Counter(r["result"] for r in logs if r["result"] not in {"arrived","stop","replan","budget","scanned","target_observed"})
    embedding={"calls":search.calls-encoder_start[0], "input_tokens":search.tokens-encoder_start[1],
               "compute_seconds":search.model_seconds-encoder_start[2], "output_tokens":0} if extended else {
                   "calls":0,"input_tokens":0,"compute_seconds":0.,"output_tokens":0}
    return {"navigation_policy":policy,"terminal":terminal,"stopped":stopped,"decisions":logs,"steps":motor.steps,"history":history,"gpt_calls":0,
            "start_attachment":planner.start_attachment,"live_semantics":supplement.report() if extended else {"enabled":False,"scans":[],"entities":{},"nodes":{},"frozen_map_modified":False},
             "semantic_retrieval":query_log,"task_queries":planner.task_queries,
             "entity_proximity":getattr(planner,"entity_proximity_audit",None),
             "embedding":embedding,
            "llm":values,"execution_failures":dict(fails),"replans_after_failure":sum(fails.values()),
            "seconds":perf_counter()-started}

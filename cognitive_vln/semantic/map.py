"""Ground a reviewed semantic map in frozen geometry and original sensor evidence."""
import argparse
from collections import defaultdict, Counter
from copy import deepcopy
from heapq import heappop, heappush
from math import ceil, cos, dist, radians
from pathlib import Path

import numpy as np

from ..habitat import camera_points, direction, signed_turn
from ..io import file_digest, read_json, relpath, write_json
from ..pipeline.world import length, vector
from ..pipeline.point_landmarks import POINT_MODE, point_only, captured_poses
from ..mapping.build import load_depth, read_traces, INSTANCE_FUSION_PROTOCOL, INSTANCE_FUSION_METHOD
from ..mapping.original_photos import is_original
from ..mapping.object_vocabulary import OBJECT_PROTOCOL, object_category
from ..mapping.geometry import Floor, edge_route, graph_distances
from ..mapping.semantic import route_points, decision_graph, refresh_dimensions, LANDMARK_HIERARCHY_PROTOCOL, CORE_LANDMARK_POLICY
from ..mapping.stair_graph import ELEVATION_CONNECTOR_PROTOCOL, route_elevation_summary
from .semantic_atoms import region_fields, atom, GENERIC, REGION_NAMING_PROTOCOL
from .annotation import (partition_regions, geometry_review_scopes, approach_fact,
                         bind_automatic_relations, audit_region_connectivity, GLOBAL_REGION_PROTOCOL)
from ..mapping.coverage import assert_connected_graph, pose_floor
from ..mapping.navigation import line_checked
from .review import representative_refs, validate_detector_owned_objects
from ..mapping.landmark_tiers import core_risk_needs_visual_review
from .portal_review import bind_structural_portals, route_portal_events
from .object_regions import bind_object_regions
from .approach_refine import (refine_object_approaches, bind_point, point_approach, POINT_RAY,
                              APPROACH_DIRECTION_DEG)
from .entity_proximity import prefer_closer_verified_bindings, restore_entity_approaches


def horizontal(a, b):
    return dist((a[0],a[2]),(b[0],b[2]))


def nearest(nodes, point, maximum, region=None):
    candidates = [(dist(point, row["position"]), key) for key,row in nodes.items()
                  if region is None or region in row["regions"]]
    distance, key = min(candidates, default=(float("inf"), None))
    return key if distance <= maximum else None


class Observations:
    def __init__(self, frames, root, nodes, floors):
        self.frames, self.root, self.nodes, self.floors = frames,root,nodes,floors
        self.depths={}
        self._view_landings={}
        self._missing_depths=set()

    def panel(self, ref):
        frame,view = ref.split(":")
        return self.frames[frame]["views"][view]

    def pose(self, ref):
        return self.frames[ref.split(":")[0]]["pose"]["position"]

    def project(self, mark):
        ref,x,y=mark
        item=self.panel(ref)
        if ref not in self.depths:
            self.depths[ref]=load_depth(relpath(self.root,item["depth"]))
        depth=self.depths[ref]
        height,width=depth.shape
        col,row=int(x*(width-1)),int(y*(height-1))
        window=depth[max(0,row-1):row+2,max(0,col-1):col+2]
        values=window[np.isfinite(window)&(window>.12)&(window<6.)]
        if len(values)<3:
            return None
        med=float(np.median(values))
        stable=values[np.abs(values-med)<.20]
        if len(stable)<.62*len(values):
            return None
        return camera_points(np.array([col]),np.array([row]),np.array([med]),item["camera"])[0].tolist()

    def floor_anchor(self, mark, maximum=.50, *, allow_cell_path=False):
        p=self.pose(mark) if isinstance(mark,str) else self.project(mark)
        if p is None:
            return None
        if any(f.links is not None for f in self.floors):
            f=pose_floor(self.floors,p)
            if f is None or abs(f.xyz(f.index(p))[1]-p[1])>.22:
                return None
            candidates=sorted((dist(p,row["position"]),n) for n,row in self.nodes.items() if row["floor"]==f.id)
            direct = next((n for d,n in candidates if d<=maximum and line_checked(f,p,self.nodes[n]["position"])),None)
            if direct is not None or not allow_cell_path:
                return direct
            # A camera inside a connected scope can be linked through measured
            # cells even if a straight diagonal to its station is blocked.
            stations = {}
            for distance, node in candidates:
                if distance <= maximum:
                    stations.setdefault(tuple(self.nodes[node]["cell"]), node)
            start = f.index(p)
            queue = [(0., start)]
            costs = {start: 0.}
            while queue:
                distance, cell = heappop(queue)
                if distance != costs[cell]:
                    continue
                if cell in stations:
                    return stations[cell]
                for neighbor, length_m in f.neighbors(cell):
                    total = distance + length_m
                    if total <= maximum and total < costs.get(neighbor, float("inf")):
                        costs[neighbor] = total
                        heappush(queue, (total, neighbor))
            return None
        if not self.floors or min(abs(p[1]-f.y) for f in self.floors)>.22:
            return None
        return nearest(self.nodes,p,maximum)

    def viewpoint(self, ref, location=None):
        p=self.pose(ref)
        anchor=self.floor_anchor(ref,.95)
        if not anchor or ":" not in ref:
            return None
        camera=self.panel(ref)["camera"]
        forward=camera_points(np.array([camera["cx"]]),np.array([camera["cy"]]),np.array([1.]),camera)[0]-camera["position"]
        if location is not None and horizontal(location,p)>.15:
            forward=vector(p,location)
        return {"node":anchor,"frame":ref,"bearing_deg":round(signed_turn([0,0,-1],forward),1)}


    def view_landings(self, ref, anchor):
        """Nearby graph stations for this actual camera pose, not the object centre.

        This is only the preliminary registration of archived viewpoints,
        not an object approach-distance filter. The final geometry-first
        refinement searches independently of these local stations.
        Cache by pose so shared frames are processed only once.
        """
        key=ref.split(":")[0],anchor
        if key not in self._view_landings:
            row=self.nodes[anchor]
            floor=next(f for f in self.floors if f.id==row["floor"])
            pose=self.pose(ref)
            self._view_landings[key]=[
                n for n,r in self.nodes.items()
                if r["floor"]==floor.id and r["adjacent"]
                and floor.contains(floor.index(r["position"]))
                and dist(pose,r["position"])<=.95
                and (n==anchor or line_checked(floor,pose,r["position"]))]
        return self._view_landings[key]

    def depth_visible(self, ref, node, position):
        return self.depth_visible_at(ref, self.nodes[node]["position"], position)

    def _ray_samples(self, ref, point, position):
        record=self.panel(ref)
        camera=record["camera"]
        if is_original(record):
            frame=ref.split(":")[0]
            camera=self.frames[frame]["views"][record["matched_simulator_view"]]["camera"]
        eye=np.asarray(point,dtype=float).copy()
        eye[1]+=camera["position"][1]-self.pose(ref)[1]
        target=np.asarray(position,dtype=float)
        return np.linspace(eye,target,max(2,int(np.ceil(dist(eye,target)/.10))+1))

    def _ray_projection(self, ref, points):
        camera=self.panel(ref)["camera"]
        # Inverse camera quaternion: depth is the camera's forward Z distance.
        local=points-np.asarray(camera["position"],dtype=float)
        axis=-np.asarray(camera["rotation_xyzw"][:3],dtype=float)
        w=camera["rotation_xyzw"][3]
        local=local+2*np.cross(axis,np.cross(axis,local)+w*local)
        z=-local[:,2]
        valid=np.all(np.isfinite(local),axis=1)&(z>.02)
        denom=np.where(valid,z,1.)
        u=np.rint(camera["fx"]*local[:,0]/denom+camera["cx"]).astype(int)
        v=np.rint(camera["cy"]-camera["fy"]*local[:,1]/denom).astype(int)
        return z,u,v,valid

    def _depth_support(self, ref, points):
        """Per-ray-sample measured free space; missing depth is never proof."""
        empty=np.zeros(len(points),dtype=bool)
        if ref in self._missing_depths:
            return empty,False
        try:
            item=self.panel(ref)
            if ref not in self.depths:
                self.depths[ref]=load_depth(relpath(self.root,item["depth"]))
        except (FileNotFoundError, KeyError):
            self._missing_depths.add(ref)
            return empty,False
        depth=self.depths[ref]
        z,u,v,valid=self._ray_projection(ref,points)
        h,width=depth.shape
        valid &= (u>=0)&(u<width)&(v>=0)&(v<h)
        values=np.full(len(points),np.nan)
        values[valid]=depth[v[valid],u[valid]]
        free=valid&np.isfinite(values)&(values>0.)&(z<=values+.10)
        surface=bool(free[-1] and abs(z[-1]-values[-1])<=.10)
        return free,surface

    def depth_visible_at(self, ref, point, position):
        """Single RGB-D view must support the complete sightline and surface."""
        if ref in self._missing_depths:
            return False
        if is_original(self.panel(ref)):
            return self.multi_view_sightline(ref,point,position) is not None
        free,surface=self._depth_support(ref,self._ray_samples(ref,point,position))
        return bool(surface and np.all(free))

    def _visibility_views(self, points, missing):
        """Rank distinct acquired cameras by proximity to uncovered samples and
        their actual field of view, with no distance-based rejection. This is
        a bounded local evidence lookup, not an extra detector or GPT request.
        """
        if not hasattr(self,"_visibility_index"):
            from scipy.spatial import cKDTree
            unique={}
            for frame,row in self.frames.items():
                for view,item in row["views"].items():
                    c=item.get("camera")
                    if c and item.get("depth") and not is_original(item):
                        key=tuple(round(float(x),3) for x in c["position"]+c["rotation_xyzw"])
                        unique.setdefault(key,(frame+":"+view,c["position"]))
            rows=list(unique.values())
            self._visibility_index=(cKDTree([p for _,p in rows]),[r for r,_ in rows]) if rows else (None,[])
        tree,refs=self._visibility_index
        if tree is None or not np.any(missing):
            return []
        # Query endpoints and midpoint of the unsupported portion, rather than
        # requiring the original detection viewpoint to be near the node.
        unknown=points[missing]
        queries=unknown[sorted({0,len(unknown)//2,len(unknown)-1})]
        _,indices=tree.query(queries,k=min(48,len(refs)))
        ranked=[]
        for i in set(np.asarray(indices).reshape(-1)):
            ref=refs[int(i)]
            z,u,v,valid=self._ray_projection(ref,points)
            c=self.panel(ref)["camera"]
            width=c.get("width",round(2*c["cx"]+1));height=c.get("height",round(2*c["cy"]+1))
            count=int(np.count_nonzero(missing&valid&(u>=0)&(u<width)&(v>=0)&(v<height)))
            if count:
                ranked.append((-count,dist(c["position"],unknown[0]),ref))
        return [ref for _,_,ref in sorted(ranked)[:16]]

    def multi_view_sightline(self, ref, point, position):
        """Verify a detected surface in its own RGB-D frame, then combine
        free-space samples from other acquired views to cover the sightline.
        No floor-level object ray, no old-camera-to-node distance cutoff.
        """
        if ref in self._missing_depths:
            return None
        points=self._ray_samples(ref,point,position)
        free,surface=self._depth_support(ref,points)
        if not surface:
            return None
        evidence=[ref]
        if is_original(self.panel(ref)):
            # Original depth proves the object surface only. The robot's
            # sightline must be supported by actual simulator observations.
            free[:-1]=False
        if np.all(free):
            return evidence
        for other in self._visibility_views(points,~free):
            if other==ref:
                continue
            supported,_=self._depth_support(other,points)
            if np.any(supported&~free):
                free |= supported
                evidence.append(other)
            if np.all(free):
                return evidence
        return None

    def visible_approaches(self, position, views, detections=()):
        """Keep the old closest visible primary, plus diverse local landings.

        This is the legacy visual seed pass, not the final physical coverage.
        Extent and spacing only control its visual representatives. Large-object
        physical alternatives are completed independently in approach_refine.
        """
        if position is None or not views:
            return []
        surfaces=defaultdict(list)
        bounds=[]
        for detection in detections:
            values=detection.get("values",{})
            point=values.get("center_xyz")
            if point is not None and detection.get("frame"):
                surfaces[detection["frame"]].append(point)
            box=np.asarray(values.get("bounds_xyz"),dtype=float)
            if box.shape==(2,3) and np.all(np.isfinite(box)) and np.all(box[0]<=box[1]):
                bounds.append(box[:,[0,2]])
        center=np.asarray(position,dtype=float)[[0,2]]
        if bounds:
            # Robust multi-view footprint: tolerate a single noisy depth box.
            lo=np.quantile([b[0] for b in bounds],.10,axis=0)
            hi=np.quantile([b[1] for b in bounds],.90,axis=0)
        else:
            points=[np.asarray(p,dtype=float)[[0,2]] for seq in surfaces.values() for p in seq
                    if len(p)==3 and np.all(np.isfinite(p))]
            lo,hi=(np.quantile(points,[.10,.90],axis=0) if points else (center,center))
        # Keep the single landing for small objects. Larger fused instances
        # need a generous map-side budget: their valid landings may span
        # several sides, even though the runtime action list remains capped.
        # This is a count budget, not a spacing or visibility threshold.
        extent=float(np.max(hi-lo))
        budget=1 if extent<=.75 else min(24,ceil(extent/.20))
        direct=defaultdict(list); nearby=defaultdict(list)
        for view in views:
            ref,anchor=view["frame"],view["node"]
            for node in self.view_landings(ref,anchor):
                (direct if node==anchor else nearby)[node].append(ref)

        def supported(node, role):
            if direct[node]:
                ref=min(direct[node],key=lambda r:(dist(self.pose(r),self.nodes[node]["position"]),r))
                method="registered_observation"
            else:
                ref=next((r for r in dict.fromkeys(nearby[node])
                          if any(self.depth_visible(r,node,p)
                                 for p in surfaces.get(r,[position]))),None)
                if ref is None:
                    return None
                method="rgbd_sightline"
            return approach_fact(self.nodes,position,node,
                evidence_ref=ref,visibility_method=method,approach_role=role,
                observation_offset_m=round(dist(self.pose(ref),self.nodes[node]["position"]),3),
                status="observation_supported_landing")

        candidates=sorted(direct.keys()|nearby.keys(),
                          key=lambda n:(horizontal(position,self.nodes[n]["position"]),n))
        selected=[]
        for node in candidates:
            if (target:=supported(node,"primary")) is not None:
                selected.append(target)
                break
        if not selected or budget==1:
            return selected

        # Prefer points close to the measured footprint, not distant stations
        # that happen to see a large object. No maximum object distance gate.
        def xz(node):
            return np.asarray(self.nodes[node]["position"],dtype=float)[[0,2]]
        def surface(node):
            return np.clip(xz(node),lo,hi)
        def diverse(node, other):
            p,q=xz(node),xz(other)
            if dist(p,q)<.55:
                return False
            # Do not let a different footprint projection bypass directional
            # suppression: inner and outer landings on one ray are redundant.
            a,b=p-center,q-center
            scale=np.linalg.norm(a)*np.linalg.norm(b)
            return scale>1e-6 and float(np.dot(a,b))/scale<cos(radians(APPROACH_DIRECTION_DEG))

        primary=selected[0]["node"]
        for node in sorted((n for n in candidates if n!=primary),
                           key=lambda n:(dist(xz(n),surface(n)),
                                         horizontal(position,self.nodes[n]["position"]),n)):
            if not all(diverse(node,t["node"]) for t in selected):
                continue
            if (target:=supported(node,"alternative")) is not None:
                selected.append(target)
                if len(selected)>=budget:
                    break
        return selected


def best_position(points):
    if not points:
        return None
    best=max(points,key=lambda p:sum(dist(p,q)<.75 for q in points))
    consistent=[q for q in points if dist(best,q)<.75]
    return np.median(consistent,axis=0).tolist()


def project_on_path(path, point, *, height_aware=False, min_s=0., max_s=float("inf")):
    """Measure x/z projection onto the active polyline, with arc lengths in meters."""
    best=None;best_rank=None
    offset=0.
    for a,b in zip(path,path[1:]):
        if offset>max_s: break
        ab=vector(a,b)
        normal=float(ab[0]**2+ab[2]**2)
        segment=dist(a,b)
        if normal>.000001 and offset+segment>=min_s and offset<=max_s:
            delta=vector(a,point)
            lo=max(0.,(min_s-offset)/segment)
            hi=min(1.,(max_s-offset)/segment)
            t=float(np.clip((delta[0]*ab[0]+delta[2]*ab[2])/normal,lo,hi))
            projected=(np.asarray(a)+t*ab).tolist()
            gap=horizontal(projected,point)
            candidate=(gap,offset+t*segment,projected,a,b)
            rank=(dist(projected,point),candidate[1]) if height_aware else candidate[:2]
            if best_rank is None or rank<best_rank:
                best=candidate;best_rank=rank
        offset+=segment
    return best



def _prepared_projection(path):
    """Reuse exact segment geometry for all point projections onto one route.

    Like project_on_path with its default unbounded arc interval, including
    its horizontal/height-aware rank and first-segment tie breaking.
    The path is fixed for the lifetime of this closure.
    """
    if any(np.asarray(p).dtype != np.float64 or not np.isfinite(p).all() for p in path):
        return lambda point, **kwargs: project_on_path(path,point,**kwargs)
    segments = []
    offset = 0.
    for a,b in zip(path,path[1:]):
        ab = vector(a,b)
        normal = float(ab[0]**2+ab[2]**2)
        segment = dist(a,b)
        if normal > .000001:
            segments.append((a,b,tuple(map(float,a)),tuple(map(float,ab)),normal,segment,offset))
        offset += segment

    # Long routes dominate the expanded Blink pool. Vectorize the distance
    # screening, then evaluate the original scalar arithmetic for every
    # near-tie (including shared endpoints), preserving arc/tie ordering.
    # Short routes are faster with the existing scalar loop.
    if len(segments) >= 16:
        starts=np.asarray([seg[2] for seg in segments],dtype=np.float64)
        deltas=np.asarray([seg[3] for seg in segments],dtype=np.float64)
        normals=np.asarray([seg[4] for seg in segments],dtype=np.float64)
        scale=max(1.,float(np.max(np.abs(starts))),float(np.max(np.abs(deltas))))
    else:
        starts=deltas=normals=None
        scale=1.

    def project(point, *, height_aware=False):
        px,py,pz = map(float,point)
        if not all(np.isfinite((px,py,pz))):
            return project_on_path(path,point,height_aware=height_aware)
        selected=segments
        if starts is not None:
            # No squared distances: use hypot to avoid numerical overflow.
            magnitude=max(scale,abs(px),abs(py),abs(pz))
            if magnitude < 1e100:
                delta=np.asarray([px,py,pz])-starts
                t=np.clip((delta[:,0]*deltas[:,0]+delta[:,2]*deltas[:,2])/normals,0.,1.)
                relative=(starts+t[:,None]*deltas)-np.asarray([px,py,pz])
                approximate=np.hypot(relative[:,0],relative[:,2])
                if height_aware:
                    approximate=np.hypot(approximate,relative[:,1])
                # A deliberately conservative absolute error envelope around
                # the vector minimum includes all numerically tied segments.
                best_distance=float(np.min(approximate))
                tolerance=1e-10*max(magnitude,best_distance)
                if np.isfinite(best_distance) and np.isfinite(tolerance):
                    selected=[segments[int(i)] for i in np.flatnonzero(approximate<=best_distance+tolerance)]
        best = best_rank = None
        for a,b,(ax,ay,az),(dx,dy,dz),normal,segment,offset in selected:
            t = min(1.,max(0.,((px-ax)*dx+(pz-az)*dz)/normal))
            projected = [ax+t*dx,ay+t*dy,az+t*dz]
            gap = horizontal(projected,point)
            s = offset+t*segment
            rank = (dist(projected,point),s) if height_aware else (gap,s)
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best = (gap,s,projected,a,b)
        return best
    return project


def route_entity_ids(data,path,node_ids,geometry_edges=()):
    """Fast conservative entity shortlist. Cached edge indexes apply only to exact paths."""
    entities=data["semantic"]["entities"];nodes=data["geometry"]["nodes"];edges=data["geometry"]["edges"]
    if geometry_edges and all(e in edges and "nearby_entity_ids" in edges[e] for e in geometry_edges):
        original=route_points(edges,geometry_edges)
        if len(original)==len(path) and all(dist(a,b)<1e-7 for a,b in zip(original,path)):
            ids={eid for e in geometry_edges for eid in edges[e]["nearby_entity_ids"]}
            # Runtime overlays were not present at freeze time.
            ids.update(eid for eid,obj in entities.items() if obj.get("source")=="live_rgbd_detector")
            return sorted(ids & entities.keys())
    lo=np.min(path,axis=0);hi=np.max(path,axis=0);via=set(node_ids)
    def near(p):
        return (lo[0]-1.1<=p[0]<=hi[0]+1.1 and lo[2]-1.1<=p[2]<=hi[2]+1.1 and lo[1]-1.62<=p[1]<=hi[1]+1.62)
    return [eid for eid,obj in entities.items() if (obj.get("threshold") in nodes and near(nodes[obj["threshold"]]["position"])) or
            (obj["position"] is not None and near(obj["position"])) or
            ((obj["position"] is None or point_only(obj)) and any(v["node"] in via for v in obj.get("views",[]))) or
            (point_only(obj) and any(t["node"] in via for t in obj.get("targets",[])))]


def route_evidence(data,path,node_ids,geometry_edges=(),*,flight_edges=None,prepare_projection=False):
    """Recompute events on the exact execution path after smoothing or trimming."""
    if len(path)<2:
        return []
    nodes=data["geometry"]["nodes"]
    entities=data["semantic"]["entities"]
    result=[]
    via_nodes=set(node_ids)
    from .compact_map import PROTOCOL as COMPACT_MAP
    compact=data.get("source",{}).get("navigation_map_protocol")==COMPACT_MAP
    project=(_prepared_projection(path) if prepare_projection else
             lambda point, **kwargs: project_on_path(path,point,**kwargs))
    total=length(path)
    vertical=route_elevation_summary(nodes,data["geometry"]["edges"],geometry_edges,path,flight_edges=flight_edges)
    if vertical:
        label={"up":"ascend stairs or ramp","down":"descend stairs or ramp",
               "up_and_down":"ascending and descending passage"}[vertical["direction"]]
        result.append({"type":"elevation_transition","label":label,"s_m":total,
                       "confidence":"verified_elevation_geometry",**vertical})
    member_regions=None
    for n in node_ids:
        row=nodes[n]
        where=project(row["position"],height_aware=True)
        if where is None or where[0]>.39:
            continue
        if member_regions and row["regions"] and member_regions!=row["regions"]:
            result.append({"type":"enter_region","label":data["semantic"]["regions"][row["regions"][0]]["label"],
                           "region":row["regions"][0],"s_m":where[1],"confidence":"map_inferred"})
        if row["regions"]:
            member_regions=row["regions"]
    portal_events = list(route_portal_events(data,geometry_edges,project))
    if data.get("source",{}).get("official_training_only") is True:
        for event in portal_events:
            event["confidence"] = "official_annotation_and_navmesh"
    result.extend(portal_events)
    for eid in route_entity_ids(data,path,node_ids,geometry_edges):
        obj=entities[eid]
        if not compact and (obj.get("requires_instance_review") or obj.get("status") in {"rejected","uncertain"}
                or core_risk_needs_visual_review(obj,sam31=data.get("source",{}).get("object_label_source")=="sam31_fixed")):
            continue
        # Candidates remain searchable; do not advertise them as ordinary verified
        # route landmarks before semantic support. GPT-reviewed objects retain their role.
        if not compact and ((obj.get("detector_evidence",{}).get("tier")=="candidate"
                or obj.get("requires_gpt_confirmation",False))
                and obj.get("status") not in {"confirmed","corrected","gpt_observed"}):
            continue
        if obj["category"]=="door" and obj.get("threshold"):
            threshold=nodes[obj["threshold"]]["position"]
            where=project(threshold,height_aware=True)
            if where and where[0]<=.28 and .10<where[1]<total-.07:
                result.append({"type":"cross_portal","label":obj["name"],"entity":eid,"s_m":where[1],
                               "confidence":"projected_threshold","side":direction(signed_turn(
                               vector(where[3],where[4]),vector(where[2],obj["position"] or threshold)))})
            continue
        if point_only(obj):
            target=next((t for t in obj.get("targets",[]) if t["node"] in via_nodes
                         and t.get("physical_proximity_method")==POINT_RAY),None)
            if target:
                where=project(nodes[target["node"]]["position"],height_aware=True)
                if where and where[0]<.4:
                    result.append({"type":"near_point_estimate",
                                   "label":obj["name"],"entity":eid,"s_m":where[1],
                                   "confidence":"approximate_point_approach","requires_visual_confirmation":True})
                    continue
        if obj["position"] is None or point_only(obj):
            viewpoints=[x for x in obj.get("views",[]) if x["node"] in node_ids]
            if viewpoints:
                where=project(nodes[viewpoints[0]["node"]]["position"],height_aware=True)
                if where and where[0]<.4:
                    result.append({"type":"visible_landmark","label":obj["name"],"entity":eid,"s_m":where[1],
                                   "confidence":"view_only"})
            continue
        # The early gate is an exact necessary condition of the existing
        # route-support predicate; only the offline-map navigation fast path
        # uses it. An endpoint exception still requires the same arc test.
        require_support=data.get("schema_version",0)>=5
        early_gate=prepare_projection and require_support
        def endpoint_supported():
            return any(t.get("approach_quality") in {None,"near"} and t["node"] in nodes and
                       horizontal(path[-1],nodes[t["node"]]["position"])<=.30 for t in obj.get("targets",[]))
        def route_supported():
            supporting={v["node"] for v in obj.get("views",[])}|{t["node"] for t in obj.get("targets",[]) if t.get("approach_quality") not in {"candidate_near","candidate_fallback"}}
            return bool(supporting.intersection(via_nodes))
        if early_gate:
            end_possible=endpoint_supported()
            if not end_possible and not route_supported():
                continue
        where=project(obj["position"])
        if where is None or where[0]>1.10 or abs(where[2][1]-obj["position"][1])>1.62:
            continue
        end=(end_possible if early_gate else endpoint_supported()) and where[1]>=total-.26
        if where[1]<.13 and not end:
            continue
        # A nearby projection alone can confuse objects behind a wall. Require
        # an observed viewpoint or a verified approach along real frozen routes.
        if require_support and not (end or route_supported()): continue
        side=direction(signed_turn(vector(where[3],where[4]),vector(where[2],obj["position"])))
        result.append({"type":"approach_landmark" if end else "pass_landmark","label":obj["name"],
                       "entity":eid,"s_m":where[1],"side":side,
                       "confidence":("official_geometry_proximity" if data.get("source",{}).get("official_training_only") is True
                                     else "verified_approach" if end else "archived_map_proximity")})
    arc=0.
    for a,b,c in zip(path,path[1:],path[2:]):
        arc+=dist(a,b)
        before,after=vector(a,b),vector(b,c)
        turn=signed_turn(before,after)
        if abs(turn)>=34 and min(dist(a,b),dist(b,c))>=.27:
            result.append({"type":"turn","label":direction(turn),"s_m":arc,"confidence":"geometry"})
    selected={}
    for event in sorted(result,key=lambda r:r["s_m"]):
        event["s_m"]=round(float(np.clip(event["s_m"],0,total)),4)
        key=(event["type"],event.get("entity",event.get("portal",event.get("region",event["label"]))),round(event["s_m"]*3) if event["type"]=="turn" else None)
        selected.setdefault(key,event)
    return list(selected.values())


def rebuild_semantics(result, floors, *, retained_base_anchors=(), require_object_regions=False, objects_already_bound=False,
                      relation_enricher=None):
    nodes=result["geometry"]["nodes"];edges=result["geometry"]["edges"]
    regions=result["semantic"]["regions"];entities=result["semantic"]["entities"]
    restore_entity_approaches(entities)
    if not objects_already_bound:
        bind_object_regions(result, floors, require_bound=require_object_regions)
    layers = {f.id: f for f in floors}
    for r in regions.values(): r["entities"]=[];r["portals"]=[]
    for n in nodes.values():
        n["entities"]=[];n.pop("observation_entities",None)
    from .landmark_mapping import landmark_extent, LANDMARK_PROTOCOL
    for eid,obj in entities.items():
        if (obj.get("vlm_annotation") or {}).get("protocol") == LANDMARK_PROTOCOL:
            obj["landmark_extent"] = landmark_extent(obj)
        obj["connections"]=[]
        if obj.get("status")=="rejected":
            obj["targets"]=[];obj["threshold"]=None;obj["connections"]=[]
            continue
        if point_only(obj):
            bind_point(obj, nodes, layers, result.get("frames", {}))
        if obj.get("region") in regions: regions[obj["region"]]["entities"].append(eid)
        for n in {t["node"] for t in obj["targets"]}|{v["node"] for v in obj["views"]}:
            if n in nodes: nodes[n]["entities"].append(eid)
    # Only refine the primary point of trusted objects; preserve the
    # original semantic evidence and trust classes.
    result.setdefault("semantic_observation_audit", {})["entity_proximity"] = prefer_closer_verified_bindings(
        nodes, edges, entities, set(result.get("decision_graph",{}).get("nodes",[])))
    result["semantic"]["relations"]=bind_automatic_relations(nodes,edges,entities,regions)
    portal_anchors=bind_structural_portals(result)
    if relation_enricher is not None:
        relation_enricher(result)
    refresh_dimensions(nodes,edges,entities)
    return rebuild_route_graph(result, retained_base_anchors=retained_base_anchors, portal_anchors=portal_anchors)


def rebuild_route_graph(result, *, retained_base_anchors=(), portal_anchors=(), additional_object_anchors=()):
    nodes, edges = result["geometry"]["nodes"], result["geometry"]["edges"]
    regions, entities = result["semantic"]["regions"], result["semantic"]["entities"]
    # Freeze short-edge evidence before assembling high-level routes. Runtime
    # reprojects onto an altered/smoothed path rather than reusing stale directions.
    for eid,edge in edges.items():
        via=[edge["from"],edge["to"]]
        edge["nearby_entity_ids"]=route_entity_ids(result,edge["path"],via)
        edge["events"]=route_evidence(result,edge["path"],via,[eid])
    fixed=result["source"].get("object_label_source") in {"yoloe_fixed","sam31_fixed"}
    if fixed:
        result["source"]["landmark_hierarchy_protocol"]=LANDMARK_HIERARCHY_PROTOCOL
        result["source"]["core_landmark_policy"]=CORE_LANDMARK_POLICY
    layered=result["source"].get("landmark_hierarchy_protocol")==LANDMARK_HIERARCHY_PROTOCOL
    def high_events(route,points):
        events=route_evidence(result,points,[edges[route[0]]["from"],*[edges[e]["to"] for e in route]],route)
        if layered:
            events=[e for e in events if e["type"]=="cross_portal" or "entity" not in e or
                    entities[e["entity"]].get("navigation_role")=="global_landmark"]
        return events
    result["decision_graph"]=decision_graph(nodes,edges,entities,high_events,
        region_anchors={rid:r["anchors"] for rid,r in regions.items()} if layered else None,
        mandatory_region_anchors=list(portal_anchors)+([n for r in regions.values() for n in r["anchors"]]
        if result["source"].get("region_partition_protocol")==GLOBAL_REGION_PROTOCOL else []),
        core_landmarks=fixed, retained_base_anchors=retained_base_anchors,
        additional_object_anchors=additional_object_anchors,
        sam31_landmarks=result["source"].get("object_label_source")=="sam31_fixed")
    return result


def make_entity(eid, name, category, aliases, pos, refs, observer, status, source, confidence=None,
                *, detections=()):
    is_point=any(point_only(d.get("values", {})) for d in detections)
    views=[v for ref in refs if ":" in ref and (v:=observer.viewpoint(ref,pos))]
    if is_point:
        targets=point_approach(observer.nodes,views,pos,
                               floors={f.id:f for f in observer.floors} if hasattr(observer,"floors") else None,
                               poses=captured_poses(refs,getattr(observer,"frames",{})),refs=refs)
    else:
        targets=observer.visible_approaches(pos,views,detections)
    near=targets[0]["node"] if targets else None
    # Region ownership is recomputed from XYZ and the actual semantic cells
    # in rebuild_semantics, independently of these visible navigation nodes.
    return {"name":name,"category":category,"aliases":aliases,"region":None,"position":pos,
            "anchor":near,"views":views,"targets":targets,
            "evidence_refs":list(dict.fromkeys(refs)),"threshold":None,"connections":[],
            "source":source,"status":status,"confidence":confidence,"attributes":{},
            **({"localization_mode":POINT_MODE,"localization_quality":"approximate" if pos is not None else "view_only"} if is_point else {})}


from ..performance import timed

@timed("automatic_evidence")
def build_automatic_evidence(old,capture,traces, *, region_mode="physical"):
    """Generate geometry-derived region IDs and retain independent object instances."""
    result=deepcopy(old);result["schema_version"]=7
    result["source"]["region_naming_protocol"]=REGION_NAMING_PROTOCOL
    result["source"]["object_approach_protocol"]="observed_visibility_multi_landing_v2"
    if old["source"].get("object_vocabulary_protocol")==OBJECT_PROTOCOL:
        result["source"]["landmark_hierarchy_protocol"]=LANDMARK_HIERARCHY_PROTOCOL
    nodes=result["geometry"]["nodes"];floors=[Floor.load(r) for r in result["floor_maps"]]
    observer=Observations(result["frames"],capture,nodes,floors)
    if region_mode=="frozen":
        regions=result["semantic"]["regions"]
    else:
        if region_mode not in {"physical","watershed"}:raise ValueError("unknown region mode")
        regions=geometry_review_scopes(floors,nodes) if region_mode=="physical" else partition_regions(floors,nodes)
        votes=defaultdict(Counter)
        for frame,record in result["frames"].items():
            anchor=observer.floor_anchor(frame,.95)
            if anchor:
                rid=nodes[anchor]["regions"][0]
                regions[rid]["evidence_refs"].extend(f"{frame}:{view}" for view,item in record["views"].items() if item.get("rgb_role")!="geometry_only")
        for t in traces:
            for d in t["decisions"]:
                frame=d["frame"];choice=d.get("choice",{});label=choice.get("room")
                anchor=observer.floor_anchor(frame,.95)
                if label and anchor:
                    try:
                        fields=region_fields(label,choice.get("room_features",[]))
                    except ValueError:
                        # Legacy capture may contain prose; final review re-labels it.
                        continue
                    votes[nodes[anchor]["regions"][0]][(fields["category"],tuple(fields["features"]))]+=1
        for rid,r in regions.items():
            if region_mode=="watershed" and votes[rid]:
                (category,features),_=votes[rid].most_common(1)[0]
                r.update(**region_fields(category,list(features)),status="visual_label_provisional",
                         source="geometry_and_online_gpt_cue")
    entities={}
    atomic=old["source"].get("object_vocabulary_protocol")==OBJECT_PROTOCOL
    for eid,obj in old["semantic"]["entities"].items():
        if atomic and object_category(obj["category"]) is None:
            continue
        if not atom(obj["category"]) and obj.get("source","").startswith("codex"):
            continue
        name=obj["category"]
        row=make_entity(eid,name,obj["category"],[a for a in obj.get("aliases",[]) if atom(a)],obj["position"],
            obj["evidence_refs"],observer,obj.get("semantic_status","unconfirmed_detection"),
            obj.get("source","detector"),obj.get("confidence"),detections=obj.get("detections",[]))
        row["detections"]=obj.get("detections",[])
        if "detector_evidence" in obj:
            row["detector_evidence"]=obj["detector_evidence"]
        if "merged_entity_ids" in obj:
            row["merged_entity_ids"]=obj["merged_entity_ids"]
        if "glass_distance_supports" in obj:
            row["glass_distance_supports"]=deepcopy(obj["glass_distance_supports"])
        for key in ("vlm_annotation", "review_evidence", "mask_geometry_evidence", "gpt_object_review"):
            if key in obj:
                row[key] = deepcopy(obj[key])
        row["instance_observations"]=len(set(row["evidence_refs"]))
        row["representative_views"]=representative_refs(row)
        entities[eid]=row
    if region_mode=="frozen":
        result["semantic"].update(entities=entities,relations={})
    else:
        result["semantic"]={"regions":regions,"entities":entities,"relations":{}}
    return rebuild_semantics(result,floors)


def bind_approach_pins(row, patch, observer, edges):
    """Attach semantic positions only to observed, connected floor landing points."""
    if point_only(row):
        return
    for record in patch.get("approach_pins",[]):
        mark=record["pin"]
        anchor=observer.floor_anchor(mark,.52)
        view_node=observer.floor_anchor(mark[0],.95)
        if not anchor or not view_node:
            continue
        reachable,_=graph_distances(observer.nodes,edges,view_node)
        if anchor not in reachable or observer.nodes[anchor]["floor"]!=observer.nodes[view_node]["floor"]:
            continue
        kind=record["kind"]
        # The floor pixel must also be locally associated with the observed object.
        if row["position"] is not None and horizontal(row["position"],observer.nodes[anchor]["position"])>2.5:
            continue
        if not any(t["node"]==anchor and t["kind"]==kind for t in row["targets"]):
            row["targets"].append(approach_fact(observer.nodes,row["position"],anchor,kind,
                status="verified_floor_pin_with_visual_relation",evidence_ref=mark[0],image_pin=mark[1:]))


@timed("final_evidence")
def build_geometry_evidence(auto, review, capture, traces, *, region_reviewer=None, online_state=None):
    """Apply GPT's semantic deltas, then refine landings on frozen free space."""
    validate_detector_owned_objects(review, auto)
    result=deepcopy(auto);nodes=result["geometry"]["nodes"]
    floors=[Floor.load(r) for r in result["floor_maps"]]
    observer=Observations(result["frames"],capture,nodes,floors)
    regions=result["semantic"]["regions"];entities=result["semantic"]["entities"]
    restore_entity_approaches(entities)
    if result["source"].get("station_review_protocol") and review["region_updates"]:
        raise ValueError("object review cannot change frozen rooms")
    for rid,patch in review["region_updates"].items():
        regions[rid].update(**region_fields(patch["category"],patch.get("features",[])),status=patch["status"],
                           label_evidence=patch["evidence_refs"],source="geometry_and_gpt_review")
    atomic=result["source"].get("object_vocabulary_protocol")==OBJECT_PROTOCOL
    excluded={}
    for eid,patch in review["entity_updates"].items():
        row=entities[eid]
        category=patch.get("category",row["category"])
        if atomic and (patch["status"]=="rejected" or object_category(category) is None):
            excluded[eid]={"category":category,"reason":
                           "gpt_rejected" if patch["status"]=="rejected" else "non_object_review_correction"}
            del entities[eid]
            continue
        row.update(status=patch["status"],review_evidence=patch["evidence_refs"])
        if result["source"].get("targeted_object_review", {}).get("mode") == "native_mask_batches":
            row["gpt_object_review"] = patch["status"]
            if patch["status"] == "confirmed":
                row["requires_gpt_confirmation"] = False
        if patch["status"]!="rejected":
            for key in ("category","aliases","attributes","navigation_role"):
                if key in patch and not (key=="aliases" and result["source"].get("object_label_source") in {"yoloe_fixed", "sam31_fixed"}):
                    row[key]=patch[key]
            if atomic:
                # Preserve the exact detector-owned label, including older
                # frozen prompt vocabularies; only mixed-mode corrections normalize.
                if result["source"].get("object_label_source") not in {"yoloe_fixed", "sam31_fixed"}:
                    row["category"]=object_category(row["category"])
                row["aliases"]=[a for a in row["aliases"] if object_category(a)]
            row["name"]=row["category"]
            row["semantic_source"]="gpt_review"
        if "threshold" in patch:
            row["threshold"]=observer.floor_anchor(patch["threshold"],.52)
            if row["threshold"]:
                row["targets"].append({"kind":"threshold","node":row["threshold"],"status":"verified_floor_pick"})
        if patch["status"]!="rejected":
            bind_approach_pins(row,patch,observer,result["geometry"]["edges"])
    for eid,patch in review["new_entities"].items():
        if atomic and object_category(patch["category"]) is None:
            excluded[eid]={"category":patch["category"],"reason":"non_object_review_addition"}
            continue
        refs=[mark[0] for mark in patch["pins"]]
        pos=best_position([p for mark in patch["pins"] if (p:=observer.project(mark)) is not None])
        category=object_category(patch["category"]) if atomic else patch["category"]
        aliases=[a for a in patch.get("aliases",[]) if not atomic or object_category(a)]
        row=make_entity(eid,category,category,aliases,pos,refs,
                        observer,"gpt_observed" if pos is not None else "view_only","gpt_review_and_sensor_depth")
        row["attributes"]=patch.get("attributes",{})
        if "navigation_role" in patch:
            row["navigation_role"]=patch["navigation_role"]
        row["visual_pins"]=patch["pins"]
        if "threshold" in patch:
            row["threshold"]=observer.floor_anchor(patch["threshold"],.52)
            if row["threshold"]:
                row["targets"].append({"kind":"threshold","node":row["threshold"],"status":"verified_floor_pick"})
        bind_approach_pins(row,patch,observer,result["geometry"]["edges"])
        row["instance_observations"]=len(set(row["evidence_refs"]))
        row["representative_views"]=representative_refs(row)
        entities[eid]=row
    require_bound=result["source"].get("object_label_source")=="sam31_fixed"
    bind_object_regions(result, floors, require_bound=require_bound)
    if region_reviewer is not None and require_bound:
        region_reviewer(result)
    # Native region ownership and any explicitly enabled legacy repair
    # have finished. Only now enrich the canonical objects, before deriving
    # navigation targets or route evidence; bind_object_regions would erase
    # these fallbacks if called after the transfer.
    relation_enricher=None
    if online_state is not None:
        from .online_semantic_transfer import PROTOCOL,transfer_online_entities,transfer_online_relations
        plan=transfer_online_entities(result,online_state)
        def relation_enricher(current):
            summary=transfer_online_relations(current,online_state,plan)
            current["source"]["online_semantic_transfer_summary"]=summary
            current["source"]["online_semantic_transfer_protocol"]=PROTOCOL
    refine_object_approaches(result, floors, observer)
    rebuild_semantics(result,floors,require_object_regions=require_bound,objects_already_bound=True,
                      **({"relation_enricher":relation_enricher} if relation_enricher is not None else {}))
    for index,row in enumerate(review.get("relations",[])):
        if any(x not in regions and x not in entities for x in (row["subject"],row["object"])): continue
        if any(entities.get(x,{}).get("status")=="rejected" for x in (row["subject"],row["object"])): continue
        result["semantic"]["relations"][f"visual:{index}"]={**row,"status":"gpt_visual_relation","edges":[]}
    result["semantic_observation_audit"]={**result.get("semantic_observation_audit",{}),
        "semantic_complete":False,"reviewed_regions":len(review["region_updates"]),
        "reviewed_entities":len(review["entity_updates"]),
        "gpt_added_entities":sum(eid in entities for eid in review["new_entities"]),
        "excluded_review_entities":excluded,
        "retained_unconfirmed":sum(o["status"] not in {"confirmed","corrected","gpt_observed","rejected"} for o in entities.values()),
        "feature_based_regions":sum(r["category"] in GENERIC and bool(r.get("features")) for r in regions.values()),
        "regions_without_visual_evidence":sum(not r["evidence_refs"] for r in regions.values())}
    return result


def summarize(data):
    objects=data["semantic"]["entities"]
    near=lambda obj: [t for t in obj["targets"] if t.get("approach_quality") in {None,"near"}]
    return {"geometry_nodes":len(data["geometry"]["nodes"]),"geometry_edges":len(data["geometry"]["edges"]),
            "decision_nodes":len(data["decision_graph"]["nodes"]),"decision_edges":len(data["decision_graph"]["edges"]),
            "elevation_connectors":sum(len(n.get("elevation_connections",[])) for n in data["geometry"]["nodes"].values())//2,
            **({"global_landmarks":sum(o.get("navigation_role")=="global_landmark" for o in objects.values()),
                "local_objects":sum(o.get("navigation_role")=="local_object" for o in objects.values())}
               if data["source"].get("landmark_hierarchy_protocol")==LANDMARK_HIERARCHY_PROTOCOL else {}),
            "entities":len(objects),"localized_entities":sum(obj["position"] is not None and not point_only(obj) for obj in objects.values()),
            "point_only_entities":sum(point_only(obj) for obj in objects.values()),
            "approximate_point_entities":sum(point_only(obj) and obj["position"] is not None for obj in objects.values()),
            "view_only_point_entities":sum(point_only(obj) and obj["position"] is None for obj in objects.values()),
            "observed_viewpoints":sum(len(obj["views"]) for obj in objects.values()),
            "approach_positions":sum(len(near(obj)) for obj in objects.values()),
            "candidate_approach_positions":sum(t.get("approach_quality") in {"candidate_near","candidate_fallback"}
                                                for obj in objects.values() for t in obj["targets"]),
            "observation_only_positions":sum(t.get("approach_quality") in {"observation_only","fallback_visible"}
                                             for obj in objects.values() for t in obj["targets"]),
            "multi_approach_entities":sum(len({t["node"] for t in near(obj)})>1 for obj in objects.values()),
            "alternative_approach_positions":sum(t.get("approach_role")=="alternative"
                                               for obj in objects.values() for t in near(obj)),
            **({"approach_refinement":data["semantic_observation_audit"]["approach_refinement"]}
               if "approach_refinement" in data.get("semantic_observation_audit",{}) else {}),
            **({"entity_proximity":data["semantic_observation_audit"]["entity_proximity"]}
               if "entity_proximity" in data.get("semantic_observation_audit",{}) else {}),
            "regions":[{"id":k,"label":v["label"],"navigable_nodes":len(v["nodes"])} for k,v in data["semantic"]["regions"].items()],
            **({"region_groups":[{"id":k,"label":v["label"],"children":v["children"],
                                 "navigable_nodes":len(v["nodes"])} for k,v in data["semantic"]["region_groups"].items()]}
               if "region_groups" in data["semantic"] else {}),
            "portal_connections":sum(len(obj["connections"])==2 for obj in objects.values())+len(data["semantic"].get("portals",{})),
            "structural_portals":len(data["semantic"].get("portals",{})),
            "relations_by_type":{t:sum(r["type"]==t for r in data["semantic"]["relations"].values())
                                 for t in sorted({r["type"] for r in data["semantic"]["relations"].values()})}}


def validate_frozen_rooms(old, result):
    """Keep the partition and original stations fixed while adding object approaches."""
    frozen = old["semantic"]["regions"]
    current = result["semantic"]["regions"]
    original = old["geometry"]["nodes"]
    nodes = result["geometry"]["nodes"]
    if current.keys() != frozen.keys():
        raise ValueError("object processing changed frozen room identities")
    added = nodes.keys() - original.keys()
    for rid, room in frozen.items():
        row = current[rid]
        count = len(room["nodes"])
        if (any(row[key] != room[key] for key in ("category", "cells", "floor", "status"))
                or row["nodes"][:count] != room["nodes"]):
            raise ValueError("object processing changed frozen room memberships: " + rid)
        for key in room["nodes"]:
            if key not in nodes or any(nodes[key][k] != original[key][k] for k in ("floor", "cell", "regions")):
                raise ValueError("object processing changed frozen station: " + key)
        extra = row["nodes"][count:]
        if not extra:
            continue
        cells = set(map(tuple, room["cells"]))
        for key in extra:
            if key not in added:
                raise ValueError("unexpected station in frozen room: " + key)
            node = nodes[key]
            if (node.get("generated_for_approach") is not True
                    or node["regions"] != [rid] or node["floor"] != room["floor"]
                    or tuple(node["cell"]) not in cells):
                raise ValueError("invalid approach station in frozen room: " + key)
            added.remove(key)
    if added:
        raise ValueError("unassigned approach stations: " + str(sorted(added)))


@timed("final_map")
def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map",required=True)
    p.add_argument("--config",default="configs/main.json")
    p.add_argument("--output",required=True)
    args=p.parse_args(argv)
    from ..run_identity import require_current_revision
    old=read_json(args.map)
    revision=require_current_revision(old["source"])
    capture=Path(old["capture_root"])
    require_current_revision(read_json(capture/"capture.json"),revision)
    traces=read_traces(capture/"teacher_trajectories.jsonl")
    dest=Path(args.output)
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/"map.json").exists():
        raise FileExistsError(dest/"map.json")
    audit=old.get("exploration_audit") or {}
    if (old["settings"].get("geometry_mode")!="sensor_connected"
            or audit.get("reference_used") is not False
            or not audit.get("ready")
            or old["source"].get("uses_reference_geometry") is not False
            or old["source"].get("task_mapping_protocol")!="task_integrated_semantic_then_global_v3"
            or audit.get("completion_claim")!="task_integrated_then_global_sensor_evidence_only"):
        raise ValueError("current reference-free geometry must pass the final global sensor evidence gate")
    if (old["source"].get("instance_fusion_protocol")!=INSTANCE_FUSION_PROTOCOL
            or (old["source"].get("object_detector") is not None
                and old["source"].get("instance_fusion_method")!=INSTANCE_FUSION_METHOD)
            or old["source"].get("elevation_connector_protocol")!=ELEVATION_CONNECTOR_PROTOCOL):
        raise ValueError("rebuild the intermediate map with current instance fusion and paired elevation anchors")
    for key, filename in (("frames_sha256","frames.json"),("teacher_trace_sha256","teacher_trajectories.jsonl")):
        if old["source"].get(key)!=file_digest(capture/filename):
            raise ValueError("capture changed after geometry freeze; rebuild geometry before review")
    from .station_review import PROTOCOL
    if old["source"].get("station_review_protocol")!=PROTOCOL:
        raise ValueError("missing post-exploration room freeze; rebuild geometry")
    auto=build_automatic_evidence(old,capture,traces,region_mode="frozen")
    detector_root=Path(args.map).resolve().parent
    cfg=read_json(args.config)
    from ..mapping.map_agent import MapAgent,active_agent,agent_context,PROTOCOL as AGENT_PROTOCOL
    from ..mapping.map_agent_models import MapAgentPhase
    agent=active_agent() or MapAgent.open(dest,cfg,old["source"].get("mapping_evidence_protocol"),old["source"]["scene"])
    if agent is not None:agent.sync_map(auto,MapAgentPhase.ENTITY_REVIEW)
    review={"scene":auto["source"]["scene"],"review":"native online-semantic consolidation",
            "region_updates":{},"entity_updates":{},"new_entities":{},
            "relations":[],"revisit_requests":[]}
    write_json(dest/"gpt_review"/"review_request.json",{"input":{
        "selected_view_refs":[],"acquired_view_count":sum(len(f["views"]) for f in auto["frames"].values()),
        "image_manifest":[],"native_image_refs":[]}})
    review_path=dest/"gpt_review"/"review.json"
    write_json(review_path,review)
    if review["scene"]!=old["source"]["scene"]:
        raise ValueError("review scene differs from capture")
    with agent_context(agent):
        result=build_geometry_evidence(auto,review,capture,traces,online_state=agent.store.state)
    validate_frozen_rooms(old, result)
    if agent is not None:agent.sync_map(result,MapAgentPhase.KNOWLEDGE_AUDIT)
    request=read_json(dest/"gpt_review"/"review_request.json")["input"]
    selected=set(request["selected_view_refs"])
    result["semantic_observation_audit"].update(review_selected_views=len(selected),
        review_acquired_views=request["acquired_view_count"],review_image_count=len(request["image_manifest"]),
        entities_with_selected_evidence=sum(bool(selected.intersection(o["evidence_refs"])) for o in auto["semantic"]["entities"].values()))
    assert_connected_graph(result["geometry"]["nodes"],result["geometry"]["edges"],result["decision_graph"])
    requests=list(review["revisit_requests"])
    for n,r in result["geometry"]["nodes"].items():
        if not r["regions"]:
            requests.append({"node":n,"reason":"no observed room or passage anchors assigned this node","evidence_refs":[]})
    for r in requests:
        r["position"]=result["geometry"]["nodes"][r["node"]]["position"]
    write_json(dest/"review_status.json",{"ready":not requests,"revisit_requests":requests,
               "geometry_mode":old["exploration_audit"]["geometry_mode"],
               "actionable_frontier_groups":old["exploration_audit"]["actionable_frontier_groups"],
               "true_coverage":None,"reference_used":False})
    if requests:
        if agent is not None:agent.transition(MapAgentPhase.BLOCKED)
        raise ValueError("whole-map review unresolved: revisit requested nodes; no final map written")
    result["source"].update(v2_map_sha256=file_digest(args.map),review_sha256=file_digest(review_path),
                            teacher_trace_sha256=file_digest(capture/"teacher_trajectories.jsonl"),
                            whole_map_review_mode="online_gpt_native_finalize")
    result["source"]["online_finalization"]={"protocol":"online_gpt_native_finalize_v1",
        "repeated_final_gpt_review":False,
        "offline_spatial_gpt_calls":result["source"].get("joint_spatial_portal_audit",{}).get("offline_reanalysis_calls",0),
        "unresolved_scopes":list(result["source"].get("unresolved_spatial_scopes",[])),
        "pending_core_region_count":len(result["semantic_observation_audit"].get("object_region_binding",{}).get("pending_core_ids",[]))}
    if result["source"].get("region_partition_protocol")==GLOBAL_REGION_PROTOCOL or result["source"].get("landmark_hierarchy_protocol")==LANDMARK_HIERARCHY_PROTOCOL:
        result["region_connectivity_audit"]=audit_region_connectivity(result)
        write_json(dest/"region_connectivity_audit.json",result["region_connectivity_audit"])
    write_json(dest/"approach_revisit_requests.json",result.get("approach_revisit_requests",[]))
    if cfg.get("mapping", {}).get("directional_bindings"):
        from .directional_bindings import enrich
        hints = detector_root / "instance_labels" / "directional-views.json"
        enrich(result, read_json(hints) if hints.exists() else {})
        write_json(dest / "directional-bindings.json", result["semantic_observation_audit"]["directional_bindings"])
    if agent is not None:
        from .instance_lineage import instance_lineage
        lineage=instance_lineage(agent.store.state["online_instance_history"],agent.store.state["online_instances"],result["semantic"]["entities"])
        write_json(dest/"instance_lineage.json",lineage)
        result["source"]["instance_lineage_summary"]={"versions":len(lineage),"exact":sum(v["canonical_id"] is not None for v in lineage.values()),"unresolved":sum(v["canonical_id"] is None for v in lineage.values())}
        # The earlier two-stage transfer has already validated and materialized
        # online relations. Do not reintroduce an unvalidated export fallback.
        result["semantic"].pop("online_relation_audit",None)
        result["semantic"]["online_landmark_hypotheses"]=agent.store.state.get("working_landmarks",{})
        result["semantic"]["room_knowledge"]=agent.store.state.get("room_knowledge",{})
        write_json(dest/"room-knowledge.json",result["semantic"]["room_knowledge"])
        agent.sync_map(result,MapAgentPhase.FREEZE)
        result["source"]["map_agent_protocol"]=AGENT_PROTOCOL
    from .map_export import freeze_and_export
    freeze_and_export(agent.store,result,dest)
    write_json(dest/"construction.json",summarize(result))
    if agent is not None:agent.finish()



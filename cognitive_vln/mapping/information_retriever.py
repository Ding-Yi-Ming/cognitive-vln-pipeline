"""Bounded, read-only information retrieval on the existing map and evidence.

No detector, movement, new memory store or arbitrary file interface. A missing
result remains missing; the final decision may request an existing guarded
physical observation through the ordinary observation protocol.
"""
from dataclasses import dataclass
from pathlib import Path
from math import dist,isfinite
from copy import deepcopy
import numpy as np
from ..io import relpath,file_digest

_GROUPS={"rooms":("room_knowledge",),"regions":("working_regions","regions","joint_candidates"),
         "landmarks":("working_landmarks","online_instances","entities"),
         "portals":("working_portals","portals"),"relations":("working_relations",),
         "gaps":("knowledge_gaps",)}
_FIELDS=("category","region_category","features","region_features","visual_description","description",
         "opening_description","proposed_category","detector_category","position","center","centroid",
         "region_id","candidate_region_ids","adjacent_region_ids","subject_id","object_id","relation",
         "navigation_role","semantic_status","geometry_status","identity_status","detection_status",
         "visibility","confidence","importance","status","reason","kind","room_id","target_id",
         "observation_status","candidate_entity_ids","evidence_refs","representative_evidence_refs",
         "observation_evidence_refs","region_evidence_refs","motion_status")
_REF_FIELDS=("evidence_refs","representative_evidence_refs","observation_evidence_refs",
             "region_evidence_refs","inside_evidence_refs")
_TYPE_GROUP={"room_details":("rooms","regions"),"landmark_details":("landmarks",),
             "portal_details":("portals",),"knowledge_gap_details":("gaps",),
             "perception_result":("landmarks","portals","rooms","regions","evidence"),
             "relations":("landmarks","portals","rooms","regions","relations"),
             "route_details":("navigation",),
             "local_geometry":("navigation","portals","landmarks","evidence","current"),
             "local_topology":("navigation","portals","landmarks","evidence","current"),
             "related_rgb":("rooms","regions","landmarks","portals","gaps","evidence","current"),
             "related_rgb_history":("rooms","regions","landmarks","portals","gaps","evidence","current"),
             "depth_evidence":("rooms","regions","landmarks","portals","gaps","evidence","current")}

def _refs(row):
    return {r for k in _REF_FIELDS for r in (row.get(k) or []) if isinstance(r,str)}

def _point(row):
    for key in ("position","center","centroid","threshold_position"):
        p=row.get(key)
        if isinstance(p,(list,tuple)) and len(p)==3 and all(type(x) in (float,int) and isfinite(x) for x in p):
            return list(p)
    return None

def _pose_point(row):
    return _point(row.get("camera_pose_world") or {})

def _summary(row):
    return {k:deepcopy(row[k]) for k in _FIELDS if k in row}

def _direction(row):
    q=(row.get("camera_pose_world") or {}).get("rotation_xyzw")
    if not isinstance(q,(list,tuple)) or len(q)!=4:return None
    x,y,z,w=q
    return np.array([-2*(x*z+w*y),-(1-2*(x*x+y*y))])

def _near_duplicate(a,b):
    pa,pb=_pose_point(a),_pose_point(b)
    da,db=_direction(a),_direction(b)
    return bool(pa is not None and pb is not None and da is not None and db is not None and
                dist(pa,pb)<.20 and np.dot(da,db)>.94)

@dataclass
class NativeInformation:
    """A read-only view of the exact current native assessment and route graph."""
    floors:object
    graph:object
    registry_revision:str
    config:object=None

    def target_floor(self,point,floor_id=None):
        from .coverage import pose_floor
        if point is None:return None
        if floor_id is not None:
            f=next((f for f in self.floors if f.id==floor_id),None)
        else:
            f=pose_floor(self.floors,point)
            if f is None:
                f=min(self.floors,key=lambda v:abs(v.y-point[1]),default=None)
        if f is None or abs(f.y-point[1])>.6:return None
        x,z=f.index(point)
        if not(0<=x<f.free.shape[0] and 0<=z<f.free.shape[1]):return None
        return f

    def route(self,target):
        f=self.target_floor(_point(target),target.get("floor_id"))
        if f is None:return None
        key=(f.id,f.index(target["position"]))
        costs,parents=self.graph
        if key not in costs:return None
        from .frontier import route_points
        points=route_points(self.floors,parents,key)
        # Compact measured path landmarks: endpoints, changes of layer and
        # intermediate points. Never send the whole route or authorize motion.
        keep={0,len(points)-1}
        keep.update(i for i in range(1,len(points)) if points[i][0]!=points[i-1][0])
        keep.update(round(i*(len(points)-1)/5) for i in range(1,5))
        return {"known_path_distance_m":float(costs[key]),"path_node_count":len(points),
                "path_samples":[{"floor_id":int(points[i][0]),"position":points[i][1]} for i in sorted(keep)[:12]],
                "crosses_height_layers":len({i for i,_ in points})>1,
                "requires_live_guard":True}

    def geometry(self,point,floor_id=None,topology=False):
        f=self.target_floor(point,floor_id)
        if f is None:return None
        x,z=f.index(point);radius=max(1,int(np.ceil(.75/f.cell)))
        x0,x1=max(0,x-radius),min(f.free.shape[0],x+radius+1)
        z0,z1=max(0,z-radius),min(f.free.shape[1],z+radius+1)
        sl=np.s_[x0:x1,z0:z1]
        blocked=f.occupied[sl]|f.hazard[sl]|f.suspected_hazard[sl]|f.support_boundary[sl]
        free=f.free[sl];nav=f.nav[sl]
        costs,parents=self.graph
        out={"floor_id":int(f.id),"cell_m":float(f.cell),"query_position":point,
             "window_radius_m":.75,"known_free_cells":int(free.sum()),
             "occupied_cells":int(f.occupied[sl].sum()),
             "unknown_cells":int((~free&~blocked).sum()),
             "blocked_cells":int(blocked.sum()),"hazard_cells":int(f.hazard[sl].sum()),
             "suspected_hazard_cells":int(f.suspected_hazard[sl].sum()),
             "support_boundary_cells":int(f.support_boundary[sl].sum()),
             "native_traversable_cells":int(nav.sum()),
             "query_cell_traversable":bool(f.nav[x,z] and not blocked[x-x0,z-z0]),
             "query_cell_connected":(f.id,(x,z)) in costs,"requires_live_guard":True}
        clearance=float(f.clearance[x,z])
        out["clearance_m"]=clearance if isfinite(clearance) and f.nav[x,z] else None
        if topology:
            nodes=[(int(a+x0),int(b+z0)) for a,b in np.argwhere(nav)]
            edges=sum(1 for p in nodes for q,_ in f.neighbors(p)
                      if x0<=q[0]<x1 and z0<=q[1]<z1)//2
            out.update(local_node_count=len(nodes),local_edge_count=edges,
                       local_branch_count=sum(sum(1 for _ in f.neighbors(p))>=3 for p in nodes),
                       reachable_local_nodes=sum((f.id,p) in costs for p in nodes))
        return out

class InformationRetriever:
    def __init__(self,state,request,root,*,native=None,initial_images=()):
        self.state=state;self.request=request;self.root=Path(root).resolve()
        self.native=native;self.revision=state["revision"]
        self.registry_revision=request.get("exploration_registry_revision")
        self.evidence=state.get("evidence_index",{})
        self.pose=(request.get("pose") or {}).get("position")
        self.initial_images=list(initial_images)
        self.max_distance=float(request.get("max_observation_detour_m",4))
        self._files={}
        self._depth_summaries={}
        self._portal_checks={}
        self.groups=self._scope()
        self.index=self.reference_index()

    def _scope(self):
        state=self.state;request=self.request
        active=state.get("active_room")
        room=state.get("room_knowledge",{}).get(active,{})
        region=room.get("region_id")
        regions={region} if region else set()
        regions.update(state.get("working_regions",{}).get(region,{}).get("adjacent_region_ids",[]))
        rooms={active} if active else set()
        rooms.update(k for k,v in state.get("room_knowledge",{}).items() if v.get("region_id") in regions)
        allowed=set(request.get("joint_evidence_refs",[]))
        # Same task's measured execution and current/adjacent room evidence.
        for observation in state.get("observation_history",[]):
            if observation.get("task")==request.get("task"):
                allowed.update(observation.get("evidence_refs",[]))
        for rid in rooms:allowed.update(_refs(state.get("room_knowledge",{}).get(rid,{})))
        for ref,row in self.evidence.items():
            p=_pose_point(row)
            if row.get("frame_id")==request.get("frame") or (self.pose is not None and p is not None and dist(self.pose,p)<=self.max_distance):
                allowed.add(ref)
        allowed={r for r in allowed if r in self.evidence and
                 self.evidence[r].get("source")!="matterport3d_original_rgbd" and self.evidence[r].get("rgb_sha256")}
        groups={k:{} for k in _GROUPS}
        for group,sections in _GROUPS.items():
            if group=="relations":continue
            for section in sections:
                for ident,row in state.get(section,{}).items():
                    if not isinstance(row,dict):continue
                    if section=="joint_candidates" and row.get("kind")!="region_candidate":continue
                    if group=="rooms":
                        local=ident in rooms or bool(_refs(row)&allowed)
                    elif group=="regions":
                        local=ident in regions or bool(_refs(row)&allowed)
                    else:
                        local=(row.get("region_id") in regions or row.get("room_id") in rooms or
                               bool(regions.intersection(row.get("candidate_region_ids",[]))) or
                               bool(_refs(row)&allowed))
                    if local:groups[group][ident]=row
        # The room memory also owns validated candidate records that may
        # not yet be expanded in the canonical top-level tables.
        for row in groups["rooms"].values():
            for group,field in (("landmarks","landmarks"),("landmarks","entity_candidates"),
                                ("portals","portals"),("gaps","knowledge_gaps")):
                for ident,value in (row.get(field) or {}).items():
                    if isinstance(value,dict):groups[group].setdefault(ident,value)
        ids=set().union(*(set(g) for g in groups.values()))
        for ident,row in state.get("working_relations",{}).items():
            if row.get("subject_id") in ids and row.get("object_id") in ids:
                groups["relations"][ident]=row
        # Entity-bound evidence is in scope only after the entity itself has
        # passed local/task authorization.
        for group in groups.values():
            for row in group.values():allowed.update(_refs(row))
        groups["evidence"]={r:self.evidence[r] for r in sorted(allowed) if r in self.evidence and
               self.evidence[r].get("rgb_sha256") and self.evidence[r].get("source")!="matterport3d_original_rgbd"}
        groups["navigation"]={t["id"]:t for t in request.get("navigation_targets",[])
                              if "id" in t and not t.get("exploration_suspended")}
        groups["current"]={"current":{"position":self.pose,"evidence_refs":[r for r,v in groups["evidence"].items()
                                                        if v.get("frame_id")==request.get("frame")]}}
        return groups

    def reference_index(self):
        index={}
        for group,rows in self.groups.items():
            if group=="evidence":
                # Current and task/room-bound evidence aliases are discoverable.
                # Entity requests can additionally discover all linked views.
                index[group]={r:{"view":v.get("view"),"frame":v.get("frame_id")} for r,v in rows.items()
                              if v.get("frame_id")==self.request.get("frame") or r in self.request.get("joint_evidence_refs",[])}
            elif group=="navigation":
                index[group]={r:{"kind":v.get("kind"),"distance_m":v.get("known_path_distance_m")} for r,v in rows.items()}
            elif group=="current":index[group]={"current":"current registered pose and sensor evidence"}
            else:index[group]={r:next((str(v[k])[:80] for k in ("category","region_category","proposed_category","description","visual_description","kind") if v.get(k)),group)
                               for r,v in rows.items()}
        return index

    def _target(self,req):
        for group in _TYPE_GROUP[req.type]:
            if req.target_ref in self.groups[group]:
                return group,self.groups[group][req.target_ref]
        return None,None

    def _evidence_for(self,group,target,ref):
        if group=="evidence":return [ref]
        if group=="current":
            refs=set(target.get("evidence_refs",[]))
            for room in self.groups["rooms"].values():refs.update(_refs(room))
            if self.pose is not None:
                refs.update(r for r,v in self.groups["evidence"].items()
                            if _pose_point(v) is not None and dist(self.pose,_pose_point(v))<=self.max_distance)
            return sorted(refs&set(self.groups["evidence"]))
        refs=_refs(target)
        if group=="rooms":
            for section in ("landmarks","portals","entity_candidates"):
                for row in (target.get(section) or {}).values():refs.update(_refs(row))
        return sorted(refs&set(self.groups["evidence"]))

    def _file(self,row,kind):
        name=row.get(kind+"_path");sha=row.get(kind+"_sha256")
        if not name or not sha:return None
        key=(name,sha)
        if key in self._files:return self._files[key]
        result=None
        try:
            path=relpath(self.root,name)
            if path.is_file() and file_digest(path)==sha:result=path
        except (OSError,ValueError):pass
        self._files[key]=result
        return result

    def _depth_summary(self,ref,row):
        if ref not in self._depth_summaries:
            result=None
            path=self._file(row,"depth")
            if path is not None and row.get("camera_pose_world"):
                from .build import load_depth
                try:
                    depth=np.asarray(load_depth(path));valid=depth[np.isfinite(depth)&(depth>0)]
                    if valid.size:
                        result={"valid_fraction":float(valid.size/depth.size),"median_depth_m":float(np.median(valid)),
                                "depth_p10_m":float(np.quantile(valid,.1)),"depth_p90_m":float(np.quantile(valid,.9)),
                                "view":row.get("view"),"frame":row.get("frame_id"),
                                "scope":"whole registered depth frame, not target-specific distance"}
                except (OSError,ValueError,KeyError):pass
            self._depth_summaries[ref]=result
        return deepcopy(self._depth_summaries[ref])

    def _portal_check(self,ident,target,refs):
        """Reuse the existing read-only RGB-D threshold verifier.

        It returns measured *candidate* points, never a traversal certificate.
        A proposal without registered depth/fingerprints remains unavailable.
        """
        if ident not in self._portal_checks:
            result=None
            if ident in self.state.get("working_portals",{}) and target.get("threshold_pixels"):
                from .online_spatial_verification import verify_online_spatial
                eligible=[r for r in refs if r in target["threshold_pixels"]]
                if eligible:
                    eligible=sorted(eligible,key=lambda r:(r not in self.request.get("joint_evidence_refs",[]),r))[:8]
                    out=verify_online_spatial(self.state,{"tool":"portal_verification","target_portal_ids":[ident],
                                                      "frame_refs":eligible},self.root,
                                             self.native.config or {} if self.native else {})
                    result=out["spatial_checks"].get(ident)
            self._portal_checks[ident]=result
        return self._portal_checks[ident]

    def _rank_views(self,refs,req,selected):
        rows=self.groups["evidence"]
        current=next((v for v in rows.values() if v.get("frame_id")==self.request.get("frame") and v.get("view")=="front"),{})
        def rank(ref):
            row=rows[ref]
            direction=_direction(row);front=_direction(current)
            similarity=float(np.dot(direction,front)) if direction is not None and front is not None else 1.
            history=row.get("frame_id")!=self.request.get("frame")
            direct=req.view_hint in {"front","left","right","back"}
            return (any(_near_duplicate(row,other) for other in selected),
                    row.get("view")!=req.view_hint if direct else False,
                    not history if req.type=="related_rgb_history" else False,
                    similarity if req.view_hint in {"opposite_side","complementary"} or req.type=="related_rgb_history" else 0.,
                    -int(str(row.get("frame_id","")).lstrip("f")) if str(row.get("frame_id","")).lstrip("f").isdigit() else 0,ref)
        return sorted(refs,key=rank)

    def resolve(self,requests,*,image_budget=2):
        results=[];memo={};images={};selected=[];duplicates=0
        seen_hashes={}
        for p in self.initial_images:
            try:seen_hashes[file_digest(p)]=Path(p)
            except OSError:pass
        def missing(reason):
            return "missing",[],{"reason":reason,"physical_observation_may_be_needed":True}
        for req in requests:
            key=(req.type,req.target_ref,req.view_hint,tuple(sorted(set(req.fields))))
            duplicate_of=None
            if key in memo:
                duplicates+=1
                status,refs,content,duplicate_of=memo[key]
            else:
                group,target=self._target(req)
                if target is None:
                    status,refs,content="unavailable",[],{"reason":"unknown or out-of-scope reference or unsupported type for target"}
                else:
                    refs=self._evidence_for(group,target,req.target_ref)
                    status="resolved";content={}
                    if req.type in {"related_rgb","related_rgb_history","depth_evidence"}:
                        status,refs,content=missing("no matching, integrity-verified existing sensor evidence")
                        for ref in self._rank_views(self._evidence_for(group,target,req.target_ref),req,selected):
                            row=self.evidence[ref]
                            if req.view_hint in {"front","left","right","back"} and row.get("view")!=req.view_hint:continue
                            if req.type=="related_rgb_history" and row.get("frame_id")==self.request.get("frame"):continue
                            if req.type=="depth_evidence":
                                content=self._depth_summary(ref,row)
                                if content is None:continue
                                status,refs="resolved",[ref];break
                            path=self._file(row,"rgb")
                            if path is None:continue
                            if row.get("frame_id")==self.request.get("frame") and row.get("view") in self.request.get("views",[]) and self.initial_images:
                                mosaic=Path(self.initial_images[0])
                                sha=file_digest(mosaic)
                                images[ref]={"path":mosaic,"sha":sha,"initial":True,
                                             "frame":row.get("frame_id"),"view":row.get("view")}
                                content={"image_ref":ref,"frame":row.get("frame_id"),"view_direction":row.get("view"),
                                         "target_ref":req.target_ref,"attachment":"current RGB mosaic"}
                                status,refs=("partial" if req.view_hint=="opposite_side" else "already_available"),[ref]
                                if status=="partial":content["reason"]="opposite-side relation not verified"
                                break
                            sha=row["rgb_sha256"]
                            existing=seen_hashes.get(sha)
                            if existing is None and (len({v["sha"] for v in images.values() if not v["initial"]})>=image_budget or
                                                    any(_near_duplicate(row,v) for v in selected)):continue
                            selected.append(row)
                            images[ref]={"path":existing or path,"sha":sha,"initial":existing is not None,
                                         "frame":row.get("frame_id"),"view":row.get("view")}
                            seen_hashes[sha]=existing or path
                            content={"image_ref":ref,"frame":row.get("frame_id"),"view_direction":row.get("view"),
                                     "target_ref":req.target_ref,"timestamp_or_sequence":row.get("timestamp") or row.get("frame_id"),
                                     "view_hint":req.view_hint,"viewpoint_relation":"registered view; opposite-side identity not independently verified"}
                            status,refs=("already_available" if existing is not None else "resolved"),[ref]
                            if req.view_hint=="opposite_side":
                                status="partial"
                                content["reason"]="complementary view supplied; opposite-side relationship not verified"
                            break
                    elif req.type in {"local_geometry","local_topology","route_details"}:
                        if self.native is None or self.native.registry_revision!=self.registry_revision:
                            status,refs,content=missing("current native geometry snapshot unavailable or stale")
                        elif req.type=="route_details":
                            content=self.native.route(target)
                            if content is None:status,refs,content=missing("no current native route")
                            else:refs=[req.target_ref]
                        else:
                            point=_point(target) or (_pose_point(target) if group=="evidence" else None)
                            portal_check=None
                            if group=="portals" and point is None:
                                portal_check=self._portal_check(req.target_ref,target,refs)
                                if portal_check and portal_check.get("status")=="measured_candidate":
                                    points=portal_check.get("threshold_candidates",[])
                                    if points:point=np.median(np.asarray(points),axis=0).tolist()
                            content=self.native.geometry(point,target.get("floor_id"),req.type=="local_topology" or "floor_continuity" in req.fields)
                            if content is None:status,refs,content=missing("target has no registered local geometric anchor")
                            else:
                                content["anchor_kind"]="camera_pose" if group=="evidence" else "measured_threshold_candidate" if portal_check else "registered_target"
                                if group=="portals":
                                    content["threshold_clearance"]=content["clearance_m"]
                                    if "floor_continuity" in req.fields:
                                        content["floor_continuity"]={"local_native_edge_count":content.get("local_edge_count"),
                                             "reachable_local_nodes":content.get("reachable_local_nodes"),
                                             "through_portal_verified":False}
                                    if portal_check:
                                        content["threshold_evidence"]={k:portal_check[k] for k in ("status","distinct_pose_count","evidence_refs") if k in portal_check}
                                refs=[req.target_ref,*((portal_check or {}).get("evidence_refs") or refs[:4])]
                                unsupported=[f for f in req.fields if f not in content]
                                if unsupported:
                                    status="partial";content["unavailable_fields"]=unsupported
                    elif req.type=="relations":
                        relations={k:_summary(v) for k,v in self.groups["relations"].items() if
                                   k==req.target_ref or req.target_ref in {v.get("subject_id"),v.get("object_id")}}
                        if not relations:status,refs,content=missing("no registered local relation")
                        else:
                            content={"relations":relations}
                            refs=sorted({r for v in relations.values() for r in _refs(v)}&set(self.groups["evidence"]))
                    elif req.type=="perception_result":
                        matches=[]
                        for row in self.state.get("perception_results",[]):
                            request=row.get("request") or {}
                            targets=set(request.get("target_entity_ids",[])+request.get("target_region_ids",[])+request.get("target_portal_ids",[]))
                            frames=set(request.get("frame_refs",[]))
                            if row.get("status")=="stale":continue
                            if req.target_ref in targets or bool(frames&set(refs)) or req.target_ref in frames:
                                checks=row.get("spatial_checks",{})
                                checks={k:{x:v[x] for x in ("status","geometry_status","motion_status","distinct_pose_count","evidence_refs","threshold_candidates") if x in v}
                                        for k,v in checks.items() if k==req.target_ref}
                                matches.append({k:row[k] for k in ("status","tool","reason","result","category") if k in row and k!="result"}|
                                               {"frame_refs":sorted(frames&set(self.groups["evidence"])),
                                                "tool":request.get("tool"),
                                                "requested_categories":request.get("requested_categories",[]),
                                                "spatial_checks":checks,
                                                "views":[{k:v[k] for k in ("ref","status","categories","reason","mask_count") if k in v}
                                                         for v in row.get("views",[]) if v.get("ref") in self.groups["evidence"]]})
                        if not matches:status,refs,content=missing("no matching existing perception result")
                        else:content={"results":matches[-6:]}
                    else:
                        content=_summary(target)
                        if req.fields:
                            unsupported=[f for f in req.fields if f not in content]
                            if unsupported:status="partial";content["unavailable_fields"]=unsupported
                        if not content:status,refs,content=missing("no registered detail")
                    if status in {"resolved","partial","already_available"}:
                        unsupported=[f for f in req.fields if f not in content]
                        if unsupported:
                            status="partial";content["unavailable_fields"]=unsupported
                        if req.type not in {"related_rgb","related_rgb_history"}:
                            refs=list(dict.fromkeys([req.target_ref,*refs]))
                memo[key]=(status,refs,content,req.request_id)
            results.append({"request_id":req.request_id,"target_ref":req.target_ref,"type":req.type,
                            "resolved_status":status,"source_refs":refs,"map_revision":self.revision,
                            "content":deepcopy(content),**({"duplicate_of":duplicate_of} if duplicate_of else {})})
        return {"results":results,"images":images,"duplicate_request_count":duplicates,
                "map_revision":self.revision,"registry_revision":self.registry_revision}

    def final_attachments(self,bundle,initial_context):
        # Mandatory current RGB, occupancy and repair/survey panels remain.
        # Historical attachments are resent only if explicitly retrieved.
        historical={v.get("image_index_1based"):v for v in initial_context.get("retrieved_history_images",[])}
        historical_refs={v.get("ref") or v.get("evidence_ref") for v in historical.values()}
        refs=[r for r in initial_context.get("joint_evidence_refs",[]) if r not in historical_refs]
        images=[p for i,p in enumerate(self.initial_images,1) if i not in historical]
        hashes={file_digest(p):i for i,p in enumerate(images,1)}
        metadata=[]
        for ref,row in bundle["images"].items():
            sha=row["sha"]
            if sha not in hashes:
                images.append(row["path"]);hashes[sha]=len(images)
            refs.append(ref)
            metadata.append({"ref":ref,"frame":row["frame"],"view_direction":row["view"],
                             "image_index_1based":hashes[sha],"reason":"requested evidence"})
        return images,list(dict.fromkeys(refs)),metadata

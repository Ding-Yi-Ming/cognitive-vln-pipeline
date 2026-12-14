"""Joint spatial interpretation tool with one schema and deterministic validation.

No model-authored XYZ or graph edits. A rejected response is a repair result
returned to the caller. A repair must regenerate both region tree and portals.
"""
from hashlib import sha256
from pathlib import Path
from math import isfinite
import numpy as np

from ..io import digest,read_json,write_json,relpath
from ..habitat import camera_points
from ..mapping.geometry import Floor
from ..mapping.original_photos import is_original
from ..mapping.teacher_mapping import MappingTeacher
from .global_regions import scope_map,select_global_views,apply_global_review
from .region_refine import room_cues
from .review_cache import review_settings
from .portal_discovery import fixed_photo_refs,render_global_map,render_numbered_photos,PROTOCOL as PORTAL_PROTOCOL
from .camera_region_binding import CameraViewIndex,bind_camera_views
from .portal_consistency import threshold_check,threshold_settings,pose_key

PROTOCOL="joint_region_portal_semantics_v2"
PROMPT="""Interpret this single sensor-observed indoor scene for reusable language navigation.
The colored map contains physical connected scopes, NOT existing semantic room boundaries.
Return exactly the provided joint JSON schema and echo the scene and spatial_revision.

Discover natural rooms and substantial distinct functional areas, including open-plan functional
transitions when justified by views from inside each area. Do not subdivide ordinary rooms by
furniture or camera viewpoints. Keep same-category distinct rooms distinct. A real bedroom suite
can contain connected bedroom, bathroom and balcony; parent means containment, not adjacency.
Optional children need at least four geometry stations and 1.5 square metres verified traversable
area. An ordinary small top-level room can have two stations. A single leaf can cover a scope
when subdivision is unsupported. Use short atomic category names and at most three short observed
distinguishing features. If function is unknown use room/area/space with uncertain status.
Each leaf must cite observed camera refs from INSIDE the leaf in the supplied scope; a view through
a doorway is not inside evidence of the room beyond it. Different leaves must not claim the same
measured camera cell. Spatially distribute seeds. Parents cite only views within descendants.
The program partitions measured connected cells and checks graph connectivity. Do not invent
regions, cells, positions, coordinates, nodes, geometry edges or traversability.

In the SAME response identify real doors, open entrances and functional transitions, including
small internal enclosures. Do not confuse a door leaf, handle, furniture door or a view of a
room with a view from that room. Use the supplied floor ID and leaf IDs (deterministic depth-first
leaf order inside each scope: scope_0000.r001, scope_0000.r002, etc.). Parent groups are not sides.
A between-room portal has exactly the two immediately connected leaves, not other nearby rooms.
An internal enclosure or exterior opening can cite one leaf. Cite only portal_allowed_refs.
For every cited photo provide threshold_pixels[ref]=[x,y], normalized 0..1 within the actual
photo excluding caption and padding, marking the SAME visible floor-level threshold center.
Omit a pixel when not visible. The program derives the portal position from measured RGB-D,
never from model coordinates. Cite independent camera poses on both sides when available.
Use status insufficient and an evidence_gap when evidence does not establish the portal.
Never invent a hidden opening or repeat the same physical entrance in several rows.
Do not assert traversability or motion. No official maps, evaluation goals or reference routes.
If this is a repair, reconsider the full tree and ALL portals together, using the stated validation
error and the same evidence inventory. Never preserve a stale portal by changing its side IDs blindly.
Unresolved must be a list of concise missing facts; never claim unknown information is confirmed."""

SCHEMA={"scene":"exact scene ID","spatial_revision":"exact supplied revision",
        "scopes":{"scope_id":{"regions":[{"category":"short functional category","features":[],
            "status":"confirmed or uncertain","evidence_refs":["supplied frame:view"],"children":[]}]}},
        "portals":[{"floor":0,"connects":["leaf region ID"],"context_regions":[],
                    "description":"distinct entrance description","evidence_refs":["frame:view"],
                    "threshold_pixels":{"frame:view":[.5,.7]},"status":"confirmed or insufficient",
                    "evidence_gap":"missing evidence or empty"}],"unresolved":["missing fact"]}

class SpatialRepairRequired(ValueError):
    def __init__(self,reason,*,response=None):
        super().__init__(reason)
        self.response=response

def portal_inventory(scoped,capture,region_refs,config):
    rows=scoped["_camera_evidence"];frames=scoped["frames"]
    selected=(set(r for r,v in rows.items() if v["binding_status"] in {"bound","no_safe_anchor"})
              if scoped["source"].get("object_detector") is None else fixed_photo_refs(scoped))
    refs=set()
    for ref in selected:
        fid,_,view=ref.partition(":")
        item=frames.get(fid,{}).get("views",{}).get(view,{})
        if is_original(item):
            view=item.get("matched_simulator_view","")
            ref=f"{fid}:{view}"
        if ref in selected and rows.get(ref,{}).get("binding_status") in {"bound","no_safe_anchor"}:
            refs.add(ref)
    max_views=config.get("spatial_understanding",{}).get("max_views_per_floor")
    if max_views is not None and (type(max_views) is not int or max_views<=0):
        raise ValueError("joint spatial mode requires a positive or unlimited portal photo budget")
    if max_views is not None:
        counts={};limited=set()
        for ref in sorted(refs,key=lambda r:(r not in region_refs,r)):
            f=rows[ref]["camera_floor_id"]
            if counts.get(f,0)<max_views:
                limited.add(ref);counts[f]=counts.get(f,0)+1
        refs=limited
    picked=[];portal_refs=set()
    for ref in sorted(refs|set(region_refs)):
        fid,view=ref.split(":",1);item=frames[fid]["views"][view]
        row=rows[ref]
        if is_original(item):continue
        path=relpath(capture,item["rgb"])
        if not path.is_file():continue
        picked.append((0.,ref,path,item["camera"],[row["camera_region"]]))
        if ref in refs:portal_refs.add(ref)
    if not set(region_refs)<={r[1] for r in picked}:
        raise ValueError("joint region input has missing archived photos")
    return picked,portal_refs


def prepare_spatial_request(data,capture,traces,config,dest):
    scoped=scope_map(data,capture,camera_pose_evidence=True)
    index=CameraViewIndex(scoped["_camera_evidence"])
    scopes=scoped["semantic"]["regions"];nodes=scoped["geometry"]["nodes"]
    selected=select_global_views(scoped,index,room_cues(scoped,traces,index),
                                 config["review"].get("max_visual_review_views",72))
    # Include all represented scopes; never substitute a robot/node location.
    represented={sid for sid,row in scopes.items() if row["nodes"]}
    if any(not set(selected)&set(scopes[sid]["evidence_refs"]) for sid in represented):
        raise SpatialRepairRequired("represented physical scope lacks a supplied inside camera seed")
    picked,portal_refs=portal_inventory(scoped,capture,selected,config)
    floors={f.id:f for f in map(Floor.load,scoped["floor_maps"])}
    numbers={row[1]:i for i,row in enumerate(picked,1)}
    maps=[];files=[]
    for fid,floor in sorted(floors.items()):
        rows=[r for r in picked if scoped["_camera_evidence"][r[1]]["camera_floor_id"]==fid]
        path=dest/f"joint-floor-{fid}.jpg"
        maps.append(render_global_map(scoped,floor,rows,path,view_numbers=numbers))
        files.append(path)
    files.extend(render_numbered_photos(picked,dest,"joint"))
    revision=digest({"scene":data["source"]["scene"],"scopes":{sid:r["cells"] for sid,r in scopes.items()},
        "selected":selected,"evidence":{r[1]:scoped["_camera_evidence"][r[1]] for r in picked}})
    context={"scene":data["source"]["scene"],"phase":"joint_region_portal","spatial_revision":revision,
             "schema":SCHEMA,"maps":maps,"portal_allowed_refs":sorted(portal_refs),
             "scopes":{sid:{"floor":r["floor"],"area_m2":r["area_m2"],
                "geometry_node_count":len(r["nodes"]),
                "views":{ref:index.context(ref,nodes) for ref in selected if ref in r["evidence_refs"]}}
                for sid,r in scopes.items() if sid in represented},
             "selected_view_refs":selected,
             "numbered_views":[{"number":numbers[row[1]],"ref":row[1],
                "camera_pose":scoped["_camera_evidence"][row[1]]["camera_pose_world"],
                "camera_grid_cell":scoped["_camera_evidence"][row[1]]["camera_grid_cell"],
                "physical_scope":row[4][0]} for row in picked],
             "image_manifest":[p.name for p in files]}
    return scoped,index,picked,portal_refs,context,files

def _measured_threshold(uv,camera,depth,depth_tol):
    if depth is None or getattr(depth,"ndim",0)!=2 or not pose_key(camera):return None
    if not isinstance(uv,list) or len(uv)!=2 or any(type(v) not in (int,float) or not isfinite(v) or not 0<=v<=1 for v in uv):return None
    h,w=depth.shape
    if (w,h)!=(camera.get("width"),camera.get("height")):return None
    if any(type(camera.get(k)) not in (float,int) or not isfinite(camera[k]) for k in ("fx","fy","cx","cy")) or min(camera["fx"],camera["fy"])<=0:return None
    u,v=round(uv[0]*(w-1)),round(uv[1]*(h-1))
    patch=np.asarray(depth[max(0,v-1):min(h,v+2),max(0,u-1):min(w,u+2)],dtype=float)
    valid=patch[np.isfinite(patch)&(patch>.12)]
    if valid.size<max(3,.67*patch.size):return None
    center=float(depth[v,u]);med=float(np.median(valid))
    stable=valid[np.abs(valid-med)<=depth_tol]
    if stable.size<.67*patch.size or not isfinite(center) or center<=.12 or abs(center-med)>depth_tol:return None
    return camera_points(np.array([u]),np.array([v]),np.array([float(np.median(stable))]),camera)[0].tolist()

def derive_portal_position(pixels,by_ref,depth_for,floor,settings):
    """Only measured pixel/depth projections can generate a world-space candidate."""
    points=[];seen=set()
    for ref,uv in sorted(pixels.items()):
        camera=by_ref[ref][3];key=pose_key(camera)
        if key is None or key in seen:continue
        point=_measured_threshold(uv,camera,depth_for(ref),settings["depth_tolerance_m"])
        if point is not None:
            seen.add(key);points.append(point)
    if not points:return None,None,"missing_measured_threshold"
    center=np.median(points,axis=0)
    if any(np.linalg.norm(np.asarray(p)-center)>settings["tolerance"] for p in points):
        return None,None,"inconsistent_threshold_positions"
    cell=tuple(map(int,floor.index(center)))
    if not all(0<=v<n for v,n in zip(cell,floor.nav.shape)):
        return None,None,"threshold_outside_floor"
    # Retain exact measured XZ, use actual layer ground height for the candidate.
    y=floor.xyz(cell)[1]
    if abs(float(center[1])-y)>settings["tolerance"]:
        return None,None,"threshold_not_at_floor_height"
    return list(cell),[float(center[0]),float(y),float(center[2])],None

def validate_spatial_response(data,scoped,index,picked,portal_refs,context,raw,config,depth_for,*,stable_ids=None,portal_ids=None,unresolved_scopes=()):
    if not isinstance(raw,dict) or set(raw)!={"scene","spatial_revision","scopes","portals","unresolved"}:
        raise SpatialRepairRequired("invalid joint response schema",response=raw)
    if raw["scene"]!=context["scene"] or raw["spatial_revision"]!=context["spatial_revision"]:
        raise SpatialRepairRequired("stale scene or spatial revision",response=raw)
    if not isinstance(raw["portals"],list) or not isinstance(raw["unresolved"],list) or any(not isinstance(x,str) for x in raw["unresolved"]):
        raise SpatialRepairRequired("invalid portal/unresolved lists",response=raw)
    result=apply_global_review(data,scoped,{"scene":raw["scene"],"scopes":raw["scopes"]},
                               context["selected_view_refs"],index,stable_ids=stable_ids,unresolved_scopes=unresolved_scopes)
    floors={f.id:f for f in map(Floor.load,result["floor_maps"])}
    regions=result["semantic"]["regions"]
    bindings=bind_camera_views(result["frames"],list(floors.values()),regions,result["geometry"]["nodes"],
                               registry=scoped["_camera_evidence"])
    for rid,region in regions.items():
        for ref in region.get("label_evidence",[]):
            row=bindings.get(ref,{})
            if row.get("binding_status")!="bound" or row.get("camera_region")!=rid:
                raise SpatialRepairRequired("final camera seed does not belong to "+rid+": "+ref,response=raw)
    # Portal sides are derived from final camera ownership, never supplied by GPT.
    by_ref={}
    for row in picked:
        ref=row[1];binding=bindings[ref]
        if ref in portal_refs:
            sides=[binding["camera_region"]] if binding["binding_status"] in {"bound","no_safe_anchor"} else []
            by_ref[ref]=(*row[:4],sides)
    settings=threshold_settings(config)
    confirmed={};pending={}
    for i,row in enumerate(raw["portals"]):
        required={"floor","connects","context_regions","description","evidence_refs","threshold_pixels","status","evidence_gap"}
        if not isinstance(row,dict) or set(row)!=required or type(row["floor"]) is not int or row["floor"] not in floors:
            raise SpatialRepairRequired(f"invalid portal fields at row {i}; model coordinates are forbidden",response=raw)
        connections=row["connects"];near=row["context_regions"];refs=row["evidence_refs"];pixels=row["threshold_pixels"]
        if (not isinstance(connections,list) or not 1<=len(connections)<=2 or
            any(not isinstance(x,str) or x not in regions for x in connections) or len(set(connections))!=len(connections) or
            not isinstance(near,list) or any(not isinstance(x,str) or x not in regions for x in near) or
            not isinstance(refs,list) or any(not isinstance(x,str) or x not in by_ref for x in refs) or
            not isinstance(pixels,dict) or any(ref not in refs for ref in pixels) or
            any(not isinstance(uv,list) or len(uv)!=2 or any(type(v) not in (int,float) or not isfinite(v) or not 0<=v<=1 for v in uv) for uv in pixels.values()) or
            row["status"] not in {"confirmed","insufficient"} or not isinstance(row["description"],str) or
            not row["description"].strip() or not isinstance(row["evidence_gap"],str)):
            raise SpatialRepairRequired(f"invalid portal evidence or region references at row {i}",response=raw)
        cell,point,error=derive_portal_position(pixels,by_ref,depth_for,floors[row["floor"]],settings)
        ident=portal_ids[i] if portal_ids is not None else "portal_"+sha256(f"scene:{i}".encode()).hexdigest()[:20]
        if ident in confirmed or ident in pending:raise SpatialRepairRequired("duplicate portal ID")
        record={"kind":"portal","floor":row["floor"],"cell":cell,"position":point,
                "position_source":"measured_rgbd_threshold" if point is not None else "unresolved",
                "grid_cell_m":floors[row["floor"]].cell,"connections":connections,
                "context_regions":list(dict.fromkeys(x for x in near if x not in connections)),
                "description":row["description"].strip(),"evidence_refs":sorted(set(refs)),
                "threshold_pixels":pixels,"edge":None,
                "photo_evidence_count":len(set(refs)),"evidence_gap":row["evidence_gap"],
                "distinct_view_count":len({k for ref in refs if (k:=pose_key(by_ref[ref][3])) is not None})}
        if point is None:
            check={"image_geometry_consistency":"needs_review","camera_side_consistency":"needs_review",
                   "geometric_crossing_support":"unchecked","motion_verification_status":"unknown",
                   "binding_status":"needs_review","reason":error}
        else:
            check=threshold_check(record,pixels,by_ref,depth_for,**settings)
        record["portal_consistency"]=check
        if row["status"]=="confirmed" and check["binding_status"]=="candidate":
            record["photo_confirmation"]="confirmed";confirmed[ident]=record
        else:
            record["photo_confirmation"]="insufficient";pending[ident]=record
    all_records={**confirmed,**pending};sem=result["semantic"]
    sem.update(portal_discovery_protocol=PORTAL_PROTOCOL,portal_discoveries=all_records,
               portal_reviews=confirmed,portal_pending_reviews=pending,portal_invalid_rows=[])
    from .map import rebuild_semantics
    rebuild_semantics(result,list(floors.values()))
    return result,bindings,confirmed,pending

def run_spatial_understanding(data,capture,traces,config,output_dir,*,repair=None,attempt=1):
    """Execute exactly one joint GPT request; return a repair error, never an old backend."""
    dest=Path(output_dir);dest.mkdir(parents=True,exist_ok=True)
    scoped,index,picked,refs,context,files=prepare_spatial_request(data,capture,traces,config,dest)
    # Previous task-time proposals are hints, never inside-camera seeds.
    from ..mapping.map_agent import active_agent
    agent=active_agent()
    if agent is not None:
        offered={r[1] for r in picked}
        hints=[]
        for ident,row in agent.store.state.get("joint_candidates",{}).items():
            refs=sorted(set(row.get("evidence_refs",[]))&offered)
            if refs and row.get("kind") in {"region_candidate","portal_proposals"}:
                hints.append({"id":ident,"kind":row["kind"],"evidence_refs":refs,
                    **{k:row[k] for k in ("region_category","features","perspective","opening_description") if k in row}})
        context["task_time_provisional_hints"]=hints[-60:]
        context["task_time_hint_policy"]="Use only as tentative hints; validate with supplied measured images and camera-cell geometry."
    if repair is not None:context["repair_request"]=repair
    write_json(dest/f"joint-request-{attempt:02d}.json",{"system":PROMPT,"input":context})
    # Keep a single ledger and original review budget across explicitly scheduled repairs.
    cfg=review_settings(config["review"],capture,region=True)
    teacher=MappingTeacher("gpt",cfg,dest)
    raw=teacher.json_request(PROMPT,context,files)
    write_json(dest/f"joint-response-{attempt:02d}.json",raw)
    from ..mapping.build import load_depth
    def depth_for(ref):
        fid,view=ref.split(":",1)
        try:return load_depth(relpath(capture,scoped["frames"][fid]["views"][view]["depth"])).squeeze()
        except (OSError,ValueError,KeyError):return None
    try:
        result,bindings,confirmed,pending=validate_spatial_response(data,scoped,index,picked,refs,context,raw,config,depth_for)
    except (ValueError,KeyError,TypeError,IndexError) as error:
        teacher.reject_review(PROMPT,context,files)
        write_json(dest/f"joint-repair-{attempt:02d}.json",{"status":"repair_required","reason":str(error),"spatial_revision":context["spatial_revision"]})
        raise SpatialRepairRequired(str(error),response=raw) from error
    teacher.accept_review(PROMPT,context,files,raw)
    all_records={**confirmed,**pending};sem=result["semantic"]
    audit={"protocol":PROTOCOL,"status":"completed_with_pending_evidence" if pending or any(
        p.get("portal_consistency",{}).get("binding_status")=="needs_review" for p in sem.get("portals",{}).values()) else "completed",
        "spatial_revision":context["spatial_revision"],"requests":1,"joint_request_count":attempt,
        "api_attempts":teacher.calls,"cache_hits":teacher.cache_hits,
        "selected":["scene"],"updates":confirmed,"errors":[],"eligible":1,"candidate_count":1,
        "candidate_scopes":{"joint_scene":1},"without_images":[],"unreviewed":[],"regions_without_images":[],
        "unresolved":raw["unresolved"],"discovered_portals":len(all_records),"reviewed_view_count":len(picked),
        "decisions":{"portal":len(confirmed)},"photo_confirmation":{"mode":"joint_region_portal","confirmed":len(confirmed),"pending":len(pending)}}
    write_json(dest/"joint-audit.json",audit)
    write_json(dest/"region_evidence_audit.json",{"physical_scopes":scoped["_camera_evidence"],"final_regions":bindings})
    write_json(dest/"portal_consistency_audit.json",{k:v.get("portal_consistency",{"binding_status":"not_evaluated"}) for k,v in {**all_records,**sem.get("portals",{})}.items()})
    result["source"]["joint_spatial_portal_audit"]={k:v for k,v in audit.items() if k not in {"updates","errors"}}
    return result,audit

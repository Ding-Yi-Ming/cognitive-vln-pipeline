"""Offline GPT review of contested *physical map cells*, never object labels.

One connected boundary can resolve many objects now or in future. Only measured
contested cells may change owner; free-space geometry and navigation are frozen.
"""
from collections import defaultdict
from pathlib import Path
from math import hypot, isfinite

import numpy as np

from PIL import Image, ImageDraw

from ..io import relpath, write_json
from ..pipeline.teacher import TeacherError
from ..mapping.geometry import Floor
from ..mapping.original_photos import is_original
from ..mapping.teacher_mapping import MappingTeacher
from .object_regions import bind_object_regions, priority_region_policy, core_region_required
from .region_footprints import BOUNDARY_PROTOCOL, validated_ownership
from .review_cache import review_settings
from .mapping_review_priority import low_value_weak, review_priority, trusted_core_spatial, SpatialReviewQueue

DEFAULTS = {"max_calls": 3, "batch_size": 6, "views_per_boundary": 4}
PROMPT = """Resolve the physical room boundary on the measured floor grid, NOT
individual objects. Each boundary is one connected set of contested measured
non-navigable cells, with existing candidate region IDs. Light/dark matching
colors are already owned navigation/physical cells; yellow cells are contested.
The region labels and existing cells are fixed. The camera markers and numbered
photos are real captured views; use the scene and mapped camera XYZ/orientation
to locate walls, doorways, furniture surfaces and open-plan transitions.
Assign contested cells to an existing candidate region only where these views
support ownership. Divide a boundary into parts if different cells belong on
different sides. Never assign a whole shared wall to one side just to finish.
Cells listed in dual_face_cells have independent depth-mask observations from
opposite sides of a wall: leave them unassigned for individual object review.
Observed surface-side conflicts are evidence for review, not automatic ownership.
Do not infer ownership solely from the closest room, room category, or camera
location. Leave unsupported cells unassigned (omit them). Do not move objects,
edit navigation cells, add geometry, invent regions or change room names.
Return JSON only: {"boundary_updates":{"boundary_id":{"assignments":
{"candidate_region_id":[[x,z_start,z_end], ...]},"evidence_refs":["frame:view",...]}}}.
Each inclusive run is in EXACT map-local integer cell coordinates (x fixed,
z_start through z_end). Only supplied contested cells may be assigned, once
each. Cite only the supplied views for that boundary. An empty assignments
object means the boundary could not be resolved. Return one result per boundary.
"""


def _view_info(data, group, floor, capture, image_paths, limit, object_refs):
    cells=group["cells"]
    cx=sum(c[0]+.5 for c in cells)/len(cells)
    cz=sum(c[1]+.5 for c in cells)/len(cells)
    center=((cx+floor.origin[0])*floor.cell,(cz+floor.origin[1])*floor.cell)
    region_refs={rid:set(data["semantic"]["regions"][rid].get("evidence_refs",[]))
                 for rid in group["candidates"]}
    candidates=[]
    for fid,frame in data.get("frames",{}).items():
        for view,record in frame.get("views",{}).items():
            # Official camera locations must never be sent to GPT, including
            # map markers. Physical boundary review uses actual sim cameras.
            if is_original(record):
                continue
            ref=f"{fid}:{view}"
            camera=record.get("camera",{})
            p=camera.get("position")
            if not isinstance(p,(tuple,list)) or len(p)!=3 or not all(isinstance(v,(int,float)) and isfinite(v) for v in p):
                continue
            if not -.2 <= p[1]-floor.y <= 3.:
                continue
            distance=hypot(p[0]-center[0],p[2]-center[1])
            if distance>4.5:
                continue
            memberships=[rid for rid,refs in region_refs.items() if ref in refs]
            if not memberships and ref not in object_refs:
                continue
            path=(image_paths or {}).get(ref)
            if path is None or not Path(path).is_file():
                if not record.get("rgb"):
                    continue
                path=relpath(capture,record["rgb"])
            if not Path(path).is_file():
                continue
            # Prefer cameras looking toward the contested boundary, not other
            # panorama directions recorded at the same station.
            q=camera.get("rotation_xyzw")
            facing=0.
            if isinstance(q,(tuple,list)) and len(q)==4 and all(isinstance(v,(int,float)) and isfinite(v) for v in q):
                axis=np.asarray(q[:3]);local=np.array([0.,0.,-1.])
                forward=local+2*np.cross(axis,np.cross(axis,local)+q[3]*local)
                toward=np.asarray(center)-np.asarray(p)[[0,2]]
                facing=float(np.dot(forward[[0,2]],toward)/(max(np.linalg.norm(toward),1e-6)))
            score=distance+2.*(1.-facing)
            if ref in object_refs:score-=.5
            candidates.append((score,ref,Path(path),camera,memberships))
    candidates.sort(key=lambda r:(r[0],r[1]))
    picked=[]
    # At least one nearby view from each side when available; then use other
    # nearby distinct stations, favoring actual observations of this seam.
    for rid in group["candidates"]:
        match=next((r for r in candidates if rid in r[4] and r not in picked),None)
        if match is not None and len(picked)<limit:
            picked.append(match)
    if group.get("portal_edges") and len(group["candidates"])==1:
        edge=next(iter(group["portal_edges"].values()))
        axis=np.asarray(edge[-1])[[0,2]]-np.asarray(edge[0])[[0,2]]
        for sign in (-1,1):
            match=next((r for r in candidates if sign*float(
                (np.asarray(r[3]["position"])[[0,2]]-center)@axis)>.02 and r not in picked),None)
            if match is not None and len(picked)<limit:
                picked.append(match)
    for r in sorted(candidates,key=lambda r:(r[1] not in object_refs,r[0],r[1])):
        if len(picked)>=limit:
            break
        if r not in picked and all(r[1].split(":")[0]!=p[1].split(":")[0] for p in picked):
            picked.append(r)
    for r in candidates:
        if len(picked)>=limit:
            break
        if r not in picked:
            picked.append(r)
    return picked


def _render(data, ident, group, floor, picked, path):
    """Coordinate-labelled map with exact cell edges plus nearby scene photos."""
    cells=group["cells"]
    palette=("#75b9f0","#72d692","#e6a0ee","#eea779","#94e0de","#ec8b9b")
    colors={rid:palette[i%len(palette)] for i,rid in enumerate(group["candidates"])}
    pad=max(3,round(1.0/floor.cell))
    xs=[c[0] for c in cells]; zs=[c[1] for c in cells]
    # Include the selected camera stations where possible.
    for _,_,_,camera,_ in picked:
        x,z=floor.index(camera["position"])
        xs.append(int(x));zs.append(int(z))
    x0=max(0,min(xs)-pad);x1=min(floor.nav.shape[0]-1,max(xs)+pad)
    z0=max(0,min(zs)-pad);z1=min(floor.nav.shape[1]-1,max(zs)+pad)
    scale=min(28, max(4, 820//max(x1-x0+1,z1-z0+1)))
    w=max(860,(x1-x0+1)*scale+60)
    top=max(65,60+12*((len(colors)+2)//3)) if group.get("discovery") else 65
    h=(z1-z0+1)*scale+top+35
    photo_w=w//2
    image=Image.new("RGB",(w,h+340*((len(picked)+1)//2)), "#181818")
    draw=ImageDraw.Draw(image)
    draw.text((8,5), f"{ident} | floor {floor.id} | {floor.cell:.2f}m/cell | X right, Z down",fill="white")
    portal_edges=group.get("portal_edges",{})
    legend=("yellow=crossing candidates; cyan=measured paths; red numbers=cameras"
            if portal_edges else "yellow=contested; light=nav; dark tint=owned; grey=occupied; red numbers=cameras")
    if group.get("discovery"):
        legend="Discover space entrances anywhere; colored regions; red numbers=cameras"
    draw.text((8,20),legend,fill="white")
    def rect(x,z):
        a=40+(x-x0)*scale;b=top+(z-z0)*scale
        return (a,b,a+scale-1,b+scale-1)
    for x in range(x0,x1+1):
        for z in range(z0,z1+1):
            color="#777777" if floor.occupied[x,z] else "#414141" if floor.free[x,z] else "#090909"
            draw.rectangle(rect(x,z),fill=color)
    for i,(rid,color) in enumerate(colors.items()):
        region=data["semantic"]["regions"][rid]
        tint=tuple(int(int(color[k:k+2],16)*.48) for k in (1,3,5))
        for field,fill in (("physical_cells",tint),("cells",color)):
            for x,z in region.get(field,[]):
                if x0<=x<=x1 and z0<=z<=z1:
                    draw.rectangle(rect(x,z),fill=fill)
        draw.text((8+(i%3)*280,36+(i//3)*12),f"{rid}: {region.get('category','room')}",fill=color)
    for edge in portal_edges.values():
        draw.line([((a+c)//2,(b+d)//2) for a,b,c,d in
                   (rect(*floor.index(p)) for p in edge)],fill="#4bd7e8",width=2)
    if not group.get("discovery"):
        for x,z in cells:
            draw.rectangle(rect(x,z),fill="#ffdc46",outline="#816c11")
    stride=max(1,round(35/scale))
    for x in range(x0,x1+1):
        if (x-x0)%stride==0:draw.text((rect(x,z0)[0],top-13),str(x),fill="white")
    for z in range(z0,z1+1):
        if (z-z0)%stride==0:draw.text((4,rect(x0,z)[1]),str(z),fill="white")
    views=[]
    for i,(_,ref,src,camera,memberships) in enumerate(picked):
        try:
            with Image.open(src) as raw:
                tile=raw.convert("RGB")
                tile.thumbnail((photo_w-12,310),Image.Resampling.LANCZOS)
        except (OSError,ValueError):
            continue
        x,z=map(int,floor.index(camera["position"]))
        if x0<=x<=x1 and z0<=z<=z1:
            a,b,c,d=rect(x,z)
            draw.ellipse((a-3,b-3,c+3,d+3),fill="#ff3333")
            draw.text((a,b),str(i+1),fill="white")
        a=(i%2)*photo_w;b=h+(i//2)*340
        draw.text((a+4,b+3),f"{i+1}: {ref}",fill="white")
        image.paste(tile,(a+4,b+22))
        views.append({"ref":ref,"camera_xyz":camera["position"],
                      "rotation_xyzw":camera.get("rotation_xyzw"),
                      "camera_cell":[x,z],"region_view_refs":memberships})
    if not views:
        return None
    image.save(path,quality=94)
    return {"floor":group["floor"],"candidates":group["candidates"],
            "cells":cells,"cell_m":floor.cell,"origin_xz_cell":list(map(int,floor.origin)),
            "candidate_categories":{r:data["semantic"]["regions"][r].get("category") for r in colors},
            "views":views,"image":path.name,
            "dual_face_cells":group.get("dual_face_cells",[]),
            "observed_surface_conflicts":group.get("observed_surface_conflicts",[])}


def _validate(row, shown):
    if not isinstance(row,dict) or set(row)!={"assignments","evidence_refs"}:
        raise ValueError("invalid boundary response")
    refs=row["evidence_refs"]
    allowed={v["ref"] for v in shown["views"]}
    if not isinstance(refs,list) or not refs or any(not isinstance(r,str) or r not in allowed for r in refs):
        raise ValueError("boundary review requires supplied visual evidence")
    if not isinstance(row["assignments"],dict):
        raise ValueError("invalid assignments")
    cells={}
    permitted={tuple(c) for c in shown["cells"]}
    for rid,runs in row["assignments"].items():
        if not isinstance(runs,list):
            raise ValueError("invalid cell runs")
        cells[rid]=[]
        for run in runs:
            if (not isinstance(run,list) or len(run)!=3 or any(type(v) is not int for v in run)
                    or not 0<=run[2]-run[1]<len(permitted)):
                raise ValueError("invalid cell run")
            cells[rid].extend([[run[0],z] for z in range(run[1],run[2]+1)])
    validated_ownership(shown,cells)
    return {"assignments":cells,"evidence_refs":sorted(set(refs))}


from ..performance import timed

@timed("region_boundary_review")
def run_region_boundary_review(data, capture, config, dest, *, image_paths=None, max_calls=3, ensure_core=False):
    """Review connected ambiguous cells, then rebind every entity in one pass."""
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    cfg={**DEFAULTS,**config.get("region_boundary_review",{})}
    if any(type(v) is not int or v<=0 for v in cfg.values()):
        raise ValueError("region_boundary_review options must be positive integers")
    base=min(max_calls,cfg["max_calls"])
    queue=SpatialReviewQueue([],[],base,cfg["batch_size"])
    reviewed=set()
    audit={"protocol":BOUNDARY_PROTOCOL,"status":"not_needed","requests":0,"api_attempts":0,
           "cache_hits":0,"eligible_boundaries":0,"affected_boundaries":0,"selected_boundaries":0,
           "pending_boundary_cells":0,"unrepresented_boundaries":[],
           "resolved_cells":0,"affected_entities_before":0,"affected_entities_after":0,
           "updates":{},"errors":[],"selected":[]}
    def finish():
        audit.update(queue.metrics(reviewed,audit["selected"],audit["requests"],audit["api_attempts"]))
        data["source"]["region_boundary_review"]={k:v for k,v in audit.items() if k not in {"updates","selected","errors"}}
        write_json(dest/"audit.json",audit)
        return audit
    if not data.get("floor_maps"):
        return finish()
    floors=[Floor.load(f) for f in data["floor_maps"]]
    by_floor={f.id:f for f in floors}
    bind_object_regions(data,floors)
    groups=data["semantic_observation_audit"]["region_physical_footprints"]["boundary_groups"]
    cell_to_group={(g["floor"],tuple(c)):ident for ident,g in groups.items() for c in g["cells"]}
    affected=defaultdict(set);refs=defaultdict(set)
    focused=config.get("targeted_object_review",{}).get("navigation_focused",True)
    deferred=set()
    entities=data["semantic"]["entities"]
    priority=priority_region_policy(data)
    for eid,obj in entities.items():
        if priority and not core_region_required(obj):
            continue
        binding=obj.get("region_binding",{})
        if binding.get("method")!="ambiguous":
            continue
        if not priority and focused and low_value_weak(obj) and (obj.get("detector_evidence") or {}).get("tier")!="reliable":
            deferred.add(eid)
            continue
        for c in binding.get("review_candidates",[]):
            key=cell_to_group.get((c["floor"],tuple(c["cell"])))
            if key:
                affected[key].add(eid);refs[key].update(obj.get("evidence_refs",[]))
    # Complete boundaries that affect objects first, then any remaining known
    # boundary with available evidence, within one small shared review budget.
    side_conflicts=set()
    for r in data["semantic_observation_audit"]["region_physical_footprints"].get("observation_side_conflicts",[]):
        ident=cell_to_group.get((r["floor"],tuple(r["cell"])))
        if ident:
            side_conflicts.add(ident)
            groups[ident].setdefault("observed_surface_conflicts",[]).append(r)
    ordered=sorted((k for k,g in groups.items() if
                    ({tuple(c) for c in g["cells"]}-{tuple(c) for c in g.get("dual_face_cells",[])})
                    and (bool(affected[k]) if priority else not focused or affected[k] or k in side_conflicts)),
                   key=lambda k:(k not in side_conflicts,
                                 -sum(not review_priority(entities[eid])[1] for eid in affected[k]),
                                 -len(affected[k]),-len(groups[k]["cells"]),k))
    audit["deferred_low_value_entities"]=sorted(deferred)
    audit["deferred_unused_boundaries"]=sorted(k for k,g in groups.items() if g["cells"] and k not in ordered)
    required={ident for ident in ordered if (priority or ensure_core) and
              any((core_region_required if priority else trusted_core_spatial)(entities[eid]) for eid in affected[ident])}
    queue=SpatialReviewQueue(ordered,required,base,cfg["batch_size"])
    limit=queue.limit
    audit["eligible_boundaries"]=len(ordered)
    audit["affected_boundaries"]=len(affected)
    audit["pending_boundary_cells"]=sum(len(g["cells"]) for g in groups.values())
    audit["affected_entities_before"]=len(set().union(*affected.values())) if affected else 0
    audit["affected_entities_after"]=audit["affected_entities_before"]
    if not ordered or limit<=0:
        if ordered:audit["status"]="budget_limited"
        return finish()
    teacher=None
    for number in range(1,limit+1):
        shown={};images=[]
        while len(shown)<cfg["batch_size"]:
            ident=queue.pop(number)
            if ident is None:break
            group=groups[ident];floor=by_floor[group["floor"]]
            picked=_view_info(data,group,floor,capture,image_paths,cfg["views_per_boundary"],refs[ident])
            if not picked:
                audit["unrepresented_boundaries"].append(ident)
                continue
            path=dest/f"boundary-{ident}.jpg"
            row=_render(data,ident,group,floor,picked,path)
            if row is not None:
                shown[ident]=row;images.append(path)
            else:
                audit["unrepresented_boundaries"].append(ident)
        if not shown:break
        if teacher is None:
            try:
                teacher=MappingTeacher("gpt",{**review_settings(config["review"],capture,region=True),
                    "max_calls_total":limit,"image_detail":"high"},dest)
            except TeacherError as error:
                audit["status"]="unavailable";audit["errors"].append(str(error))
                return finish()
        context={"scene":data["source"].get("scene"),"phase":"region_boundary_review","boundaries":shown}
        if any(ident in queue.retried for ident in shown):
            context["mandatory_retry"]=True
        audit["selected"].extend(shown);audit["selected_boundaries"]=len(set(audit["selected"]))
        write_json(dest/f"request-{number:02d}.json",context)
        try:
            audit["requests"]+=1
            response=teacher.json_request(PROMPT,context,images)
            write_json(dest/f"response-{number:02d}.json",response)
            if not isinstance(response,dict) or set(response)!={"boundary_updates"} or not isinstance(response["boundary_updates"],dict):
                raise ValueError("invalid boundary_updates")
            rows=response["boundary_updates"];valid={};errors={}
            if set(rows)-set(shown):errors["response"]="unknown boundary"
            for ident,row in shown.items():
                try:
                    valid[ident]=_validate(rows.get(ident),row)
                except (ValueError,TypeError,KeyError) as error:
                    errors[ident]=str(error)
            if errors:
                audit["errors"].append(errors);teacher.reject_review(PROMPT,context,images)
            else:
                teacher.accept_review(PROMPT,context,images,response)
            reviewed.update(valid)
            queue.retry(set(shown)-set(valid))
            for ident,record in valid.items():
                if not any(record["assignments"].values()):
                    continue
                previous=data["semantic"]["region_boundary_reviews"].get(ident,{"assignments":{},"evidence_refs":[]})
                combined={rid:list(cells) for rid,cells in previous["assignments"].items()}
                for rid,cells in record["assignments"].items():
                    combined.setdefault(rid,[]).extend(cells)
                data["semantic"]["region_boundary_reviews"][ident]={"assignments":combined,
                    "evidence_refs":sorted(set(previous["evidence_refs"]+record["evidence_refs"]))}
                audit["updates"][ident]=record
                audit["resolved_cells"]+=sum(map(len,record["assignments"].values()))
        except (TeacherError,OSError,ValueError,TypeError,KeyError,IndexError) as error:
            audit["errors"].append(str(error));queue.retry(shown)
    if teacher is not None:
        audit["api_attempts"]=teacher.calls if isinstance(teacher.calls,int) else 0
        audit["cache_hits"]=teacher.cache_hits if isinstance(teacher.cache_hits,int) else 0
    if audit["updates"]:
        bind_object_regions(data,floors)
    audit["affected_entities_after"]=sum(entities[eid].get("region") is None for eid in set().union(*affected.values())) if affected else 0
    audit["pending_boundary_cells"]=sum(len(g["cells"]) for g in
        data["semantic_observation_audit"]["region_physical_footprints"]["boundary_groups"].values())
    audit["status"]=("partial" if audit["errors"] or audit["affected_entities_after"] or
                     audit["pending_boundary_cells"] else "completed")
    return finish()

"""GPT-first navigation entrances; semantic existence is independent of routing."""
from collections import Counter, defaultdict
from hashlib import sha256
from math import dist, isfinite
from pathlib import Path

import numpy as np

from ..io import read_json, relpath, write_json
from ..pipeline.teacher import TeacherError
from ..v2.geometry import Floor
from ..v2.original_photos import is_original
from ..v2.teacher_mapping import MappingTeacher
from .review_cache import review_settings

PROTOCOL = "gpt_global_map_photo_entrance_v3"
DISCOVERY_PROTOCOLS = {PROTOCOL, "gpt_global_map_entrance_discovery_v2", "gpt_space_entrance_discovery_v1"}
PROMPT = """Your only task is to locate the entrances and exits of indoor spaces.
Use the full coordinate-labelled floor map as the primary spatial reference.
A portal is a meaningful entrance/exit of a room, functional area, corridor,
or smaller space such as a shower. It need not have a door leaf, frame,
wall, or narrow passage. Include open entrances and closed physical doors
when their location is known. Do not include furniture doors or arbitrary
positions inside one space. Do not classify materials or opening mechanisms,
review objects, redraw rooms, or select route edges.
Mark the actual center of each entrance on the map, not a camera position,
room center, or a nearby landmark. The cell is the integer [x,z] index on
the map axes (X right, Z down), NOT world metres or image pixel coordinates.
Use the accompanying numbered photos and marked camera orientations, if
available, to refine the map location and discover entrances within a room.
Trust your spatial understanding of the map. Propose map-supported entrances
also when the supplied overview photos do not show them; these are provisional
and will receive targeted photo confirmation. Cite any actual photos of the
entrance you can identify, not merely photos of its room.
For each distinct entrance return its cell, the existing region IDs it
connects, and a short useful description. For an entrance within one mapped
region or at an exterior boundary, give one region ID. Return all entrances
you identify, not a fixed number. Merge different views of the same physical
entrance; if updating a supplied known portal, set same_as to its ID.
Return exactly {"portals":[{"cell":[x,z],"connects":["region ID"],
"description":"short description","evidence_refs":[],"same_as":null}]}.
Every entrance must have a concrete map location. Do not list unlocalized
names or invent an unseen entrance. The program will handle geometry binding."""


def discovery_batches(data, capture, image_paths, views_per_batch, max_views_per_floor=32):
    """Select globally distributed photo evidence, never portal candidates."""
    floors = {f.id: f for f in map(Floor.load, data["floor_maps"])}
    regions = data["semantic"]["regions"]
    # Explicit map-only discovery still sends one complete map per mapped layer.
    if max_views_per_floor == 0:
        batches = {f"floor_{fid}_0": (fid, None, []) for fid in sorted({r["floor"] for r in regions.values()})}
        return floors, batches, []
    owners = {(r["floor"], tuple(c)): rid for rid, r in regions.items() for c in r.get("cells", [])}
    nodes = data["geometry"]["nodes"]
    frames = data.get("frames", {})
    selected = set(data.get("semantic_observation_audit", {}).get("detector_refs", []))
    # The region evidence inventory contains every historical frame, not just
    # keyframes. Keep the SAM keyframes plus GPT naming seeds rather than
    # re-reviewing thousands of nearly identical photographs.
    selected.update(ref for r in regions.values() for ref in r.get("label_evidence", []))
    if not selected:
        selected = {fid+":"+view for fid, row in frames.items() for view in row.get("views", {})}
    # An original photograph may have a matched simulator camera. Use the
    # measured simulator pose and image, never official dataset camera poses.
    def simulator_ref(ref):
        fid, sep, view = ref.partition(":")
        row = frames.get(fid, {}).get("views", {}).get(view)
        if not sep or not row:
            return None
        if is_original(row):
            view = row.get("matched_simulator_view")
            if not view or view not in frames[fid]["views"]:
                return None
        return fid+":"+view
    refs = {r for ref in selected if (r:=simulator_ref(ref))}
    # Ensure even a region without selected detector photos can be reviewed.
    def item(ref, region_hint=None):
        fid, view = ref.split(":", 1)
        frame = frames.get(fid, {})
        row = frame.get("views", {}).get(view, {})
        camera = row.get("camera", {})
        pos = camera.get("position")
        if is_original(row) or not isinstance(pos, (list, tuple)) or len(pos)!=3 or not all(isinstance(v,(int,float)) and isfinite(v) for v in pos):
            return None
        robot = frame.get("pose", {}).get("position", pos)
        f = (floors[regions[region_hint]["floor"]] if region_hint is not None else
             min(floors.values(), key=lambda f: abs(f.y-robot[1]), default=None))
        if f is None:
            return None
        cell = f.index(robot)
        rid = region_hint or owners.get((f.id, cell))
        if rid is None:
            nearby = [(dist(robot, n["position"]), n["regions"][0]) for n in nodes.values()
                      if n["floor"]==f.id and len(n.get("regions",[]))==1]
            if not nearby:
                return None
            rid = min(nearby)[1]
        path = (image_paths or {}).get(ref)
        if path is None or not Path(path).is_file():
            if not row.get("rgb"):
                return None
            path = relpath(capture, row["rgb"])
        if not Path(path).is_file():
            return None
        return (f.id, rid), (0., ref, Path(path), camera, [rid])
    groups = defaultdict(list)
    for ref in sorted(refs):
        value = item(ref)
        if value:
            groups[value[0]].append(value[1])
    # Region naming seeds are explicitly associated with the space by GPT;
    # retain this evidence even on tiny elevated regions where the camera
    # position itself is closest to a different nominal floor.
    for rid, region in sorted(regions.items()):
        key=(region["floor"],rid)
        existing={p[1] for p in groups[key]}
        for ref in region.get("label_evidence", []):
            ref=simulator_ref(ref)
            if ref and ref not in existing and (value:=item(ref, rid)):
                groups[key].append(value[1]);existing.add(ref)
        if not groups[key]:
            # Prefer explicitly recorded room evidence for uncovered spaces.
            # One complete panorama-sized batch is enough to begin reviewing
            # a room; never claim that rooms without usable photos were reviewed.
            for ref in region.get("evidence_refs", []):
                ref=simulator_ref(ref)
                if ref and ref not in existing and (value:=item(ref, rid)):
                    groups[key].append(value[1]);existing.add(ref)
                if len(groups[key])>=views_per_batch:
                    break
    missing={rid for rid,r in regions.items() if not groups[(r["floor"],rid)]}
    if missing:
        for fid, row in sorted(frames.items()):
            for view in sorted(row.get("views", {})):
                ref=fid+":"+view
                if ref in refs:
                    continue
                value = item(ref)
                if value and value[0][1] in missing and len(groups[value[0]])<views_per_batch:
                    groups[value[0]].append(value[1])
    # Reuse the existing global-region view selection: one station per region
    # first, then graph-distance coverage and complementary viewing directions.
    # The cap is on auxiliary photographs, not on the number of entrances.
    from .global_regions import select_global_views
    batches = {}
    photo_covered = set()
    for fid in sorted({r["floor"] for r in regions.values()}):
        floor_regions={rid:r for rid,r in regions.items() if r["floor"]==fid}
        by_ref={}
        index={}
        for rid,region in sorted(floor_regions.items()):
            station_ids=[n for n in region.get("nodes",[]) if n in nodes and nodes[n]["floor"]==fid]
            for picked in groups.get((fid,rid),[]):
                if not station_ids:
                    continue
                ref=picked[1]
                point=picked[3]["position"]
                n=min(station_ids,key=lambda n:(dist(point,nodes[n]["position"]),n))
                if ref not in index:
                    by_ref[ref]=picked
                    index[ref]=n
        scoped={**data,"semantic":{**data["semantic"],"regions":floor_regions}}
        cues=[{"ref":r} for region in floor_regions.values() for ref in region.get("label_evidence",[])
              if (r:=simulator_ref(ref)) in index]
        chosen=select_global_views(scoped,index,cues,min(max_views_per_floor,len(index))) if index else []
        photo_covered.update(rid for ref in chosen for rid in by_ref[ref][4])
        # No photo is required to identify entrances directly on the map.
        for start in range(0,max(1,len(chosen)),views_per_batch):
            picked=[by_ref[ref] for ref in chosen[start:start+views_per_batch]]
            key=f"floor_{fid}_{start//views_per_batch}"
            batches[key]=(fid,None,picked)
    return floors, batches, sorted(set(regions)-photo_covered)


def render_global_map(data, floor, picked, path, known=None):
    """A full floor map, with exact grid axes and numbered measured cameras."""
    from PIL import Image, ImageDraw, ImageFont
    nx,nz=floor.nav.shape
    scale=max(2,min(18,1560//max(nx,nz)))
    left,top=62,62
    palette=("#7abdf0","#81c98e","#c8a0eb","#efb279","#76c9d0","#e7a6bb",
             "#dacb72","#9dafea","#a2d5ac","#cdb0a1","#f0a0a0","#a8c4d8")
    regions={rid:r for rid,r in data["semantic"]["regions"].items() if r["floor"]==floor.id}
    colors={rid:palette[i%len(palette)] for i,rid in enumerate(sorted(regions))}
    rgb=np.zeros((nx,nz,3),dtype=np.uint8)
    rgb[:]=[24,24,24]
    rgb[floor.free]=[74,74,74]
    rgb[floor.nav]=[180,180,180]
    rgb[floor.occupied]=[98,98,98]
    for rid,r in regions.items():
        color=tuple(int(colors[rid][k:k+2],16) for k in (1,3,5))
        for x,z in r.get("cells",[]):
            if 0<=x<nx and 0<=z<nz and floor.nav[x,z]:
                rgb[x,z]=color
    image=Image.new("RGB",(left+nx*scale+340,max(top+nz*scale+44,80+30*len(regions))),"#ffffff")
    image.paste(Image.fromarray(rgb.transpose(1,0,2)).resize((nx*scale,nz*scale),Image.Resampling.NEAREST),(left,top))
    draw=ImageDraw.Draw(image)
    try:
        font=ImageFont.truetype("DejaVuSans.ttf",14)
        small=ImageFont.truetype("DejaVuSans.ttf",11)
    except OSError:
        font=small=ImageFont.load_default()
    def pixel(cell):
        return (left+(float(cell[0])+.5)*scale,top+(float(cell[1])+.5)*scale)
    draw.text((left,10),f"Floor layer {floor.id} | cell={floor.cell:.3f} m | X right, Z down",font=font,fill="black")
    draw.text((left,30),"Read integer grid indices [x,z]. Numbered red arrows = camera positions and headings.",font=small,fill="black")
    step=max(5,5*int(np.ceil(45/(5*scale))))
    for x in range(0,nx,step):
        px,_=pixel((x,0))
        draw.line((px,top,px,top+nz*scale),fill="#59616b",width=1)
        draw.text((px-5,top-17),str(x),font=small,fill="black")
        draw.text((px-5,top+nz*scale+5),str(x),font=small,fill="black")
    for z in range(0,nz,step):
        _,py=pixel((0,z))
        draw.line((left,py,left+nx*scale,py),fill="#59616b",width=1)
        draw.text((left-30,py-6),str(z),font=small,fill="black")
    legend_x=left+nx*scale+14
    nodes=data["geometry"]["nodes"]
    for i,(rid,r) in enumerate(sorted(regions.items())):
        yy=top+30*i
        draw.rectangle((legend_x,yy,legend_x+15,yy+15),fill=colors[rid],outline="#444444")
        draw.text((legend_x+21,yy),f"{rid}",font=small,fill="black")
        draw.text((legend_x+21,yy+13),r.get("label",r.get("category","room")),font=small,fill="black")
        if r.get("anchors") and r["anchors"][0] in nodes:
            x,z=pixel(floor.index(nodes[r["anchors"][0]]["position"]))
            draw.text((x+3,z-7),rid.split(".")[-1],font=small,fill="black",stroke_width=2,stroke_fill="white")
    for n in nodes.values():
        if n["floor"]!=floor.id:
            continue
        x,z=pixel(floor.index(n["position"]))
        draw.ellipse((x-1,z-1,x+1,z+1),fill="#292929")
    views=[]
    for i,(_,ref,src,camera,memberships) in enumerate(picked,1):
        cell=list(map(int,floor.index(camera["position"])))
        x,z=pixel(cell)
        q=camera.get("rotation_xyzw")
        if isinstance(q,(list,tuple)) and len(q)==4 and all(isinstance(v,(int,float)) and isfinite(v) for v in q):
            axis=np.asarray(q[:3]);local=np.array([0.,0.,-1.])
            forward=local+2*np.cross(axis,np.cross(axis,local)+q[3]*local)
            u=forward[[0,2]]
            norm=np.linalg.norm(u)
            if norm>1e-6:
                tip=np.array([x,z])+u/norm*max(12,scale*2)
                draw.line((x,z,*tip),fill="#b71c1c",width=3)
        draw.ellipse((x-3,z-3,x+3,z+3),fill="#d71920",outline="white")
        draw.text((x+5,z-8-((i-1)%3)*9),str(i),font=small,fill="#bd1118",stroke_width=2,stroke_fill="white")
        views.append({"number":i,"ref":ref,"camera_cell":cell,"camera_xyz":camera["position"],
                      "rotation_xyzw":q,"regions":memberships})
    for i,(ident,p) in enumerate(sorted((known or {}).items()),1):
        if p["floor"]!=floor.id:
            continue
        x,z=pixel(p["cell"])
        draw.ellipse((x-6,z-6,x+6,z+6),fill="#ffe34b",outline="#382900",width=2)
        draw.text((x+7,z+3),f"P{i}",font=small,fill="black",stroke_width=2,stroke_fill="white")
    image.save(path,quality=95)
    return {"floor":floor.id,"cell_m":floor.cell,"origin_xz_cell":list(map(int,floor.origin)),
            "grid_shape_xz":[nx,nz],"coordinate_system":"integer grid indices; X right, Z down",
            "candidate_categories":{rid:r.get("label",r.get("category","room")) for rid,r in regions.items()},
            "views":views,"image":Path(path).name}


def render_numbered_photos(picked, dest, key):
    """Separate JPEG inputs avoid the huge downscaled contact sheet."""
    from PIL import Image, ImageDraw
    paths=[]
    for i,(_,ref,src,_,_) in enumerate(picked,1):
        with Image.open(src) as raw:
            photo=raw.convert("RGB")
            photo.thumbnail((768,768),Image.Resampling.LANCZOS)
        canvas=Image.new("RGB",(max(340,photo.width),photo.height+24),"white")
        ImageDraw.Draw(canvas).text((5,5),f"View {i}: {ref}",fill="black")
        canvas.paste(photo,(0,24))
        path=dest/f"{key}-view-{i:02d}.jpg"
        canvas.save(path,quality=94)
        paths.append(path)
    return paths


def validate_discoveries(response, shown, known, floors):
    """Validate format/references only, not whether a GPT entrance really exists."""
    if not isinstance(response,dict) or set(response)!={"portals"} or not isinstance(response["portals"],list):
        raise ValueError("expected a list of entrances")
    f=floors[shown["floor"]]
    allowed=set(shown["candidate_categories"])
    refs={v["ref"] for v in shown["views"]}
    records=[]
    for row in response["portals"]:
        if not isinstance(row,dict) or not {"cell","connects","description","evidence_refs"}<=row.keys():
            raise ValueError("missing portal location or semantic fields")
        cell=row["cell"]; connections=row["connects"]; evidence=row["evidence_refs"]
        description=row["description"]; same=row.get("same_as"); edge=row.get("edge")
        if not isinstance(cell,list) or len(cell)!=2 or any(type(v) is not int for v in cell) or any(not 0<=v<n for v,n in zip(cell,f.nav.shape)):
            raise ValueError("portal cell must be an in-map grid coordinate")
        if not isinstance(connections,list) or not 1<=len(connections)<=2 or any(not isinstance(r,str) or r not in allowed for r in connections) or len(set(connections))!=len(connections):
            raise ValueError("portal connections must cite shown region IDs")
        if not isinstance(description,str) or not description.strip():
            raise ValueError("missing portal description")
        if not isinstance(evidence,list) or any(not isinstance(r,str) or r not in refs for r in evidence):
            raise ValueError("photo references must cite supplied photographs")
        if same is not None and (not isinstance(same,str) or same not in known or known[same]["floor"]!=f.id):
            raise ValueError("unknown existing portal ID")
        # A missing or unsupported edge cannot veto semantic existence.
        edge=edge if isinstance(edge,str) and edge in shown.get("edges",{}) else None
        records.append({"kind":"portal","floor":f.id,"cell":cell,"position":f.xyz(tuple(cell)),
                        "position_source":"gpt_map_grid","grid_cell_m":f.cell,
                        "connections":connections,"description":description.strip(),
                        "evidence_refs":sorted(set(evidence)),"edge":edge,"same_as":same})
    return records


def run_discovery(data,capture,config,dest,*,image_paths=None,max_calls=None):
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    cfg=config.get("portal_review",{})
    views=cfg.get("views_per_batch",32);attempts=cfg.get("max_attempts",3)
    maximum=cfg.get("max_views_per_floor",32)
    if (type(views) is not int or not 1<=views<=64 or type(attempts) is not int or attempts<1
            or type(maximum) is not int or maximum<0):
        raise ValueError("invalid portal discovery batch settings")
    floors,batches,missing=discovery_batches(data,capture,image_paths,views,maximum)
    manifest={k:{"floor":fid,"region":rid,"refs":[p[1] for p in picked]} for k,(fid,rid,picked) in batches.items()}
    stored=dest/"discovery-verdicts.json"
    sem=data["semantic"]
    known={}; done=set()
    if stored.is_file():
        saved=read_json(stored)
        if saved.get("protocol")!=PROTOCOL or saved.get("batches")!=manifest:
            raise ValueError("saved portal discovery differs from current archived views")
        known=saved["portals"];done=set(saved["completed"])
    audit={"protocol":PROTOCOL,"requests":0,"api_attempts":0,"cache_hits":0,"selected":[],
           "errors":[],"updates":{},"eligible":len(batches)-len(done),"candidate_count":len(batches),
           "candidate_scopes":{"full_floor_maps":len(batches)},"without_images":missing,
           "unreviewed":sorted(set(batches)-done),"status":"not_needed",
           "regions_without_images":missing,"max_views_per_floor":maximum,
           "planned_photo_count":sum(len(m["refs"]) for m in manifest.values()),
           "reviewed_view_count":sum(len(manifest[k]["refs"]) for k in done)}
    write_json(dest/"discovery-batches.json",manifest)
    def finish():
        audit["unreviewed"]=sorted(set(batches)-done)
        audit["reviewed_view_count"]=sum(len(manifest[k]["refs"]) for k in done)
        audit["discovered_portals"]=len(known)
        audit["discovery_requests"]=audit["requests"]
        if audit["status"] not in {"unavailable","budget_limited"}:
            audit["status"]="partial" if audit["unreviewed"] else "completed"
        if done and not audit["unreviewed"]:
            # Do not publish incomplete global discovery as a completed map.
            sem["portal_discovery_protocol"]=PROTOCOL
            sem["portal_discoveries"]=known
            if maximum>0:
                from .portal_photo_confirmation import confirm_portals
                remaining=None if max_calls is None else max(0,max_calls-audit["requests"])
                final,pending,photo_audit=confirm_portals(data,known,floors,capture,config,
                    dest/"photo-confirmation",image_paths=image_paths,max_calls=remaining)
                sem["portal_pending_reviews"]=pending
                audit["photo_confirmation"]=photo_audit
                for k in ("requests","api_attempts","cache_hits"):
                    audit[k]+=photo_audit[k]
                if photo_audit["pending"]:
                    audit["status"]="completed_with_pending_evidence"
            else:
                # Explicit map-only ablation remains available, never mistaken
                # for the default photo-confirmed experiment.
                final={k:{**r,"photo_confirmation":"map_only_ablation"} for k,r in known.items()}
                sem["portal_pending_reviews"]={}
            sem["portal_reviews"]=final
            audit["decisions"]={"portal":len(final)}
            for fid in sorted({batches[k][0] for k in done}):
                render_global_map(data,floors[fid],[],dest/f"located-portals-floor-{fid}.jpg",final)
                render_global_map(data,floors[fid],[],dest/f"discovered-portals-floor-{fid}.jpg",known)
        else:
            audit["decisions"]={"portal":0}
        write_json(dest/"audit.json",audit)
        return audit
    if not audit["unreviewed"]:
        return finish()
    budget=max_calls if max_calls is not None else len(audit["unreviewed"])*attempts
    if budget<=0:
        audit["status"]="budget_limited";return finish()
    try:
        teacher=MappingTeacher("gpt",{**review_settings(config["review"],capture,region=True),
            "max_calls_total":budget,"image_detail":"high"},dest)
    except TeacherError as error:
        audit["status"]="unavailable";audit["errors"].append(str(error));return finish()
    regions=sem["regions"];geometry=data["geometry"];nodes=geometry["nodes"]
    for key,(fid,rid,picked) in batches.items():
        if key in done or audit["requests"]>=budget:
            continue
        f=floors[fid]
        path=dest/(key+"-map.jpg")
        shown=render_global_map(data,f,picked,path,known)
        images=[path]+render_numbered_photos(picked,dest,key)
        shown["known_portals"]={k:{v:r[v] for v in ("cell","connections","description")}
                              for k,r in known.items() if r["floor"]==fid}
        context={"scene":data["source"].get("scene"),"phase":"space_entrance_discovery","map":shown}
        audit["selected"].append(key)
        for attempt in range(attempts):
            if audit["requests"]>=budget:break
            audit["requests"]+=1;n=audit["requests"]
            write_json(dest/f"request-{n:03d}.json",context)
            try:
                response=teacher.json_request(PROMPT,context,images)
                write_json(dest/f"response-{n:03d}.json",response)
                records=validate_discoveries(response,shown,known,floors)
                teacher.accept_review(PROMPT,context,images,response)
                for i,record in enumerate(records):
                    same=record.pop("same_as")
                    ident=same or "portal_"+sha256(f"{key}:{i}".encode()).hexdigest()[:20]
                    if same:
                        record["evidence_refs"]=sorted(set(record["evidence_refs"])|set(known[same]["evidence_refs"]))
                    known[ident]=record;audit["updates"][ident]=record
                done.add(key)
                write_json(stored,{"protocol":PROTOCOL,"batches":manifest,"completed":sorted(done),"portals":known})
                break
            except (TeacherError,OSError,ValueError,TypeError,KeyError,IndexError) as error:
                audit["errors"].append({"batch":key,"error":str(error)})
                teacher.reject_review(PROMPT,context,images)
                context={**context,"validation_feedback":str(error)}
    audit["api_attempts"]=teacher.calls if isinstance(teacher.calls,int) else 0
    audit["cache_hits"]=teacher.cache_hits if isinstance(teacher.cache_hits,int) else 0
    return finish()


def bind_discovered(data):
    """Keep every GPT portal. Attach only already measured, compatible crossings."""
    from .portal_review import crossing_candidates, _binding
    from .map import project_on_path
    sem=data["semantic"];geometry=data["geometry"];nodes=geometry["nodes"];edges=geometry["edges"]
    # The geometric scan is used only after GPT has located entrances.
    candidates=crossing_candidates(data,include_interior=False)
    portals={};unbound={};anchors=set()
    for ident,record in sem["portal_reviews"].items():
        point=record["position"];connections=record["connections"];fid=record["floor"]
        scope="between_regions" if len(connections)==2 else "within_region"
        portal={**record,"scope":scope,"motion":"unknown","material":"unknown",
                "geometry_edges":[],"directions":{},"sides":{},"normal_xz":[0.,0.],"anchors":[],
                "binding_status":"semantic_only"}
        options={}
        if scope=="between_regions":
            for g in candidates.values():
                if g["floor"]==fid and set(g["candidates"])==set(connections):
                    options.update({eid:p for eid,p in g["edges"].items() if dist(point,p)<=.40})
        else:
            # A same-room entrance may be a nearby parallel path. Require GPT
            # to explicitly identify the crossing edge before attaching it.
            selected=record.get("edge")
            if selected in edges:
                e=edges[selected]
                if all(nodes[e[k]]["floor"]==fid and connections[0] in nodes[e[k]].get("regions",[]) for k in ("from","to")):
                    where=project_on_path(e["path"],point,height_aware=True)
                    if where and where[0]<=.30 and abs(where[2][1]-point[1])<=.25:
                        options[selected]=where[2]
                        reverse=e["to"]+">"+e["from"]
                        if reverse in edges:options[reverse]=where[2]
        if options:
            selected=record.get("edge") if record.get("edge") in options else min(options,key=lambda e:(dist(point,options[e]),e))
            threshold=options[selected]
            bound=_binding(threshold,selected,options,geometry)
            if bound:
                portal.update(bound,threshold_position=threshold,binding_status="verified_crossing")
                anchors.update(bound["anchors"])
        # Always retain the GPT grid coordinate and record the closest safe
        # existing station on each named side, with its actual separation.
        # A distant node is not misrepresented as the location of the portal.
        nearest=[]
        for rid in connections:
            choices=[(dist(point,n["position"]),nid) for nid,n in nodes.items()
                     if n["floor"]==fid and rid in n.get("regions",[]) and n.get("adjacent")
                     and n.get("navigation_attributes",{}).get("can_stop",True)
                     and n.get("navigation_attributes",{}).get("can_traverse",True)]
            if choices:
                gap,nid=min(choices)
                nearest.append({"region":rid,"node":nid,"distance_m":round(gap,3)})
                if portal["binding_status"]=="semantic_only" and gap<=1.10:
                    portal["anchors"].append(nid)
        portal["nearest_nodes"]=nearest
        if portal["binding_status"]=="semantic_only":
            portal["anchors"]=sorted(set(portal["anchors"]))
            unbound[ident]={**portal,"reason":"no_verified_crossing"}
        portals[ident]=portal
        for rid in connections:
            sem["regions"][rid].setdefault("portals",[]).append(ident)
        if scope=="between_regions" and portal["geometry_edges"]:
            ra,rb=connections
            sem["relations"][f"structural:{ident}"]={"subject":ra,"object":rb,
                "type":"connected_by_door","portal":ident,"status":"verified_geometry_and_visual",
                "edges":portal["geometry_edges"],"evidence_refs":record["evidence_refs"]}
    sem["portals"]=portals;sem["unbound_portals"]=unbound
    return sorted(anchors)

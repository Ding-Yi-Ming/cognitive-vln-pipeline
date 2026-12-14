"""GPT-first navigation entrances; semantic existence is independent of routing."""
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from math import dist, isfinite
from pathlib import Path

import numpy as np

from ..io import read_json, relpath, write_json
from ..pipeline.teacher import TeacherError
from ..mapping.geometry import Floor
from ..mapping.original_photos import is_original
from ..mapping.teacher_mapping import MappingTeacher
from .review_cache import review_settings

SEMANTIC_ANCHOR_M = 1.10
PROTOCOL = "gpt_joint_scene_fixed_photos_v9"
DISCOVERY_PROTOCOLS = {PROTOCOL, "gpt_joint_scene_fixed_photos_v8", "gpt_joint_scene_fixed_photos_v7", "gpt_joint_scene_fixed_photos_v6", "gpt_joint_scene_entrance_coverage_v5",
                       "gpt_joint_scene_entrances_v4", "gpt_global_map_photo_entrance_v3",
                       "gpt_global_map_entrance_discovery_v2", "gpt_space_entrance_discovery_v1"}
PROMPT = """In ONE joint annotation, mark ALL meaningful doors and entrances/exits
of this entire indoor scene on the supplied coordinate-labelled maps.
Your only task is entrance discovery, localization and identity resolution.
A portal is where a person enters or leaves a room, functional area,
corridor or smaller space such as a shower. A door leaf, frame, wall or
narrow passage is not required. Include open entrances and physical doors.
Exclude furniture doors and arbitrary locations inside one space.
All maps and photos describe ONE scene, not independent review tasks.
Geometric height layers may be adjacent steps, small elevated bathroom
areas or parts of the same room; they are NOT necessarily different floors.
Use layer heights, common world coordinates, region labels and photo poses
to understand the full scene together. Do not output the same physical
entrance twice because it appears in different images, neighboring rooms,
or local height layers. Distinguish genuinely different entrances.
Inspect the supplied photos jointly. For EACH confirmed portal, cite at
least TWO distinct camera views that actually show the SAME entrance or
spatial transition, not just the room. Use the map and both views to locate
the actual entrance center, not a camera, room center or nearby landmark.
Choose the map layer that best represents its physical location. The cell
is an integer [x,z] grid index on that layer (X right, Z down), not metres
or image pixels. Region IDs may belong to different adjacent height layers.
For connects give only the one or two region IDs directly on the sides
of this opening, one representative per physical side.
Use just one region for an internal enclosure without its own room, or an
exterior door. A step or small height patch can be part of the same room.
Put additional nearby map subdivisions in context_regions, never in connects
solely due to grid overlap, photographic viewpoint or a line of sight.
Check what a person reaches immediately after crossing, before any other door.
Use the center of the passage at floor level, not the open leaf or its handle.
Match the two faces, hinges, reflections and frame to a single opening before
returning even an insufficient candidate. A door edge alone does not imply
a second doorway. Keep nearby distinct openings separate.
Before returning, check all rooms and their internal enclosures, including
bathroom/shower/toilet partitions, physical sliding doors and distinct
open-plan connections. Give each opening a short distinguishing description.
Identify what it connects or where it leads and a nearby landmark or visible
feature when available. Mention a sliding door, frosted glass, frame color
or bed beside the opening only if supported. Avoid generic names like "door".
Return all entrances in a SINGLE list, after resolving duplicates globally.
Look for enclosure entrances from the approach as well as inside. A fixture
or panel alone is not an entrance. If an independent entrance is plausible
but lacks two actual views, mark insufficient and explain the missing evidence
in evidence_gap. Retain its best position and do not invent references. In an explicit
map-only ablation, use status confirmed for map-supported entrances and
empty evidence_refs. Do not classify door materials/motion, review objects,
redraw rooms, or select routing edges.
Return exactly {"portals":[{"floor":0,"cell":[x,z],
"connects":["region ID"],"context_regions":[],"description":"short navigation description",
"evidence_gap":"empty for confirmed, otherwise what is missing",
"status":"confirmed/insufficient","evidence_refs":["frame:view","frame:view"]}]}.
Every record must have a concrete map coordinate. There is no fixed number
of entrances. Do not guess hidden entrances. The program handles geometry
binding and trusts your semantic judgments."""


def fixed_photo_refs(data):
    """Read the frozen mapping photo inventory; never search the capture archive."""
    refs=data.get("semantic_observation_audit",{}).get("detector_refs")
    if not isinstance(refs,list) or not refs:
        raise ValueError("fixed mapping photo inventory (detector_refs) is missing")
    return set(refs)


def _near_obstruction(depth):
    """An almost entirely close surface provides little approach context."""
    if depth is None or not depth.size:
        return False
    return np.mean(np.isfinite(depth) & (depth > 0) & (depth < .30)) >= .95


def entrance_photo_pair(rows,position,evidence=(),*,depth_for=None,approach=False):
    """Rank already selected mapping RGB by target projection and viewpoint.

    Projection is a prioritization proxy, not a visibility or semantic test.
    Do not discard known useful evidence just because the old coordinate errs.
    """
    point=np.asarray(position,dtype=float)
    known=set(evidence)
    unique={row[1]:row for row in rows}
    ranked=[]
    for row in unique.values():
        camera=row[3];pos=np.asarray(camera["position"],dtype=float)
        delta=point-pos
        distance=float(np.linalg.norm(delta[[0,2]]))
        q=np.asarray(camera.get("rotation_xyzw") or [],dtype=float)
        projected=False
        visibility=None
        if q.size==4 and np.linalg.norm(q)>1e-8 and all(
                isinstance(camera.get(k),(int,float)) for k in ("fx","fy","cx","cy","width","height")):
            q=q/np.linalg.norm(q);axis=-q[:3]
            for height in (.65,1.25):
                world=delta.copy();world[1]+=height
                local=world+2*np.cross(axis,np.cross(axis,world)+q[3]*world)
                depth=-local[2]
                if depth<=.15:continue
                u=camera["cx"]+camera["fx"]*local[0]/depth
                v=camera["cy"]-camera["fy"]*local[1]/depth
                if 0<=u<camera["width"] and 0<=v<camera["height"]:
                    projected=True
                    measured=depth_for(row[1]) if depth_for else None
                    if measured is None:
                        break
                    x,y=int(u),int(v)
                    patch=measured[max(0,y-2):y+3,max(0,x-2):x+3]
                    good=patch[np.isfinite(patch)&(patch>0)]
                    if good.size:
                        # Rank a clear line of sight ahead of a nearer wall.
                        # A panel at the opening itself is useful evidence.
                        visibility=bool(np.median(good)>=depth-.25)
                        if visibility:
                            break
        # Prioritize views of the actual target, with close and centered
        # poses preferred by the existing boundary retrieval score.
        rank=(row[1] not in known,not projected,visibility is False,
              approach and distance<.8,float(row[0]),distance,row[1])
        ranked.append((rank,row))
    ranked.sort(key=lambda x:x[0])
    if not ranked:return []
    first=ranked[0][1]
    first_pos=np.asarray(first[3]["position"],float)
    first_pose=_pose_signature(first[3])
    others=[(rank,row) for rank,row in ranked[1:] if _pose_signature(row[3])!=first_pose]
    if not others:return [first]
    def second_score(pair):
        rank,row=pair
        d=float(np.linalg.norm(np.asarray(row[3]["position"],float)-first_pos))
        return (*rank[:4],d<.20,*rank[4:])
    return [first,min(others,key=second_score)[1]]


def discovery_batches(data, capture, image_paths, views_per_batch=32, max_views_per_floor=None, *, camera_pose_evidence=False):
    """Prepare GPT inputs only, using the fixed mapping photo inventory."""
    floors = {f.id: f for f in map(Floor.load, data["floor_maps"])}
    regions = data["semantic"]["regions"]
    # Explicit map-only discovery still sends one complete map per mapped layer.
    if max_views_per_floor == 0:
        batches = {f"floor_{fid}_0": (fid, None, []) for fid in sorted({r["floor"] for r in regions.values()})}
        return floors, batches, []
    owners = {(r["floor"], tuple(c)): rid for rid, r in regions.items() for c in r.get("cells", [])}
    nodes = data["geometry"]["nodes"]
    frames = data.get("frames", {})
    camera_rows={}
    if camera_pose_evidence:
        from .camera_region_binding import bind_camera_views
        camera_rows=bind_camera_views(frames,list(floors.values()),regions,nodes)
    selected = fixed_photo_refs(data)
    # Keep the existing measured-camera policy. A native RGB-D reference
    # may resolve to its matched simulator image ONLY if that image was
    # also selected for mapping; never import an extra historical view.
    # An original photograph may have a matched simulator camera. Use the
    # measured simulator pose and image, never official dataset camera poses.
    def simulator_ref(ref):
        if ref not in selected:
            return None
        fid, sep, view = ref.partition(":")
        row = frames.get(fid, {}).get("views", {}).get(view)
        if not sep or not row:
            return None
        if is_original(row):
            view = row.get("matched_simulator_view")
            if not view or view not in frames[fid]["views"]:
                return None
        resolved=fid+":"+view
        return resolved if resolved in selected else None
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
        if camera_pose_evidence:
            binding=camera_rows.get(ref,{})
            if binding.get("binding_status") not in {"bound","no_safe_anchor"}:
                return None
            rid=binding["camera_region"];f=floors[binding["camera_floor_id"]]
            if region_hint is not None and rid!=region_hint:
                return None
        else:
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
                if ref not in refs:
                    continue
                value = item(ref)
                if value and value[0][1] in missing and len(groups[value[0]])<views_per_batch:
                    groups[value[0]].append(value[1])
    # Use existing boundary photo retrieval on the frozen inventory.
    # Select useful evidence, not a fixed-size global room sample.
    from .region_boundary_review import _view_info
    from .portal_review import crossing_candidates
    # Reuse the existing door/boundary photo retrieval, but expose only the
    # frozen measured images. This is not a new keyframe selection strategy.
    # Existing geometry hints are used to order GPT images, never to limit
    # which entrances GPT may discover or retain.
    scoped_frames={}
    for ref in sorted(refs):
        fid,view=ref.split(":",1)
        if fid not in scoped_frames:
            scoped_frames[fid]={**frames[fid],"views":{}}
        scoped_frames[fid]["views"][view]=frames[fid]["views"][view]
    photo_source={**data,"frames":scoped_frames}
    @lru_cache(maxsize=128)
    def depth_for(ref):
        frame_id,view=ref.split(":",1)
        record=scoped_frames[frame_id]["views"][view]
        if not record.get("depth") or capture is None:
            return None
        from ..mapping.build import load_depth
        try:
            depth=load_depth(relpath(capture,record["depth"])).squeeze()
        except (OSError,ValueError,KeyError):
            return None
        cam=record["camera"]
        return depth if depth.shape==(cam.get("height"),cam.get("width")) else None

    @lru_cache(maxsize=None)
    def blocked(ref):
        return _near_obstruction(depth_for(ref))

    boundary_hints=crossing_candidates(data)
    batches = {}
    photo_covered = set()
    for fid in sorted({r["floor"] for r in regions.values()}):
        floor_regions={rid:r for rid,r in regions.items() if r["floor"]==fid}
        by_ref={}
        for rid in sorted(floor_regions):
            for picked in groups.get((fid,rid),[]):
                ref=picked[1]
                if ref in by_ref:
                    previous=by_ref[ref]
                    by_ref[ref]=(*previous[:4],sorted(set(previous[4])|set(picked[4])))
                else:
                    by_ref[ref]=picked

        # Existing portal evidence is reused only if it belongs to the fixed
        # measured photo inventory. Old portal IDs/labels are not sent to GPT.
        door_groups=[]
        for ident,g in sorted(boundary_hints.items()):
            if g["floor"]!=fid or not g["edges"]:
                continue
            cells=[list(map(int,floors[fid].index(p))) for p in g["edges"].values()]
            group={"floor":fid,"candidates":g["candidates"],"cells":cells}
            interior=g.get("scope")=="within_region"
            rows=_view_info(photo_source,group,floors[fid],capture,image_paths,12 if interior else 2,refs)
            if interior:
                center=np.mean(list(g["edges"].values()),axis=0)
                rows=entrance_photo_pair(rows,center,depth_for=depth_for,approach=True)
            if rows:
                door_groups.append(rows)
        # Prior discoveries may have valid coordinates but no reusable
        # evidence in the fixed inventory. Retrieve replacement pictures
        # around those coordinates instead of silently dropping the hint.
        previous={}
        for key in ("portal_discoveries","portal_pending_reviews","portals"):
            previous.update(data["semantic"].get(key,{}))
        def local_photos(position, connections, evidence=()):
            cell=tuple(map(int,floors[fid].index(position)))
            # A toilet, partition or closed doorway may occupy a blocked
            # cell. Bounds, not walkability, determine photo search validity.
            if not all(0<=v<n for v,n in zip(cell,floors[fid].nav.shape)):
                return []
            group={"floor":fid,"candidates":connections,"cells":[list(cell)]}
            rows=_view_info(photo_source,group,floors[fid],capture,image_paths,12,refs)
            return entrance_photo_pair(rows,position,evidence,depth_for=depth_for)
        for _,p in sorted(previous.items()):
            if p.get("floor")!=fid or p.get("position") is None:
                continue
            connections=[rid for rid in p.get("connections",[]) if rid in regions]
            if not connections:
                continue
            evidence=list(dict.fromkeys(p.get("evidence_refs",[])))
            existing=[by_ref[r] for r in evidence if r in by_ref]
            rows=entrance_photo_pair(existing+local_photos(p["position"],connections,evidence),
                                     p["position"],evidence)
            if rows:
                door_groups.append(rows)
        # A door inside a bathroom may not have a graph boundary at all.
        # Use the existing confirmed shower/toilet/door object observations
        # as image retrieval cues, not as a prediction that a door exists.
        for _,obj in sorted(data["semantic"].get("entities",{}).items()):
            rid=obj.get("region")
            if (rid not in floor_regions or obj.get("position") is None
                or obj.get("status") not in {"confirmed","corrected","gpt_observed"}
                or obj.get("category") not in {"shower","shower door","shower enclosure",
                                              "toilet","door","doorway","sliding door","glass door"}):
                continue
            evidence=obj.get("vlm_annotation",{}).get("evidence_refs",[])
            point=list(obj["position"])
            # Fixture centers are elevated object coordinates, whereas the
            # photo projection helper expects a ground-level location.
            cell=tuple(map(int,floors[fid].index(point)))
            if not all(0<=v<n for v,n in zip(cell,floors[fid].nav.shape)):
                continue
            point[1]=floors[fid].xyz(cell)[1]
            rows=local_photos(point,[rid],evidence)
            if rows:
                door_groups.append(rows)
        # One view of each opening first, then a second. There is no
        # default image quota, and no padding with unrelated room photos.
        chosen=[]
        def include(row):
            ref=row[1]
            if camera_pose_evidence:
                bound=camera_rows.get(ref,{})
                if bound.get("binding_status") not in {"bound","no_safe_anchor"} or bound["camera_floor_id"]!=fid:
                    return
                row=(*row[:4],[bound["camera_region"]])
            if ref in by_ref:
                previous=by_ref[ref]
                by_ref[ref]=(*previous[:4],sorted(set(previous[4])|set(row[4])))
            else:
                by_ref[ref]=row
            if ref not in chosen and (max_views_per_floor is None or len(chosen)<max_views_per_floor):
                chosen.append(ref)

        for i in range(2):
            for rows in door_groups:
                if i<len(rows) and not blocked(rows[i][1]):
                    include(rows[i])

        # Only rooms with no selected evidence get a small discovery aid.
        # Preserve opportunities to find entrances absent from graph hints,
        # without filling any arbitrary image budget.
        for rid,region in sorted(floor_regions.items()):
            if any(rid in by_ref[ref][4] for ref in chosen):
                continue
            seeds={r for ref in region.get("label_evidence",[]) if (r:=simulator_ref(ref))}
            rows=sorted(groups.get((fid,rid),[]),key=lambda row:(row[1] not in seeds,row[1]))
            # Keep even a poor view if it is the room's only evidence.
            rows=[row for row in rows if not blocked(row[1])] or rows
            used_frames=set()
            for row in rows:
                frame_id=row[1].split(":",1)[0]
                if frame_id in used_frames:
                    continue
                include(row)
                used_frames.add(frame_id)
                if len(used_frames)>=2:
                    break
        photo_covered.update(rid for ref in chosen for rid in by_ref[ref][4])
        # No photo is required to identify entrances directly on the map.
        for start in range(0,max(1,len(chosen)),views_per_batch):
            picked=[by_ref[ref] for ref in chosen[start:start+views_per_batch]]
            key=f"floor_{fid}_{start//views_per_batch}"
            batches[key]=(fid,None,picked)
    return floors, batches, sorted(set(regions)-photo_covered)


def render_global_map(data, floor, picked, path, known=None, *, view_numbers=None, nearby_layers=()):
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
    draw.text((left,10),f"Layer {floor.id} | y={floor.y:.3f}m | cell={floor.cell:.3f}m | X right, Z down",font=font,fill="black")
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
    # Outline nearby height layers in the same world XZ coordinate frame.
    # This is a display aid, not a change to free space or region membership.
    for other in nearby_layers:
        for oc in np.argwhere(other.nav):
            x,z=floor.index(other.xyz(tuple(oc)))
            if 0<=x<nx and 0<=z<nz:
                px,py=pixel((x,z))
                draw.rectangle((px-scale/2,py-scale/2,px+scale/2,py+scale/2),outline="#bd00c8",width=2)
        if np.any(other.nav):
            x,z=floor.index(other.xyz(tuple(np.argwhere(other.nav)[0])))
            if 0<=x<nx and 0<=z<nz:
                px,py=pixel((x,z))
                draw.text((px+4,py-14),f"Layer {other.id}",font=small,fill="#9b009f",stroke_width=2,stroke_fill="white")
    views=[]
    for i,(_,ref,src,camera,memberships) in enumerate(picked,1):
        i=(view_numbers or {}).get(ref,i)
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
    return {"floor":floor.id,"height_m":floor.y,"cell_m":floor.cell,"origin_xz_cell":list(map(int,floor.origin)),
            "traversable_cells":int(np.count_nonzero(floor.nav)),
            "nearby_height_layer_outlines":[other.id for other in nearby_layers],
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
        if not isinstance(connections,list) or not connections or any(not isinstance(r,str) or r not in allowed for r in connections) or len(set(connections))!=len(connections):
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


def joint_inventory(batches):
    """Unify all selected views and layer memberships before the only request."""
    by_ref={}
    by_floor=defaultdict(list)
    for _,(fid,_,picked) in sorted(batches.items()):
        for row in picked:
            ref=row[1]
            if ref not in by_ref:
                by_ref[ref]=row
            else:
                old=by_ref[ref]
                by_ref[ref]=(*old[:4],sorted(set(old[4])|set(row[4])))
            if ref not in by_floor[fid]:
                by_floor[fid].append(ref)
    return list(by_ref.values()),dict(by_floor)


def _pose_signature(camera):
    """Repeated files of the same camera pose cannot count as two views."""
    q=np.asarray(camera.get("rotation_xyzw") or [],dtype=float)
    if q.size==4 and np.linalg.norm(q)>1e-8:
        q=q/np.linalg.norm(q)
        first=next((v for v in q if abs(v)>1e-8),1.)
        if first<0:q=-q
    return tuple(round(float(v),4) for v in [*camera["position"],*q])


def validate_joint_discoveries(response,maps,picked,floors,*,map_only=False,row_errors=None):
    """Only check coordinates, region references and actual photo evidence.

    GPT alone decides portal identity and meaning. No proximity/shape gate.
    Preserve insufficient evidence separately rather than making another call.
    """
    if not isinstance(response,dict) or set(response)!={"portals"} or not isinstance(response["portals"],list):
        raise ValueError("expected one joint list of entrances")
    by_floor={m["floor"]:m for m in maps}
    categories={rid:category for m in maps for rid,category in m["candidate_categories"].items()}
    by_ref={p[1]:p for p in picked}
    all_views=[{"ref":ref} for ref in by_ref]
    confirmed={};pending={}
    for i,row in enumerate(response["portals"]):
        try:
            if not isinstance(row,dict) or type(row.get("floor")) is not int or row["floor"] not in by_floor:
                raise ValueError("entrance must identify an existing map layer")
            if row.get("status") not in {"confirmed","insufficient"}:
                raise ValueError("entrance must give its joint photo verdict")
            # A connected region can be on an adjacent height layer; do not
            # reject this semantic decision. The router remains unchanged.
            shown={**by_floor[row["floor"]],"candidate_categories":categories,"views":all_views}
            output={k:row[k] for k in ("cell","connects","description","evidence_refs")}
            record=validate_discoveries({"portals":[output]},shown,{},floors)[0]
            record.pop("same_as",None)
            context=row.get("context_regions",[])
            if not isinstance(context,list) or any(not isinstance(r,str) or r not in categories for r in context):
                raise ValueError("context_regions must cite shown region IDs")
            record["context_regions"]=list(dict.fromkeys(r for r in context if r not in record["connections"]))
            ident="portal_"+sha256(f"scene:{i}".encode()).hexdigest()[:20]
            count=len({_pose_signature(by_ref[ref][3]) for ref in record["evidence_refs"]})
            record.update(photo_evidence_count=len(record["evidence_refs"]),distinct_view_count=count)
            if row["status"]=="confirmed" and (map_only or count>=2):
                record["photo_confirmation"]="map_only_ablation" if map_only else "confirmed"
                confirmed[ident]=record
            else:
                record["photo_confirmation"]="insufficient"
                record["confirmation_reason"]="gpt_insufficient" if row["status"]=="insufficient" else "fewer_than_two_distinct_views"
                gap=row.get("evidence_gap")
                if isinstance(gap,str) and gap.strip():
                    record["evidence_gap"]=gap.strip()
                pending[ident]=record
        except (ValueError,TypeError,KeyError,IndexError) as error:
            if row_errors is None:
                raise
            # Preserve the raw malformed row for inspection. Never throw
            # away the other independent, valid GPT annotations.
            row_errors.append({"row_index":i,"error":str(error),"raw":row})
    if row_errors and not confirmed and not pending:
        raise ValueError("all portal rows invalid")
    return confirmed,pending


def run_discovery(data,capture,config,dest,*,image_paths=None,max_calls=None):
    """Send every map layer and all selected photos together, exactly once."""
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    cfg=config.get("portal_review",{})
    maximum=cfg.get("max_views_per_floor")
    if maximum is not None and (type(maximum) is not int or maximum<0):
        raise ValueError("max_views_per_floor must be null or a nonnegative integer")
    # Explicit experimental caps are optional, not the normal policy.
    strict=cfg.get("verify_threshold_pixels",False) and maximum!=0
    floors,batches,missing=(discovery_batches(data,capture,image_paths,32,maximum,camera_pose_evidence=True)
                            if strict else discovery_batches(data,capture,image_paths,32,maximum))
    picked,by_floor=joint_inventory(batches)
    map_ids=sorted({r["floor"] for r in data["semantic"]["regions"].values()})
    if maximum!=0 and not {p[1] for p in picked}<=fixed_photo_refs(data):
        raise ValueError("GPT photo input escaped the fixed mapping inventory")
    manifest={"scene":{"floors":map_ids,"refs":[p[1] for p in picked],
                       "refs_by_floor":{str(fid):refs for fid,refs in by_floor.items()}}}
    write_json(dest/"discovery-batches.json",manifest)
    audit={"protocol":PROTOCOL,"requests":0,"api_attempts":0,"cache_hits":0,
           "selected":[],"errors":[],"updates":{},"eligible":1,"candidate_count":1,
           "candidate_scopes":{"joint_scene_maps":1,"map_layers":len(map_ids)},
           "without_images":missing,"unreviewed":["scene"],"status":"not_needed",
           "regions_without_images":missing,"max_views_per_floor":maximum,
           "planned_photo_count":len(picked),"reviewed_view_count":0,
           "discovery_requests":0,"discovered_portals":0}
    def finish():
        write_json(dest/"audit.json",audit)
        return audit
    if not map_ids:
        audit.update(status="not_needed",eligible=0,candidate_count=0,unreviewed=[])
        return finish()
    if max_calls is not None and max_calls<=0:
        audit["status"]="budget_limited";return finish()
    if maximum!=0 and len(picked)<2:
        audit.update(status="partial",errors=["fewer than two archived scene views available"])
        return finish()
    try:
        settings=review_settings(config["review"],capture,region=True)
        # Deliberately no per-door calls, per-layer calls or semantic retries.
        teacher=MappingTeacher("gpt",{**settings,"max_calls_total":1,"retries":0,
            "timeout_s":max(300,settings.get("timeout_s",180)),"image_detail":"high"},dest)
    except TeacherError as error:
        audit["status"]="unavailable";audit["errors"].append(str(error));return finish()
    by_ref={row[1]:row for row in picked}
    numbers={row[1]:i for i,row in enumerate(picked,1)}
    maps=[];images=[]
    try:
        for fid in map_ids:
            floor=floors[fid]
            rows=[by_ref[ref] for ref in by_floor.get(fid,[])]
            # Display only nearby-height outlines. Other actual floors keep
            # their own map panels but are still in the SAME request.
            near=[floors[oid] for oid in map_ids if oid!=fid
                  and abs(floors[oid].y-floor.y)<=.60
                  and np.count_nonzero(floors[oid].nav)<np.count_nonzero(floor.nav)]
            path=dest/f"scene-layer-{fid}-map.jpg"
            maps.append(render_global_map(data,floor,rows,path,view_numbers=numbers,nearby_layers=near))
            images.append(path)
        images+=render_numbered_photos(picked,dest,"scene")
        # All photos are numbered globally, including shared observations of
        # local elevated layers. Provide their exact poses once in the request.
        views=[{"number":numbers[row[1]],"ref":row[1],"camera_xyz":row[3]["position"],
                "rotation_xyzw":row[3].get("rotation_xyzw"),"regions":row[4]} for row in picked]
        context={"scene":data["source"].get("scene"),"phase":"joint_scene_entrance_annotation",
                 "maps":maps,"views":views,"map_only_ablation":maximum==0,
                 "coordinate_note":"world XZ=(grid index+origin_xz_cell+0.5)*cell_m; purple outlines show nearby height layers, not new walls"}
        write_json(dest/"request-001.json",context)
        audit.update(requests=1,discovery_requests=1,selected=["scene"])
        prompt= PROMPT
        if strict:
            prompt += (" For each portal add threshold_pixels: an object mapping each cited frame:view "
                       "to [x,y] normalized 0..1 coordinates of the SAME visible floor-level passage center. "
                       "Do not mark handles or door leaves. Omit a pixel if the floor threshold is not visible. "
                       "The program checks these pixels against calibrated depth and the map location.")
        response=teacher.json_request(prompt,context,images)
        write_json(dest/"response-001.json",response)
        row_errors=[]
        try:
            confirmed,pending=validate_joint_discoveries(response,maps,picked,floors,map_only=maximum==0,row_errors=row_errors)
        finally:
            write_json(dest/"invalid-portal-rows.json",row_errors)
            audit["invalid_rows"]=row_errors
        if row_errors:
            teacher.reject_review(prompt,context,images)
        else:
            teacher.accept_review(prompt,context,images,response)
        if strict:
            from .portal_consistency import threshold_check,threshold_settings
            from ..mapping.build import load_depth
            def depth_for(ref):
                fid,view=ref.split(":",1)
                item=data["frames"][fid]["views"][view]
                try:
                    return load_depth(relpath(capture,item["depth"])).squeeze()
                except (OSError,ValueError,KeyError):
                    return None
            for i,row in enumerate(response["portals"]):
                ident="portal_"+sha256(f"scene:{i}".encode()).hexdigest()[:20]
                record=confirmed.get(ident) or pending.get(ident)
                if record is None:continue
                record["portal_consistency"]=threshold_check(record,row.get("threshold_pixels",{}),
                    by_ref,depth_for,**threshold_settings(config))
            write_json(dest/"portal_consistency_audit.json",
                {ident:record["portal_consistency"] for ident,record in {**confirmed,**pending}.items()})
    except (TeacherError,OSError,ValueError,TypeError,KeyError,IndexError) as error:
        audit.update(status="partial",api_attempts=teacher.calls if isinstance(teacher.calls,int) else 0,
                     cache_hits=teacher.cache_hits if isinstance(teacher.cache_hits,int) else 0)
        audit["errors"].append(str(error))
        return finish()
    all_records={**confirmed,**pending}
    sem=data["semantic"]
    sem["portal_discovery_protocol"]=PROTOCOL
    sem["portal_discoveries"]=all_records
    sem["portal_reviews"]=confirmed
    sem["portal_pending_reviews"]=pending
    sem["portal_invalid_rows"]=row_errors
    write_json(dest/"discovery-verdicts.json",{"protocol":PROTOCOL,"batches":manifest,
        "completed":["scene"],"portals":all_records,"confirmed":confirmed,"pending":pending,"invalid_rows":row_errors})
    for fid in map_ids:
        render_global_map(data,floors[fid],[],dest/f"located-portals-floor-{fid}.jpg",confirmed)
        render_global_map(data,floors[fid],[],dest/f"discovered-portals-floor-{fid}.jpg",all_records)
    audit.update(status="completed_with_invalid_rows" if row_errors else ("completed_with_pending_evidence" if pending else "completed"),
        unreviewed=[],reviewed_view_count=len(picked),discovered_portals=len(all_records),
        decisions={"portal":len(confirmed)},updates=confirmed,
        api_attempts=teacher.calls if isinstance(teacher.calls,int) else 0,
        cache_hits=teacher.cache_hits if isinstance(teacher.cache_hits,int) else 0,
        photo_confirmation={"mode":"joint_scene","requests":0,"confirmed":len(confirmed),
                            "pending":len(pending),"selected_photo_count":0})
    return finish()


def elevation_threshold(record, geometry):
    """Allow only a unique reciprocal walked crossing of the two named height bands."""
    from ..mapping.stair_graph import verified_elevation_direction
    from .map import project_on_path
    nodes, edges = geometry["nodes"], geometry["edges"]
    pair = set(record["connections"])
    matches = {}
    if len(pair) != 2:
        return matches
    for key, edge in edges.items():
        if not verified_elevation_direction(nodes, edge):
            continue
        a, b = nodes[edge["from"]], nodes[edge["to"]]
        if (record["floor"] not in (a["floor"], b["floor"])
                or set(a["regions"] + b["regions"]) != pair):
            continue
        where = project_on_path(edge["path"], record["position"], height_aware=True)
        if where and dist(where[2], record["position"]) <= .4:
            matches[key] = where[2]
    if len(matches) != 2:
        return {}
    first, second = (edges[k] for k in matches)
    return matches if (first["from"], first["to"]) == (second["to"], second["from"]) else {}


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
        scope="between_regions" if len(connections)>1 else "within_region"
        portal={**record,"scope":scope,"motion":"unknown","material":"unknown",
                "geometry_edges":[],"directions":{},"sides":{},"normal_xz":[0.,0.],"anchors":[],
                "binding_status":"semantic_only"}
        options={}
        if scope=="between_regions":
            # A physical doorway may touch several local height subdivisions.
            # Keep all GPT regions, but bind at most one observed crossing
            # group. Never invent links between every possible region pair.
            matches=[]
            for gid,g in candidates.items():
                if g["floor"]!=fid or not set(g["candidates"])<=set(connections):
                    continue
                close={eid:p for eid,p in g["edges"].items() if dist(point,p)<=.40}
                if close:
                    matches.append((min(dist(point,p) for p in close.values()),gid,g,close))
            if matches:
                matches.sort(key=lambda item:(item[0],item[1]))
                _,_,g,close=matches[0]
                # Multiple distinct competing crossings are not proof of a
                # passage. Retain the landmark without an ambiguous binding.
                if len(connections)==2 or len(matches)==1:
                    options=close
                    portal["bound_regions"]=g["candidates"]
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
        if not options and data.get("source", {}).get("navigation_partition") == "measured_portal_partition_v1":
            options = elevation_threshold(record, geometry)
        consistency=record.get("portal_consistency")
        if consistency is not None:
            tolerance=consistency["tolerance_m"]
            options={eid:where for eid,where in options.items() if dist(point,where)<=tolerance}
            consistency={**consistency,"cross_region_edge_support":"supported" if options else "absent",
                         "geometric_crossing_support":"supported" if options else "absent"}
            if consistency["binding_status"]!="candidate" or not options:
                options={}
                consistency["binding_status"]="needs_review"
            portal["portal_consistency"]=consistency
        if options:
            selected=record.get("edge") if record.get("edge") in options else min(options,key=lambda e:(dist(point,options[e]),e))
            threshold=options[selected]
            bound=_binding(threshold,selected,options,geometry)
            if bound:
                portal.update(bound,threshold_position=threshold,binding_status="verified_crossing")
                if consistency is not None:
                    portal["portal_consistency"]={**consistency,"binding_status":"verified_geometry",
                                                  "motion_verification":"unknown"}
                anchors.update(bound["anchors"])
        # Always retain the GPT grid coordinate and record the closest safe
        # existing station on each named side, with its actual separation.
        # A distant node is not misrepresented as the location of the portal.
        nearest=[]
        for rid in connections:
            choices=[(dist(point,n["position"]),nid) for nid,n in nodes.items()
                     if n["floor"]==sem["regions"][rid].get("floor",fid) and rid in n.get("regions",[]) and n.get("adjacent")
                     and n.get("navigation_attributes",{}).get("can_stop",True)
                     and n.get("navigation_attributes",{}).get("can_traverse",True)]
            if choices:
                gap,nid=min(choices)
                nearest.append({"region":rid,"node":nid,"distance_m":round(gap,3)})
                if portal["binding_status"]=="semantic_only" and gap<=SEMANTIC_ANCHOR_M:
                    portal["anchors"].append(nid)
        portal["nearest_nodes"]=nearest
        if portal["binding_status"]=="semantic_only":
            portal["anchors"]=sorted(set(portal["anchors"]))
            if consistency is not None:
                portal["portal_consistency"]["binding_status"]="needs_review"
            unbound[ident]={**portal,"reason":"no_verified_crossing"}
        portals[ident]=portal
        for rid in connections:
            sem["regions"][rid].setdefault("portals",[]).append(ident)
        if scope=="between_regions" and portal["geometry_edges"]:
            ra,rb=portal.get("bound_regions",connections)
            sem["relations"][f"structural:{ident}"]={"subject":ra,"object":rb,
                "type":"connected_by_door","portal":ident,"status":"verified_geometry_and_visual",
                "edges":portal["geometry_edges"],"evidence_refs":record["evidence_refs"]}
    sem["portals"]=portals;sem["unbound_portals"]=unbound
    return sorted(anchors)

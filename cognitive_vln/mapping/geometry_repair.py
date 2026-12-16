"""Evidence-bound GPT geometry edits; original sensor measurements are immutable."""
from collections import defaultdict
from math import dist
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import label

from ..io import digest, relpath

WATER_CATEGORIES=("water","swimming_pool")
WATER_REVIEW="review_water_region"
MAX_WATER_REVIEW_CELLS=4096


def _ref(frames, ref):
    fid,view=ref.split(":",1)
    return frames[fid]["views"][view]


def _row(fusion, layer):
    return next((r for r in fusion.floors if r["id"]==layer),None)


def _eligible_hit(row, cell):
    # Never suppress a collision, independent lidar hit, drop, or missing
    # measured floor. Require contradictory measured floor and free rays.
    n=row["hit"].get(cell,0)
    return (n>0 and row["floor"].get(cell,0)>0 and
            row["ray"].get(cell,0)>=max(4,2*n) and
            not row["lidar_hit"].get(cell,0) and cell not in row["collision"] and
            not row["drop"].get(cell,0))


def hit_override_active(fusion,row,cell):
    cap=fusion.hit_repairs.get(row["id"],{}).get(cell,0)
    return cap>=row["hit"].get(cell,0)>0 and _eligible_hit(row,cell)


def visible_ground(cells, layer, item, depth, cell_m):
    """Only actual depth matching projected floor centres is counterevidence."""
    xyz=np.array([[(x+.5)*cell_m,layer.y,(z+.5)*cell_m] for x,z in cells])
    for i,(x,z) in enumerate(cells):
        idx=(x-layer.origin[0],z-layer.origin[1])
        if layer.heights is not None and all(0<=v<n for v,n in zip(idx,layer.free.shape)):
            xyz[i,1]=float(layer.heights[idx])
    cam=item["camera"]; q=np.asarray(cam["rotation_xyzw"],float)
    axis=-q[:3]; relative=xyz-np.asarray(cam["position"])
    local=relative+2*np.cross(axis,np.cross(axis,relative)+q[3]*relative)
    d=-local[:,2]; h,w=depth.shape
    result={}
    for i in np.flatnonzero(d>.1):
        u=round(cam["cx"]+cam["fx"]*local[i,0]/d[i])
        v=round(cam["cy"]-cam["fy"]*local[i,1]/d[i])
        if 0<=u<w and 0<=v<h:
            reading=float(depth[v,u])
            if np.isfinite(reading) and reading>.1 and abs(reading-d[i])<=.18:
                result[cells[i]]=[u/w,v/h]
    return result


def catalog(fusion,floors,frames,current,survey,position,root,load_depth,limit=4):
    """Offer local hypotheses, not arbitrary raster coordinates, with real images."""
    layer=next((f for f in floors if f.id==int(np.floor(position[1]/.48+.5))),None)
    if layer is None: return []
    raw=_row(fusion,layer.id)
    if raw is None: return []
    active=fusion.hazards.active_votes(layer.id,"glass")
    by_ref=defaultdict(set)
    for cell,votes in active.items():
        if cell not in raw["walk"]:
            for ref in votes: by_ref[ref].add(cell)
    proposals=[]
    def add(kind,cells,refs,markers):
        cells=sorted({tuple(map(int,c)) for c in cells})
        if not cells or len(cells)>(MAX_WATER_REVIEW_CELLS if kind==WATER_REVIEW else 100): return
        center=np.mean(cells,axis=0)
        pos=[float((center[0]+.5)*layer.cell),float(layer.y),float((center[1]+.5)*layer.cell)]
        # A distant prior annotation is reviewed at a nearby safe approach.
        if dist(pos,position)>5.: return
        ident="R"+digest([layer.id,kind,cells,refs])[:9]
        if any(r["id"]==ident for r in fusion.repair_history): return
        proposals.append({"id":ident,"kind":kind,"floor_id":layer.id,
                          "position":pos,"cells":[list(c) for c in cells],
                          "cell_count":len(cells),"evidence_refs":list(refs),"markers":markers})
    # Source-specific: never delete an unrelated neighbouring glass mark.
    for ref,cells in sorted(by_ref.items()):
        try: _ref(frames,ref)
        except (ValueError,KeyError): continue
        if not cells: continue
        bounds=np.asarray(sorted(cells))
        lo=bounds.min(axis=0);hi=bounds.max(axis=0)
        raster=np.zeros(tuple(hi-lo+1),bool)
        raster[tuple((bounds-lo).T)]=True
        labs,n=label(raster,np.ones((3,3),int))
        for i in range(1,n+1):
            group=[tuple(p+lo) for p in np.argwhere(labs==i)]
            polygons=[r["polygon"] for r in fusion.hazards.observations.values()
                      if r["category"]=="glass" and r["floor_id"]==layer.id and r["evidence_ref"]==ref]
            if polygons:
                add("false_glass_projection",group,[ref],{ref:{"polygons":polygons}})
    # Review connected physical water footprints, not every detection/image.
    # Review original source votes, not just a cell ID: an uncertain old
    # view must not hide new evidence. Rejected votes are already inactive.
    reviewed={(category,tuple(c["cell"]),ref) for record in fusion.repair_history
              if record["floor_id"]==layer.id and record["kind"]==WATER_REVIEW
              and record.get("verdict") in {"confirmed","uncertain"}
              for c in record["applied_cells"]
              for category,refs in c["hazard_refs"].items() for ref in refs}
    water=defaultdict(set)
    for category in WATER_CATEGORIES:
        for cell,votes in fusion.hazards.active_votes(layer.id,category).items():
            if cell in raw["walk"]:
                continue
            remaining={ref for ref in votes if (category,cell,ref) not in reviewed}
            if remaining:
                water[cell].update(remaining)
    if water:
        points=np.asarray(sorted(water)); lo=points.min(axis=0); hi=points.max(axis=0)
        raster=np.zeros(tuple(hi-lo+1),bool)
        raster[tuple((points-lo).T)]=True
        labels,n=label(raster,np.ones((3,3),int))
        for j in range(1,n+1):
            group={tuple(p+lo) for p in np.argwhere(labels==j)}
            ref_cells=defaultdict(set)
            for cell in group:
                for ref in water[cell]:
                    try:
                        if "rgb" not in _ref(frames,ref): continue
                    except (ValueError,KeyError):
                        continue
                    ref_cells[ref].add(cell)
            # At most two actual representative views, covering as many
            # measured/projected cells as possible. Only shown votes editable.
            refs=[]; covered=set()
            for _ in range(2):
                remaining=[k for k in ref_cells if k not in refs]
                if not remaining: break
                ref=min(remaining,key=lambda k:(-len(ref_cells[k]-covered),k))
                refs.append(ref); covered.update(ref_cells[ref])
            if not refs or not covered: continue
            markers={ref:{"polygons":[r["polygon"] for r in fusion.hazards.observations.values()
                       if r["category"] in WATER_CATEGORIES and r["floor_id"]==layer.id
                       and r["evidence_ref"]==ref]} for ref in refs}
            if all(markers[ref]["polygons"] for ref in refs):
                add(WATER_REVIEW,sorted(covered)[:MAX_WATER_REVIEW_CELLS],refs,markers)
    # Only conflict cells backed by measured floor and ray evidence, and
    # visible in the actual current or surveyed depth, can be modified.
    wanted=[]
    for local in np.argwhere(layer.review_conflict):
        cell=tuple(map(int,local+layer.origin))
        if _eligible_hit(raw,cell): wanted.append(cell)
    refs=[f"{current}:{view}" for view in frames[current]["views"]]
    refs.extend(f"{fid}:front" for fid in (survey or {}).get("frames",{}).values())
    if wanted:
        wanted=[c for c in wanted if dist([(c[0]+.5)*layer.cell,layer.y,(c[1]+.5)*layer.cell],position)<=5.]
        for ref in dict.fromkeys(refs):
            if not wanted: break
            item=_ref(frames,ref)
            depth=load_depth(relpath(root,item["depth"])).squeeze()
            visible=visible_ground(wanted,layer,item,depth,layer.cell)
            if not visible: continue
            mask=np.zeros(layer.free.shape,bool)
            for cell in visible: mask[tuple(np.asarray(cell)-layer.origin)]=True
            labs,n=label(mask,np.ones((3,3),int))
            for i in range(1,n+1):
                group=[tuple(map(int,p+layer.origin)) for p in np.argwhere(labs==i)]
                add("contradicted_rgbd_wall",group,[ref],{ref:{"points":[visible[c] for c in group]}})
    proposals.sort(key=lambda r:(r["kind"]!=WATER_REVIEW,r["kind"]!="false_glass_projection",
                                 dist(position,r["position"]),-r["cell_count"],r["id"]))
    # Avoid inundating GPT with many near-identical tiny fragments.
    return proposals[:limit]


def review_image(rows,frames,root,path,*,tile=None):
    if not rows:return None
    # One actual image per ref, even when several repair hypotheses share it.
    # Each target retains its original ID and distinct labelled overlay.
    groups={}
    for row in rows:
        for ref in row["evidence_refs"]:
            groups.setdefault(ref,[]).append(row)
    width,height=(540,250) if tile is None or tile<=224 else (tile,tile)
    colors=("#ff4234","#00cfff","#ffcf33","#8aff45")
    stride=height+24+16*max(map(len,groups.values()))
    columns=2 if len(groups)>1 else 1
    canvas=Image.new("RGB",(width*columns,stride*((len(groups)+columns-1)//columns)),"white")
    draw=ImageDraw.Draw(canvas)
    for i,(ref,targets) in enumerate(groups.items()):
        item=_ref(frames,ref)
        with Image.open(relpath(root,item["rgb"])) as source:
            im=source.convert("RGB");im.thumbnail((width,height))
        painter=ImageDraw.Draw(im);w,h=im.size
        x=(i%columns)*width;y=(i//columns)*stride
        draw.text((x+7,y+4),ref,fill="black")
        for j,row in enumerate(targets):
            color=colors[j%len(colors)];marks=row["markers"][ref];anchor=None
            for polygon in marks.get("polygons",[]):
                p=[(u*w,v*h) for u,v in polygon]
                if p:
                    painter.line(p+[p[0]],fill=color,width=3);anchor=p[0]
            for u,v in marks.get("points",[]):
                p=(u*w,v*h);painter.ellipse((p[0]-3,p[1]-3,p[0]+3,p[1]+3),fill=color);anchor=p
            if anchor is not None:
                painter.text((min(max(0,anchor[0]+4),max(0,w-45)),max(0,anchor[1]-13)),str(j+1),fill=color,stroke_width=1,stroke_fill="black")
            legend_y=y+height+24+16*j
            draw.rectangle((x+7,legend_y+2,x+17,legend_y+12),fill=color)
            draw.text((x+22,legend_y),f'{j+1}: {row["id"]} {row["kind"]}',fill="black")
        canvas.paste(im,(x+(width-w)//2,y+24))
    canvas.save(path,quality=92)
    return path


def public(rows):
    return [{k:v for k,v in row.items() if k not in {"cells","markers"}} for row in rows]


def validate_choice(choice,request):
    edit=choice.get("geometry_repair")
    if not isinstance(edit,dict) or set(edit) not in ({"target_id","evidence_refs","reason"},
                                                       {"target_id","evidence_refs","reason","verdict"}):
        raise ValueError("geometry_repair requires target_id, evidence_refs, reason and water verdict if offered")
    if any(k in choice for k in ("yaw","steps","navigate_to","frontier_id","deferred_frontiers",
                                  "hazards","target_position","position","floor_id")) or any(
            choice.get(k) for k in ("stop","end","survey","follow_frontier_route","blocked","local_blocked")):
        raise ValueError("geometry repair is a separate no-motion action")
    row=next((r for r in request.get("geometry_repair_candidates",[]) if r["id"]==edit["target_id"]),None)
    refs=edit["evidence_refs"]
    if (row is None or not isinstance(refs,list) or not refs or
        refs!=row["evidence_refs"] or
        not isinstance(edit["reason"],str) or not edit["reason"].strip() or len(edit["reason"])>1000):
        raise ValueError("repair must name an offered hypothesis and cite its actual shown evidence")
    if row["kind"]==WATER_REVIEW:
        if edit.get("verdict") not in {"confirmed","false_positive","uncertain"}:
            raise ValueError("water region requires confirmed, false_positive or uncertain verdict")
    elif "verdict" in edit:
        raise ValueError("only a water region takes a verdict")
    return choice


def apply(fusion,row,edit,*,frame,decision):
    """Accept a bounded edit, then recompute (do not mark new free space)."""
    layer=row["floor_id"]; raw=_row(fusion,layer); kind=row["kind"]
    cells=[tuple(c) for c in row["cells"]]
    before=fusion.finalize(incremental=True)
    f=next((f for f in before if f.id==layer),None)
    record={"id":row["id"],"kind":kind,"floor_id":layer,"frame":frame,
            "decision":decision,"reason":edit["reason"],"evidence_refs":edit["evidence_refs"],
            "target_cells":row["cells"],"cell_m":fusion.cell,"applied_cells":[],
            "before_nav_cells":int(f.nav.sum()) if f is not None else 0}
    if raw is not None and kind==WATER_REVIEW:
        record["verdict"]=edit["verdict"]
        active={category:fusion.hazards.active_votes(layer,category) for category in WATER_CATEGORIES}
        for cell in cells:
            by_category={category:sorted(set(active[category].get(cell,{}))&set(edit["evidence_refs"]))
                         for category in WATER_CATEGORIES}
            by_category={category:refs for category,refs in by_category.items() if refs}
            if by_category:
                record["applied_cells"].append({"cell":list(cell),"hazard_refs":by_category})
    elif raw is not None and kind=="false_glass_projection":
        active=fusion.hazards.active_votes(layer,"glass")
        for cell in cells:
            votes=active.get(cell,{})
            removed=sorted(set(votes)&set(edit["evidence_refs"]))
            if removed:
                record["applied_cells"].append({"cell":list(cell),"rejected_refs":removed})
    elif raw is not None and kind=="contradicted_rgbd_wall":
        for cell in cells:
            idx=tuple(np.asarray(cell)-f.origin) if f is not None else None
            if f is not None and f.contains(idx,f.review_conflict) and _eligible_hit(raw,cell):
                record["applied_cells"].append({"cell":list(cell),"hit_count":int(raw["hit"][cell]),
                                               "ground_count":int(raw["floor"][cell]),"ray_count":int(raw["ray"][cell])})
    record["status"]="applied" if record["applied_cells"] else "rejected_no_supported_edit"
    replay(fusion,record)
    after=next((f for f in fusion.finalize(incremental=True) if f.id==layer),None)
    record["after_nav_cells"]=int(after.nav.sum()) if after is not None else 0
    record["nav_gain_cells"]=record["after_nav_cells"]-record["before_nav_cells"]
    if f is not None and after is not None:
        old={tuple(p+f.origin) for p in np.argwhere(f.nav)}
        new={tuple(p+after.origin) for p in np.argwhere(after.nav)}
        record["new_nav_cells"]=[list(map(int,p)) for p in sorted(new-old)]
    return record


def replay(fusion,record):
    """Replay approved edits over original measurements; later hits still veto."""
    if not isinstance(record,dict) or record["kind"] not in {"false_glass_projection","contradicted_rgbd_wall",WATER_REVIEW}:
        raise ValueError("invalid recorded geometry repair")
    if any(r["id"]==record["id"] for r in fusion.repair_history): return
    layer=record["floor_id"]
    if record.get("cell_m")!=fusion.cell or len(record["target_cells"])>(MAX_WATER_REVIEW_CELLS if record["kind"]==WATER_REVIEW else 100):
        raise ValueError("invalid geometry repair footprint")
    targets={tuple(c) for c in record["target_cells"]}
    if (not targets or any(len(c)!=2 or any(type(v)!=int for v in c) for c in targets)
            or record["status"] not in {"applied","rejected_no_supported_edit"}
            or (record["status"]=="applied")!=bool(record["applied_cells"])):
        raise ValueError("invalid repair audit state")
    if record["id"]!="R"+digest([layer,record["kind"],sorted(targets),record["evidence_refs"]])[:9]:
        raise ValueError("repair footprint does not match selected ID")
    for row in record["applied_cells"]:
        cell=tuple(row["cell"])
        if cell not in targets: raise ValueError("repair cell outside selected hypothesis")
        if record["kind"]==WATER_REVIEW:
            verdict=record.get("verdict")
            if verdict not in {"confirmed","false_positive","uncertain"}:
                raise ValueError("invalid water review verdict")
            for category,refs in row["hazard_refs"].items():
                if category not in WATER_CATEGORIES or not refs or not set(refs)<=set(record["evidence_refs"]):
                    raise ValueError("unbound water evidence")
                if not set(refs)<=set(fusion.hazards.votes.get(layer,{}).get(category,{}).get(cell,{})):
                    raise ValueError("water review lacks original source votes")
                if verdict=="false_positive":
                    fusion.hazards.rejected.update((layer,category,cell,ref) for ref in refs)
                elif verdict=="confirmed":
                    fusion.hazards.confirm_water_review(layer,category,cell,refs)
        elif record["kind"]=="false_glass_projection":
            refs=row["rejected_refs"]
            if not set(refs)<=set(record["evidence_refs"]): raise ValueError("unbound rejected glass evidence")
            fusion.hazards.rejected.update((layer,"glass",cell,ref) for ref in refs)
        else:
            cap=row["hit_count"]
            if type(cap)!=int or cap<1: raise ValueError("invalid RGB-D hit override")
            old=fusion.hit_repairs[layer].get(cell,0)
            fusion.hit_repairs[layer][cell]=max(old,cap)
    fusion.repair_history.append(record)
    fusion.invalidate(layer)


def replay_decision(fusion,decision,frames):
    record=decision.get("geometry_repair_audit")
    if record is None:
        if "geometry_repair" in decision["choice"]:
            raise ValueError("geometry repair action lacks audit record")
        return
    choice=decision["choice"]["geometry_repair"]
    if (record["id"]!=choice["target_id"] or record["reason"]!=choice["reason"] or
        record["evidence_refs"]!=choice["evidence_refs"] or record["frame"]!=decision["frame"] or
        record.get("verdict")!=choice.get("verdict")):
        raise ValueError("geometry repair audit differs from GPT action")
    for ref in record["evidence_refs"]: _ref(frames,ref)
    replay(fusion,record)

"""Bounded actual RGB evidence indexed by map entity ID and candidate letter."""
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np

from ..io import relpath
from .task_query import matches_target


def save_current(live, directory, index):
    view = "front" if "front" in live.last_views else next(iter(live.last_views), None)
    if view is None:
        return None
    path=Path(directory)/f"{index:04d}_current.png"
    path.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray(np.asarray(live.last_views[view]["rgb"])[...,:3].astype(np.uint8)).convert("RGB").save(path)
    return str(path.resolve())


def instance_panel(planner, eid):
    """Use original observations and mark only observed detection polygons/pins."""
    obj=planner.entities[eid]
    root=planner.data.get("capture_root")
    if not root:
        return None
    frames=planner.data.get("frames",{})
    refs=list(dict.fromkeys([*obj.get("representative_views",[]),*obj.get("evidence_refs",[])]))
    # Prefer views with a physical mask or a GPT object pin, not arbitrary views.
    marks={}
    for d in obj.get("detections",[]):
        poly=d.get("values",{}).get("polygon")
        if poly:
            marks[d["frame"]]=("polygon",poly)
    for ref,x,y in obj.get("visual_pins",[]):
        marks.setdefault(ref,("pin",(x,y)))
    for ref in sorted(refs,key=lambda r:r not in marks):
        frame,sep,view=ref.partition(":")
        item=frames.get(frame,{}).get("views",{}).get(view,{})
        if not sep or not item.get("rgb"):
            continue
        try:
            with Image.open(relpath(root,item["rgb"])) as raw:
                img=raw.convert("RGB")
        except (OSError,ValueError):
            continue
        marked=ref in marks
        if marked:
            mode,mark=marks[ref];draw=ImageDraw.Draw(img)
            w,h=img.size
            if mode=="polygon":
                pts=[(x*(w-1),y*(h-1)) for x,y in mark]
                draw.line([*pts,pts[0]],fill="#00ff90",width=max(2,w//90))
            else:
                x,y=mark[0]*(w-1),mark[1]*(h-1)
                r=max(4,w//35);draw.ellipse((x-r,y-r,x+r,y+r),outline="#00ff90",width=2)
        return img,ref,marked
    return None


def decision_visual(planner, options, task_queries, current, directory, index, max_instances=3):
    if not current:
        return None,[]
    queries=[*task_queries.get("route_targets",[]),*task_queries.get("goal_targets",[])]
    linked={}
    for option in options:
        ids={e["entity"] for e in option.get("destination",{}).get("targets",[]) if "entity" in e}
        ids.update(e["entity"] for e in option.get("evidence",[]) if "entity" in e)
        for eid in ids:
            if eid in planner.entities:
                linked.setdefault(eid,[]).append(option["id"])
    ranked=[]
    for eid,obj in planner.entities.items():
        relevant=any(matches_target(q,obj,planner.regions,relaxed=True) for q in queries)
        if obj.get("status")!="rejected" and relevant:
            # Rank all queries against candidate-linked instances first; final goals are
            # a tie-breaker, not a substitute for current-position/route evidence.
            ranked.append((eid not in linked,not any(matches_target(q,obj,planner.regions) for q in queries),
                           not any(matches_target(q,obj,planner.regions,relaxed=True) for q in task_queries["goal_targets"]),eid))
    panels=[]
    for _,__,___,eid in sorted(ranked):
        item=instance_panel(planner,eid)
        if item:
            img,ref,marked=item
            panels.append((img,{"entity":eid,"candidate_ids":linked.get(eid,[]),
                                "ref":ref,"marked":marked,"source":"archived_map_observation"}))
        if len(panels)>=max_instances:
            break
    with Image.open(current) as raw:
        live=raw.convert("RGB")
    if not panels:
        return current,[{"panel":1,"source":"current_rgb"}]
    # One predictable bounded montage, preserving the unmodified current observation.
    panels=[(live,{"source":"current_rgb"}),*panels]
    size=256
    sheet=Image.new("RGB",(size*2,(size+36)*((len(panels)+1)//2)),"#17202a")
    draw=ImageDraw.Draw(sheet)
    manifest=[]
    for i,(img,info) in enumerate(panels):
        x,y=i%2*size,i//2*(size+36)
        img.thumbnail((size,size))
        sheet.paste(img,(x+(size-img.width)//2,y+(size-img.height)//2))
        label=f"{i+1}: CURRENT RGB" if i==0 else f"{i+1}: MAP {info['entity']}"
        if i:
            label+=f" [{','.join(info['candidate_ids']) or '-'}]"
        draw.text((x+4,y+size+4),label,fill="white")
        manifest.append({"panel":i+1,**info})
    path=Path(directory)/f"{index:04d}_decision.jpg"
    sheet.save(path,quality=92)
    return str(path.resolve()),manifest

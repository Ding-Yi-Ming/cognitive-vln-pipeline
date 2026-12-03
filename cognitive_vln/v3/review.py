"""Whole-map GPT semantic review: only evidence references can add semantics."""
from math import isfinite
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..io import relpath, write_json
from ..v2.geometry import Floor
from ..v2.teacher_mapping import MappingTeacher, REVIEW_PROMPT


SCHEMA = {
    "scene":"exact scene ID", "review":"brief assessment",
    "region_updates":{"existing_region_id":{"label":"observed room or passage name",
        "category":"room type", "description":"distinctive observed cues",
        "status":"confirmed or uncertain", "evidence_refs":["frame_id:view"]}},
    "entity_updates":{"existing_entity_id":{"status":"confirmed/corrected/rejected/uncertain",
        "name":"optional corrected name","category":"optional corrected category",
        "aliases":["optional synonyms"],"attributes":{"color":"observed color","material":"observed material"},
        "evidence_refs":["frame_id:view"],"threshold":["frame_id:view",.5,.85]}},
    "new_entities":{"new_unique_id":{"name":"visible missing object", "category":"object category",
        "aliases":[],"attributes":{},"pins":[["frame_id:view",.5,.5]]}},
    "memory_updates":{"memory_new_unique_id":{"text":"short reusable observed visual cue",
        "status":"confirmed/corrected/rejected", "evidence_refs":["frame_id:view"]}},
    "relations":[{"subject":"existing or new ID","type":"visual relationship",
        "object":"existing or new ID","evidence_refs":["frame_id:view"]}],
    "revisit_requests":[{"node":"existing geometry node", "reason":"unresolved physical geometry", "evidence_refs":["frame_id:view"]}]
}


def validate_review(row,data,traces,allowed_refs=None):
    """Only accept semantic deltas with actual supplied visual evidence."""
    if not isinstance(row,dict) or row.get("scene")!=data["source"]["scene"]:
        raise ValueError("review scene differs from capture")
    views={f"{f}:{v}" for f,r in data["frames"].items() for v in r["views"]}
    if allowed_refs is not None: views &= set(allowed_refs)
    regions=data["semantic"]["regions"];entities=data["semantic"]["entities"]
    def refs(value):
        if not isinstance(value,list) or not value or not all(isinstance(v,str) and v in views for v in value):
            raise ValueError("review requires actual supplied visual references")
    def mark(value):
        if not isinstance(value,list) or len(value)!=3 or value[0] not in views or not all(
                type(x) in (int,float) and isfinite(x) and 0<=x<=1 for x in value[1:]):
            raise ValueError("invalid or unseen image pin")
    def label_fields(patch,required=False):
        for k in ("name","category"):
            if (required or k in patch) and (not isinstance(patch.get(k),str) or not patch[k].strip()):
                raise ValueError("invalid entity name/category")
        if "aliases" in patch and (not isinstance(patch["aliases"],list) or
                                    not all(isinstance(a,str) for a in patch["aliases"])):
            raise ValueError("invalid aliases")
        if "attributes" in patch and (not isinstance(patch["attributes"],dict) or
                not all(isinstance(v,str) for v in patch["attributes"].values())):
            raise ValueError("attributes must be factual string values")
    for key in ("region_updates","entity_updates","new_entities"):
        if not isinstance(row.get(key),dict): raise ValueError("missing semantic delta object")
    if not set(row["region_updates"])<=regions.keys() or not set(row["entity_updates"])<=entities.keys():
        raise ValueError("cannot create region or update unknown entity")
    if set(row["new_entities"]) & (regions.keys() | entities.keys()):
        raise ValueError("new entity ID collides")
    for rid,patch in row["region_updates"].items():
        refs(patch["evidence_refs"])
        if not set(patch["evidence_refs"])<=set(regions[rid]["evidence_refs"]):
            raise ValueError("region label must cite a view of that region")
        if patch["status"] not in {"confirmed","uncertain"} or not all(
            isinstance(patch.get(k),str) and patch[k].strip() for k in ("label","category")):
            raise ValueError("invalid room label")
        if not isinstance(patch.get("description",""),str): raise ValueError("invalid region description")
    for eid,patch in row["entity_updates"].items():
        refs(patch["evidence_refs"]);label_fields(patch)
        if not set(patch["evidence_refs"])<=set(entities[eid]["evidence_refs"]):
            raise ValueError("entity correction lacks original object evidence")
        if patch["status"] not in {"confirmed","corrected","rejected","uncertain"}:
            raise ValueError("invalid review status")
        if patch["status"]=="corrected": label_fields(patch,True)
        if "threshold" in patch:
            mark(patch["threshold"])
            if patch["threshold"][0] not in patch["evidence_refs"] or (
                patch.get("category",entities[eid]["category"]) not in {"door","doorway","opening","passage"}):
                raise ValueError("portal threshold requires matching door observation")
    for patch in row["new_entities"].values():
        label_fields(patch,True)
        if not isinstance(patch.get("pins"),list) or not patch["pins"]:
            raise ValueError("new entity requires visible object pins")
        for m in patch["pins"]: mark(m)
        if "threshold" in patch:
            mark(patch["threshold"])
            if patch["category"] not in {"door","doorway","opening","passage"} or patch["threshold"][0] not in {m[0] for m in patch["pins"]}:
                raise ValueError("threshold must cite new portal evidence")
    ids=regions.keys()|entities.keys()|row["new_entities"].keys()
    memories=data["semantic"].get("memories",{})
    updates=row.get("memory_updates",{})
    if not isinstance(updates,dict): raise ValueError("invalid semantic memory deltas")
    for ident,patch in updates.items():
        if ident in ids or not ident.startswith("memory_") or not isinstance(patch,dict):
            raise ValueError("memory ID must be distinct from geometry/entities/regions")
        if not set(patch)<={"text","status","evidence_refs"}: raise ValueError("memory cannot supply geometric fields")
        refs(patch["evidence_refs"])
        if patch["status"] not in {"confirmed","corrected","rejected"}:
            raise ValueError("invalid memory status")
        if ident in memories and not set(patch["evidence_refs"])<=set(memories[ident]["evidence_refs"]):
            raise ValueError("memory correction lacks original observed evidence")
        if patch["status"]=="rejected":
            if ident not in memories: raise ValueError("cannot reject a nonexistent memory")
        elif not isinstance(patch.get("text"),str) or not 0<len(patch["text"].strip())<=200:
            raise ValueError("memory text must be a short visual description")
    if not isinstance(row.get("relations"),list) or not isinstance(row.get("revisit_requests"),list):
        raise ValueError("review must provide relations and revisit_requests")
    for r in row["relations"]:
        if r["subject"] not in ids or r["object"] not in ids or not isinstance(r["type"],str):
            raise ValueError("unbound relationship")
        refs(r["evidence_refs"])
        if r["type"] in {"connected_by_door","connected_passage","traversable","reachable"}:
            raise ValueError("connectivity is computed by geometry, not GPT")
    for r in row["revisit_requests"]:
        if r["node"] not in data["geometry"]["nodes"] or not isinstance(r["reason"],str):
            raise ValueError("invalid geometry revisit")
        refs(r["evidence_refs"])
    return row


def map_image(data, path):
    """Render the real serialized grid, geometry edges, and identified nodes."""
    f = Floor.load(data["floor_maps"][0]); scale = max(4, min(12, 1100 // max(f.nav.shape)))
    rgb = np.full((*f.nav.shape, 3), [224, 227, 232], dtype=np.uint8)
    rgb[f.free] = [183, 212, 226]; rgb[f.occupied] = [55, 59, 67]; rgb[f.nav] = [66, 174, 139]
    palette=[(66,174,139),(111,171,216),(225,186,102),(169,144,215),(228,145,137),(127,191,182)]
    for i,region in enumerate(data["semantic"]["regions"].values()):
        if region.get("floor")==f.id and region.get("cells"):
            coords=np.asarray(region["cells"]);rgb[coords[:,0],coords[:,1]]=palette[i%len(palette)]
    canvas = Image.fromarray(rgb.transpose(1,0,2)).resize((f.nav.shape[0]*scale, f.nav.shape[1]*scale), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(canvas)
    def pix(p):
        x,z=f.index(p); return ((x+.5)*scale,(z+.5)*scale)
    for edge in data["geometry"]["edges"].values():
        if len(edge["path"])>1:
            draw.line([pix(p) for p in edge["path"]],fill="#187968",width=1)
    for ident,node in data["geometry"]["nodes"].items():
        x,y=pix(node["position"])
        draw.ellipse((x-2,y-2,x+2,y+2), fill="#15355b")
        draw.text((x+3,y-6),ident,fill="#142843")
    for rid,region in data["semantic"]["regions"].items():
        if region.get("floor")==f.id and region.get("anchors"):
            x,y=pix(data["geometry"]["nodes"][region["anchors"][0]]["position"])
            draw.text((x+3,y+7),rid,fill="#40204b",stroke_width=1,stroke_fill="white")
    return save_jpeg(canvas,path)


def save_jpeg(image,path):
    image.convert("RGB").save(path,quality=88)
    return path


def representative_refs(obj, limit=2):
    quality={}
    for d in obj.get("detections",[]):
        v=d.get("values",{});ref=d["frame"]
        q=(bool(v.get("depth_supported_pixels",0)>=3),float(v.get("confidence",0)),v.get("mask_pixels",0))
        quality[ref]=max(q,quality.get(ref,(False,0.,0)))
    return sorted(set(obj["evidence_refs"]),key=lambda r:(quality.get(r,(False,0.,0)),r),reverse=True)[:limit]


def select_review_views(data, max_views=72, per_region=3, required_refs=()):
    """Cover each geometric region, then add views with novel/uncertain objects.

    Every view remains in the archive, but GPT sees only selected representatives.
    The cap is soft for region coverage: no observed region is omitted just to save tokens.
    """
    by_ref={f"{f}:{v}":item for f,row in data["frames"].items() for v,item in row["views"].items()}
    entities=data["semantic"]["entities"];regions=data["semantic"]["regions"]
    objects={ref:set() for ref in by_ref}
    for eid,obj in entities.items():
        for ref in obj["evidence_refs"]:
            if ref in objects: objects[ref].add(eid)
    representative={ref:set() for ref in by_ref};preferred={ref:set() for ref in by_ref}
    for eid,obj in entities.items():
        for rank,ref in enumerate(representative_refs(obj)):
            if ref in representative:
                representative[ref].add(eid)
                if rank==0: preferred[ref].add(eid)
    seen=set();chosen=[]
    def add(ref):
        if ref not in chosen: chosen.append(ref);seen.update(objects[ref])
    def score(ref):
        return (sum(2 if entities[e].get("status")!="multi_view_detection" else 1
                    for e in representative[ref]-seen),len(preferred[ref]-seen),len(objects[ref]-seen),len(representative[ref]),len(objects[ref]),ref)
    for rid,r in sorted(regions.items()):
        candidates=[ref for ref in r["evidence_refs"] if ref in by_ref]
        if candidates: add(max(candidates,key=score))
    for ref in required_refs:
        if ref in by_ref: add(ref)
    for memory in data["semantic"].get("memories",{}).values():
        candidates=[ref for ref in memory["evidence_refs"] if ref in by_ref]
        if len(chosen)<max_views and candidates: add(max(candidates,key=score))
    for rid,r in sorted(regions.items()):
        candidates=[ref for ref in r["evidence_refs"] if ref in by_ref and ref not in chosen]
        for _ in range(per_region-1):
            if not candidates or len(chosen)>=max_views: break
            ref=max(candidates,key=score);add(ref);candidates.remove(ref)
    while len(chosen)<max_views:
        candidates=[ref for ref in by_ref if ref not in chosen and objects[ref]-seen]
        if not candidates: break
        add(max(candidates,key=score))
    return chosen


def prepare(data,capture,traces,dest,cfg=None):
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    cfg=cfg or {}
    images=[map_image(data,dest/"whole-map.jpg")]
    regions=data["semantic"]["regions"];entities=data["semantic"]["entities"]
    deferred=[d for t in traces for d in t.get("deferred_frontiers",[])]
    selected=select_review_views(data,cfg.get("max_visual_review_views",72),
                                 cfg.get("representative_views_per_region",3),
                                 [d["evidence_ref"] for d in deferred])
    indexed=[]
    for ref in selected:
        f,v=ref.split(":");indexed.append((ref,data["frames"][f]["views"][v]["rgb"]))
    for offset in range(0,len(indexed),8):
        chunk=indexed[offset:offset+8]
        sheet=Image.new("RGB",(4*320,2*348),"#141820");draw=ImageDraw.Draw(sheet)
        for i,(ref,name) in enumerate(chunk):
            x,y=i%4*320,i//4*348
            with Image.open(relpath(capture,name)) as original:
                img=original.convert("RGB");img.thumbnail((320,320))
                # The complete original view is retained; label only its panel.
                sheet.paste(img,(x+(320-img.width)//2,y+(320-img.height)//2))
            draw.text((x+4,y+325),ref,fill="white")
        images.append(save_jpeg(sheet,dest/f"views-{offset//8:03}.jpg"))
    ref_set=set(selected)
    context={"scene":data["source"]["scene"],"output_schema_example":SCHEMA,
        "note":"Output delta updates only. Geometry, region partitions, positions and connectivity already exist. Never infer hidden objects or claim semantic completeness. Pins are normalized in the individual selected view.",
        "map_legend":"colored geometric region basins=verified navigation, pale blue=other sensor free, gray=unknown, dark=observed occupied; identical colors need not be same region",
        "sensor_exploration_audit":data.get("exploration_audit") or {},
        "regions":{rid:{"label":r["label"],"category":r["category"],"anchors":r["anchors"],
            "area_m2":r["area_m2"],"views":[v for v in r["evidence_refs"] if v in ref_set]}
            for rid,r in regions.items()},
        "entities":{eid:{"category":o["category"],"name":o["name"],"region":o["region"],
            "status":o["status"],"confidence":o["confidence"],"views":[v for v in o["evidence_refs"] if v in ref_set],
            "localized":o["position"] is not None,"approach":bool(o["targets"]),
            "representative_views":[v for v in representative_refs(o) if v in ref_set],
            "detection_boxes":[{"view":d["frame"],"bbox_xyxy_normalized":[min(x[0] for x in poly),min(x[1] for x in poly),
                max(x[0] for x in poly),max(x[1] for x in poly)]} for d in o.get("detections",[])
                if d["frame"] in ref_set and (poly:=d["values"].get("polygon"))]}
            for eid,o in entities.items() if ref_set.intersection(o["evidence_refs"])},
        "memories":{mid:{"text":m["text"],"nodes":m["nodes"],"regions":m["regions"],
            "views":[v for v in m["evidence_refs"] if v in ref_set]} for mid,m in data["semantic"].get("memories",{}).items()
            if ref_set.intersection(m["evidence_refs"])},
        "automatic_connections":[[r["subject"],r["object"]] for r in data["semantic"]["relations"].values()
                                  if r["type"]=="connected_passage"],
        "deferred_frontier_evidence":deferred,
        "selected_view_refs":selected,"acquired_view_count":sum(len(f["views"]) for f in data["frames"].values()),
        "image_manifest":[p.name for p in images]}
    write_json(dest/"review_request.json",{"system":REVIEW_PROMPT,"input":context})
    return context,images


def run_review(data, capture, traces, dest, cfg):
    context,images=prepare(data,capture,traces,dest,cfg["review"])
    teacher=MappingTeacher("gpt", cfg["review"],dest)
    # Retry invalid evidence references with a distinct, cached correction request.
    for attempt in range(cfg["review"]["max_calls_total"]):
        result=teacher.json_request(REVIEW_PROMPT,context,images)
        write_json(Path(dest)/f"raw-review-{attempt+1}.json",result)
        try:
            return validate_review(result,data,traces,context["selected_view_refs"])
        except (ValueError,TypeError,KeyError,IndexError) as error:
            context={**context,"correction_attempt":attempt+1,"validation_error":str(error)[:500]}
    raise ValueError("GPT review failed evidence validation; no final map written")

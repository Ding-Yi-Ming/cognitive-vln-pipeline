"""Whole-map GPT semantic review: only evidence references can add semantics."""
from math import isfinite
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..io import relpath, write_json
from ..v2.geometry import Floor
from ..v2.teacher_mapping import MappingTeacher, REVIEW_PROMPT
from .semantic_atoms import atom, region_fields
from .task_query import RELATIONS
from .annotation import GLOBAL_REGION_PROTOCOL


SCHEMA = {
    "scene":"exact scene ID", "review":"brief assessment",
    "region_updates":{"existing_region_id":{"category":"short room type or room/area",
        "features":["optional short observed interior feature; required for generic category"],
        "status":"confirmed or uncertain", "evidence_refs":["frame_id:view"]}},
    "entity_updates":{"existing_entity_id":{"status":"confirmed/corrected/rejected/uncertain",
        "category":"optional corrected category",
        "navigation_role":"global_landmark or local_object",
        "aliases":["optional synonyms"],"attributes":{"color":"observed color","material":"observed material"},
        "evidence_refs":["frame_id:view"],
         "approach_pins":[{"kind":"foot_of_bed","pin":["frame_id:view",.5,.85]}]}},
    "new_entities":{"new_unique_id":{"category":"visible independent object noun",
        "navigation_role":"global_landmark or local_object",
        "aliases":[],"attributes":{},"pins":[["frame_id:view",.5,.5]],
         "approach_pins":[{"kind":"front","pin":["frame_id:view",.5,.85]}]}},
    "relations":[{"subject":"existing or new ID","type":"visual relationship",
        "object":"existing or new ID","evidence_refs":["frame_id:view"]}],
    "revisit_requests":[{"node":"existing geometry node", "reason":"unresolved physical geometry", "evidence_refs":["frame_id:view"]}]
}


def validate_detector_owned_objects(row, data):
    """A fixed-prompt object layer cannot be manufactured or renamed by GPT."""
    if data["source"].get("object_label_source") not in {"yoloe_fixed", "sam31_fixed", "boxer_fixed"}:
        return
    if row.get("new_entities"):
        raise ValueError("fixed detector object layer: new_entities must be empty")
    for eid, patch in row.get("entity_updates", {}).items():
        if not isinstance(patch, dict):
            raise ValueError("invalid entity review patch")
        entity = data["semantic"]["entities"].get(eid)
        if entity is None:
            continue  # regular validation handles unknown IDs
        if patch.get("status") == "corrected" or (
                "category" in patch and patch["category"] != entity["category"]):
            raise ValueError("fixed detector object layer: GPT must not relabel detector classes")


def validate_review(row,data,traces,allowed_refs=None, allowed_entity_ids=None):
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
        if "navigation_role" in patch and patch["navigation_role"] not in {"global_landmark","local_object"}:
            raise ValueError("invalid navigation role")
        if patch.get("navigation_role")=="global_landmark" and patch.get("status") in {"uncertain","rejected"}:
            raise ValueError("unconfirmed objects cannot be global landmarks")
        if "name" in patch or "description" in patch:
            raise ValueError("object name is derived from category; use atomic attributes and aliases")
        if (required or "category" in patch) and not atom(patch.get("category")):
            raise ValueError("invalid entity category")
        if "aliases" in patch and (not isinstance(patch["aliases"],list) or
                                    len(patch["aliases"])>3 or not all(atom(a) for a in patch["aliases"])):
            raise ValueError("invalid aliases")
        if "attributes" in patch and (not isinstance(patch["attributes"],dict) or
                len(patch["attributes"])>3 or not all(atom(k,3) and atom(v) for k,v in patch["attributes"].items())):
            raise ValueError("attributes must be factual string values")
    def approaches(patch, refs):
        rows=patch.get("approach_pins",[])
        if not isinstance(rows,list) or len(rows)>6:
            raise ValueError("invalid number of approach pins")
        for record in rows:
            if not isinstance(record,dict) or record.get("kind") not in RELATIONS-{"near","middle","between"}:
                raise ValueError("invalid semantic approach kind")
            mark(record.get("pin"))
            if record["pin"][0] not in refs:
                raise ValueError("approach pin needs object evidence in the same view")
    for key in ("region_updates","entity_updates","new_entities"):
        if not isinstance(row.get(key),dict): raise ValueError("missing semantic delta object")
    if not set(row["region_updates"])<=regions.keys() or not set(row["entity_updates"])<=entities.keys():
        raise ValueError("cannot create region or update unknown entity")
    validate_detector_owned_objects(row, data)
    if allowed_entity_ids is not None and not set(row["entity_updates"]) <= set(allowed_entity_ids):
        raise ValueError("object updates must be limited to the selected review entities")
    if set(row["new_entities"]) & (regions.keys() | entities.keys()):
        raise ValueError("new entity ID collides")
    if "memory_updates" in row:
        raise ValueError("independent semantic memories are not part of the atomic map")
    locked=data["source"].get("region_partition_protocol")==GLOBAL_REGION_PROTOCOL
    if locked and row["region_updates"]:
        raise ValueError("global semantic region tree is already reviewed; region_updates must be empty")
    missing=set() if locked else {rid for rid,r in regions.items() if views.intersection(r["evidence_refs"])} - row["region_updates"].keys()
    if missing:
        raise ValueError("every region with supplied visual evidence requires a category or visual features: "+", ".join(sorted(missing)))
    for rid,patch in row["region_updates"].items():
        refs(patch["evidence_refs"])
        if not set(patch["evidence_refs"])<=set(regions[rid]["evidence_refs"]):
            raise ValueError("region label must cite a view of that region")
        if set(patch)-{"category","features","status","evidence_refs"}:
            raise ValueError("use structured category and features; do not supply region label or description")
        fields=region_fields(patch["category"],patch.get("features",[]))
        if patch["status"] not in {"confirmed","uncertain"}:
            raise ValueError("invalid room label status")
        if patch["status"]=="uncertain" and fields["category"] not in {"room","area","space"}:
            raise ValueError("uncertain room function must use generic category and visible features")
    for eid,patch in row["entity_updates"].items():
        refs(patch["evidence_refs"]);label_fields(patch)
        if not set(patch["evidence_refs"])<=set(entities[eid]["evidence_refs"]):
            raise ValueError("entity correction lacks original object evidence")
        if patch["status"] not in {"confirmed","corrected","rejected","uncertain"}:
            raise ValueError("invalid review status")
        if patch["status"]=="corrected": label_fields(patch,True)
        approaches(patch,patch["evidence_refs"])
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
        approaches(patch,{m[0] for m in patch["pins"]})
        if "threshold" in patch:
            mark(patch["threshold"])
            if patch["category"] not in {"door","doorway","opening","passage"} or patch["threshold"][0] not in {m[0] for m in patch["pins"]}:
                raise ValueError("threshold must cite new portal evidence")
    ids=regions.keys()|entities.keys()|row["new_entities"].keys()
    if not isinstance(row.get("relations"),list) or not isinstance(row.get("revisit_requests"),list):
        raise ValueError("review must provide relations and revisit_requests")
    for r in row["relations"]:
        if r["subject"] not in ids or r["object"] not in ids or not atom(r["type"],3):
            raise ValueError("unbound relationship")
        refs(r["evidence_refs"])
        if r["type"] in {"connected_by_door","connected_passage","traversable","reachable","left_of","right_of","in_front_of","behind","near","next_to","located_in"}:
            raise ValueError("connectivity is computed by geometry, not GPT")
    for r in row["revisit_requests"]:
        if r["node"] not in data["geometry"]["nodes"] or not isinstance(r["reason"],str):
            raise ValueError("invalid geometry revisit")
        refs(r["evidence_refs"])
    return row


def map_image(data, path, *, region_colors=False):
    """Render separate real evidence layers. Never flatten overlapping levels."""
    panels=[]
    nodes=data["geometry"]["nodes"]
    for record in data["floor_maps"]:
        f=Floor.load(record); scale=max(2,min(12,1100//max(f.nav.shape)))
        rgb=np.full((*f.nav.shape,3),[224,227,232],dtype=np.uint8)
        rgb[f.nav]=[66,174,139];rgb[f.blocked]=[55,59,67]
        if region_colors:
            palette=[(126,181,224),(166,206,153),(231,183,109),(196,150,212),
                     (115,204,198),(228,145,145),(188,188,115),(155,171,215)]
            for i,(rid,r) in enumerate(sorted(data["semantic"]["regions"].items())):
                if r.get("floor")!=f.id: continue
                for cell in r.get("cells",[]):
                    if f.contains(tuple(cell)):
                        rgb[tuple(cell)]=palette[i%len(palette)]
        body=Image.fromarray(rgb.transpose(1,0,2)).resize((f.nav.shape[0]*scale,f.nav.shape[1]*scale),Image.Resampling.NEAREST)
        canvas=Image.new("RGB",(max(body.width,290),body.height+32),"#e0e3e8")
        canvas.paste(body,(0,32));draw=ImageDraw.Draw(canvas)
        draw.text((5,6),f"Layer {f.id} | y~{f.y:.2f}m | XZ slice",fill="#142843")
        def pix(p):
            x,z=f.index(p);return ((x+.5)*scale,(z+.5)*scale+32)
        for edge in data["geometry"]["edges"].values():
            if nodes[edge["from"]]["floor"]!=f.id: continue
            other=nodes[edge["to"]]["floor"]
            if other==f.id and len(edge["path"])>1:
                draw.line([pix(p) for p in edge["path"]],fill="#187968",width=1)
            elif other!=f.id:
                x,y=pix(nodes[edge["from"]]["position"])
                draw.ellipse((x-5,y-5,x+5,y+5),outline="#b51c90",width=2)
                draw.text((x+6,y+4),f"to L{other}",fill="#891676",stroke_width=1,stroke_fill="white")
        for ident,node in nodes.items():
            if node["floor"]!=f.id: continue
            x,y=pix(node["position"])
            draw.ellipse((x-2,y-2,x+2,y+2),fill="#15355b")
            draw.text((x+3,y-6),ident,fill="#142843")
            for i,c in enumerate(node.get("elevation_connections",[])):
                draw.ellipse((x-7,y-7,x+7,y+7),outline="#de7900",width=2)
                tag=("UP" if c["direction"]=="up" else "DN")+"->"+c["to"]
                draw.text((x+8,y+5+i*12),tag,fill="#995000",stroke_width=1,stroke_fill="white")
        for rid,region in data["semantic"]["regions"].items():
            if region.get("floor")==f.id and region.get("anchors"):
                x,y=pix(nodes[region["anchors"][0]]["position"])
                draw.text((x+3,y+7),rid,fill="#40204b",stroke_width=1,stroke_fill="white")
        for p in data["semantic"].get("portals",{}).values():
            if p["floor"]==f.id:
                x,y=pix(p["position"])
                draw.rectangle((x-5,y-5,x+5,y+5),outline="#a300b8",width=2)
                draw.text((x+7,y+5),p["kind"],fill="#800090",stroke_width=1,stroke_fill="white")
        panels.append(canvas)
    width=max(p.width for p in panels)
    combined=Image.new("RGB",(width,sum(p.height+8 for p in panels)-8),"#141820")
    y=0
    for panel in panels:
        combined.paste(panel,(0,y));y+=panel.height+8
    return save_jpeg(combined,path)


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


def prepare(data,capture,traces,dest,cfg=None, *, entity_ids=None):
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    cfg=cfg or {}
    images=[map_image(data,dest/"whole-map.jpg")]
    regions=data["semantic"]["regions"];entities=data["semantic"]["entities"]
    if entity_ids is not None:
        entities={eid: entities[eid] for eid in entity_ids}
    view_data={**data,"semantic":{**data["semantic"],"entities":entities}}
    deferred=[d for t in traces for d in t.get("deferred_frontiers",[])]
    selected=select_review_views(view_data,cfg.get("max_visual_review_views",72),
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
        "note":"Build compact, reusable atomic evidence for a small on-device model. Review every region with a supplied view. Object entries are proposals: confirm/correct/reject only with visible evidence; add only missed independent objects. Keep structure, surfaces and connections out of the object layer. Geometry already exists. Pins are normalized in the individual selected view.",
        "map_legend":"green=traversable, dark=blocked, gray=not confirmed traversable; purple rings mark measured height transitions; orange rings and UP/DN labels pair walked lower/upper anchors",
        "sensor_exploration_audit":data.get("exploration_audit") or {},
        "paired_elevation_anchors":[{k:c[k] for k in ("lower_node","upper_node","height_change_m")}
            for c in data["geometry"].get("elevation_connectors",{}).values()],
        "hazard_observations":data.get("hazard_observations",[]),
        "geometry_repair_audit":[{k:v for k,v in row.items() if k not in
            {"target_cells","applied_cells","new_nav_cells"}} for row in data.get("geometry_repair_audit",[])],
        "geometry_repair_note":"Geometry reflects recorded GPT repairs and subsequent sensor evidence. "
            "Retracted hazard votes are historical observations, not authoritative active walls.",
        "regions":{rid:{"label":r["label"],"category":r["category"],"features":r.get("features",[]),"anchors":r["anchors"],
            "area_m2":r["area_m2"],"views":[v for v in r["evidence_refs"] if v in ref_set]}
            for rid,r in regions.items()},
        "entities":{eid:{"category":o["category"],"name":o["name"],"region":o["region"],
            "status":o["status"],"confidence":o["confidence"],"views":[v for v in o["evidence_refs"] if v in ref_set],
            "localized":o["position"] is not None,"approach":bool(o["targets"]),
            "navigation_role":o.get("navigation_role","local_object"),
            "representative_views":[v for v in representative_refs(o) if v in ref_set],
            "detection_boxes":[{"view":d["frame"],"bbox_xyxy_normalized":[min(x[0] for x in poly),min(x[1] for x in poly),
                max(x[0] for x in poly),max(x[1] for x in poly)]} for d in o.get("detections",[])
                if d["frame"] in ref_set and (poly:=d["values"].get("polygon"))]}
            for eid,o in entities.items() if ref_set.intersection(o["evidence_refs"])},
        "automatic_connections":[[r["subject"],r["object"]] for r in data["semantic"]["relations"].values()
                                  if r["type"]=="connected_passage"],
        "deferred_frontier_evidence":deferred,
        "selected_view_refs":selected,"acquired_view_count":sum(len(f["views"]) for f in data["frames"].values()),
        "image_manifest":[p.name for p in images]}
    if data["source"].get("region_partition_protocol")==GLOBAL_REGION_PROTOCOL:
        context["region_partition_locked"]=True
        context["region_groups"]={rid:{"category":r["category"],"children":r["children"],"parent_region":r["parent_region"]}
                                  for rid,r in data["semantic"].get("region_groups",{}).items()}
        context["note"]="The global semantic region tree is already GPT-reviewed. Return empty region_updates; review object instances only."
    if data["source"].get("object_label_source") in {"yoloe_fixed", "sam31_fixed"}:
        context["detector_owned_objects"] = True
        context["note"] += (" Fixed detector object layer: new_entities must be empty; keep the detector "
                            "category unchanged; do not add subtype aliases. Confirm, mark uncertain or reject existing detections. "
                            "High-level object roles are assigned from the core vocabulary by the program. "
                            "Review only the supplied selected entity IDs; do not decide navigation roles.")
        patch = {k:v for k,v in SCHEMA["entity_updates"]["existing_entity_id"].items() if k not in {"category","aliases","navigation_role"}}
        patch["status"]="confirmed/rejected/uncertain"
        context["output_schema_example"]={**SCHEMA,"new_entities":{},
                                          "entity_updates":{"existing_entity_id":patch}}
    write_json(dest/"review_request.json",{"system":REVIEW_PROMPT,"input":context})
    return context,images


from ..performance import timed

@timed("object_review")
def run_review(data, capture, traces, dest, cfg, *, image_paths=None, region_only=False):
    entity_ids=[] if region_only else None
    if region_only and data["semantic"]["entities"]:
        raise ValueError("region-only review cannot receive object instances")
    prompt=REVIEW_PROMPT + ("\nReview regions only. Return empty entity_updates, new_entities and relations." if region_only else "")
    fixed=data["source"].get("object_label_source") in {"yoloe_fixed","sam31_fixed"}
    if (data["source"].get("object_label_source") == "sam31_fixed" and
            data["source"].get("region_partition_protocol") == GLOBAL_REGION_PROTOCOL):
        from .targeted_object_review import run_targeted_review
        dest = Path(dest)
        audit = run_targeted_review(data, capture, cfg, dest, "sam31",
                                    image_paths=image_paths, apply_updates=False, apply_instance_updates=True)
        data["source"]["targeted_object_review"] = {
            k: audit[k] for k in ("protocol", "backend", "eligible", "selected_count",
                                  "reviewed_count", "unreviewed_count", "counts", "status", "requests",
                                  "conflict_eligible","conflict_reviewed_count","presented_count",
                                  "api_attempts","cache_hits","region_boundary_eligible","region_boundary_selected","region_boundary_resolved","region_boundary_review","object_region_fallback","structural_portal_review","shared_max_calls","object_max_calls","mandatory_core_review","mandatory_spatial_review","effective_shared_max_calls","total_requests","total_api_attempts","total_cache_hits")}
        data["source"]["targeted_object_review"]["mode"] = "native_mask_batches"
        write_json(dest/"object-selection.json", {"selected": audit["selected"], "reasons": audit["reasons"]})
        write_json(dest/"review_request.json", {"input": {
            "selected_view_refs": audit["presented_refs"],
            "acquired_view_count": sum(len(f["views"]) for f in data["frames"].values()),
            "image_manifest": audit["image_manifest"], "native_image_refs": audit["native_image_refs"]}})
        return {"scene": data["source"]["scene"], "review": "Targeted mask-based detector verification",
                "region_updates": {}, "new_entities": {}, "relations": [], "revisit_requests": [],
                "entity_updates": {eid: {k: r[k] for k in ("status", "evidence_refs") if k in r}
                                   for eid, r in audit["updates"].items()}}
    if fixed:
        from .targeted_object_review import review_candidates, settings, PROTOCOL
        backend="sam31" if data["source"]["object_label_source"]=="sam31_fixed" else "yoloe"
        if backend=="sam31":
            from .large_instance_review import mark_pending
            mark_pending(data)
        selected_cfg=settings(cfg)
        candidates,reasons=review_candidates(data["semantic"]["entities"],backend,selected_cfg)
        entity_ids=candidates[:selected_cfg["max_calls"]*selected_cfg["batch_size"]]
        data["source"]["targeted_object_review"]={"protocol":PROTOCOL,"backend":backend,
            "eligible":len(candidates),"selected":len(entity_ids),"mode":"whole_map_geometry_review"}
        write_json(Path(dest)/"object-selection.json",{"selected":entity_ids,"reasons":reasons})
    context,images=prepare(data,capture,traces,dest,cfg["review"],entity_ids=entity_ids)
    from .review_cache import review_settings
    teacher=MappingTeacher("gpt", review_settings(cfg["review"],capture),dest)
    # Retry invalid evidence references with a distinct, cached correction request.
    for attempt in range(cfg["review"]["max_calls_total"]):
        result=teacher.json_request(prompt,context,images)
        write_json(Path(dest)/f"raw-review-{attempt+1}.json",result)
        try:
            validated=validate_review(result,data,traces,context["selected_view_refs"],
                                      allowed_entity_ids=entity_ids)
            if region_only and any(validated[k] for k in ("entity_updates","new_entities","relations")):
                raise ValueError("region-only review cannot create or edit objects or relations")
            if fixed:
                from collections import Counter
                data["source"]["targeted_object_review"].update(
                    status="completed", reviewed_count=len(validated["entity_updates"]),
                    counts=dict(Counter(x["status"] for x in validated["entity_updates"].values())))
            teacher.accept_review(prompt,context,images,result)
            return validated
        except (ValueError,TypeError,KeyError,IndexError) as error:
            teacher.reject_review(prompt,context,images)
            context={**context,"correction_attempt":attempt+1,"validation_error":str(error)[:500]}
    raise ValueError("GPT review failed evidence validation; no final map written")

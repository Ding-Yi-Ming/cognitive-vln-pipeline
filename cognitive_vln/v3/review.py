"""Whole-map GPT semantic review: only evidence references can add semantics."""
from math import isfinite
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..io import relpath, write_json
from ..v2.geometry import Floor
from ..v2.teacher_mapping import MappingTeacher, REVIEW_PROMPT


SCHEMA = {
    "scene": "exact scene ID from input", "review": "brief evidence-based assessment",
    "regions": {"region_id": {"label": "room or passage name", "category": "room type",
                                "seeds": ["frame_id", ["frame_id:view", .5, .8]], "radius_m": 2.0}},
    "entities": {"entity_id": {"name": "landmark name", "category": "door/furniture/etc", "aliases": [],
                                 "region": "region_id", "pins": [["frame_id:view", .5, .5]],
                                 "targets": [["approach", "frame_id:view", .5, .8]],
                                 "threshold": ["frame_id:view", .5, .8], "connects": ["region_id"]}},
    "relations": [{"subject": "region_id or entity_id", "type": "relation label", "object": "region_id or entity_id",
                   "evidence": "logged decision frame_id", "motion": False}],
    "revisit_requests": [{"node": "existing geometry node ID", "reason": "specific missing or contradictory evidence",
                          "evidence_refs": ["frame_id:view"]}],
}


def validate_review(row, data, traces):
    """Reject malformed/hallucinated references before interpreting any GPT output."""
    if not isinstance(row, dict) or row.get("scene") != data["source"]["scene"]:
        raise ValueError("review scene differs from capture")
    frames = data["frames"]
    views = {f"{f}:{v}" for f, frame in frames.items() for v in frame["views"]}
    decisions = {d["frame"] for t in traces for d in t["decisions"]}
    nodes = data["geometry"]["nodes"]

    def mark(value, require_pixels=False):
        if isinstance(value, str) and not require_pixels:
            if value in frames or value in views:
                return
        if isinstance(value, list) and len(value) == 3 and isinstance(value[0], str) and value[0] in views:
            if all(type(x) in (float, int) and isfinite(x) and 0 <= x <= 1 for x in value[1:]):
                return
        raise ValueError(f"unbound or invalid image pick: {value!r}")

    def labels(value):
        return isinstance(value, list) and all(isinstance(x, str) for x in value)

    regions, entities = row["regions"], row["entities"]
    if not isinstance(regions, dict) or not regions or not isinstance(entities, dict) or set(regions) & set(entities):
        raise ValueError("review requires distinct region and entity objects")
    for r in regions.values():
        if not all(isinstance(r[k], str) and r[k] for k in ("label", "category")):
            raise ValueError("missing region label/category")
        if not r["seeds"] or type(r["radius_m"]) not in (int, float) or not 0 < r["radius_m"] <= 3:
            raise ValueError("region needs evidence seeds and a finite spatial extent")
        for m in r["seeds"]:
            mark(m)
    for e in entities.values():
        if e["region"] not in regions or not labels(e["aliases"]) or not isinstance(e["pins"], list) or not e["pins"]:
            raise ValueError("landmark needs region, aliases and visual evidence")
        if not all(isinstance(e[k], str) and e[k] for k in ("name", "category")):
            raise ValueError("invalid landmark label")
        for m in e["pins"]:
            mark(m, True)
        for target in e.get("targets", []):
            if len(target) not in (2, 4) or not isinstance(target[0], str):
                raise ValueError("invalid target")
            mark(target[1] if len(target) == 2 else target[1:])
        if "threshold" in e:
            mark(e["threshold"])
            if not labels(e.get("connects", [])) or not set(e.get("connects", [])) <= regions.keys():
                raise ValueError("portal connects unknown region")
            e.setdefault("connects", [])
    for r in row["relations"]:
        if (r["subject"] not in regions.keys() | entities.keys() or r["object"] not in regions.keys() | entities.keys()
                or r["evidence"] not in decisions or type(r["motion"]) is not bool or not isinstance(r["type"], str)):
            raise ValueError("relation is not grounded in a logged decision")
    if not isinstance(row.get("revisit_requests"), list):
        raise ValueError("review must explicitly provide revisit_requests (empty when resolved)")
    for r in row["revisit_requests"]:
        if r["node"] not in nodes or not isinstance(r["reason"], str) or not labels(r["evidence_refs"]):
            raise ValueError("invalid revisit request")
        if not set(r["evidence_refs"]) <= set(frames) | views:
            raise ValueError("revisit cites unseen evidence")
    return row


def map_image(data, path):
    """Render the real serialized grid, geometry edges, and identified nodes."""
    f = Floor.load(data["floor_maps"][0]); scale = max(4, min(12, 1100 // max(f.nav.shape)))
    rgb = np.full((*f.nav.shape, 3), [224, 227, 232], dtype=np.uint8)
    rgb[f.free] = [183, 212, 226]; rgb[f.occupied] = [55, 59, 67]; rgb[f.nav] = [66, 174, 139]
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
    return save_jpeg(canvas,path)


def save_jpeg(image,path):
    image.convert("RGB").save(path,quality=88)
    return path


def prepare(data, capture, traces, dest):
    dest = Path(dest); dest.mkdir(parents=True, exist_ok=True)
    images = [map_image(data, dest/"whole-map.jpg")]
    indexed = []
    for frame_id, frame in data["frames"].items():
        for view, item in frame["views"].items():
            indexed.append((f"{frame_id}:{view}", item["rgb"]))
    # Every actual view is included, rather than cherry-picking successful paths.
    for offset in range(0,len(indexed),24):
        chunk=indexed[offset:offset+24]
        sheet=Image.new("RGB",(6*224,4*248),"#141820"); draw=ImageDraw.Draw(sheet)
        for i,(ref,name) in enumerate(chunk):
            x,y=i%6*224,i//6*248
            with Image.open(relpath(capture,name)) as original:
                img=original.convert("RGB"); img.thumbnail((224,224))
                sheet.paste(img,(x+(224-img.width)//2,y+(224-img.height)//2))
            draw.text((x+4,y+226),ref,fill="white")
        images.append(save_jpeg(sheet,dest/f"views-{offset//24:03}.jpg"))
    context={"scene":data["source"]["scene"],"output_schema_example":SCHEMA,
             "note":"threshold/connects/targets are optional; revisit_requests is required. True environmental coverage is unknown; identify unresolved visual openings, not ground-truth missing cells. Geometry is immutable. Use multiple grounded region seeds in large rooms, with radius_m <= 3. Unknown labels should result in revisit, not invented labels.",
             "map_legend":"green=verified navigation, pale blue=other sensor free, gray=unknown, dark=observed occupied; labelled blue dots=actual map nodes; x right, z down",
             "sensor_exploration_audit":data.get("exploration_audit") or {},
             "nodes":{n:r["position"] for n,r in data["geometry"]["nodes"].items()},
             "node_adjacency":{n:[data["geometry"]["edges"][e]["to"] for e in r["adjacent"]] for n,r in data["geometry"]["nodes"].items()},
             "frames":{f:{"pose":r["pose"],"views":list(r["views"])} for f,r in data["frames"].items()},
             "deferred_frontier_evidence":[f for t in traces for f in t.get("deferred_frontiers",[])],
             "global_completion_pass":traces[-1].get("post_task") if traces else None,
             "mapping_decisions":[{"frame":d["frame"],"phase":d.get("phase","TASK"),"observations":{k:v for k,v in d["choice"].items() if k in {"room","cues","survey_cues","uncertainty"}},"motion":d.get("motion"),"route_survey":d.get("route_survey")} for t in traces for d in t["decisions"]],
             "detected_landmarks":[{"id":k,"category":v["category"],"position":v["position"],"evidence_refs":v["evidence_refs"]} for k,v in data["semantic"]["entities"].items()],
             "image_manifest":[p.name for p in images]}
    write_json(dest/"review_request.json",{"system":REVIEW_PROMPT,"input":context})
    return context, images


def run_review(data, capture, traces, dest, cfg):
    context,images=prepare(data,capture,traces,dest)
    teacher=MappingTeacher("gpt", cfg["review"],dest)
    # Retry invalid evidence references with a distinct, cached correction request.
    for attempt in range(cfg["review"]["max_calls_total"]):
        result=teacher.json_request(REVIEW_PROMPT,context,images)
        write_json(Path(dest)/f"raw-review-{attempt+1}.json",result)
        try:
            return validate_review(result,data,traces)
        except (ValueError,TypeError,KeyError,IndexError) as error:
            context={**context,"correction_attempt":attempt+1,"validation_error":str(error)[:500]}
    raise ValueError("GPT review failed evidence validation; no final map written")

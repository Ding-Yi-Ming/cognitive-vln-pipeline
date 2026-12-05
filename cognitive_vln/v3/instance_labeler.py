"""Freeze category-free RGB-D instances; annotate them with an independent local VLM.

The frozen artifact and its visual sheets are model-independent, reusable by
both Qwen3.8-27B and Qwen3.5-9B. Unresolved entities stay in the audit, not in
the active semantic graph. Semantic inference cannot modify metric geometry.
"""
import argparse
from collections import Counter
from copy import deepcopy
import json
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from ..io import digest, file_digest, read_json, write_json
from ..sam31_detector import UNLABELED, segmentation_mode
from ..worker import ModelWorker
from ..performance import timed, record_details
from ..v2.object_vocabulary import object_category, normalize_label
from .targeted_object_review import panel

PROTOCOL = "sam31_geometry_then_vlm_v1"
MODELS = ("Qwen3.8-27B", "Qwen3.5-9B")
PROMPT = """Independently identify ONLY the physical target inside the red mask outline.
Each sheet shows one 3D candidate, with context and a close crop of each view.
In new sheets, pixels outside the target are darkened in the crop. Never name
a nearby object merely because it appears in the context. First decide whether
the mask represents an independent object, a structural/background surface,
a furniture part, or an ambiguous mixture. Name independent objects with a
short ordinary English noun phrase. Example: a pillow on a sofa is a pillow,
a curtain next to a sofa is a curtain, not a sofa. A sofa arm/back/seat mask
that isolates only a component is not a separate sofa; use rejected for
non-independent fragments, walls, floors, ceilings, vents, and baseboards.
If the image clips part of an otherwise identifiable object, use its proper
object category when the mask and context support that identity. Keep movable
pillows and other independent items. If views disagree or the mask mixes
objects, use uncertain. Do not guess.
Return exactly one record per supplied ID as JSON:
{"objects":{"ID":{"status":"confirmed|uncertain|rejected","category":null,
"evidence_refs":["frame:view"]}}}. Confirmed requires an independent object
noun; uncertain/rejected require null. Cite only printed views for that ID.
No coordinates or topology.
"""

# Explicit non-object verdicts are valid rejections, not transport/code errors.
STRUCTURAL_CATEGORIES = frozenset({
    "wall", "floor", "ceiling", "surface", "background", "reflection",
    "baseboard", "skirting board", "air vent", "ceiling vent", "vent",
    "wall vent", "air conditioning vent", "ventilation grille",
    "sofa arm", "sofa armrest", "sofa back", "sofa backrest", "sofa seat",
    "chair back", "chair leg", "chair armrest", "table leg",
})


def settings(config):
    cfg = {"model": MODELS[0], "model_python": ".model/bin/python",
           "model_root": "models", "batch_size": 4, "views_per_instance": 3,
           "context_resolution": 384, "crop_resolution": 512,
           "max_new_tokens": 1024, "timeout_s": 900,
           **config.get("instance_labeling", {})}
    if cfg["model"] not in MODELS:
        raise ValueError("instance_labeling.model must be Qwen3.8-27B or Qwen3.5-9B")
    for key in ("batch_size", "views_per_instance", "context_resolution",
                "crop_resolution", "max_new_tokens", "timeout_s"):
        if type(cfg[key]) is not int or cfg[key] <= 0:
            raise ValueError(f"invalid instance_labeling.{key}")
    return cfg


def automatic_mode(mapping):
    """Legacy predicate for the pure point-grid baseline."""
    return segmentation_mode(mapping) == "automatic"


def representative_observations(row):
    """Rank depth-backed observations; greedily prefer distinct viewing angles."""
    chosen, candidates = [], {}
    for obs in row.get("attributes", []):
        v = obs["values"]
        ref, poly = obs["frame"], v.get("polygon")
        if ref not in row["views"] or not isinstance(poly, list) or len(poly) < 3:
            continue
        if any(not isinstance(p, (list, tuple)) or len(p) != 2 or
               any(not isinstance(x, (int,float)) or not isfinite(x) or not 0 <= x <= 1
                   for x in p) for p in poly):
            continue
        n = v.get("depth_supported_pixels", 0)
        if n < 5:
            continue
        rank = (v.get("proposal_source") == "text", n/max(1, v.get("mask_pixels", n)), min(n, 10000), v.get("confidence", 0))
        direction = None
        if v.get("camera_xyz") is not None and v.get("center_xyz") is not None:
            d = np.asarray(v["camera_xyz"])-np.asarray(v["center_xyz"])
            if np.linalg.norm(d) > 1e-6:
                direction = d/np.linalg.norm(d)
        if ref not in candidates or rank > candidates[ref][0]:
            candidates[ref] = (rank, direction, poly)
    while candidates:
        def key(ref):
            rank, direction, _ = candidates[ref]
            diversity = min((1-float(np.dot(direction, d)) for _,d,_ in chosen
                             if direction is not None and d is not None), default=1.)
            return (diversity >= .13, rank, diversity, ref)
        ref = max(candidates, key=key)
        _, direction, poly = candidates.pop(ref)
        chosen.append((ref, direction, poly))
    return [(ref, poly) for ref, _, poly in chosen]


@timed("freeze_semantic_instances")
def freeze_instances(entities, image_for, output, config, *, identity, metadata):
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    sheets = root/"instance_label_evidence"
    sheets.mkdir(exist_ok=True)
    cfg = settings(config)
    records = {}
    for eid, row in sorted(entities.items()):
        if row["category"] != UNLABELED:
            raise ValueError("cannot freeze a semantically pre-labeled instance")
        actual, panels = [], []
        for ref, poly in representative_observations(row):
            try:
                full, crop, _ = panel(image_for(ref), poly, cfg["context_resolution"], cfg["crop_resolution"], dim_crop_background=True)
            except (OSError, KeyError, ValueError):
                continue
            actual.append(ref)
            panels.append((full,crop))
            if len(actual) == cfg["views_per_instance"]:
                break
        record = {"views": actual}
        if panels:
            width = cfg["context_resolution"]+cfg["crop_resolution"]
            h = max(cfg["context_resolution"], cfg["crop_resolution"])+24
            image = Image.new("RGB", (width, h*len(panels)), "#181818")
            draw = ImageDraw.Draw(image)
            for i, (full,crop) in enumerate(panels):
                draw.text((4,i*h+3), f"{eid} | {actual[i]}", fill="white")
                image.paste(full,(0,i*h+24)); image.paste(crop,(cfg["context_resolution"],i*h+24))
            path = sheets/f"{eid}.jpg"
            image.save(path, quality=95)
            record.update(image=str(path.relative_to(root)), image_sha256=file_digest(path))
        records[eid] = record
    artifact = {"protocol": PROTOCOL, "identity": identity, "metadata": metadata,
                "instances": entities, "evidence": records, "evidence_style":"context_and_mask_dimmed_crop_v1"}
    path = root/"frozen_instances.json"
    write_json(path, artifact)
    return path


def load_frozen(path, *, identity=None):
    path = Path(path).resolve()
    frozen = read_json(path)
    if frozen.get("protocol") != PROTOCOL or (
            identity is not None and frozen.get("identity") != identity):
        raise ValueError("frozen instances do not belong to the current source capture")
    if set(frozen["instances"]) != set(frozen["evidence"]):
        raise ValueError("incomplete instance evidence manifest")
    for eid, rec in frozen["evidence"].items():
        row = frozen["instances"][eid]
        if row["category"] != UNLABELED or not set(rec["views"]) <= set(row["views"]):
            raise ValueError("invalid frozen instance or view provenance")
        if rec["views"]:
            image = (path.parent/rec["image"]).resolve()
            if path.parent not in image.parents or file_digest(image) != rec["image_sha256"]:
                raise ValueError("frozen instance evidence changed")
    return frozen


def validate_response(response, expected):
    """Return only valid row-level verdicts; unknown IDs never enter the map."""
    if isinstance(response, dict) and "objects" not in response and response.keys() & expected.keys():
        response = {"objects": response}
    if not isinstance(response, dict) or set(response) != {"objects"} or not isinstance(response["objects"], dict):
        return {}, {eid: "invalid top-level response" for eid in expected}
    result, errors = {}, {}
    for eid, refs in expected.items():
        row = response["objects"].get(eid)
        if (not isinstance(row, dict) or set(row) != {"status","category","evidence_refs"}
                or row["status"] not in ("confirmed","uncertain","rejected")
                or not isinstance(row["evidence_refs"], list) or not row["evidence_refs"]
                or any(not isinstance(r,str) or r not in refs for r in row["evidence_refs"])):
            errors[eid] = "invalid verdict or evidence"
            continue
        if (row["status"] == "confirmed" and isinstance(row["category"],str)
                and normalize_label(row["category"]) in STRUCTURAL_CATEGORIES):
            result[eid] = {"status":"rejected", "category":None,
                           "evidence_refs":list(dict.fromkeys(row["evidence_refs"])),
                           "raw_category":row["category"], "reason":"non_independent_surface_or_part"}
            continue
        cat = object_category(row["category"]) if row["status"] == "confirmed" and isinstance(row["category"], str) else None
        if (row["status"] == "confirmed" and (not cat or cat in {"object","item","part","surface","wall","floor","ceiling","reflection"})) or (
                row["status"] != "confirmed" and row["category"] is not None):
            errors[eid] = "invalid semantic category"
            continue
        result[eid] = {"status":row["status"],"category":cat,
                       "evidence_refs":list(dict.fromkeys(row["evidence_refs"]))}
    return result, errors


def parse_response(value, expected):
    value = value.strip()
    if value.startswith(("```json\n", "```\n")) and value.endswith("```"):
        value = value.partition("\n")[2].removesuffix("```")
    return validate_response(json.loads(value), expected)


@timed("vlm_instance_labeling")
def annotate(path, output, config, *, worker_factory=ModelWorker):
    path, output = Path(path).resolve(), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frozen = load_frozen(path)
    cfg = settings(config)
    pending = [eid for eid, r in sorted(frozen["evidence"].items()) if r["views"]]
    audit = {"protocol":PROTOCOL,"input_sha256":file_digest(path),"model":cfg["model"],
             "objects":{},"errors":{},"calls":0,"input_tokens":0,"output_tokens":0,
             "missing_images":sorted(set(frozen["instances"])-set(pending)), "seconds":0., "cache_hits":0}
    start = perf_counter()
    write_json(output/"annotation_audit.json",audit)
    if pending:
        with worker_factory(cfg["model_python"], "instance-label",
                            Path(cfg["model_root"])/cfg["model"], output/"model.log",
                            timeout=cfg["timeout_s"]) as worker:
            audit["model_meta"] = worker.meta
            # Cache per exact frozen input, weight identity, prompt and batch;
            # different Qwen variants never share verdicts.
            for attempt in range(2):
                queue = [eid for eid in pending if eid not in audit["objects"]]
                for i in range(0,len(queue),cfg["batch_size"]):
                    ids=queue[i:i+cfg["batch_size"]]
                    expected={eid:frozen["evidence"][eid]["views"] for eid in ids}
                    request={"images":[str(path.parent/frozen["evidence"][eid]["image"]) for eid in ids],
                             "prompt":PROMPT+"\nRequested instances and view refs: "+json.dumps(expected),
                             "max_new_tokens":cfg["max_new_tokens"]}
                    key=digest({"input":audit["input_sha256"],"model":worker.meta,"request":request})
                    cache=output/f"label-{key}.json"
                    if cache.is_file():
                        response=read_json(cache)
                        audit["cache_hits"]+=1
                    else:
                        response=worker.call(request)
                        write_json(cache,response)
                        audit["calls"]+=1
                        audit["input_tokens"]+=response["input_tokens"]
                        audit["output_tokens"]+=response["output_tokens"]
                    try:
                        updates,errors=parse_response(response["text"],expected)
                    except (ValueError,TypeError,KeyError):
                        updates,errors={}, {eid:"invalid JSON" for eid in ids}
                    audit["objects"].update(updates)
                    for eid in updates:
                        audit["errors"].pop(eid,None)
                    audit["errors"].update(errors)
                    if errors:
                        # Archive the exact failed reply; retry just invalid rows.
                        write_json(output/"unparsed"/f"attempt-{attempt+1}-batch-{i//cfg['batch_size']+1:05d}.json",
                                   {"expected":expected,"response":response,"errors":errors})
                        cache.unlink(missing_ok=True)
                    write_json(output/"annotation_audit.json",audit)
    audit["seconds"]=perf_counter()-start
    audit["counts"]=dict(Counter(r["status"] for r in audit["objects"].values()))
    audit["unresolved"]=sorted(set(frozen["instances"])-set(audit["objects"]))
    write_json(output/"annotation_audit.json",audit)
    record_details("vlm_annotation", {k:audit[k] for k in ("model","calls","cache_hits","input_tokens","output_tokens","seconds","counts")})
    return audit


def apply_labels(frozen, audit):
    """Only confirmed semantics enter the active graph; raw geometry is untouched."""
    result={}
    for eid, verdict in audit["objects"].items():
        if verdict["status"] != "confirmed":
            continue
        row=deepcopy(frozen["instances"][eid])
        category=verdict["category"]
        row["category"]=category
        row["kind"]="portal" if category in {"door","doorway"} else "landmark"
        row["vlm_annotation"]={**verdict,"model":audit["model"],"protocol":PROTOCOL,
                               "model_identity":digest(audit.get("model_meta",{}))}
        # Compatibility with existing geometric group/ownership review. These
        # are inherited labels, NOT independent SAM class votes.
        for obs in row["attributes"]:
            v=obs["values"]
            v["raw_category"]=UNLABELED
            v["category"]=category
            v["category_source"]="inherited_instance_vlm"
        old=row.pop("detector_evidence",{})
        row["mask_geometry_evidence"]=old
        row["detector_evidence"]={"tier":"candidate","reasons":["mask_score_not_semantic_confidence"],
                                  "category_source":"vlm","confidence_is_calibrated":False}
        result[eid]=row
    return result


def label_world(world, frozen_path, output, config, *, identity=None):
    frozen=load_frozen(frozen_path,identity=identity)
    audit=annotate(frozen_path,output,config)
    if frozen["instances"] and not audit["objects"]:
        raise RuntimeError("No valid VLM verdicts; frozen instances retained, check annotation_audit.json")
    world.entities=apply_labels(frozen,audit)
    return {k:v for k,v in audit.items() if k not in {"objects","errors","missing_images","unresolved"}} | {
        "frozen_instances":str(frozen_path),"unresolved_count":len(audit["unresolved"]),
        "missing_images_count":len(audit["missing_images"])}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",required=True)
    parser.add_argument("--output",required=True)
    parser.add_argument("--config",default="configs/main.json")
    parser.add_argument("--model",choices=MODELS)
    args=parser.parse_args(argv)
    config=read_json(args.config)
    if args.model:
        config.setdefault("instance_labeling",{})["model"]=args.model
    annotate(args.input,args.output,config)


if __name__=="__main__":
    main()

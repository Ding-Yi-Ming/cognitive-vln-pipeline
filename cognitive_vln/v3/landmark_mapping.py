"""Discovery-first RGB-D landmark mapping; SAM masks are temporary localization evidence.

The only metric authority is the acquired RGB-D geometry. Local and external
VLMs can propose labels and flag identity/extent problems, never fabricate XYZ.
"""
from collections import Counter
from math import ceil
from pathlib import Path
from time import perf_counter
import json
import re

import numpy as np

from ..io import digest, file_digest, read_json, write_json
from ..performance import record_details
from ..worker import ModelWorker
from ..v2.object_vocabulary import object_category_relation
from ..v2.landmark_tiers import CORE_OBJECTS
from ..pipeline.teacher import TeacherError
from .semantic_keyframes import SemanticKeyframes, pose_signature, rgb_profile
from .verified_instance_labeling import _category, validate_verdict, sam_evidence
from .instance_labeler import settings, load_frozen, annotation_settings_sha256, PROTOCOL

LANDMARK_PROTOCOL = "vlm_discovery_metric_landmarks_v1"
DISCOVERY_PROTOCOL = "vlm_category_inventory_v2"
DISCOVERY_HARD_TOKEN_CAP = 256

# Shared visual admission rules, not a closed vocabulary. Keep the examples
# about observable evidence rather than disallowing any genuine object class.
PHYSICAL_OBJECT_RULES = """Name actual physical items in the mapped indoor scene.
A painting, poster, mirror or TV is a real item; people, animals and objects
depicted on it or seen only in reflections are NOT extra objects. Ignore
reflected scanning cameras/tripods and reconstruction artifacts.
Omit structural background (walls, floors, ceilings, fixed wall cladding,
vents) and integral parts such as door frames, handles, hinges and bedposts.
Keep identifiable whole objects, including partly visible ones. Small objects,
wall-mounted fixtures, light switches, signs, rugs, loose pillows and towels
are valid objects, even when on or near a larger object.
Use visible distinguishing features: upholstery alone is not a bed or sofa;
a vent or chandelier is not a fan; door glazing is not a mirror. Do not guess
from room type or hidden objects. Use a broader ordinary noun if fine type is
uncertain but the physical object is clear."""
DISCOVERY_PROMPT = """List all recognizable physical object types visible in this image,
including small and partially visible objects. Use an open vocabulary and
list each distinct type only once.
""" + PHYSICAL_OBJECT_RULES + """
Return only a compact JSON array of short English category names, e.g.
["bed","chair","television"]. No boxes, coordinates, counts, instance IDs,
descriptions or reasoning. Return [] only if no eligible object is recognizable."""

MARKED_TARGET_RULES = """A mask that isolates only painted/printed/displayed content
is a component, not a separate depicted object. If the marked target and
metric evidence genuinely represent the physical carrier, name that carrier.
A reflected object remains a reflection even when repeated across views."""

AUDIT_PROMPT = """Audit an indoor navigation LANDMARK map after metric association,
not a segmentation benchmark. Each candidate ID has measured XYZ and coarse observed
bounds, plus marked context and crops from actual observations. Inspect the visible
physical object and independently name it. A partial view is sufficient when the
whole object's identity is clear. Ignore imperfect mask edges unless they move the
landmark onto another object. Do not invent objects, coordinates or complete hidden
geometry. Check for radically wrong categories, reflections, parts, mixed distinct
objects, implausible extent and duplicate IDs. Look at neighboring candidates too.
A wrong proposed category is NOT grounds for rejecting a real object: correct it.
If identity/geometry is ambiguous report uncertain, not rejected; reject only
clear component, structure or reflection. Use short ordinary English nouns.
""" + PHYSICAL_OBJECT_RULES + "\n" + MARKED_TARGET_RULES + """
Return JSON only, one record per requested ID:
{"objects":{"ID":{"status":"confirmed|uncertain|rejected","category":null,
"object_type":"independent_object|partial_object|component|structure|reflection|mixed|unclear",
"alternative_categories":[],"evidence_refs":["frame:view"],
"visual_cues":{"frame:view":"short visible evidence"},"issues":[]}}}.
Confirmed requires a category; other statuses require null. Each cited ref must
belong to that ID. Issues may be any of wrong_label, mixed_instances, duplicate,
wrong_position, wrong_extent, weak_evidence, possible_missing. Use issues for
suspected problems; never perform a merge/split or modify geometry yourself.
A suspected missing landmark must not be returned as an invented ID."""

COMPACT_AUDIT_PROMPT = """Independently name the physical object outlined in red in each candidate.
Use the supplied room views and crops, measured XYZ and observed bounds. Images
with the same candidate ID show the same target. Compare nearby IDs in this
batch for duplicate objects. Name the marked object, not its surroundings.
Partial visibility and imperfect mask edges are fine when identity is clear.
A clear component, structure or reflection is rejected; uncertain or mixed
evidence must stay uncertain. Do not guess a category or invent geometry.
Use a short ordinary English noun for any identifiable whole object, not a
description of the task or a fixed category list.
""" + PHYSICAL_OBJECT_RULES + "\n" + MARKED_TARGET_RULES + """
Check EACH supplied red outline separately, not just whether the category is
present somewhere in the scene. A real sofa does not validate an outline that
also includes a padded wall, another seat, floor or unrelated structure.
Flag specific supplied view refs (including labeled survey thumbnails) with wrong/mixed masks in suspect_refs,
even if the other view clearly shows a real object. Do not delete anything.
Return compact JSON only:
{"objects":{"ID":{"category":"sofa","object_type":"independent_object","issues":[],"suspect_refs":[]}}}
Use null category for nonphysical or unclear candidates. object_type is
independent_object, partial_object, component, structure, reflection, mixed,
or unclear. Issues may include wrong_label, mixed_instances, duplicate,
wrong_position, wrong_extent, weak_evidence, possible_missing. For suspected
duplicates use the duplicate issue; never merge or change geometry yourself.
Return every supplied ID exactly once, with no prose or reasoning.
"""

GPT_REPAIR_PROMPT = AUDIT_PROMPT + """
Additional authority: You may correct a measured instance by removing specific
bad SAM observations while keeping the object. Inspect EACH outlined view
independently, especially the Qwen suspect views and surface outliers.
A padded wall is not a sofa back; a real sofa can coexist with a wrong mask.
If a particular displayed outline includes unrelated structures, reflections
or another object, but other views establish the target, return a confirmed
verdict with the accurate category and remove_refs mapping exact displayed
mask refs to short visible reasons. Cite only surviving supporting views in
evidence_refs. Use issues for problems that still remain AFTER the correction.
Example: "remove_refs":{"f00001:right":"outline includes padded wall"}.
Return remove_refs={} when no correction is necessary. Do not invent
coordinates, polygons, unshown refs or identities. If no surviving evidence
supports the object, mark it rejected or uncertain instead. Minor clipping
or a legitimate unseen surface is not sufficient reason to remove a mask.
"""

ISSUES = {"wrong_label", "mixed_instances", "duplicate", "wrong_position",
          "wrong_extent", "weak_evidence", "possible_missing"}
GEOMETRY_ISSUES = {"mixed_instances", "duplicate", "wrong_position", "wrong_extent"}


def enabled(config):
    return (settings(config)["strategy"] == "landmark" and
            config["mapping"].get("sam31_mode", "text") == "hybrid")


def decode_json(text):
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.partition("\n")[2].removesuffix("```").strip()
    return json.loads(text)


def validate_discovery(value):
    """Normalize category-only inventories; never infer instance counts or boxes."""
    if isinstance(value, dict) and set(value) == {"categories"}:
        value = value["categories"]
    if not isinstance(value, list) or any(not isinstance(x, str) for x in value):
        raise ValueError("expected a list of category names")
    categories = []
    for name in value:
        category = _category(name)
        if category and category not in categories:
            categories.append(category)
    return categories


def parse_discovery(text):
    """Accept the requested string array, a category wrapper, or plain CSV.
    Reject prose and old bbox records instead of assigning them to real masks.
    """
    text = text.strip()
    try:
        return validate_discovery(decode_json(text))
    except (TypeError, ValueError):
        if text.startswith(("[", "{", "```")):
            raise
    if not re.fullmatch(r"[A-Za-z][A-Za-z '\-]*(?:,\s*[A-Za-z][A-Za-z '\-]*)*", text):
        raise ValueError("invalid category inventory")
    names = [name.strip() for name in text.split(",")]
    if any(len(name.split()) > 5 or re.match(r"(?i)^(i |there |here |the image |visible objects|objects include|no objects)", name)
           for name in names):
        raise ValueError("expected category names, not prose")
    return validate_discovery(names)


def cached_call(worker, request, cache, stats):
    key = digest({"protocol":LANDMARK_PROTOCOL,"model":worker.meta,"request":{k:v for k,v in request.items() if k!="images"},
                  "image_digests":[file_digest(p) for p in request["images"]]})
    path = cache / f"{key}.json"
    try:
        value = read_json(path)
        if value["key"] == key and digest(value["response"]) == value["sha256"]:
            stats["cache_hits"] += 1
            return value["response"]
    except (OSError, ValueError, TypeError, KeyError):
        pass
    response = worker.call(request)
    for field in ("input_tokens","output_tokens","seconds"):
        stats[field] += response.get(field,0)
    stats["calls"] += 1
    write_json(path,{"key":key,"sha256":digest(response),"response":response})
    return response


def prepare_discovery(config, frames, images, capture, output, *, dense, depth_loader,
                      worker_factory=ModelWorker):
    """Render only the same mapping keyframes as SAM, then close renderer before Qwen.
    Never co-load Qwen and SAM; cache valid per-image requests for resume.
    """
    from ..io import relpath
    cfg = settings(config)
    keyframes = None if dense else SemanticKeyframes.from_mapping(config["mapping"])
    seen, paths = set(), {}
    for frame in frames.values():
        priority = frame.get("event") in {"decision","decision_after_survey","task_end","post_task_end"}
        for view, record in frame["views"].items():
            camera = record["camera"]
            sig = pose_signature(camera) if dense else None
            if frame.get("geometry_reused_from") or (dense and sig in seen):
                continue
            if keyframes is not None and not keyframes.keep(camera,
                    depth_loader(relpath(capture,record["depth"])),
                    rgb_profile(relpath(capture,record["rgb"])),priority):
                continue
            paths[f"{frame['id']}:{view}"] = str(images.path(frame, view, record))
            if dense:
                seen.add(sig)
    images.__exit__(None,None,None)
    cache = output.parent/"vlm-discovery-cache"
    cache.mkdir(parents=True,exist_ok=True)
    stats, records, errors = Counter(), {}, {}
    started = perf_counter()
    # Old configs used 4096 tokens for bounding boxes. Do not let a stale
    # config resurrect that cost for the new category-only protocol.
    token_cap = min(cfg["discovery_max_new_tokens"], DISCOVERY_HARD_TOKEN_CAP)
    if paths:
        with worker_factory(cfg["model_python"],"instance-label",Path(cfg["model_root"])/cfg["model"],
                            output/"discovery-model.log",timeout=cfg["timeout_s"]) as worker:
            for index,(ref,path) in enumerate(paths.items(),1):
                for attempt in range(2):
                    request = {"images":[path],"prompt":DISCOVERY_PROMPT+("\nOnly the category name array. Each type once." if attempt else ""),
                               "max_new_tokens":token_cap,"enable_thinking":False}
                    try:
                        response = cached_call(worker,request,cache,stats)
                        if response.get("reached_token_cap"):
                            stats["discovery_token_cap"] += 1
                            # The complete structured array is still usable if its
                            # closing bracket was generated at the cap; an incomplete
                            # CSV/JSON response is not an invented inventory.
                            records[ref] = validate_discovery(decode_json(response["text"]))
                        else:
                            records[ref] = parse_discovery(response["text"])
                    except (ValueError,TypeError,KeyError) as error:
                        errors[ref] = str(error)
                        continue
                    errors.pop(ref,None)
                    break
                if index%25==0 or index==len(paths):
                    print(f"Qwen discovery: {index}/{len(paths)} views; {len(errors)} invalid; {stats['cache_hits']} cached",flush=True)
    audit = {"protocol":LANDMARK_PROTOCOL,"discovery_protocol":DISCOVERY_PROTOCOL,"model":cfg["model"],"selected_views":len(paths),
             "max_new_tokens":token_cap,"valid_views":len(records),"fallback_views":0,
             "failed_views":len(paths)-len(records),"empty_inventory_views":sum(not categories for categories in records.values()),
             "errors":errors,"categories":records,"stats":dict(stats),
             "wall_seconds":perf_counter()-started}
    write_json(output/"vlm_discovery.json",audit)
    record_details("vlm_discovery",{k:v for k,v in audit.items() if k not in {"categories","errors"}})
    if paths and not records:
        raise RuntimeError("Qwen category discovery failed for all views; refusing to publish an empty semantic map. See vlm_discovery.json.")
    return paths, records


def prompts_for_view(base, discovery):
    """Only Qwen-observed categories, including novel categories.
    The base vocabulary orders known categories deterministically, never adds
    classes. Missing or empty inventories produce zero prompts.
    """
    found = set(discovery or ())
    return list(dict.fromkeys([*(category for category in base if category in found),
                              *sorted(found - set(base))]))


def attach_discovery(response, categories):
    """Record category corroboration only; SAM supplies the distinct masks.
    Do not assign a view-level class to an unlabelled automatic proposal.
    """
    result = {**response, "detections": []}
    matched = set()
    for original in response["detections"]:
        item = {**original, "landmark_proposal": True}
        hint = item.get("proposal_hint")
        if hint:
            # Exact category equivalence is semantic evidence, not an
            # instance association; family relations are not identity.
            matching = [c for c in categories if object_category_relation(hint, c) == "exact"]
            if matching:
                item["discovery_category"] = matching[0]
                matched.update(matching)
        result["detections"].append(item)
    return result, [c for c in categories if c not in matched]


def validate_batch(value, presented, *, allow_repair=False):
    if not isinstance(value,dict) or set(value)!={"objects"} or not isinstance(value["objects"],dict):
        raise ValueError("invalid landmark audit batch")
    records, errors = {}, {}
    for eid, refs in presented.items():
        try:
            row = dict(value["objects"][eid])
            issues = row.pop("issues")
            suspects=row.pop("suspect_refs",[])
            if not isinstance(suspects,list) or any(not isinstance(r,str) or r not in refs for r in suspects):
                raise ValueError("invalid suspect observation refs")
            explicit_repair="remove_refs" in row
            edits=row.pop("remove_refs",{}) if allow_repair else {}
            if not isinstance(edits,dict) or any(r not in refs or not isinstance(reason,str) or not reason.strip()
                                                for r,reason in edits.items()):
                raise ValueError("invalid observation removal")
            if not isinstance(issues,list) or any(not isinstance(x,str) or x not in ISSUES for x in issues):
                raise ValueError("invalid landmark issues")
            records[eid] = {**validate_verdict(row,refs),"issues":sorted(set(issues)),
                            "suspect_refs":sorted(set(suspects)), **({"remove_refs":edits,"repair_decision_present":explicit_repair} if allow_repair else {})}
        except (ValueError,TypeError,KeyError) as error:
            errors[eid]=str(error)
    if set(value["objects"])-set(presented):
        errors["_unexpected_ids"]="unexpected landmark IDs ignored"
    return records,errors


def landmark_extent(row):
    """Observed robust AABB, not a collision polygon; y is vertical."""
    boxes=[]
    # World rows use a list of observations; exported entities use a metadata
    # dict named attributes and the actual observations live in detections.
    observations = row.get("attributes")
    if not isinstance(observations, list) or not observations:
        observations = row.get("detections", [])
    from ..pipeline.surface_voxels import GRAPH_FIELD, GRAPH_VOXEL_M, decode_surface, voxel_centers
    fine_cells = set().union(*(decode_surface(obs.get("values",{}).get(GRAPH_FIELD) or "")
                              for obs in observations if not obs.get("values",{}).get("possible_reflection")))
    if fine_cells:
        lo, hi = np.quantile(voxel_centers(fine_cells, GRAPH_VOXEL_M), [.05,.95], axis=0)
        return {"bounds_xyz":[lo.tolist(),hi.tolist()],"size_xyz_m":(hi-lo).tolist(),
                "footprint_xz":[lo[[0,2]].tolist(),hi[[0,2]].tolist()],
                "source":"observed_rgbd_mask_graph_surface_union","is_observed_extent":True}
    for obs in observations:
        try:
            b=np.asarray(obs["values"].get("bounds_xyz"),dtype=float)
            if b.shape==(2,3) and np.isfinite(b).all() and (b[1]>=b[0]).all():
                boxes.append(b)
        except (TypeError,ValueError,KeyError):
            continue
    if not boxes:
        return None
    lo=np.quantile([b[0] for b in boxes],.10,axis=0)
    hi=np.quantile([b[1] for b in boxes],.90,axis=0)
    return {"bounds_xyz":[lo.tolist(),hi.tolist()],"size_xyz_m":(hi-lo).tolist(),
            "footprint_xz":[lo[[0,2]].tolist(),hi[[0,2]].tolist()],
            "source":"observed_rgbd_robust_aabb","is_observed_extent":True}


def _batch_evidence(frozen,path,ids,views, *, survey=False, suspects=None, repair_dir=None, cfg=None):
    refs,images,context = {},[],{}
    for eid in ids:
        rec=frozen["evidence"][eid]
        refs[eid]=rec["views"][:views]
        layout=[]
        if rec.get("view_images"):
            for ref in refs[eid]:
                for role in ("context","outlined_crop"):
                    images.append(str(path.parent/rec["view_images"][ref]["images"][role]["path"]))
                    layout.append({"image":len(images),"ref":ref,"role":role})
        elif rec["views"]:
            refs[eid]=rec["views"]
            images.append(str(path.parent/rec["image"]))
            layout.append({"image":len(images),"refs":refs[eid],"role":"legacy_sheet"})
        row=frozen["instances"][eid]
        primary=list(refs[eid])
        if survey:
            for page in rec.get("survey_pages",[]):
                images.append(str(path.parent/page["path"]))
                layout.append({"image":len(images),"refs":page["refs"],"role":"remaining_mask_survey"})
                refs[eid]=list(dict.fromkeys([*refs[eid],*page["refs"]]))
        if suspects:
            from .targeted_object_review import panel
            for ref in suspects.get(eid,[]):
                if ref in refs[eid]:
                    continue
                if ref in rec.get("view_images",{}):
                    entry=rec["view_images"][ref]
                    for role in ("context","outlined_crop"):
                        images.append(str(path.parent/entry["images"][role]["path"]))
                        layout.append({"image":len(images),"ref":ref,"role":role})
                elif ref in rec.get("survey_views",{}):
                    entry=rec["survey_views"][ref]
                    source=Path(entry["source_path"])
                    if not source.is_file() or file_digest(source)!=entry["source_sha256"]:
                        raise ValueError("original suspect observation image changed or missing")
                    obs=row["attributes"][entry["observation_index"]]
                    from .observation_repair import observation_key
                    if observation_key(obs)!=entry["observation_key"] or obs["frame"]!=ref:
                        raise ValueError("suspect observation identity changed")
                    full,_,_,outline=panel(source,obs["values"]["polygon"],cfg["context_resolution"],
                                           cfg["crop_resolution"],dim_crop_background=True,include_undimmed_crop=True)
                    repair_dir.mkdir(parents=True,exist_ok=True)
                    for role,im in (("context",full),("outlined_crop",outline)):
                        name=repair_dir/f"{eid}-{entry['observation_index']}-{role}.jpg"
                        im.save(name,quality=95)
                        images.append(str(name));layout.append({"image":len(images),"ref":ref,"role":role})
                else:
                    continue
                refs[eid].append(ref)
        entries={**rec.get("survey_views",{}),**rec.get("view_images",{})}
        context[eid]={"position":row["position"],"extent":landmark_extent(row),"image_layout":layout,
                      "allowed_refs":refs[eid],"primary_refs":primary,
                      "observation_surface_evidence":{ref:entries.get(ref,{}).get("surface_risk",{})
                                                      for ref in refs[eid]}}
    return refs,images,context


def _hint_categories(row):
    return sorted({c["category"] for hint in sam_evidence(row) for c in hint["candidates"]} |
                  {v["discovery_category"] for o in row["attributes"] if
                   (v:=o["values"]).get("discovery_category")})


def validate_compact_batch(value, presented):
    """Validate free categories and explicit evidence provenance, fail closed."""
    from .verified_instance_labeling import PHYSICAL, NON_OBJECT, OBJECT_TYPES
    # Qwen occasionally omits only the outer JSON envelope. Accept a direct
    # mapping of requested IDs, but never relax the record/evidence validation.
    if isinstance(value,dict) and value and "objects" not in value and set(value)<=set(presented):
        value={"objects":value}
    if not isinstance(value, dict) or set(value) != {"objects"} or not isinstance(value["objects"], dict):
        raise ValueError("invalid compact landmark audit batch")
    records, errors = {}, {}
    for eid, refs in presented.items():
        try:
            row = value["objects"][eid]
            if not isinstance(row, dict) or not {"category", "object_type", "issues"} <= set(row) <= {"category", "object_type", "issues","suspect_refs"}:
                raise ValueError("invalid compact landmark record")
            suspects=row.get("suspect_refs",[])
            if not isinstance(suspects,list) or any(not isinstance(r,str) or r not in refs for r in suspects):
                raise ValueError("invalid suspect observation refs")
            kind = row["object_type"]
            if not isinstance(kind, str) or kind not in OBJECT_TYPES:
                raise ValueError("invalid object type")
            issues = row["issues"]
            if not isinstance(issues, list) or any(not isinstance(i, str) or i not in ISSUES for i in issues):
                raise ValueError("invalid landmark issues")
            category = _category(row["category"])
            if kind in PHYSICAL:
                if category is None:
                    raise ValueError("physical object needs a specific category")
                status = "confirmed"
            else:
                if row["category"] is not None:
                    raise ValueError("nonphysical or unclear object must have null category")
                status = "rejected" if kind in NON_OBJECT else "uncertain"
                if kind == "mixed":
                    issues = [*issues, "mixed_instances"]
                elif kind == "unclear":
                    issues = [*issues, "weak_evidence"]
            records[eid] = {"status":status, "category":category, "object_type":kind,
                "alternative_categories":[], "evidence_refs":list(refs),
                "evidence_ref_source":"provided_views", "visual_cues":{}, "issues":sorted(set(issues)), "suspect_refs":sorted(set(suspects))}
        except (ValueError, TypeError, KeyError) as error:
            errors[eid] = str(error)
    if set(value["objects"]) - set(presented):
        errors["_unexpected_ids"] = "unexpected landmark IDs ignored"
    return records, errors


def review_landmark_batches(worker, path, frozen, pending, cfg, cache, stats, output, local, errors):
    compact = cfg["landmark_local_response"] == "compact"
    prompt = COMPACT_AUDIT_PROMPT if compact else AUDIT_PROMPT
    validator = validate_compact_batch if compact else validate_batch
    batch_size = cfg["batch_size"]
    for i in range(0, len(pending), batch_size):
        batch = pending[i:i+batch_size]
        remaining = list(batch)
        # Retry only missing/invalid IDs, never regenerate valid answers.
        for attempt in range(2):
            refs, images, context = _batch_evidence(frozen, path, remaining, cfg["review_views"],survey=compact)
            cap = min(cfg["landmark_audit_max_new_tokens"], 48 + 80*len(remaining) + 12*sum(max(0,len(r)-2) for r in refs.values())) if compact else cfg["landmark_audit_max_new_tokens"]
            request = {"images":images, "prompt":prompt+"\n"+json.dumps(context, separators=(",",":"))+
                       ("\nReturn every requested ID with valid evidence." if attempt else ""),
                       "enable_thinking":False, "max_new_tokens":cap}
            try:
                response = cached_call(worker, request, cache, stats)
                valid, bad = validator(decode_json(response["text"]), refs)
                if compact:
                    for eid,v in valid.items():
                        v["evidence_refs"]=[ref for ref in context[eid]["primary_refs"] if ref not in v.get("suspect_refs",[])]
                local.update(valid)
                errors.update(bad)
                for eid in valid:
                    errors.pop(eid, None)
            except (ValueError, TypeError, KeyError) as error:
                for eid in remaining:
                    errors[eid] = str(error)
            remaining = [eid for eid in batch if eid not in local]
            if not remaining:
                break
        done = min(i+batch_size, len(pending))
        if i == 0 or done == len(pending) or done//cfg["checkpoint_every"] != i//cfg["checkpoint_every"]:
            write_json(output/"landmark_review_progress.json", {"reviewed":list(local), "errors":errors})
            print(f"Qwen landmark review: {done}/{len(pending)} instances; {len(errors)} invalid; {stats['cache_hits']} cached", flush=True)


def gpt_review_reasons(row, verdict, cfg):
    hints=_hint_categories(row)
    if row.get("experimental_geometry_pending"):
        return ["geometry_pending"]
    if verdict and verdict["status"]=="rejected" and not hints and not verdict["issues"]:
        return []
    if verdict is None:
        return ["missing_or_invalid_qwen_verdict"]
    reasons=[]
    if verdict["status"]!="confirmed":
        reasons.append("qwen_uncertain_or_rejected")
    if verdict.get("suspect_refs"):
        reasons.append("qwen_suspect_observation")
    if verdict["issues"]:
        reasons.extend("qwen_issue:"+issue for issue in verdict["issues"])
    if verdict["status"]!="confirmed" or verdict["issues"]:
        return reasons
    if len(verdict["evidence_refs"])<2:
        reasons.append("single_view")
    if any(not object_category_relation(verdict["category"],h) for h in hints):
        reasons.append("discovery_label_conflict")
    if any(o["values"].get("possible_reflection_hint") for o in row["attributes"]):
        reasons.append("reflection_hint")
    if cfg["require_gpt_core_review"] and verdict["category"] in CORE_OBJECTS:
        reasons.append("mandatory_core_review")
    return reasons


def needs_gpt(row, verdict, cfg):
    return bool(gpt_review_reasons(row,verdict,cfg))


def annotate_landmarks(path,output,config,*,worker_factory=ModelWorker,teacher_factory=None):
    from ..v2.teacher_mapping import MappingTeacher
    path,output=Path(path).resolve(),Path(output)
    output.mkdir(parents=True,exist_ok=True)
    cache=output/"landmark-audit-cache";cache.mkdir(exist_ok=True)
    frozen,cfg=load_frozen(path),settings(config)
    rows=frozen["instances"]
    ids=sorted(rows,key=lambda eid:(tuple(int(x//3) for x in rows[eid]["position"]),eid))
    pending=[eid for eid in ids if frozen["evidence"][eid]["views"]]
    local,external,errors={}, {}, {}
    repairs={}
    stats=Counter()
    started=perf_counter()
    audit={"protocol":PROTOCOL,"annotation_protocol":LANDMARK_PROTOCOL,
           "settings_sha256":annotation_settings_sha256(config),"input_sha256":file_digest(path),
           "model":cfg["model"],"review_model":cfg["review_model"] or cfg["model"],
           "local_response":cfg["landmark_local_response"],
           "gpt_model_requested":cfg["landmark_gpt_model"],"local_verdicts":local,"gpt_verdicts":external,"errors":errors,
           "missing_images":sorted(set(ids)-set(pending))}
    if pending:
        with worker_factory(cfg["model_python"],"instance-label",Path(cfg["model_root"])/audit["review_model"],
                            output/"landmark-review-model.log",timeout=cfg["timeout_s"]) as worker:
            audit["model_meta"]=worker.meta
            audit["review_model_meta"]=worker.meta
            review_landmark_batches(worker, path, frozen, pending, cfg, cache, stats, output, local, errors)
    reasons={eid:gpt_review_reasons(rows[eid],local.get(eid),cfg) for eid in pending}
    # Independently route dominant unsupported surfaces for review even if Qwen missed them.
    for eid in pending:
        risk={**frozen["evidence"][eid].get("survey_views",{}),**frozen["evidence"][eid].get("view_images",{})}
        if len(rows[eid]["attributes"])>1 and any(
            r.get("surface_risk",{}).get("unique_fraction",0)>.5 for r in risk.values()):
            reasons[eid].append("dominant_unsupported_surface")
    queue=[eid for eid in pending if reasons[eid]]
    audit["gpt_required_reasons"]={eid:reasons[eid] for eid in queue}
    audit["gpt_required_reason_counts"]=dict(Counter(reason for eid in queue for reason in reasons[eid]))
    audit["gpt_required_ids"]=queue
    audit["gpt_required_count"]=len(queue)
    audit["gpt_status"]="disabled" if not cfg["landmark_gpt_review"] else "not_needed"
    if queue and cfg["landmark_gpt_review"]:
        dest=output/"gpt_landmark_review";dest.mkdir(exist_ok=True)
        factory=teacher_factory or MappingTeacher
        # No fixed global quota can silently drop required reviews. Allow one
        # request per batch plus one retry for malformed/missing verdicts.
        teacher_cfg={**config.get("review",{}),"model":cfg["landmark_gpt_model"],
                     "max_calls_total":2*ceil(len(queue)/cfg["batch_size"]),
                     "max_output_tokens":cfg["landmark_audit_max_new_tokens"],"timeout_s":180,
                     "retries":0,"image_detail":"high"}
        try:
            teacher=factory("gpt",teacher_cfg,dest)
            audit["gpt_model_actual"]=getattr(teacher,"model",cfg["landmark_gpt_model"])
            audit["gpt_status"]="completed"
            for i in range(0,len(queue),cfg["batch_size"]):
                batch=queue[i:i+cfg["batch_size"]]
                try:
                    refs,images,context=_batch_evidence(frozen,path,batch,cfg["arbitration_views"],
                        suspects={eid:local.get(eid,{}).get("suspect_refs",[]) for eid in batch},
                        repair_dir=dest/"suspect-evidence",cfg=cfg)
                except (OSError,ValueError,KeyError) as error:
                    audit.setdefault("gpt_errors",[]).append(str(error))
                    continue
                for eid in batch:
                    context[eid]["qwen_suspect_refs"]=local.get(eid,{}).get("suspect_refs",[])
                    context[eid]["review_reasons"]=reasons[eid]
                for attempt in range(2):
                    try:
                        payload={"phase":"landmark_final_review","entities":context,"attempt":attempt}
                        value=teacher.json_request(GPT_REPAIR_PROMPT,payload,images)
                        valid,bad=validate_batch(value,refs,allow_repair=True)
                        from .observation_repair import repair_plan
                        for eid in list(valid):
                            if eid in external:
                                valid.pop(eid)
                                continue
                            try:
                                # Never silently clear a flagged observation with an old label-only reply.
                                if (local.get(eid,{}).get("suspect_refs") or "dominant_unsupported_surface" in reasons[eid]) and not valid[eid].get("repair_decision_present"):
                                    raise ValueError("missing explicit GPT observation repair decision")
                                plan=repair_plan(rows[eid],frozen["evidence"][eid],valid[eid],refs[eid])
                                if plan: repairs[eid]=plan
                                else: repairs.pop(eid,None)
                            except ValueError as error:
                                bad[eid]=str(error);valid.pop(eid)
                        external.update(valid)
                        for eid in valid:
                            audit.get("gpt_validation_errors",{}).pop(eid,None)
                        if bad:
                            audit.setdefault("gpt_validation_errors",{}).update(bad)
                            teacher.reject_review(GPT_REPAIR_PROMPT,payload,images)
                        else:
                            teacher.accept_review(GPT_REPAIR_PROMPT,payload,images,value)
                        if all(eid in external for eid in batch): break
                    except (TeacherError,OSError,ValueError,TypeError,KeyError) as error:
                        audit.setdefault("gpt_errors",[]).append(str(error))
            audit["gpt_calls"]=teacher.calls
            audit["gpt_cache_hits"]=teacher.cache_hits
            if set(queue)-set(external): audit["gpt_status"]="partial"
        except TeacherError as error:
            audit["gpt_status"]="unavailable";audit["gpt_errors"]=[str(error)]
    result={}
    for eid in ids:
        verdict=external.get(eid) or local.get(eid)
        if verdict is None:
            continue
        v=dict(verdict)
        v["candidate_categories"]=sorted(set(_hint_categories(rows[eid])) |
                     set(v["alternative_categories"]) | ({v["category"]} if v["category"] else set()))
        v["review_stage"]="gpt" if eid in external else "qwen"
        v["requires_external_review"]=eid in queue and eid not in external
        # Geometry doubts are not resolvable by a text-only label correction.
        # Preserve the original measured instance for replay; do not activate it.
        if (rows[eid].get("experimental_geometry_pending") or set(v["issues"]) & (GEOMETRY_ISSUES | {"weak_evidence"})
                or v.get("suspect_refs")):
            v.update(status="uncertain",category=None,requires_external_review=True)
        result[eid]=v
    audit["observation_repairs"]=repairs
    audit["repaired_instance_count"]=len(repairs)
    audit["removed_observation_count"]=sum(len(v["removed"]) for v in repairs.values())
    write_json(output/"observation_repairs.json",repairs)
    audit["gpt_reviewed_count"]=len(external)
    audit["local_reviewed_count"]=len(local)
    audit["total_instances"]=len(ids)
    audit.update(objects=result,counts=dict(Counter(v["status"] for v in result.values())),
                 unresolved=sorted(eid for eid in ids if result.get(eid,{}).get("status")!="confirmed" or
                                   result.get(eid,{}).get("requires_external_review")),
                 seconds=perf_counter()-started,**{k:stats[k] for k in ("calls","cache_hits","input_tokens","output_tokens")})
    write_json(output/"annotation_audit.json",audit)
    write_json(output/"pending_landmarks.json",{"protocol":LANDMARK_PROTOCOL,
        "instances":{eid:rows[eid] for eid in audit["unresolved"]},
        "verdicts":{eid:result.get(eid) for eid in audit["unresolved"]}})
    record_details("landmark_audit",{k:audit[k] for k in ("counts","gpt_status","calls","cache_hits","input_tokens","output_tokens","seconds")})
    return audit

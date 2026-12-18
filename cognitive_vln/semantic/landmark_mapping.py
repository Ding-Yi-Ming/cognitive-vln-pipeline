"""Fixed-vocabulary RGB-D landmark mapping; SAM masks are temporary localization evidence.

The only metric authority is the acquired RGB-D geometry. Local and external
VLMs can propose labels and flag identity/extent problems, never fabricate XYZ.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from math import ceil
from pathlib import Path
from time import perf_counter
import json
import re

import numpy as np

from ..io import digest, file_digest, read_json, write_json
from ..performance import record_details
from ..worker import ModelWorker
from ..mapping.object_vocabulary import object_category_relation, DETAIL_OBJECTS
from ..mapping.landmark_tiers import CORE_OBJECTS, is_core_review_category, mandatory_gpt_category
from ..pipeline.teacher import TeacherError
from ..pipeline.point_landmarks import point_only
from .local_category_agreement import (REVIEW_CLASSES, REVIEW_VOCABULARY_PROMPT,
    category_agreement, category_check, review_category, same_carrier_names)
from .semantic_keyframes import SemanticKeyframes, pose_signature, rgb_profile
from .navigation_attachment_policy import (ATTRIBUTE_ONLY_PROMPTS, CARRIER_ATTRIBUTE_PARENTS,
    CARRIER_ATTRIBUTE_PROMPT, attach_visual_attributes)
from .verified_instance_labeling import _category, validate_verdict, sam_evidence
from .instance_labeler import settings, load_frozen, annotation_settings_sha256, PROTOCOL

LANDMARK_PROTOCOL = "vlm_discovery_metric_landmarks_v1"
DISCOVERY_PROTOCOL = "vlm_category_inventory_v9_precision_first_core_sam"
DISCOVERY_HARD_TOKEN_CAP = 256
FIXED_DETECTION_PROTOCOL = "sam31_fixed_landmark_v4_carrier_attributes"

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
from room type or hidden objects."""
DISCOVERY_PROMPT = """List only reliably identifiable physical object types in this image.
Precision is more important than recall: prefer missing an item to naming a wrong one.
Use an open vocabulary and list each distinct type only once.
""" + PHYSICAL_OBJECT_RULES + """
Reject visual evidence corrupted by reconstruction/rendering artifacts: warped or
stretched shapes, smeared textures, torn geometry, holes or severe blur. If these
prevent reliable identification of an item, omit it; do not interpret a distorted
part of one object as a different object. For example, an ambiguous distorted
bedside-table base is not sufficient evidence for a trash can. If no item in the
image has reliable visual evidence, return []. Judge each item independently:
a corrupted region must not veto clear objects elsewhere in the same image.
Do not reject a photo solely because it is close, distant, occluded or mostly
background. Ignore bare surfaces and texture-only regions (including padded walls
and close-up upholstery). Keep partial objects with recognizable shape or
distinctive structure, e.g. a sofa's seat/back/arm contour. Check small wall
fixtures: a recognizable switch, outlet or TV on an otherwise empty wall still
counts. Output a category only when the visible evidence clearly identifies it.
A clear ordinary object category is sufficient even if its subtype is uncertain:
use "table" if a table is clear but its subtype is not. If the object category
itself is unclear, omit the item entirely; do not guess or use generic placeholders
such as "furniture" or "object". Do not impose minimum size or distance.
Return only a compact JSON array of short English category names, e.g.
["bed","chair","television"]. Start with [ and end with ]. No Markdown fences.
No boxes, coordinates, counts, instance IDs,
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
geometry. Cyan dots indicate depth-consistent projected surface points, not
SAM outlines. Use for whole-object identity only; never cite/remove those refs.
Check for radically wrong categories, reflections, parts, mixed distinct
objects, implausible extent and duplicate IDs. Look at neighboring candidates too.
For localization_mode=semantic_point_only_v1, the position is only an approximate
foreground point or null, and there is intentionally no 3D extent. Judge the
marked physical object's existence and category using the RGB evidence.
Do not flag wrong_extent just because its geometry is absent; do not infer
a surface, precise position, or another object from transmitted background.
Do not confuse a transparent material hint with a confirmed material label.
Name the real physical object from the evidence; do not infer a prior verdict.
If the supplied views are too blurred, distant, occluded, or indistinct to
reliably recognize a separate physical object, return status="rejected" and
category=null. Set issues=[] and describe the observed limitation in visual_cues.
Reserve uncertain for a recognizable object whose mask extent or physical
identity across views remains unresolved. Reject clear components, structures
and reflections as well. Use short ordinary English nouns.
""" + PHYSICAL_OBJECT_RULES + """ Use a broader ordinary noun if fine type is
uncertain but the physical object is clear.""" + "\n" + MARKED_TARGET_RULES + """
Return JSON only, one record per requested ID:
{"objects":{"ID":{"status":"confirmed|uncertain|rejected","category":null,
"object_type":"independent_object|partial_object|component|structure|reflection|mixed|unclear",
"alternative_categories":[],"evidence_refs":["frame:view"],
"visual_cues":{"frame:view":"short visible evidence"},"issues":[]}}}.
Confirmed requires a category; other statuses require null. Each cited ref must
belong to that ID. Issues may be any of wrong_label, mixed_instances, duplicate,
wrong_position, wrong_extent, possible_missing. Use issues for
suspected problems; never perform a merge/split or modify geometry yourself.
A suspected missing landmark must not be returned as an invented ID.
identity_conflicts contains read-only reference candidates with indexed images.
Compare physical identities; do not cite or modify reference-only views.
Use the reference images to distinguish neighboring objects from different
outlines of the same physical object. Name the real marked object accurately
even if another candidate may represent it; if that identity is clear, do
not flag duplicate solely because the other outline overlaps. The measured
geometry stage handles confirmed duplicate IDs. Never confuse a separate
loose object with the furniture supporting it.""" + "\n" + CARRIER_ATTRIBUTE_PROMPT

VALIDATION_PROTOCOL = "independent_category_visual_validation_v3"
VALIDATION_REASON_MAX_CHARS = 96
VALIDATION_INPUT_PROTOCOL = "compact_local_visual_v6_risk_projected_context"
GPT_ROUTING_PROTOCOL = "targeted_landmark_review_v13_no_single_view_gate_visual_decision"
VALIDATION_PROMPT = """Review each ID's red-marked physical object independently; detector labels are hidden.
Name one allowed category, or null if unclear, out of vocabulary, background,
reflection or integral part. Keep recognizable partial objects and loose items.
A painted/displayed/reflected object is not a separate physical object.
Ignore minor mask errors; flag substantial contamination or multiple objects.
view_pairs = [view_ref, context image, outlined crop]; survey_pages and
legacy_sheets = [image, view_refs]. Inspect all supplied outlines.
projected_contexts = [view_ref, image, coverage]; cyan projection is identity
context only, not a mask. Image indices start at 1.
mask_correct and instance_consistent: true if supported, false if clearly
wrong, null if unclear. Give exact suspect_refs only for problematic outlines.
Do not infer from room type; point-only landmarks need no 3D extent.
Return compact JSON keyed by every ID:
{"ID":{"reason":"short visible evidence","category":"sofa","mask_correct":true,"instance_consistent":true,"suspect_refs":[]}}
Reason must be nonempty, at most 96 characters. No prose outside JSON.
""" + "\n" + REVIEW_VOCABULARY_PROMPT


GPT_REPAIR_PROMPT = AUDIT_PROMPT + """
Additional authority: You may correct a measured instance by removing specific
bad SAM observations while keeping the object. Inspect EACH outlined view
independently, including the additional observations and surface outliers.
A padded wall is not a sofa back; a real sofa can coexist with a wrong mask.
A fixed striped wall panel is not a hanging curtain. Door glazing and reflected
images are not mirrors. An attached TV pedestal/legs are a component of the TV;
an independent TV stand is a distinct object, not necessarily a cabinet.
Check the actual highlighted surface rather than a nearby visible landmark.
If a particular displayed outline includes unrelated structures, reflections
or another object, but other views establish the target, return a confirmed
verdict with the accurate category and remove_refs mapping exact displayed
mask refs to short visible reasons. Cite only surviving supporting views in
evidence_refs. Use issues for problems that still remain AFTER the correction.
Example: "remove_refs":{"f00001:right":"outline includes padded wall"}.
Return remove_refs={} when no correction is necessary. Do not invent
coordinates, polygons, unshown refs or identities. If the surviving views do
not reliably identify an object, return status="rejected", category=null,
issues=[], suspect_refs=[] and remove_refs={}. Explain the limitation in
visual_cues. Minor clipping or a legitimate unseen surface is not sufficient
reason to remove a mask.
"""

MIXED_RECOVERY_PROMPT = """Judge each reconstructed indoor navigation landmark
independently. The geometry is a subset of actually measured RGB-D cells.
Every cyan dot in the retained_surface_context and retained_surface_crop images
is a surviving cell projected into its ORIGINAL acquired RGB frame, depth
checked and inside its original SAM mask. These dots are not a filled mask.
The orthographic image shows surviving measured 3D cells only, not a photograph.
The supplied measured XYZ and extent must fit the highlighted real physical
object. projected_surface_coverage is the fraction of surviving cells shown
by all supplied depth-checked projections together; do not assume unshown
geometry is verified. Confirm only if the projected cells across independent views identify
ONE physical landmark, not a neighboring object, reflection or mixed parts.
If the supplied views do not reliably identify a physical object, return
status="rejected", category=null and issues=[]. Describe the observed
limitation in visual_cues. Use uncertain for a recognizable object whose
retained geometry or identity across views remains unresolved. Do not guess
from room type, majority labels or object frequency. For confirmation, cite
at least two distinct supporting acquired view_refs from allowed_refs. Never
cite the plot.
Do not request further edits. Return remove_refs={} and suspect_refs=[].
""" + PHYSICAL_OBJECT_RULES + """
Return JSON only, one record per requested ID:
{"objects":{"ID":{"status":"confirmed|uncertain|rejected","category":null,
"object_type":"independent_object|partial_object|component|structure|reflection|mixed|unclear",
"alternative_categories":[],"evidence_refs":["frame:view"],"visual_cues":{"frame:view":"visible evidence"},
"issues":[],"remove_refs":{},"suspect_refs":[]}}}.
Confirmed requires an accurate ordinary noun and a physical object_type.
All other statuses require null category. Issues may be any of wrong_label,
mixed_instances, duplicate, wrong_position, wrong_extent, possible_missing.
Do not invent geometry or identities.
""" + "\n" + CARRIER_ATTRIBUTE_PROMPT

ISSUES = {"wrong_label", "mixed_instances", "duplicate", "wrong_position",
          "wrong_extent", "weak_evidence", "possible_missing"}
GEOMETRY_ISSUES = {"mixed_instances", "duplicate", "wrong_position", "wrong_extent"}


def enabled(config):
    return (settings(config)["strategy"] == "landmark" and
            config["mapping"].get("sam31_mode", "text") == "hybrid")


def _unique_json_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key: " + key)
        result[key] = value
    return result


def decode_json(text):
    """Decode one complete payload, tolerating only unambiguous formatting noise.

    Never invent missing JSON, turn prose into a verdict, accept duplicate
    IDs, or choose between competing responses.
    """
    text = text.strip().lstrip("\ufeff").strip()
    # A single explicit JSON fence may be surrounded by harmless whitespace.
    fenced = re.fullmatch(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    decoder = json.JSONDecoder(object_pairs_hook=_unique_json_keys)
    value, end = decoder.raw_decode(text)
    tail = text[end:].strip()
    # Some models emit one surplus closing brace after a complete object.
    # Unlike repairing truncated JSON this does not modify any field.
    if tail and not (isinstance(value, dict) and tail == "}"):
        raise ValueError("unexpected data after complete JSON payload")
    return value


def normalize_id_map(value, wrapper, expected):
    """Accept the canonical direct map and the legacy wrapped response.

    Unknown rows are never assigned to an instance. Keep them for the caller
    to report, and do not accept mixed wrapper/direct forms.
    """
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object keyed by IDs")
    if wrapper in value:
        if set(value) != {wrapper} or not isinstance(value[wrapper], dict):
            raise ValueError("invalid " + wrapper + " response wrapper")
        return value[wrapper]
    if value and not set(value).intersection(expected):
        raise ValueError("response contains no requested IDs")
    return value


def validation_image_refs(context):
    """Map only the ID's actually presented image numbers to view refs."""
    result = {}
    for eid, entry in context.items():
        mapping = {}
        for ref, *numbers in entry.get("view_pairs", []):
            for number in numbers:
                mapping.setdefault(number, set()).add(ref)
        for field in ("survey_pages", "legacy_sheets"):
            for number, refs in entry.get(field, []):
                mapping.setdefault(number, set()).update(refs)
        result[eid] = mapping
    return result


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


def _cached_response(worker, request, cache, stats):
    key = digest({"protocol":LANDMARK_PROTOCOL,"model":worker.meta,"request":{k:v for k,v in request.items() if k!="images"},
                  "image_digests":[file_digest(p) for p in request["images"]]})
    path = cache / f"{key}.json"
    try:
        value = read_json(path)
        if value["key"] == key and digest(value["response"]) == value["sha256"]:
            stats["cache_hits"] += 1
            return key, value["response"]
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return key, None


def _record_response(key, response, cache, stats):
    path = cache / f"{key}.json"
    for field in ("input_tokens","output_tokens","seconds","preprocess_seconds","generation_seconds","grammar_prepare_seconds"):
        stats[field] += response.get(field,0)
    if response.get("structured_decoding") == "xgrammar_json_schema":
        stats["structured_decoding_calls"] += 1
    stats["calls"] += 1
    write_json(path,{"key":key,"sha256":digest(response),"response":response})
    return response


def cached_call(worker, request, cache, stats):
    key, hit = _cached_response(worker, request, cache, stats)
    if hit is not None:
        return hit
    return _record_response(key, worker.call(request), cache, stats)


def cached_review_batch(worker, requests, cache, stats):
    answers, misses = {}, {}
    for eid, request in requests.items():
        key, hit = _cached_response(worker, request, cache, stats)
        if hit is None:
            misses[eid] = key
        else:
            answers[eid] = hit
    if misses:
        batch = [requests[eid] for eid in misses]
        if len(batch) == 1:
            results = [worker.call(batch[0])]
        else:
            results = worker.call({"independent_reviews": batch})["responses"]
        if not isinstance(results, list) or len(results) != len(batch):
            raise ValueError("worker response count differs from review batch")
        stats["review_gpu_batches"] += 1
        stats["review_gpu_batch_max"] = max(stats["review_gpu_batch_max"], len(batch))
        for (eid,key), response in zip(misses.items(), results):
            answers[eid] = _record_response(key, response, cache, stats)
    return answers


def fixed_landmark_prompts(*, include_attribute_only=False):
    """Separate the geometry prompt list from the unchanged language vocabulary.

    The opt-in full list exists for controlled diagnostic replay only.
    Material aliases are derived from the SAME base, so excluded carrier
    details cannot re-enter through e.g. glass picture frame.
    """
    from ..pipeline.material_risk import active_material_prompts
    if ATTRIBUTE_ONLY_PROMPTS & set(CORE_OBJECTS):
        raise ValueError("cannot defer a core navigation landmark")
    base=[c for c in (*CORE_OBJECTS,*DETAIL_OBJECTS)
          if include_attribute_only or c not in ATTRIBUTE_ONLY_PROMPTS]
    return list(dict.fromkeys([*base,*active_material_prompts(base)]))


def required_core_prompts():
    """Core45 base categories plus their established material-safety aliases."""
    from ..pipeline.material_risk import active_material_prompts
    return list(dict.fromkeys([*CORE_OBJECTS,*active_material_prompts(CORE_OBJECTS)]))


def configure_fixed_landmark_mapping(mapping):
    """Effective landmark detection never depends on a stale tier/override."""
    mapping.pop("detector_classes", None)
    mapping["detector_vocabulary_tier"] = "full"
    mapping["detector_expand_observed_cues"] = False


def mark_fixed_proposals(response):
    """SAM supplies hypotheses and geometry, not independent Qwen evidence."""
    from ..pipeline.material_risk import risk_proposal
    base=[*CORE_OBJECTS,*DETAIL_OBJECTS]
    return {**response,"detections":[risk_proposal({**item,"landmark_proposal":True},base)
                                     for item in response["detections"]]}


def _prepare_detection_images(config, frames, images, capture, *, dense, depth_loader, forced_refs=(), require_rgbd=False):
    """Preserve acquired-keyframe selection and release the renderer before SAM."""
    from ..io import relpath
    from ..mapping.original_photos import semantic_views, is_original
    from .coverage_acquisition import acquisition_decision
    keyframes = None if dense else SemanticKeyframes.from_mapping(config["mapping"])
    seen, paths = set(), {}
    for frame in frames.values():
        priority = frame.get("event") in {"decision","decision_after_survey","task_end","post_task_end"}
        for view, record in frame["views"].items():
            ref=f"{frame['id']}:{view}"
            forced=ref in forced_refs
            if record.get("rgb_role")=="geometry_only":continue
            if require_rgbd and (not record.get("rgb") or not record.get("depth")):continue
            # Render-primary mapping keeps the selected rendered evidence.
            # Native photos supplement it; they never replace its geometry.
            if not dense and not forced and record.get("semantic_replaced_by") and not config["mapping"].get("render_primary_instances",False):continue
            camera = record["camera"]
            original=is_original(record)
            sig = ("original",record["photo_id"]) if original else pose_signature(camera) if dense else None
            if frame.get("geometry_reused_from") or (dense and sig in seen and not forced):
                continue
            plan=acquisition_decision(frame,view,dense)
            if not forced and plan is not None and not plan["selected"]:
                continue
            if not forced and plan is None and not original and keyframes is not None and not keyframes.keep(camera,
                    depth_loader(relpath(capture,record["depth"])),
                    rgb_profile(relpath(capture,record["rgb"])),priority):
                continue
            paths[ref] = str(images.archived_fallback(frame,view,record) if forced else images.path(frame, view, record))
            if dense:
                seen.add(sig)
    images.__exit__(None,None,None)
    return paths


def full_offline_prompts():
    """All 240 fixed base classes, plus established material aliases."""
    base=(*CORE_OBJECTS,*DETAIL_OBJECTS)
    if len(base)!=240 or len(set(base))!=240:raise ValueError("invalid 240-class vocabulary")
    return fixed_landmark_prompts(include_attribute_only=True)


def prepare_fixed_detection(config, frames, images, capture, output, *, dense, depth_loader, forced_refs=(), require_rgbd=False):
    """Select SAM inputs only; never run a VLM before fixed-vocabulary SAM.

    Normal mapping honors acquired H3 decisions, including negative ones.
    Online raw evidence is preserved; dense is an explicit pose ablation.
    There is deliberately no all-valid RGB-D bypass.
    """
    paths = _prepare_detection_images(config, frames, images, capture, dense=dense, depth_loader=depth_loader,
                                      forced_refs=forced_refs,require_rgbd=require_rgbd)
    audit = {"protocol": LANDMARK_PROTOCOL, "detection_protocol": FIXED_DETECTION_PROTOCOL,
             "status": "disabled", "reason": "dense_pose" if dense else "selected_acquired_photos",
             "selected_views": len(paths), "prompt_classes": full_offline_prompts(),"online_evidence_overrides":sorted(forced_refs),
             "attribute_only_prompts": sorted(ATTRIBUTE_ONLY_PROMPTS),
             "qwen_discovery_calls": 0}
    write_json(output/"vlm_discovery.json", audit)
    record_details("vlm_discovery", audit)
    return paths


def prepare_discovery(config, frames, images, capture, output, *, dense, depth_loader,
                      worker_factory=ModelWorker):
    """Historical discovery-only experiment; not used by the production mapper."""
    cfg = settings(config)
    paths = _prepare_detection_images(config, frames, images, capture, dense=dense, depth_loader=depth_loader)
    cache = output.parent/"vlm-discovery-cache"
    cache.mkdir(parents=True,exist_ok=True)
    stats, records, errors = Counter(), {}, {}
    model_meta = None
    started = perf_counter()
    # Old configs used 4096 tokens for bounding boxes. Do not let a stale
    # config resurrect that cost for the new category-only protocol.
    token_cap = min(cfg["discovery_max_new_tokens"], DISCOVERY_HARD_TOKEN_CAP)
    if paths:
        with worker_factory(cfg["model_python"],"instance-label",Path(cfg["model_root"])/cfg["model"],
                            output/"discovery-model.log",timeout=cfg["timeout_s"]) as worker:
            model_meta = worker.meta
            for index,(ref,path) in enumerate(paths.items(),1):
                truncated = False
                for attempt in range(2):
                    retry_cap = min(DISCOVERY_HARD_TOKEN_CAP, 2*token_cap) if attempt and truncated else token_cap
                    request = {"images":[path],"prompt":DISCOVERY_PROMPT+("\nOne line of JSON only. No Markdown fences, adjectives, duplicate synonyms or commentary." if attempt else ""),
                               "max_new_tokens":retry_cap,"enable_thinking":False}
                    if retry_cap > token_cap:
                        stats["discovery_expanded_retries"] += 1
                    try:
                        response = cached_call(worker,request,cache,stats)
                        truncated = bool(response.get("reached_token_cap"))
                        if truncated:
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
             "max_new_tokens":token_cap,"valid_views":len(records),
             "fallback_views":len(paths)-len(records) if records else 0,
             "core_prompt_classes":list(CORE_OBJECTS),
             "core_prompts_independent_of_qwen":True,
             "failed_views":len(paths)-len(records),"empty_inventory_views":sum(not categories for categories in records.values()),
             "errors":errors,"categories":records,"stats":dict(stats),"model_meta":model_meta,
             "wall_seconds":perf_counter()-started}
    write_json(output/"vlm_discovery.json",audit)
    record_details("vlm_discovery",{k:v for k,v in audit.items() if k not in {"categories","errors"}})
    if paths and not records:
        raise RuntimeError("Qwen category discovery failed for all views; refusing to publish an empty semantic map. See vlm_discovery.json.")
    return paths, records


def prompts_for_view(base, discovery):
    """Always test the fixed core shortlist; add only Qwen-discovered extras.

    Prompts are hypotheses, not positive observations. Even an empty/failed
    inventory cannot veto a core test. The base only orders discovered extras.
    """
    found = set(discovery or ())
    return list(dict.fromkeys([*CORE_OBJECTS,
                              *(category for category in base if category in found),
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
    value = {"objects": normalize_id_map(value, "objects", presented)}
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
            # Only the GPT repair contract asks for an explicit rejection of
            # indistinct pixels. Keep the older three-pass validator strict.
            clean_rejection = allow_repair and explicit_repair and not (issues or suspects or edits)
            verdict = validate_verdict(row, refs, allow_unclear_rejection=clean_rejection)
            records[eid] = {**verdict,"issues":sorted(set(issues)),
                            "suspect_refs":sorted(set(suspects)), **({"remove_refs":edits,"repair_decision_present":explicit_repair} if allow_repair else {})}
        except (ValueError,TypeError,KeyError) as error:
            errors[eid]=str(error)
    if set(value["objects"])-set(presented):
        errors["_unexpected_ids"]="unexpected landmark IDs ignored"
    return records,errors


def landmark_extent(row):
    """Observed robust AABB, not a collision polygon; y is vertical."""
    if point_only(row):
        return None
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


def local_projection_required(row):
    """Keep identity-only projection for measured ambiguity and material risk."""
    return (point_only(row) or bool(row.get("experimental_geometry_pending"))
            or bool(row.get("fusion_geometry_review_required"))
            or any(o.get("values",{}).get(k) for o in row.get("attributes",[])
                   for k in ("possible_reflection", "possible_reflection_hint", "material_prompt")))


def _batch_evidence(frozen,path,ids,views, *, survey=False, suspects=None, repair_dir=None, cfg=None, preferred_refs=None, include_projected_context=True):
    refs,images,context = {},[],{}
    for eid in ids:
        rec=frozen["evidence"][eid]
        ordered=list(dict.fromkeys([*(preferred_refs or {}).get(eid,[]),*rec["views"]]))
        refs[eid]=[ref for ref in ordered if ref in rec["views"]][:views]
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
        if include_projected_context is True or (include_projected_context == "risk" and local_projection_required(row)):
            for projected in rec.get("projected_contexts",[]):
                images.append(str(path.parent/projected["path"]))
                layout.append({"image":len(images),"ref":projected["ref"],"role":"reprojected_context",
                               "coverage":round(projected["coverage"],3)})
        entries={**rec.get("survey_views",{}),**rec.get("view_images",{})}
        context[eid]={"position":row["position"],"extent":landmark_extent(row),"image_layout":layout,
                      **({"localization_mode":row["localization_mode"]} if point_only(row) else {}),
                      "allowed_refs":refs[eid],"primary_refs":primary,
                      "observation_surface_evidence":{ref:entries.get(ref,{}).get("surface_risk",{})
                                                      for ref in refs[eid]}}
    return refs,images,context


def _hint_categories(row):
    return sorted({c["category"] for hint in sam_evidence(row) for c in hint["candidates"]} |
                  {v["discovery_category"] for o in row["attributes"] if
                   (v:=o["values"]).get("discovery_category")})


def proposed_label_evidence(row, refs=None):
    """Choose from non-redundant measured surface evidence; retain raw votes for routing."""
    by_ref = {}
    cameras = {}
    for obs in row.get("attributes", []):
        ref, v = obs["frame"], obs["values"]
        if refs is not None and ref not in refs:
            continue
        labels = by_ref.setdefault(ref, set())
        label = _category(v.get("discovery_category")) or _category(v.get("proposal_hint"))
        if label:
            labels.add(label)
        try:
            xyz = np.asarray(v.get("camera_xyz", []), dtype=float)
            if xyz.shape == (3,) and np.isfinite(xyz).all():
                cameras[ref] = xyz
        except (TypeError, ValueError):
            pass
    # Deterministic tie break, NOT an automatic positive verdict.
    votes = Counter(label for labels in by_ref.values() for label in labels)
    from .instance_view_selection import measured_view_weights
    weighted=measured_view_weights(row,by_ref)
    category = min(votes, key=lambda c: (-weighted.get(c,0.),-votes[c], c)) if votes else None
    supporting = [ref for ref, labels in by_ref.items() if labels and category and all(
        object_category_relation(category, label) for label in labels)]
    # Count independent acquisition positions, not multiple crops or directions
    # at the same station. A 2cm separation avoids floating-point pose jitter.
    positions = []
    for ref in sorted(supporting):
        if ref in cameras and all(np.linalg.norm(cameras[ref]-p) >= .02 for p in positions):
            positions.append(cameras[ref])
    span = max((float(np.linalg.norm(a-b)) for a in positions for b in positions), default=0.)
    return {"proposed_category":category, "votes":dict(sorted(votes.items())),
            "measured_surface_weights":dict(sorted(weighted.items())),
            "hint_agreement":len(supporting)/max(1,len(by_ref)), "supporting_refs":supporting,
            "observed_refs":len(by_ref), "independent_positions":len(positions), "camera_span_m":span}


def validation_response_schema(presented):
    """Exact IDs/refs, one independently named class or null, and two visual checks."""
    properties = {}
    for eid, refs in presented.items():
        allowed = list(dict.fromkeys(refs))
        fields = {
            "reason": {"type":"string","minLength":1,"maxLength":VALIDATION_REASON_MAX_CHARS},
            "category": {"enum":[*REVIEW_CLASSES, None]},
            **{key: {"type":["boolean","null"]} for key in
               ("mask_correct","instance_consistent")},
            "suspect_refs": {"type":"array","items":{"type":"string",**({"enum":allowed} if allowed else {})},
                             "maxItems":len(allowed)},
        }
        required = list(fields)
        fields["visual_attributes"] = {"type":"object","additionalProperties":False,
            "properties":{key:{"type":"object","additionalProperties":False,
                "required":["value","evidence_ref"],
                "properties":{"value":{"type":"string","maxLength":64},
                    "evidence_ref":{"type":"string",**({"enum":allowed} if allowed else {})}}}
                for key in CARRIER_ATTRIBUTE_PARENTS}}
        properties[eid] = {"type":"object","properties":fields,"required":required,
                           "additionalProperties":False}
    return {"type":"object","properties":properties,"required":list(properties),
            "additionalProperties":False}


def validate_visual_batch(value, presented, proposed, *, image_refs=None, require_reason=False):
    """Compare independent visual categories to SAM only after model inference.
    Old boolean category approvals cannot satisfy this new response contract.
    """
    value = {"objects": normalize_id_map(value, "objects", presented)}
    records, errors = {}, {}
    keys = {"mask_correct", "instance_consistent"}
    for eid, refs in presented.items():
        try:
            row=value["objects"][eid]
            allowed_fields=keys|{"category","suspect_refs","reason"}
            required_fields=allowed_fields if require_reason else keys|{"category"}
            if not isinstance(row,dict) or not required_fields<=set(row)<=allowed_fields|{"visual_attributes"}:
                raise ValueError("invalid independent classification fields")
            reason = row.get("reason")
            if (require_reason or "reason" in row) and (
                    not isinstance(reason,str) or not reason.strip() or
                    len(reason) > VALIDATION_REASON_MAX_CHARS or "\n" in reason or "\r" in reason):
                raise ValueError("expected one short nonempty visual reason")
            if any(row[k] is not None and type(row[k]) is not bool for k in keys):
                raise ValueError("checks must be boolean or null")
            raw_suspects=row.get("suspect_refs",[])
            if not isinstance(raw_suspects,list):
                raise ValueError("invalid suspect observation refs")
            suspects=[]
            for ref in raw_suspects:
                if isinstance(ref,str) and ref in refs:
                    suspects.append(ref)
                    continue
                # Numeric references are an observed model formatting error.
                # For a survey page, flag all its displayed refs for GPT to
                # inspect individually; this is NOT an observation removal.
                index = int(ref) if isinstance(ref,str) and re.fullmatch(r"[1-9][0-9]*",ref) and len(ref)<=9 else ref
                mapped = (image_refs or {}).get(eid,{}).get(index) if type(index) is int else None
                if not mapped or not set(mapped)<=set(refs):
                    raise ValueError("invalid suspect observation refs")
                suspects.extend(mapped)
            observed=review_category(row["category"])
            proposed_category=proposed[eid]
            agreement=category_agreement(proposed_category, observed)
            checks={**{k:row[k] for k in sorted(keys)},
                    "category_correct":category_check(proposed_category, observed)}
            issues=[]
            for key, issue in (("category_correct","wrong_label"),("mask_correct","wrong_extent"),
                               ("instance_consistent","mixed_instances")):
                if checks[key] is False: issues.append(issue)
            if any(v is None for v in checks.values()): issues.append("weak_evidence")
            if suspects and "wrong_extent" not in issues: issues.append("wrong_extent")
            passed=bool(observed) and all(v is True for v in checks.values()) and not suspects
            records[eid]={"status":"confirmed" if passed else "uncertain",
                "category":observed if passed else None, "proposed_category":proposed_category,
                "qwen_category":observed, "category_agreement":agreement,
                "validation_protocol":VALIDATION_PROTOCOL,"checks":checks,
                "object_type":"independent_object" if passed else "unclear",
                "alternative_categories":[observed] if observed and not passed else [],"evidence_refs":[r for r in refs if r not in suspects],
                "evidence_ref_source":"provided_views","visual_cues":{},"issues":sorted(set(issues)),
                "suspect_refs":sorted(set(suspects))}
            if reason is not None:
                records[eid]["reason"] = reason.strip()
            attach_visual_attributes(records[eid],row.get("visual_attributes",{}),
                                     records[eid]["evidence_refs"])
        except (ValueError,TypeError,KeyError) as error:
            errors[eid]=str(error)
    if set(value["objects"])-set(presented):
        errors["_unexpected_ids"]="unexpected landmark IDs ignored"
    return records,errors


def compact_validation_context(context, *, include_metric=True):
    """Model-facing layout only; leave metric evidence and GPT repair context intact.

    A frame ref may appear under several ID-specific masks. Preserve the explicit
    image indices for every mask, and never collapse distinct targets by frame.
    """
    compact = {}
    for eid, info in context.items():
        pairs = {}
        surveys, legacy, projected = [], [], []
        for item in info["image_layout"]:
            role = item["role"]
            if role in {"context", "outlined_crop"}:
                pairs.setdefault(item["ref"], {})[role] = item["image"]
            elif role == "remaining_mask_survey":
                surveys.append([item["image"], item["refs"]])
            elif role == "legacy_sheet":
                legacy.append([item["image"], item["refs"]])
            elif role == "reprojected_context":
                projected.append([item["ref"],item["image"],item["coverage"]])
            else:
                raise ValueError(f"unknown local visual evidence role: {role}")
        visible_refs = set(pairs) | {ref for _, page_refs in surveys + legacy for ref in page_refs}
        if visible_refs != set(info["allowed_refs"]):
            raise ValueError(f"local visual evidence refs changed for {eid}")
        row = {
            "position_m": [round(float(x), 2) for x in info["position"]] if info["position"] is not None else None,
            **({"localization_mode":info["localization_mode"]} if info.get("localization_mode") else {}),
            "view_pairs": [[ref, roles["context"], roles["outlined_crop"]] for ref, roles in pairs.items()],
        }
        # Restore only a compact observed 3D box. The full per-mask geometry
        # remains internal; never estimate a hidden or solid object volume.
        extent = info.get("extent")
        if extent is None:
            row.update(bounds_xyz_m=None,size_xyz_m=None,aabb_volume_m3=None)
        else:
            bounds = np.asarray(extent["bounds_xyz"], dtype=float)
            size = np.asarray(extent["size_xyz_m"], dtype=float)
            row.update(bounds_xyz_m=[[round(float(x),2) for x in p] for p in bounds],
                       size_xyz_m=[round(float(x),2) for x in size],
                       aabb_volume_m3=float(f"{float(np.prod(size)):.2g}"))
        if not include_metric:
            for key in ("position_m","bounds_xyz_m","size_xyz_m","aabb_volume_m3"):
                row.pop(key,None)
        if projected:
            row["projected_contexts"] = projected
        if surveys:
            row["survey_pages"] = surveys
        if legacy:
            row["legacy_sheets"] = legacy
        # The full numeric surface evidence is still available to deterministic
        # routing and GPT. A single unique surface is not by itself an outlier.
        risks = [ref for ref, surface in info["observation_surface_evidence"].items()
                 if surface.get("unique_fraction", 0) > .5] if len(info["allowed_refs"]) > 1 else []
        if risks and include_metric:
            row["risk_refs"] = risks
        compact[eid] = row
    return compact


def review_landmark_batches(worker, path, frozen, pending, cfg, cache, stats, output, local, errors, proposals):
    prompt,schema=VALIDATION_PROMPT,validation_response_schema
    from .review_ledger import active_review_ledger,review_fingerprint,reuse,remember
    review_ledger=active_review_ledger()
    batch_size=cfg.get("landmark_local_batch_size") or cfg["batch_size"]
    from .offline_review_batching import local_batches
    from .group_identity_review import deduplicate_images
    batches=local_batches(frozen,pending,cfg,batch_size)
    done=0
    for batch in batches:
        remaining=list(batch)
        truncated=False
        for attempt in range(2):
            refs,images,context=_batch_evidence(frozen,path,remaining,cfg["review_views"],survey=True,include_projected_context="risk")
            images=deduplicate_images(images,context)
            review_prompt=prompt+("\\nReturn every requested ID with valid evidence." if attempt else "")
            def key_for(eid):
                return review_fingerprint(frozen["instances"][eid],refs[eid],images,context[eid],"qwen_mask_category",review_prompt,worker.meta,{"review_views":cfg["review_views"],"proposed_category":proposals[eid]["proposed_category"],"validation_protocol":VALIDATION_PROTOCOL}) if review_ledger is not None else None
            fingerprints={eid:key_for(eid) for eid in remaining}
            for eid in list(remaining):
                cached=reuse(review_ledger,fingerprints[eid])
                if cached is not None:
                    local[eid]=cached;errors.pop(eid,None);stats["review_ledger_hits"]+=1
            remaining=[eid for eid in remaining if eid not in local]
            if not remaining:break
            refs,images,context=_batch_evidence(frozen,path,remaining,cfg["review_views"],survey=True,include_projected_context="risk")
            images=deduplicate_images(images,context)
            fingerprints={eid:key_for(eid) for eid in remaining}
            local_context=compact_validation_context(context,include_metric=False)
            # A bounded reason per ID adds a small actual output, but reserve
            # sufficient worst-case space so the JSON cannot be cut merely
            # for including a reason. The grammar limits the actual generation.
            budget=48+(80+VALIDATION_REASON_MAX_CHARS)*len(remaining)+12*sum(len(r) for r in refs.values())
            cap=min(cfg["landmark_audit_max_new_tokens"],budget*(2 if truncated else 1))
            request={"images":images,"prompt":prompt+"\n"+json.dumps(local_context,separators=(",",":"))+
                     ("\nReturn every requested ID with valid evidence." if attempt else ""),
                     "enable_thinking":False,"max_new_tokens":cap,
                     "json_schema":schema(refs)}
            stats["validation_requests_planned"] += 1
            stats["validation_images_total"] += len(images)
            stats["validation_images_max"] = max(stats["validation_images_max"], len(images))
            stats["validation_instances_max"] = max(stats["validation_instances_max"], len(remaining))
            stats["validation_observation_refs_max"] = max(stats["validation_observation_refs_max"], sum(map(len, refs.values())))
            try:
                response=cached_call(worker,request,cache,stats)
                truncated=bool(response.get("reached_token_cap"))
                if truncated:
                    stats["validation_token_cap"] += 1
                names={eid:proposals[eid]["proposed_category"] for eid in remaining}
                decoded=decode_json(response["text"])
                valid,bad=validate_visual_batch(decoded,refs,names,
                        image_refs=validation_image_refs(local_context),require_reason=True)
                for eid,v in valid.items():
                    v["judged_refs"]=list(refs[eid])
                    v["evidence_refs"]=[ref for ref in context[eid]["primary_refs"] if ref not in v.get("invalid_views",v["suspect_refs"])]
                for eid,v in valid.items():
                    remember(review_ledger,fingerprints[eid],v,review_type="qwen_mask_category",model=getattr(worker,"meta",None),refs=refs[eid])
                local.update(valid)
                errors.update(bad)
                for eid in valid: errors.pop(eid,None)
            except (ValueError,TypeError,KeyError) as error:
                for eid in remaining: errors[eid]=str(error)
            remaining=[eid for eid in batch if eid not in local]
            if not remaining: break
        before=done
        done+=len(batch)
        if before==0 or done==len(pending) or done//cfg["checkpoint_every"]!=before//cfg["checkpoint_every"]:
            write_json(output/"landmark_review_progress.json",{"reviewed":list(local),"errors":errors})
            print(f"Qwen landmark validation: {done}/{len(pending)} instances; {len(errors)} invalid; {stats['cache_hits']} cached",flush=True)


def gpt_review_reasons(row, verdict, cfg):
    proposal=proposed_label_evidence(row)
    reasons=[]
    from .online_review_reuse import PROTOCOL as ONLINE_REUSE_PROTOCOL
    from .cross_category_review import PAIR_CORRECTION_PROTOCOL
    v=verdict or {}
    online=v.get("validation_protocol")==ONLINE_REUSE_PROTOCOL
    pair_corrected=v.get("pair_category_correction")==PAIR_CORRECTION_PROTOCOL
    risk_based=cfg.get("risk_based_gpt_review",False)
    clean=(v.get("status")=="confirmed" and all(v.get("checks",{}).get(k) is True
            for k in ("category_correct","mask_correct","instance_consistent"))
            and not v.get("issues") and not v.get("suspect_refs"))
    # For navigation, semantic certainty and multi-view completeness are
    # different. A reliable measured XYZ is mandatory for waiving a risk
    # review, but it need not be observed from three separate stations.
    from ..pipeline.surface_voxels import GRAPH_FIELD,decode_surface
    position=row.get("position")
    measured=(isinstance(position,(tuple,list)) and len(position)==3
              and all(np.isfinite(x) for x in position)
              and any(decode_surface(o["values"].get(GRAPH_FIELD,"")) for o in row.get("attributes",[])))
    # Exact, uniquely grounded online GPT labels already have GPT semantic
    # evidence. Do not apply the Qwen-only category agreement/mandatory gate.
    mandatory=any(mandatory_gpt_category(c) for c in
                 (proposal["proposed_category"],v.get("category"),v.get("qwen_category")))
    optical={"mirror","blind","window blind","curtain","shower curtain",
             "glass table","glass cabinet","glass door","glass panel","glass partition"}
    actual_optical=any(c in optical for c in (proposal["proposed_category"],v.get("category"),v.get("qwen_category")))
    if mandatory and not online and not (risk_based and clean and measured and not actual_optical):
        reasons.append("mandatory_risk_category")
    if point_only(row):
        reasons.append("semantic_point_visual_review")
    elif any(o["values"].get("material_prompt") for o in row.get("attributes",[])):
        reasons.append("material_surface_risk")
    if row.get("experimental_geometry_pending"): reasons.append("geometry_pending")
    if row.get("fusion_geometry_review_required"): reasons.append("fusion_surface_ambiguity")
    if not proposal["proposed_category"] and not online and not pair_corrected: reasons.append("missing_proposed_category")
    elif verdict is None: reasons.append("missing_or_invalid_qwen_verdict")
    else:
        for question, answer in verdict["checks"].items():
            if answer is not True:
                reasons.append("qwen_validation:"+question+(":uncertain" if answer is None else ":false"))
        if verdict.get("suspect_refs"): reasons.append("qwen_suspect_observation")
        if verdict["status"]!="confirmed" and not any(r.startswith("qwen_validation:") for r in reasons):
            reasons.append("qwen_unconfirmed")
        shown=proposed_label_evidence(row,set(verdict.get("judged_refs",verdict["evidence_refs"])))
        # Independent positions count only reviewed evidence. Contradictory
        # majority from unseen views cannot waive a review.
        strong=(shown["proposed_category"]==proposal["proposed_category"] and
                shown["independent_positions"]>=3 and shown["camera_span_m"]>=.3 and
                shown["hint_agreement"]>=.8 and proposal["hint_agreement"]>=.8)
        # A single acquired position is a valid observation, not a stand-alone
        # semantic error. Keep independent positions only for core/conflict risk.
        if not online and not pair_corrected and (shown["proposed_category"]!=proposal["proposed_category"] or
                proposal["hint_agreement"]<1 or shown["hint_agreement"]<1):
            if not strong: reasons.append("discovery_label_conflict")
        if cfg["require_gpt_core_review"] and (is_core_review_category(proposal["proposed_category"]) or
                    is_core_review_category(verdict.get("qwen_category"))) and not strong and not online and not (
                    risk_based and clean and measured and (pair_corrected or
                    (shown["hint_agreement"]>=.8 and proposal["hint_agreement"]>=.8))):
            reasons.append("weak_core_evidence")
    if any(o["values"].get("possible_reflection") or o["values"].get("possible_reflection_hint")
           for o in row.get("attributes",[])):
        reasons.append("reflection_hint")
    return reasons


def needs_gpt(row, verdict, cfg):
    return bool(gpt_review_reasons(row,verdict,cfg))


def important_recovery_category(category):
    return is_core_review_category(category)


def mixed_recovery_proposal(eid, frozen, cfg, dest, first, record, trusted, candidates, distinct, *, prepared=None, parent=None):
    """Prepare certified projection evidence, or abstain before another GPT call."""
    from .mixed_instance_recovery import (prepare, evidence_records, surface_image, camera_position,
                                          pose_count, projected_evidence, MIN_POSES)
    from .cross_category_review import covered_recovery
    source_id=parent or eid
    row = frozen["instances"][source_id]
    plan, repaired = prepared if prepared is not None else prepare(row)
    record["proposal"] = plan
    covered = covered_recovery(source_id,repaired,trusted,candidates,distinct)
    if covered:
        record.update(status="covered_by_existing", existing_ids=covered)
        return None
    # Look beyond the first few chosen raw masks if depth, clipping or missing
    # source files make a projection unsuitable. Old frozen artifacts without
    # actual acquired RGB-D references cannot be visually certified.
    catalog = frozen.get("recovery_views", {})
    selected = evidence_records(row, frozen["evidence"][source_id], plan, len(plan["retained_surfaces"]))
    from ..pipeline.surface_voxels import GRAPH_FIELD,decode_surface
    by_ref={r["ref"]:decode_surface(r[GRAPH_FIELD]) for r in selected}
    chosen, projections, poses, failures = [], [], set(), {}
    shown_cells=set()
    limit = max(MIN_POSES, cfg["arbitration_views"])
    while selected and len(chosen)<limit:
        # Select diverse high-support masks with new measured surface coverage,
        # without increasing the configured number or resolution of images.
        options=[r for r in selected if pose_count(poses | {
            camera_position(row["attributes"][r["index"]])}) > pose_count(poses)]
        if not options and pose_count(poses)<MIN_POSES:
            break
        r=max(options or selected,key=lambda x:(len(by_ref[x["ref"]]-shown_cells),
                                                 x["fraction"],x["after_voxels"],-x["index"]))
        selected.remove(r)
        ref=r["ref"]
        pose=camera_position(row["attributes"][r["index"]])
        try:
            projection=projected_evidence(row,r,catalog[ref],dest,eid,cfg)
        except (OSError,ValueError,TypeError,KeyError) as error:
            failures[ref]=str(error)
            continue
        chosen.append(r)
        projections.append(projection)
        poses.add(pose)
        shown_cells.update(projection["visible_cells"])
    if failures:
        record["projection_failures"] = failures
    if pose_count(poses) < MIN_POSES:
        raise ValueError("insufficient independent depth-consistent recovery projections; refreeze with acquired RGB-D")
    all_cells=set().union(*(decode_surface(r[GRAPH_FIELD]) for r in plan["retained_surfaces"]))
    coverage=len(shown_cells)/max(1,len(all_cells))
    refs, images, layout = [r["ref"] for r in chosen], [], []
    for item in projections:
        for role in ("context","crop"):
            images.append(item[role])
            layout.append({"image":len(images),"ref":item["ref"],"role":"retained_surface_"+role,
                           "visible_pixels":item["visible_pixels"]})
    plot = dest / f"{eid}-retained-surface.png"
    surface_image(repaired, plot)
    images.append(str(plot))
    info = {"position":repaired["position"],"extent":landmark_extent(repaired),
            "allowed_refs":refs,"image_layout":layout,"retained_surface_image":len(images),
            "projected_surface_coverage":round(coverage,3),
            "retained_observation_count":plan["after_count"],"removed_observation_count":len(plan["removed"]),
            "retained_surface_fraction":{r["ref"]:round(r["fraction"],3) for r in chosen}}
    record.update(status="ready", review_refs=refs, first_verdict=first,
                  projected_pixels={p["ref"]:p["visible_pixels"] for p in projections},
                  projected_surface_coverage=coverage)
    return plan, info, images, {r["ref"]:camera_position(row["attributes"][r["index"]]) for r in chosen}


def review_mixed_batch(batch, teacher, records, repairs, external):
    """Batch all safe proposals; no extra semantic retry for ordinary duplicates."""
    from .mixed_instance_recovery import pose_count
    images, entities, refs = [], {}, {}
    for eid,(plan,info,paths,poses) in batch.items():
        context = dict(info)
        context["image_layout"] = [{**v,"image":v["image"]+len(images)} for v in info["image_layout"]]
        context["retained_surface_image"] += len(images)
        images.extend(paths)
        entities[eid] = context
        refs[eid] = context["allowed_refs"]
        records[eid]["status"] = "review_requested"
    payload = {"phase":"landmark_mixed_recovery", "entities":entities}
    value = teacher.json_request(MIXED_RECOVERY_PROMPT,payload,images)
    valid,bad = validate_batch(value,refs,allow_repair=True)
    if bad:
        teacher.reject_review(MIXED_RECOVERY_PROMPT,payload,images)
    else:
        teacher.accept_review(MIXED_RECOVERY_PROMPT,payload,images,value)
    for eid,(plan,info,paths,poses) in batch.items():
        record=records[eid]
        if eid not in valid:
            record.update(status="unresolved",reason=str(bad.get(eid,"missing recovery verdict")))
            continue
        verdict=valid[eid]
        record["recovery_verdict"]=verdict
        if (verdict["status"]!="confirmed" or not important_recovery_category(verdict["category"])
                or verdict["issues"] or verdict["suspect_refs"] or verdict["remove_refs"]
                or pose_count(poses[ref] for ref in verdict["evidence_refs"])<2):
            record["status"]="not_confirmed"
            continue
        record["status"]="confirmed"
        repairs[eid],external[eid]=plan,verdict

def annotate_landmarks(path,output,config,*,worker_factory=ModelWorker,teacher_factory=None):
    from ..mapping.teacher_mapping import MappingTeacher
    from .cross_category_review import (find_conflicts, review_pairs, apply_pair_verdicts,
        final_identity_candidates, geometry_identity_merges, distinct_endpoints, hold_unresolved_identity,
        protect_existing_from_recovery,
        unresolved_category_conflicts, GEOMETRY_IDENTITY_PROTOCOL, PROTOCOL as CONFLICT_PROTOCOL)
    from .landmark_geometry import (PROTOCOL as CORE_GEOMETRY_PROTOCOL, landmark_shape_risk,
                                    nested_core_pairs, nested_core_merges, hold_nested_category_conflicts)
    path,output=Path(path).resolve(),Path(output)
    output.mkdir(parents=True,exist_ok=True)
    cache=output/"landmark-audit-cache";cache.mkdir(exist_ok=True)
    frozen,cfg=load_frozen(path),settings(config)
    gpt_only=cfg.get("landmark_reviewer")=="gpt"
    rows=frozen["instances"]
    render_primary=config.get("mapping",{}).get("render_primary_instances",False)
    group_review=render_primary and cfg.get("identity_group_review",True)
    from .group_identity_review import spatial_batches,deduplicate_images
    from ..pipeline.mask_graph_fusion import observation_domain
    def same_domain_pairs(pairs,source_rows):
        # Existing geometry-union / suppression paths remain unchanged within
        # each source. Cross-domain identity is decided by exact visual pairs.
        return {pid:p for pid,p in pairs.items()
                if not render_primary or observation_domain(source_rows[p["target"]])==
                    observation_domain(source_rows[p["reference"]])}
    ids=sorted(rows,key=lambda eid:(rows[eid]["position"] is None,
        tuple(int(x//3) for x in (rows[eid]["position"] or [])),eid))
    pending=[eid for eid in ids if frozen["evidence"][eid]["views"]]
    proposals={eid:proposed_label_evidence(rows[eid]) for eid in ids}
    validation_pending=list(pending)
    local,external,errors={}, {}, {}
    repairs={}
    stats=Counter()
    started=perf_counter()
    audit={"protocol":PROTOCOL,"annotation_protocol":LANDMARK_PROTOCOL,
           "settings_sha256":annotation_settings_sha256(config),"input_sha256":file_digest(path),
           **({"model":cfg["landmark_gpt_model"],"landmark_reviewer":"gpt",
               "gpt_routing_protocol":"all_evidenced_landmarks_gpt_v1"} if gpt_only else
              {"model":cfg["model"],"review_model":cfg["review_model"] or cfg["model"],
               "local_response":cfg["landmark_local_response"],"validation_protocol":VALIDATION_PROTOCOL,
               "validation_input_protocol":VALIDATION_INPUT_PROTOCOL,"gpt_routing_protocol":GPT_ROUTING_PROTOCOL}),
           "proposed_labels":proposals,
           "gpt_model_requested":cfg["landmark_gpt_model"],"local_verdicts":local,"gpt_verdicts":external,"errors":errors,
           "missing_images":sorted(set(ids)-set(pending))}
    conflicts=same_domain_pairs(find_conflicts(frozen,proposals,validation_pending),rows)
    conflict_review={"protocol":CONFLICT_PROTOCOL,"pairs":{},"verdicts":{},"coverage":{},"errors":{}}
    suppressed={}
    from .online_review_reuse import PROTOCOL as ONLINE_REUSE_PROTOCOL, reusable_verdicts
    reused={}
    if cfg.get("reuse_online_semantics",False):
        reused=reusable_verdicts(frozen,proposals,validation_pending,conflicts,cfg)
        local.update(reused)
    audit["online_semantic_reuse_count"]=len(reused)
    audit["online_semantic_reuse_ids"]=sorted(reused)
    review_pending=[eid for eid in validation_pending if eid not in reused]
    qwen_pending = review_pending
    if review_pending and not gpt_only and cfg["unified_local_review"]:
        from .siglip_review import screen, accepted
        risks = {eid for eid in review_pending if point_only(rows[eid])
                 or rows[eid].get("experimental_geometry_pending")
                 or landmark_shape_risk(rows[eid], proposals[eid]["proposed_category"])
                 or any(v.get("surface_risk", {}).get("unique_fraction", 0) > .5
                        for v in frozen["evidence"][eid].get("view_images", {}).values())}
        report = screen(path, frozen, review_pending, proposals, cfg, risks, output)
        qwen_pending = []
        for eid in review_pending:
            decision = report["decisions"][eid]
            if decision["route"] == "accept":
                local[eid] = accepted(proposals[eid]["proposed_category"], decision)
            else:
                qwen_pending.append(eid)
        audit.update(unified_local_review=True, siglip2=report,
                     siglip2_accepted=len(review_pending)-len(qwen_pending),
                     qwen_pending_ids=qwen_pending, review_gpu_batches=0, review_gpu_batch_max=0)
        write_json(output / "siglip2_review.json", report)
        print(f"SigLIP 2: {audit['siglip2_accepted']} accepted, {len(qwen_pending)} for Qwen", flush=True)
    if qwen_pending and not gpt_only:
        with worker_factory(cfg["model_python"],"instance-label",Path(cfg["model_root"])/audit["review_model"],
                            output/"landmark-review-model.log",timeout=cfg["timeout_s"]) as worker:
            audit["model_meta"]=worker.meta
            audit["review_model_meta"]=worker.meta
            if cfg["unified_local_review"]:
                from .unified_local_review import review_unified
                before=stats.copy()
                review_unified(worker,path,frozen,qwen_pending,cfg,proposals,local,cache,stats,output,errors)
                audit["unified_local_review"]=True
                audit["review_gpu_batches"]=stats["review_gpu_batches"]
                audit["review_gpu_batch_max"]=stats["review_gpu_batch_max"]
                conflict_review["performance_scope"]="single_target_sam_verification"
            else:
                # Historical configurations may explicitly replay the old two-stage baseline.
                review_landmark_batches(worker, path, frozen, review_pending, cfg, cache, stats, output, local, errors, proposals)
                before=stats.copy()
                conflict_review=review_pairs(worker,path,frozen,conflicts,cfg,proposals,local,cache,stats)
            conflict_review["performance"]={k:stats[k]-before[k] for k in ("calls","cache_hits","input_tokens","output_tokens","generation_seconds")}
    # Save the raw Qwen outputs before any pair-based category correction.
    from copy import deepcopy
    audit["primary_local_verdicts"]=deepcopy(local)
    risk_refs,shape_risks={},{}
    for eid in pending:
        risk={**frozen["evidence"][eid].get("survey_views",{}),**frozen["evidence"][eid].get("view_images",{})}
        risk_refs[eid]=[ref for ref,r in risk.items() if r.get("surface_risk",{}).get("unique_fraction",0)>.5] if len(rows[eid]["attributes"])>1 else []
        shape=landmark_shape_risk(rows[eid],local.get(eid,{}).get("category") or
                                  local.get(eid,{}).get("qwen_category") or proposals[eid]["proposed_category"])
        if shape:
            shape_risks[eid]=shape
    from .unified_local_review import PROTOCOL as UNIFIED_PROTOCOL, resolve_decisions
    unified=bool(audit.get("unified_local_review"))
    if unified:
        audit["validation_protocol"]=UNIFIED_PROTOCOL
        reasons=resolve_decisions(frozen,local,review_pending,repairs)
        visual_merges={}
        reasons.update({eid:[] for eid in reused})
        category_conflicts={}
        audit["local_category_agreement_counts"]=dict(Counter(
            local.get(eid,{}).get("category_agreement") or "unavailable" for eid in validation_pending))
        audit["cross_category_review"]={**conflict_review,"geometric_candidates":conflicts,
            "suppressed_components":dict(suppressed),"suppressed_duplicates":{}}
        distinct=distinct_endpoints(conflict_review)
        # Only measured geometry can consolidate verified instances.
        verified={eid:{"proposed_category":v["category"]} for eid,v in local.items()
                  if v["status"]=="confirmed" and eid not in repairs}
        pre_pairs=same_domain_pairs(find_conflicts(frozen,verified,list(verified),post_label=True),rows)
    else:
        effective_review=conflict_review
        if cfg.get("risk_based_gpt_review",False):
            from .cross_category_review import reconcile_pair_categories
            effective_review,corrections=reconcile_pair_categories(local,conflict_review)
            audit["pair_category_corrections"]=corrections
        audit["local_category_agreement_counts"]=dict(Counter(
            local.get(eid,{}).get("category_agreement") or "unavailable" for eid in validation_pending))
        # A later contradictory pair must not be hidden by a successful duplicate
        # verdict on another pair, nor can a bad carrier authorize suppression.
        pair_attention=unresolved_category_conflicts(effective_review,pending,{})
        # The new visual identity path performs one explicit merge below. Do
        # not first downgrade or suppress its endpoints via the old 100% overlap gate.
        legacy_review=effective_review
        if cfg.get("risk_based_gpt_review",False):
            legacy_review={**effective_review,"pairs":{pid:p for pid,p in effective_review["pairs"].items()
                if effective_review["verdicts"].get(pid,{}).get("relation")!="same_object"
                or effective_review["verdicts"][pid].get("target_category_correct") is not True
                or effective_review["verdicts"][pid].get("reference_category_correct") is not True}}
        effective,suppressed=apply_pair_verdicts(local,legacy_review)
        primary_reasons={eid:["gpt_only"] if gpt_only and eid not in reused else gpt_review_reasons(rows[eid],local.get(eid),cfg)
                         for eid in pending}
        if render_primary:
            for eid in pending:
                if observation_domain(rows[eid])=="original":
                    primary_reasons[eid].append("native_supplement_independence_review")
        # Include programmatic risks before deciding even an otherwise valid
        # duplicate: a later risk must not be lost because its ID was suppressed.
        for eid in pending:
            if risk_refs[eid]: primary_reasons[eid].append("dominant_unsupported_surface")
            if eid in shape_risks: primary_reasons[eid].append("core_landmark_shape_risk")
        for eid,ref in list(suppressed.items()):
            if eid in pair_attention or ref in pair_attention or primary_reasons[eid] or primary_reasons[ref]:
                effective[eid]=dict(local[eid])
                suppressed.pop(eid)
        local.update(effective)
        audit["cross_category_review"]={**conflict_review,"geometric_candidates":conflicts,"suppressed_components":{eid:ref for eid,ref in suppressed.items() if local[eid].get("component_of")},
            "suppressed_duplicates":{eid:ref for eid,ref in suppressed.items() if local[eid].get("duplicate_of")}}
        reasons={eid:[] if eid in suppressed else list(dict.fromkeys(
            [*primary_reasons[eid],*([] if gpt_only else gpt_review_reasons(rows[eid],local.get(eid),cfg))]))
            for eid in pending}
        # Keep geometric conflicts even when the initial Qwen category failed.
        # review_pairs deliberately only sees locally confirmed targets; its
        # filtered result must NOT determine what identity evidence GPT receives.
        affected={p["target"] for p in conflicts.values()}
        for eid in affected:
            if eid not in suppressed and local.get(eid,{}).get("status")!="confirmed":
                reasons[eid].append("cross_category_identity_unresolved")
        # A directional pair review can flag the reference label as wrong. Review
        # both unresolved conflicting labels in the EXISTING GPT batch rather than
        # allowing an earlier positive Qwen verdict to bypass correction.
        category_conflicts=pair_attention
        for eid in category_conflicts:
            reasons[eid].append("cross_category_label_conflict")
        audit["gpt_category_conflict_pairs"]=category_conflicts
        # Near-identical measured fragments do not need a second semantic ID.
        # Reuse only a carrier that already passed local validation and routing.
        pre_pairs=same_domain_pairs(find_conflicts(frozen,proposals,validation_pending,post_label=True),rows)
        distinct=distinct_endpoints(conflict_review)
        visual_merges={}
        if cfg.get("risk_based_gpt_review",False):
            from .cross_category_review import confirmed_visual_pair_merges
            local_after,visual_merges=confirmed_visual_pair_merges(rows,local,effective_review,reasons,
                                                                  protected=set(suppressed.values()))
            local.update(local_after)
    local_after,identity_merges=geometry_identity_merges(
        rows,local,pre_pairs,{eid for eid in pending if not reasons[eid]},distinct,
        primary={**audit["primary_local_verdicts"],**{eid:dict(local[eid]) for eid in audit.get("pair_category_corrections",{})}},
        protected=set(suppressed.values()) | {m["reference"] for m in visual_merges.values()} |
                  {eid for eid in pending if reasons[eid]})
    local.update(local_after)
    identity_merges={**visual_merges,**identity_merges}
    audit["qwen_visual_identity_merges"]=visual_merges
    # A small wrong furniture label can be almost completely contained by
    # a larger trusted body even when the reverse overlap is tiny. Run the
    # additional one-way gate before GPT so deterministic fragments cost no
    # extra calls. Ambiguous cross-label pairs use the existing GPT batch.
    nested_labels={eid:local.get(eid,{}).get("category") or proposals[eid]["proposed_category"]
                   for eid in validation_pending if eid not in suppressed and eid not in identity_merges and eid not in repairs}
    nested_pairs=same_domain_pairs(nested_core_pairs(rows,nested_labels),rows)
    local_after,nested_merges=nested_core_merges(
        rows,local,nested_pairs,{eid for eid in pending if not reasons[eid]},distinct,
        protected=set(suppressed.values()) | {m["reference"] for m in identity_merges.values()} |
                  {eid for eid in pending if reasons[eid]})
    local.update(local_after)
    identity_merges.update(nested_merges)
    for pair in nested_pairs.values():
        a,b=pair["target"],pair["reference"]
        if (a in identity_merges or b in identity_merges or a in suppressed or b in suppressed
                or pair["same_category"] or pair.get("attachment") or frozenset((a,b)) in distinct
                or same_carrier_names(nested_labels[a],nested_labels[b])):
            continue
        if not unified and local.get(a,{}).get("status") == "confirmed" and local.get(b,{}).get("status") == "confirmed":
            reasons[a].append("core_nested_category_conflict")
    # Nested pairs also supply the actual reference images to GPT if routed.
    conflicts={**conflicts,**nested_pairs}
    audit["core_geometry_review"]={"protocol":CORE_GEOMETRY_PROTOCOL,
        "shape_risks":shape_risks,"pre_gpt_nested_pairs":nested_pairs,
        "pre_gpt_nested_merges":nested_merges}
    pre_suppressed={eid:m["reference"] for eid,m in identity_merges.items()}
    suppressed.update(pre_suppressed)
    pre_attachments={eid:ref for eid,ref in pre_suppressed.items()
                     if identity_merges[eid].get("relation")=="attachment"}
    audit["cross_category_review"]["suppressed_attachments"]=dict(pre_attachments)
    audit["cross_category_review"]["suppressed_duplicates"].update(
        {eid:ref for eid,ref in pre_suppressed.items() if eid not in pre_attachments})
    audit["pre_gpt_identity_review"]={"protocol":GEOMETRY_IDENTITY_PROTOCOL,
        "pairs":pre_pairs,"suppressed_duplicates":{eid:ref for eid,ref in pre_suppressed.items() if eid not in pre_attachments},
        "suppressed_attachments":pre_attachments}
    audit["pre_gpt_identity_merge_count"]=len(pre_suppressed)-len(pre_attachments)
    # Keep risk signals for local merge decisions above. Once those are
    # complete, a final Qwen confirmation closes the semantic review.
    qwen_confirmed={eid for eid in review_pending if not gpt_only
                    and local.get(eid,{}).get("status")=="confirmed"}
    for eid in qwen_confirmed:
        reasons[eid]=[]
    queue=[eid for eid in pending if reasons[eid]]
    audit["gpt_required_reasons"]={eid:reasons[eid] for eid in queue}
    audit["gpt_required_reason_counts"]=dict(Counter(reason for eid in queue for reason in reasons[eid]))
    audit["gpt_required_ids"]=queue
    audit["gpt_required_count"]=len(queue)
    audit["gpt_status"]="disabled" if not cfg["landmark_gpt_review"] else "not_needed"
    if queue and cfg["landmark_gpt_review"]:
        workers=config.get("review",{}).get("landmark_workers",1)
        if type(workers) is not int or workers < 1:
            raise ValueError("review.landmark_workers must be a positive integer")
        dest=output/"gpt_landmark_review";dest.mkdir(exist_ok=True)
        factory=teacher_factory or MappingTeacher
        # No fixed global quota can silently drop required reviews. Allow one
        # request per batch plus one retry for malformed/missing verdicts,
        # plus at most one batch of recovery reviews per queued batch.
        teacher_cfg={**config.get("review",{}),"model":cfg["landmark_gpt_model"],
                     "max_calls_total":3*ceil(len(queue)/cfg["batch_size"]),
                     "max_output_tokens":cfg["landmark_gpt_max_new_tokens"] or cfg["landmark_audit_max_new_tokens"],
                      "timeout_s":cfg["landmark_gpt_timeout_s"],
                     "retries":0,"image_detail":"high"}
        try:
            teacher=factory("gpt",teacher_cfg,dest)
            audit["gpt_model_actual"]=getattr(teacher,"model",cfg["landmark_gpt_model"])
            if gpt_only:
                audit["model"]=audit["gpt_model_actual"]
                audit["model_meta"]={"model":audit["model"]}
            audit["gpt_status"]="completed"
            def review_batch(batch):
                from .review_ledger import active_review_ledger,review_fingerprint,reuse,remember,restrict_context
                review_ledger=active_review_ledger()
                verdicts, batch_repairs, validation_errors, errors = {}, {}, {}, []
                for attempt in range(2):
                    remaining=[eid for eid in batch if eid not in verdicts]
                    if not remaining: break
                    try:
                        refs,images,context=_batch_evidence(frozen,path,remaining,cfg["arbitration_views"],
                            suspects={eid:list(dict.fromkeys([*local.get(eid,{}).get("suspect_refs",[]),*risk_refs[eid]])) for eid in remaining},
                            repair_dir=dest/"suspect-evidence",cfg=cfg)
                    except (OSError,ValueError,KeyError) as error:
                        errors.append(str(error))
                        continue
                    try:
                        for eid in remaining:
                            # Blind independent labeling: retain geometric conflict
                            # evidence, not Qwen's labels or verdicts. Include either
                            # endpoint if it is being reconsidered by GPT.
                            context[eid]["geometry_risk_refs"]=risk_refs[eid]
                            if eid in shape_risks:
                                context[eid]["geometry_shape_risks"]={
                                    **shape_risks[eid],
                                    "interpretation":"Heuristic on observed surface only; partial visibility is valid. Independently identify the marked physical item and verify its 3D extent."}
                            identity_conflicts=[]
                            for pid,pair in conflicts.items():
                                if eid not in (pair["target"],pair["reference"]):
                                    continue
                                forward=pair["target"]==eid
                                reference=pair["reference"] if forward else pair["target"]
                                _,ref_images,ref_ctx=_batch_evidence(frozen,path,[reference],1,
                                    preferred_refs={reference:[pair["shared_view_ref"]]} if pair["shared_view_ref"] else {},
                                    include_projected_context=False)
                                info=ref_ctx[reference]
                                for entry in info["image_layout"]:
                                    entry["image"]+=len(images)
                                images.extend(ref_images)
                                fractions=[pair["target_surface_fraction"],pair["reference_surface_fraction"]]
                                identity_conflicts.append({"pair_id":pid,"reference_id":reference,
                                    "surface_fractions":fractions if forward else fractions[::-1],
                                    "reference_position":info["position"],"reference_extent":info["extent"],
                                    "reference_image_layout":info["image_layout"]})
                            if identity_conflicts:
                                context[eid]["identity_conflicts"]=identity_conflicts
                        # Only independently valid verdicts without cross-entity repair
                        # dependencies can be reused across provisional/canonical IDs.
                        reviewer=teacher.request_settings({"phase":"landmark_final_review"}) if review_ledger is not None else None
                        fingerprints={eid:review_fingerprint(rows[eid],refs[eid],images,context[eid],"gpt_mask_review",GPT_REPAIR_PROMPT,reviewer,{"arbitration_views":cfg["arbitration_views"],"model":cfg["landmark_gpt_model"]}) if review_ledger is not None and not attempt and not context[eid].get("identity_conflicts") else None for eid in remaining}
                        for eid in remaining:
                            cached=reuse(review_ledger,fingerprints[eid])
                            if cached is not None:verdicts[eid]=cached
                        remaining=[eid for eid in remaining if eid not in verdicts]
                        if not remaining:break
                        if len(remaining)!=len(context):
                            context,images=restrict_context(context,images,remaining)
                            refs={eid:refs[eid] for eid in remaining}
                        if group_review:
                            images=deduplicate_images(images,context)
                        payload={"phase":"landmark_final_review","entities":context,"attempt":attempt}
                        prompt=GPT_REPAIR_PROMPT
                        if attempt:
                            payload["validation_feedback"]={eid:validation_errors[eid] for eid in remaining if eid in validation_errors}
                            from .local_category_agreement import OPEN_GPT_CATEGORY_PROMPT
                            prompt += "\n\n" + OPEN_GPT_CATEGORY_PROMPT + (
                                "\nUse the validation feedback to reconsider each remaining verdict against its images. "
                                "Use the accurate physical category, including names outside the detector vocabulary. If the shown views "
                                "do not reliably identify a physical object, return rejected with category null, "
                                "issues=[], suspect_refs=[] and remove_refs={}. Leave alternative_categories "
                                "empty when no supported alternatives remain. Use object_type=unclear for "
                                "indistinct evidence. Doors, windows and railings belong to the structural "
                                "map. If the marked target is such a structure, return rejected with "
                                "object_type=structure and category null. For a clearly visible lamp or "
                                "light fixture, name the physical fixture, not the illumination 'light'. "
                                "Cite only exact allowed_refs and give each cited ref its own visual cue. "
                                "If retained views still show mixed "
                                "identities after a proposed removal, report the unresolved mixture instead of confirming it."
                            )
                        value=teacher.json_request(prompt,payload,images)
                        valid,bad=validate_batch(value,refs,allow_repair=True)
                        from .observation_repair import repair_plan, point_mixed_repair_plan
                        for eid in list(valid):
                            if eid in verdicts:
                                valid.pop(eid)
                                continue
                            try:
                                # Never silently clear a flagged observation with an old label-only reply.
                                if (gpt_only or local.get(eid,{}).get("suspect_refs") or local.get(eid,{}).get("checks",{}).get("mask_correct") is False or "dominant_unsupported_surface" in reasons[eid]) and not valid[eid].get("repair_decision_present"):
                                    raise ValueError("missing explicit GPT observation repair decision")
                                # A still-mixed verdict is a recovery trigger,
                                # not a certified geometric correction.
                                mixed = ("mixed_instances" in valid[eid]["issues"] or
                                         valid[eid]["object_type"] == "mixed")
                                if mixed:
                                    plan=point_mixed_repair_plan(rows[eid],frozen["evidence"][eid],valid[eid],refs[eid])
                                else:
                                    plan=repair_plan(rows[eid],frozen["evidence"][eid],valid[eid],refs[eid])
                                if plan: batch_repairs[eid]=plan
                                else:
                                    batch_repairs.pop(eid,None)
                                    if not mixed and valid[eid]["status"]=="confirmed" and not valid[eid].get("issues"):
                                        remember(review_ledger,fingerprints[eid],valid[eid],review_type="gpt_mask_review",model=reviewer,refs=refs[eid])
                            except ValueError as error:
                                bad[eid]=str(error);valid.pop(eid)
                        verdicts.update(valid)
                        for eid in valid:
                            validation_errors.pop(eid,None)
                        if bad:
                            validation_errors.update(bad)
                            teacher.reject_review(prompt,payload,images)
                        else:
                            teacher.accept_review(prompt,payload,images,value)
                        if all(eid in verdicts for eid in batch): break
                    except (TeacherError,OSError,ValueError,TypeError,KeyError) as error:
                        errors.append(str(error))
                return verdicts, batch_repairs, validation_errors, errors

            def collect(result):
                verdicts, batch_repairs, validation_errors, errors = result
                external.update(verdicts)
                repairs.update(batch_repairs)
                if validation_errors:
                    audit.setdefault("gpt_validation_errors",{}).update(validation_errors)
                if errors:
                    audit.setdefault("gpt_errors",[]).extend(errors)

            if group_review:
                # Use raw cross-domain conflicts only to schedule nearby
                # candidates in the same labeling batch, not to suppress them.
                scheduling_pairs=find_conflicts(frozen,proposals,validation_pending,post_label=True)
                from .cross_source_identity import propose_pairs
                tentative={eid:{"status":"confirmed","category":p["proposed_category"]}
                           for eid,p in proposals.items() if p["proposed_category"]}
                scheduling_pairs={**scheduling_pairs,**propose_pairs(rows,tentative,render_primary=True)}
                batches=spatial_batches(queue,scheduling_pairs,cfg["batch_size"])
                audit["spatial_review_batches"]=batches
            else:
                batches=[queue[i:i+cfg["batch_size"]] for i in range(0,len(queue),cfg["batch_size"])]
            audit["gpt_review_workers"]=min(workers,len(batches))
            if workers == 1 or len(batches) == 1:
                for batch in batches:
                    collect(review_batch(batch))
            else:
                with ThreadPoolExecutor(max_workers=workers,thread_name_prefix="landmark-review") as pool:
                    futures=[pool.submit(copy_context().run,review_batch,batch) for batch in batches]
                    for future in futures:
                        collect(future.result())
            # Do not spend another semantic review on ordinary duplicates or
            # already confirmed instances. Only actual GPT mixed verdicts over
            # a core navigation category can trigger measured recovery.
            mixed_recovery = audit.setdefault("mixed_instance_recovery", {})
            from .observation_repair import repaired_rows
            existing_rows = repaired_rows(frozen,{"observation_repairs":repairs})
            trusted = {}
            for eid in ids:
                v=external.get(eid) or local.get(eid,{})
                if (eid not in suppressed and not (eid in queue and eid not in external)
                        and v.get("status")=="confirmed" and not v.get("issues")
                        and not v.get("suspect_refs") and not rows[eid].get("experimental_geometry_pending")):
                    trusted[eid]=(existing_rows[eid],v["category"])
            proposals_ready = {}
            recovery_parents=audit.setdefault("mixed_recovery_parents", {})
            from .mixed_instance_recovery import prepare_candidates
            for eid, first in list(external.items()):
                if (eid in suppressed or eid in repairs or point_only(rows[eid]) or
                        ("mixed_instances" not in first["issues"] and first["object_type"] != "mixed") or
                        "duplicate" in first["issues"] or rows[eid].get("experimental_geometry_pending")):
                    continue
                candidates=set(proposals[eid]["votes"]) | set(first["alternative_categories"])
                if first["category"]:
                    candidates.add(first["category"])
                if not any(important_recovery_category(c) for c in candidates):
                    continue
                errors_by_cluster={}
                try:
                    plans=prepare_candidates(rows[eid],errors_by_cluster)
                except (OSError,ValueError,TypeError,KeyError) as error:
                    mixed_recovery[eid]={"status":"unresolved","first_verdict":first,
                                         "reason":str(error),"cluster_errors":errors_by_cluster}
                    continue
                multiple=len(plans)>1
                if multiple:
                    mixed_recovery[eid]={"status":"split_candidates","first_verdict":first,
                        "candidate_ids":[],"cluster_errors":errors_by_cluster}
                for i,plan in enumerate(plans,1):
                    child=f"{eid}_r{i:02d}" if multiple else eid
                    record=mixed_recovery[child]={"status":"pending","first_verdict":first,
                                                  "parent_id":eid,"cluster_errors":errors_by_cluster}
                    if multiple:
                        if child in rows:
                            raise ValueError("mixed recovery ID collision")
                        mixed_recovery[eid]["candidate_ids"].append(child)
                        # Virtual IDs are reconstructed from the untouched original
                        # frozen row and a certified plan during audit replay.
                        recovery_parents[child]=eid
                        rows[child]=rows[eid]
                        frozen["evidence"][child]=frozen["evidence"][eid]
                        proposals[child]=proposals[eid]
                        ids.append(child)
                    try:
                        prepared=mixed_recovery_proposal(child,frozen,cfg,dest/"mixed-recovery-evidence",
                            first,record,trusted,candidates,distinct,prepared=plan,parent=eid)
                        if prepared is not None:
                            proposals_ready[child]=prepared
                    except (TeacherError,OSError,ValueError,TypeError,KeyError) as error:
                        record.update(status="unresolved",reason=str(error))
            ready_ids=list(proposals_ready)
            # A mixed parent may produce more than one independently supported
            # child. Allocate only the actual additional candidate batches.
            teacher_cfg["max_calls_total"] = 2*ceil(len(queue)/cfg["batch_size"]) + ceil(len(ready_ids)/cfg["batch_size"])
            audit["gpt_recovery_batch_budget"]=ceil(len(ready_ids)/cfg["batch_size"])
            for offset in range(0,len(ready_ids),cfg["batch_size"]):
                b={eid:proposals_ready[eid] for eid in ready_ids[offset:offset+cfg["batch_size"]]}
                try:
                    review_mixed_batch(b,teacher,mixed_recovery,repairs,external)
                except (TeacherError,OSError,ValueError,TypeError,KeyError) as error:
                    for eid in b:
                        mixed_recovery[eid].update(status="unresolved",reason=str(error))
            audit["mixed_recovery_confirmed_count"] = sum(r["status"] == "confirmed" for r in mixed_recovery.values())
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
        # Preserve the original GPT verdict in gpt_verdicts; clear only the
        # exact issue certified by a replayable point-observation repair.
        plan=repairs.get(eid,{})
        if eid in external and plan.get("point_only") and plan.get("resolved_issues"):
            v["issues"]=[issue for issue in v["issues"] if issue not in plan["resolved_issues"]]
            removed_refs={item["ref"] for item in plan["removed"]}
            v["suspect_refs"]=[ref for ref in v.get("suspect_refs",[]) if ref not in removed_refs]
            v["resolved_observation_issues"]=plan["resolved_issues"]
        v["candidate_categories"]=sorted(set(_hint_categories(rows[eid])) |
                     set(v["alternative_categories"]) | ({v["category"]} if v["category"] else set()))
        v["review_stage"]="geometry" if eid in identity_merges else "gpt" if eid in external else "online_gpt_native" if eid in reused else "siglip2" if v.get("semantic_protocol") else "qwen"
        v["requires_external_review"]=eid in queue and eid not in external
        # Match the actual routing decision, rather than reapplying an
        # unconditional category veto after successful online reuse.
        v["mandatory_gpt_required"]="mandatory_risk_category" in reasons.get(eid,[])
        v["local_validation_passed"]=eid not in queue and v.get("validation_protocol") in {VALIDATION_PROTOCOL,ONLINE_REUSE_PROTOCOL,UNIFIED_PROTOCOL} and v["status"]=="confirmed"
        if unified and eid in repairs and eid not in external:
            v["local_mask_repaired"]=True
        # Geometry doubts are not resolvable by a text-only label correction.
        # Preserve the original measured instance for replay; do not activate it.
        if (eid not in suppressed and not (unified and v["status"]=="rejected") and (rows[eid].get("experimental_geometry_pending") or set(v["issues"]) & (GEOMETRY_ISSUES | {"weak_evidence", "wrong_label"})
                or v.get("suspect_refs"))):
            v.update(status="uncertain",category=None,requires_external_review=True)
        if (not unified and eid not in suppressed and eid not in external and eid not in qwen_confirmed and
                (eid in category_conflicts or v["mandatory_gpt_required"] or point_only(rows[eid])
                 or (render_primary and observation_domain(rows[eid])=="original"))):
            v.update(status="uncertain",category=None,requires_external_review=True,
                     local_validation_passed=False)
        result[eid]=v
    for eid,ref in list(suppressed.items()):
        if (result.get(ref,{}).get("status")!="confirmed" or result[ref].get("requires_external_review") or
            ((result[eid].get("duplicate_of") or result[eid].get("subordinate_of")) and (ref in repairs or
             result[ref].get("category")!=identity_merges.get(eid,{}).get("reference_category",proposals[eid]["proposed_category"])))):
            result[eid].update(status="uncertain",category=None,object_type="unclear",
                               issues=["weak_evidence"],requires_external_review=True)
            result[eid].pop("component_of",None)
            result[eid].pop("duplicate_of",None)
            result[eid].pop("subordinate_of",None)
            audit["cross_category_review"]["suppressed_attachments"].pop(eid,None)
            audit["cross_category_review"]["suppressed_components"].pop(eid,None)
            audit["cross_category_review"]["suppressed_duplicates"].pop(eid,None)
            suppressed.pop(eid)
            identity_merges.pop(eid,None)
    # Recompute after category corrections and mask repair. This is a
    # deterministic geometry gate, never a second GPT request.
    identity_started=perf_counter()
    final_rows,_,final_pairs=final_identity_candidates(frozen,result,repairs,set(external))
    final_pairs=same_domain_pairs(final_pairs,final_rows)
    recovered_ids = {eid for eid, plan in repairs.items() if "retained_surfaces" in plan}
    # Reproduce the previous identity policy on the original (non-recovered)
    # population FIRST. A new recovery must never remove or hold a previously
    # accepted object, nor change its geometry or distinct-veto evidence.
    ordinary_pairs = {pid:p for pid,p in final_pairs.items()
                      if not ({p["target"],p["reference"]} & recovered_ids)}
    result,post_merges=geometry_identity_merges(
        final_rows,result,ordinary_pairs,set(result),distinct,protected=set(suppressed.values()))
    held=hold_unresolved_identity(result,ordinary_pairs,set(external),distinct,
                                  protected=set(suppressed.values()) | {m["reference"] for m in post_merges.values()})
    if recovered_ids:
        from .observation_repair import repaired_rows
        # Replay normal identity consolidation before comparing new candidates
        # with surviving carriers. It must not be influenced by recovered IDs.
        final_rows=repaired_rows(frozen,{"observation_repairs":repairs,
                          "identity_merges":{**identity_merges,**post_merges}})
        active=[eid for eid,v in result.items() if v["status"]=="confirmed"
                and not v.get("requires_external_review") and v.get("category")]
        final_proposals={eid:{"proposed_category":result[eid]["category"]} for eid in active}
        rec_pairs={f"r{pid[1:]}":p for pid,p in
            find_conflicts({**frozen,"instances":final_rows},final_proposals,active,post_label=True).items()
            if {p["target"],p["reference"]} & recovered_ids}
        rec_pairs=same_domain_pairs(rec_pairs,final_rows)
    else:
        rec_pairs={}
    final_pairs={**ordinary_pairs,**rec_pairs}
    new_merges,new_holds=protect_existing_from_recovery(
        final_rows,result,rec_pairs,recovered_ids,distinct)
    post_merges.update(new_merges)
    held.update(new_holds)
    # Use the same measured surface union that will actually be exported.
    # This checks ALL surviving objects, including Qwen-only pairs (the old
    # final identity gate only rechecked pairs involving a GPT-reviewed ID).
    from .observation_repair import repaired_rows
    final_rows=repaired_rows(frozen,{"observation_repairs":repairs,
                                    "identity_merges":{**identity_merges,**post_merges}})
    active_labels={eid:v["category"] for eid,v in result.items()
                   if v["status"]=="confirmed" and not v.get("requires_external_review") and v.get("category")}
    final_nested=same_domain_pairs(nested_core_pairs(final_rows,active_labels),final_rows)
    final_shape_risks={eid:risk for eid,c in active_labels.items()
                       if (risk:=landmark_shape_risk(final_rows[eid],c))}
    result,final_nested_merges=nested_core_merges(
        final_rows,result,final_nested,
        set(active_labels) - (set(final_shape_risks)-set(external)),distinct,
        protected=set(suppressed.values()) | {m["reference"] for m in post_merges.values()},
        recovered=recovered_ids)
    post_merges.update(final_nested_merges)
    audit["core_geometry_review"].update(final_nested_pairs=final_nested,
        final_nested_merges=final_nested_merges,final_shape_risks=final_shape_risks)
    # A newly introduced cross-label conflict may be ambiguous. If its
    # smaller candidate has never been independently reviewed, keep it
    # pending rather than silently publishing a conflicting label. Never
    # invalidate an established object solely because recovery found a new one.
    nested_held,nested_retained=hold_nested_category_conflicts(
        result,final_nested,distinct,set(external),
        protected=set(suppressed.values()) | {m["reference"] for m in post_merges.values()},
        recovered=recovered_ids)
    audit["core_geometry_review"]["final_nested_held"]=nested_held
    audit["core_geometry_review"]["final_nested_retained_compatible"]=nested_retained
    held.update(nested_held)
    identity_merges.update(post_merges)
    final_suppressed={eid:m["reference"] for eid,m in post_merges.items()}
    suppressed.update(final_suppressed)
    final_attachments={eid:ref for eid,ref in final_suppressed.items()
                       if post_merges[eid].get("relation")=="attachment"}
    final_duplicates={eid:ref for eid,ref in final_suppressed.items() if eid not in final_attachments}
    audit["cross_category_review"]["suppressed_attachments"].update(final_attachments)
    audit["cross_category_review"]["suppressed_duplicates"].update(final_duplicates)
    final_review={"protocol":GEOMETRY_IDENTITY_PROTOCOL,"pairs":final_pairs,
                  "suppressed_duplicates":final_duplicates,"suppressed_attachments":final_attachments,
                  "held_unresolved":held,
                  "gpt_calls":0}
    if (render_primary or config.get("mapping",{}).get("coverage_acquisition",{}).get("independent_source_ledgers")) and cfg["landmark_gpt_review"]:
        from .cross_source_identity import review_cross_source
        protected=(set(repairs)|set(identity_merges)|{m["reference"] for m in identity_merges.values()}
                   |set(suppressed)|set(suppressed.values()))
        cross_merges,cross_review=review_cross_source(frozen,path,result,cfg,config,output,
            distinct,protected,teacher_factory or MappingTeacher)
        identity_merges.update(cross_merges)
        suppressed.update({eid:m["reference"] for eid,m in cross_merges.items()})
        audit["cross_source_identity_review"]=cross_review
        audit["cross_source_duplicate_count"]=len(cross_merges)
        audit["gpt_calls"]=audit.get("gpt_calls",0)+cross_review["gpt_calls"]
        audit["gpt_cache_hits"]=audit.get("gpt_cache_hits",0)+cross_review["gpt_cache_hits"]
    audit["identity_merges"]=identity_merges
    audit["post_gpt_identity_review"]=final_review
    audit["post_gpt_identity_pair_count"]=len(final_pairs)
    audit["post_gpt_identity_duplicate_count"]=len(final_review.get("suppressed_duplicates",{}))
    audit["post_gpt_identity_held_count"]=len(final_review.get("held_unresolved",{}))
    audit["post_gpt_identity_seconds"]=perf_counter()-identity_started
    audit["core_geometry_shape_risk_count"]=len(shape_risks)
    audit["core_geometry_pre_merge_count"]=sum(eid in identity_merges and m.get("relation")=="identity"
        for eid,m in nested_merges.items())
    audit["core_geometry_final_merge_count"]=len(final_nested_merges)-len(final_attachments)
    audit["subordinate_detail_count"]=len(audit["cross_category_review"]["suppressed_attachments"])
    print(f"Core geometry: {len(shape_risks)} shape risks, "
          f"{audit['core_geometry_pre_merge_count']+audit['core_geometry_final_merge_count']} nested landmark merges, "
          f"{audit['subordinate_detail_count']} subordinate details, {len(nested_held)} pending conflicts",flush=True)
    for eid, recovery in audit.get("mixed_instance_recovery", {}).items():
        v = result.get(eid, {})
        recovery.update(final_status=v.get("status"), final_category=v.get("category"),
                        final_duplicate_of=v.get("duplicate_of"))
    audit["mixed_recovery_active_count"] = sum(
        r["status"] == "confirmed" and r["final_status"] == "confirmed"
        for r in audit.get("mixed_instance_recovery", {}).values())
    audit["observation_repairs"]=repairs
    audit["repaired_instance_count"]=len(repairs)
    audit["removed_observation_count"]=sum(len(v["removed"]) for v in repairs.values())
    write_json(output/"observation_repairs.json",repairs)
    audit.setdefault("gpt_calls",0)
    audit.setdefault("gpt_cache_hits",0)
    audit["gpt_reviewed_count"]=len(external)
    if gpt_only:
        audit["gpt_unreviewed_ids"]=sorted(set(queue)-set(external))
    audit["local_reviewed_count"]=len(local)
    audit["qwen_local_reviewed_count"]=sum(eid not in reused for eid in local)
    audit["total_instances"]=len(ids)
    audit["source_instance_count"]=len(ids)-len(audit.get("mixed_recovery_parents",{}))
    audit["mixed_recovery_child_count"]=len(audit.get("mixed_recovery_parents",{}))
    audit.update(objects=result,counts=dict(Counter(v["status"] for v in result.values())),
                 unresolved=sorted(eid for eid in ids if eid not in suppressed and
                                   not (unified and local.get(eid,{}).get("status")=="rejected") and
                                   (result.get(eid,{}).get("status")!="confirmed" or
                                    result.get(eid,{}).get("requires_external_review"))),
                 seconds=perf_counter()-started,**{k:stats[k] for k in ("calls","cache_hits","input_tokens","output_tokens","preprocess_seconds","generation_seconds",
                     "grammar_prepare_seconds","structured_decoding_calls","validation_token_cap",
                     "validation_requests_planned","validation_images_total","validation_images_max",
                     "validation_instances_max","validation_observation_refs_max")})
    write_json(output/"annotation_audit.json",audit)
    write_json(output/"pending_landmarks.json",{"protocol":LANDMARK_PROTOCOL,
        "instances":{eid:rows[eid] for eid in audit["unresolved"]},
        "verdicts":{eid:result.get(eid) for eid in audit["unresolved"]}})
    record_details("landmark_audit",{k:audit[k] for k in ("counts","gpt_status","calls","cache_hits","input_tokens","output_tokens","preprocess_seconds","generation_seconds",
                     "grammar_prepare_seconds","structured_decoding_calls","validation_token_cap","seconds",
                     "validation_requests_planned","validation_images_total","validation_images_max",
                     "validation_instances_max","validation_observation_refs_max")})
    if gpt_only and audit["gpt_unreviewed_ids"]:
        raise TeacherError(f"GPT review incomplete for {len(audit['gpt_unreviewed_ids'])} evidenced landmarks; "
                           f"see {output/'annotation_audit.json'}")
    return audit


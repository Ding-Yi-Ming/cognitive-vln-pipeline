"""Evidence-based, offline VLM annotation of already measured RGB-D candidates.

The three passes are fresh requests (not three independent models by default).
SAM hints are hidden from first-pass recognition and cannot create a landmark.
All decisions, including uncertain/rejected geometry, remain replayable.
"""
from collections import Counter
import json
from math import isfinite
from pathlib import Path
from time import perf_counter

from ..io import digest, file_digest, read_json, write_json
from ..performance import record_details
from ..mapping.landmark_tiers import is_core_review_category
from ..mapping.object_vocabulary import object_category, normalize_label
from .instance_labeler import (ANNOTATION_PROTOCOL, PROTOCOL, STRUCTURAL_CATEGORIES,
                               annotation_settings_sha256, load_frozen, settings)

ROLES = ("context", "outlined_crop", "dimmed_crop")
OBJECT_TYPES = {"independent_object", "partial_object", "component", "structure",
                "reflection", "mixed", "unclear"}
PHYSICAL = {"independent_object", "partial_object"}
NON_OBJECT = {"component", "structure", "reflection"}
STATUSES = {"confirmed", "uncertain", "rejected"}

COMMON = """You are labeling a measured indoor RGB-D candidate for a navigation map.
Images are ordered by the supplied index and view reference. Each view may have
three images: full scene with red mask boundary, native local crop with the
same boundary, and crop with the outside dimmed. They are the SAME target,
not three objects. Legacy evidence is a sheet with refs printed on it.
Inspect the marked pixels, their shape/texture, local edges and full-scene
relations. Do not name an unmarked nearby object, or guess from mask shape
alone. Consider visibility, clipping, occlusion, real versus reflected/printed
content, and whether views show the same physical object. A real mirror or
picture is an object; the things depicted inside are not extra objects.
A lamp with several bulbs is one fixture. A sofa arm or table leg alone is a
component, whereas a separately movable cushion is a real object. A partially
visible but identifiable whole physical item may be a partial_object.
Do not label mixed unrelated masks as a single object. Walls, floors, ceilings,
baseboards and vents are structural, not independent navigation objects.
Prefer a short ordinary English object noun; use the most specific class that
is actually visible, not speculative attributes or long descriptions.
For confirmed, category must be an independent/partial physical object and
the marked pixels must supply distinctive evidence for that class. Rejected
requires clear component/structure/reflection evidence; uncertainty is not
rejection. Use uncertain with null category for ambiguous or conflicting
evidence; include plausible independent object alternatives if any.
Cite only supplied refs that actually support the decision; use two different
views when both clearly support it, never invent extra evidence.
Return one JSON record in this exact schema, no additional keys:
{"status":"confirmed|uncertain|rejected","category":null,
 "object_type":"independent_object|partial_object|component|structure|reflection|mixed|unclear",
 "alternative_categories":[],
 "evidence_refs":["frame:view"],
 "visual_cues":{"frame:view":"short concrete visible distinguishing feature"}}
Alternative categories are at most three short object nouns, not aliases of
the chosen class. Every cited ref must have its own brief visible cue, not a
confidence score or simply the proposed name. No coordinates or topology.
"""
PRIMARY = COMMON + """
Pass 1: independently recognize this target from the pixels. No external
category hypotheses are available. Examine the full scene and close-up before
deciding; do not infer a category solely from the room."""
REVIEW = COMMON + """
Pass 2: inspect the images yourself before consulting the supplied hypotheses.
SAM text hints and the earlier VLM verdict are fallible candidate evidence,
never truth or independent votes for each image. Compare discriminating visible
features of plausible rival categories. You may confirm, correct, reject, or
remain uncertain, and may propose a category absent from all hypotheses.
If a hint conflicts with the pixels, prefer pixels; if evidence is weak,
do not simply agree with the earlier label. No forced-choice restriction."""
ARBITRATION = COMMON + """
Pass 3: adjudicate disagreement or weak evidence using all supplied views,
including additional viewpoints when present. Independently re-examine the
target, then test the competing explanations against actual visible features.
Check if apparently different categories are separate objects, parts, or a
reflection. Reject incompatible hypotheses; do not vote by model count or SAM
confidence. You may return an unseen category, but uncertain if the evidence
doesn't distinguish candidates."""


def _category(value):
    if not isinstance(value, str) or normalize_label(value) in STRUCTURAL_CATEGORIES:
        return None
    # A generic object description is not an open-vocabulary physical category.
    # In particular, do not turn a copied audit instruction into a map landmark.
    name = normalize_label(value)
    if ("recognizable independent physical object" in name or
            "identifiable physical object" in name or
            name.split()[-1:] in (["object"], ["item"], ["thing"], ["fragment"], ["component"])):
        return None
    cat = object_category(value)
    return cat if cat not in {None, "object", "item", "part", "surface", "reflection",
                              "wall", "floor", "ceiling"} else None


def validate_verdict(value, refs, *, allow_unclear_rejection=False):
    """Strictly validate a single response, including actual view citations."""
    fields = {"status", "category", "object_type", "alternative_categories",
              "evidence_refs", "visual_cues"}
    if not isinstance(value, dict) or not fields <= set(value) <= fields | {"visual_attributes"}:
        raise ValueError("invalid verdict schema")
    status, kind = value["status"], value["object_type"]
    if not isinstance(status, str) or status not in STATUSES or not isinstance(kind, str) or kind not in OBJECT_TYPES:
        raise ValueError("invalid status or object_type")
    category = _category(value["category"])
    if status == "confirmed":
        if kind not in PHYSICAL or category is None:
            raise ValueError("confirmed requires a physical object category")
    elif value["category"] is not None or (
            status == "rejected" and kind not in NON_OBJECT and
            not (allow_unclear_rejection and kind == "unclear" and value["alternative_categories"] == [])):
        raise ValueError("invalid non-confirmed verdict")
    alternatives = value["alternative_categories"]
    if not isinstance(alternatives, list) or len(alternatives) > 3 or any(_category(x) is None for x in alternatives):
        raise ValueError("invalid alternative categories")
    alternatives = list(dict.fromkeys(c for x in alternatives if (c := _category(x)) != category))
    evidence, cues = value["evidence_refs"], value["visual_cues"]
    if (not isinstance(evidence, list) or not evidence or
            any(not isinstance(ref, str) or ref not in refs for ref in evidence) or
            len(evidence) != len(set(evidence)) or not isinstance(cues, dict) or
            set(cues) != set(evidence) or any(not isinstance(x, str) or not x.strip() or len(x) > 240 for x in cues.values())):
        raise ValueError("invalid visual evidence references or cues")
    verdict = {"status": status, "category": category, "object_type": kind,
               "alternative_categories": alternatives, "evidence_refs": evidence,
               "visual_cues": {k:v.strip() for k,v in cues.items()}}
    from .navigation_attachment_policy import attach_visual_attributes
    return attach_visual_attributes(verdict,value.get("visual_attributes",{}),evidence)


def parse_verdict(text, refs):
    text = text.strip()
    if text.startswith(("```json\n", "```\n")) and text.endswith("```"):
        text = text.partition("\n")[2].removesuffix("```").strip()
    return validate_verdict(json.loads(text), refs)


def sam_evidence(instance):
    """Preserve per-mask hypotheses without converting them into class votes."""
    result = []
    for obs in instance.get("attributes", []):
        v = obs["values"]
        hint = v.get("proposal_hint") if v.get("proposal_source") == "text" else None
        candidates = []
        if _category(hint):
            candidates.append({"category": _category(hint), "role": "primary",
                               "score": v["confidence"] if isinstance(v.get("confidence"), (int,float))
                               and isfinite(v["confidence"]) else None})
        for a in v.get("proposal_alternatives", []) if hint else []:
            if isinstance(a, dict) and _category(a.get("category")):
                score = a.get("confidence")
                candidates.append({"category": _category(a["category"]), "role": "alternative",
                                   "score": score if isinstance(score,(int,float)) and isfinite(score) else None})
        reflection = bool(v.get("possible_reflection") or v.get("possible_reflection_hint"))
        if candidates or reflection:
            result.append({"ref": obs["frame"], "candidates": candidates,
                           "possible_reflection": reflection})
    return result


def _layout(root, record, stage, cfg):
    refs = record["views"]
    # Old artifacts retain their exact sheet; never pretend they contain new
    # native-scale evidence. A fresh freeze can recover the separate images.
    if not record.get("view_images"):
        return refs, [str(root/record["image"])], [{"image":1,"role":"legacy_sheet","refs":refs}]
    count = cfg[{"primary":"primary_views","review":"review_views","arbitration":"arbitration_views"}[stage]]
    selected = refs[:count]
    if stage == "review" and len(refs) > count and count > 1:
        # Best anchor plus additional, previously unshown views when available.
        selected = [refs[0], *refs[-(count-1):]]
    images, layout = [], []
    for ref in selected:
        for role in ROLES:
            images.append(str(root/record["view_images"][ref]["images"][role]["path"]))
            layout.append({"image":len(images),"ref":ref,"role":role})
    return selected, images, layout


def _primary_hints(sam):
    return {c["category"] for row in sam for c in row["candidates"] if c["role"] == "primary"}


def _signature(verdict):
    if not verdict or verdict["status"] == "uncertain":
        return None
    if verdict["status"] == "confirmed":
        return ("confirmed", verdict["category"])
    return ("rejected", verdict["object_type"])


def needs_arbitration(primary, review, sam, available_refs):
    p, r = _signature(primary), _signature(review)
    if p is None or r is None or p != r:
        return True
    hints = _primary_hints(sam)
    if p[0] == "confirmed":
        if hints and hints != {p[1]}:
            return True
        if any(row["possible_reflection"] for row in sam):
            return True
        if len(available_refs) > 1 and len(set(primary["evidence_refs"] + review["evidence_refs"])) < 2:
            return True
    elif hints:
        # A SAM whole-object proposal is a reason to recheck a rejection,
        # not a reason to force an object label.
        return True
    return False


def resolve(primary, review, arbitration, sam, *, arbitration_required, require_gpt_core_review):
    """Only a valid corroborated verdict is published; all hypotheses survive."""
    stages = {"primary":primary, "review":review, "arbitration":arbitration}
    valid = {k:v for k,v in stages.items() if v is not None}
    if not valid:
        return None
    categories = set(_primary_hints(sam))
    categories.update(c["category"] for row in sam for c in row["candidates"])
    for v in valid.values():
        if v["category"]:
            categories.add(v["category"])
        categories.update(v["alternative_categories"])
    final = arbitration if arbitration_required else review
    sig = _signature(final)
    agreeing = [k for k,v in valid.items() if sig is not None and _signature(v) == sig]
    if sig is not None and len(agreeing) >= 2:
        refs = list(dict.fromkeys(ref for k in agreeing for ref in valid[k]["evidence_refs"]))
        category = final["category"]
        return {"status":final["status"], "category":category, "object_type":final["object_type"],
                "evidence_refs":refs, "candidate_categories":sorted(categories),
                "supporting_passes":agreeing, "arbitrated":arbitration_required,
                "verification_strength":"multiple_referenced_views" if len(refs) >= 2 else "single_referenced_view",
                # A local VLM consensus is NOT independent expert/GT verification.
                "requires_external_review":bool(require_gpt_core_review and is_core_review_category(category))}
    return {"status":"uncertain","category":None,"object_type":"unclear",
            "evidence_refs":list(dict.fromkeys(ref for v in valid.values() for ref in v["evidence_refs"])),
            "candidate_categories":sorted(categories),"supporting_passes":[],
            "arbitrated":arbitration_required,"reason":"unresolved_visual_disagreement",
            "requires_external_review":False}


def annotate_verified(path, output, config, *, worker_factory):
    path, output = Path(path).resolve(), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frozen, cfg = load_frozen(path), settings(config)
    pending = [eid for eid,r in sorted(frozen["evidence"].items()) if r["views"]]
    hints = {eid:sam_evidence(row) for eid,row in frozen["instances"].items()}
    passes = {stage:{} for stage in ("primary","review","arbitration")}
    audit = {"protocol":PROTOCOL,"annotation_protocol":ANNOTATION_PROTOCOL,
             "settings_sha256":annotation_settings_sha256(config),
             "input_sha256":file_digest(path),"model":cfg["model"],
             "review_model":cfg["review_model"] or cfg["model"],
             "evidence_style":frozen.get("evidence_style","legacy_sheet"),
             "objects":{},"passes":passes,"sam_evidence":hints,"errors":{},
             "stage_errors":{stage:{} for stage in passes},
             "stage_stats":{stage:{"calls":0,"cache_hits":0,"input_tokens":0,"output_tokens":0,
                                    "seconds":0.,"valid":0,"invalid":0} for stage in passes},
             "calls":0,"cache_hits":0,"input_tokens":0,"output_tokens":0,
             "missing_images":sorted(set(frozen["instances"])-set(pending)), "seconds":0.}
    start = perf_counter()
    audit_path = output/"annotation_audit.json"
    write_json(audit_path,audit)

    def checkpoint():
        audit["seconds"] = perf_counter()-start
        write_json(audit_path,audit)

    def run_stage(worker, stage, eids):
        stats, errors = audit["stage_stats"][stage], audit["stage_errors"][stage]
        prompt = {"primary":PRIMARY,"review":REVIEW,"arbitration":ARBITRATION}[stage]
        print(f"VLM {stage}: {len(eids)} instances ({worker.meta.get('model', 'local model')})", flush=True)
        for idx,eid in enumerate(eids):
            refs,images,layout = _layout(path.parent,frozen["evidence"][eid],stage,cfg)
            context = {"instance_id":eid,"image_layout":layout,"allowed_refs":refs}
            if stage != "primary":
                # Hints are raw candidates, never confidence-based decisions.
                context["sam_hypotheses"] = [{"ref":row["ref"],
                    "candidates":[{k:c[k] for k in ("category","role")} for c in row["candidates"]],
                    "possible_reflection":row["possible_reflection"]}
                    for row in hints[eid] if row["ref"] in refs]
                context["prior_verdicts"] = {k:passes[k][eid] for k in
                    ("primary","review") if eid in passes[k] and k != stage}
            base_request = {"images":images,"prompt":prompt+"\nEvidence layout and hypotheses: "+json.dumps(context),
                            "enable_thinking":stage == "arbitration" and cfg["arbitration_thinking"],
                            "max_new_tokens":cfg["arbitration_max_new_tokens"] if stage == "arbitration"
                                else cfg["max_new_tokens"]}
            for attempt in range(2):
                request = dict(base_request)
                if attempt:
                    request["prompt"] += "\nThe previous reply failed JSON/evidence validation. Follow the exact schema and cite only the allowed refs."
                key = digest({"protocol":ANNOTATION_PROTOCOL,"input":audit["input_sha256"],
                              "model":worker.meta,"stage":stage,"request":request})
                cache = output/f"{stage}-{key}.json"
                response = None
                try:
                    saved = read_json(cache)
                    if saved["key"] == key and saved["response_sha256"] == digest(saved["response"]):
                        response = saved["response"]
                except (OSError,ValueError,TypeError,KeyError):
                    pass
                if response is not None:
                    stats["cache_hits"] += 1
                    audit["cache_hits"] += 1
                else:
                    response = worker.call(request)
                    write_json(cache,{"key":key,"response_sha256":digest(response),"response":response})
                    stats["calls"] += 1
                    audit["calls"] += 1
                    stats["seconds"] += response.get("seconds",0.)
                    for field in ("input_tokens","output_tokens"):
                        stats[field] += response[field]
                        audit[field] += response[field]
                try:
                    verdict = parse_verdict(response["text"],refs)
                except (ValueError,TypeError,KeyError,AttributeError) as error:
                    errors[eid] = str(error)
                    continue
                passes[stage][eid] = verdict
                errors.pop(eid,None)
                break
            if eid in passes[stage]:
                stats["valid"] += 1
            else:
                stats["invalid"] += 1
            # Raw responses are atomically written per call; avoid rewriting
            # an ever-growing full audit on every shared-disk request.
            if (idx+1) % cfg["checkpoint_every"] == 0:
                checkpoint()
                print(f"VLM {stage}: {idx+1}/{len(eids)}, "
                      f"{stats['valid']} valid, {stats['cache_hits']} cached", flush=True)
        checkpoint()
        print(f"VLM {stage} complete: {stats['valid']} valid, {stats['invalid']} invalid, "
              f"{stats['calls']} calls, {stats['cache_hits']} cached", flush=True)

    def worker_for(model, log):
        return worker_factory(cfg["model_python"],"instance-label",
                    Path(cfg["model_root"])/model,output/log,timeout=cfg["timeout_s"])

    def review_and_arbitrate(worker):
        audit["review_model_meta"] = worker.meta
        run_stage(worker,"review",pending)
        queue = [eid for eid in pending if needs_arbitration(passes["primary"].get(eid),
                    passes["review"].get(eid),hints[eid],frozen["evidence"][eid]["views"])]
        audit["arbitration_count"] = len(queue)
        run_stage(worker,"arbitration",queue)
        return set(queue)

    arbitration_ids = set()
    if pending:
        with worker_for(cfg["model"],"model.log") as worker:
            audit["model_meta"] = worker.meta
            run_stage(worker,"primary",pending)
            if audit["review_model"] == cfg["model"]:
                arbitration_ids = review_and_arbitrate(worker)
        if audit["review_model"] != cfg["model"]:
            # Never hold two large model weights on the GPU simultaneously.
            with worker_for(audit["review_model"],"review-model.log") as worker:
                arbitration_ids = review_and_arbitrate(worker)
    for eid in pending:
        final = resolve(passes["primary"].get(eid),passes["review"].get(eid),
                        passes["arbitration"].get(eid),hints[eid],
                        arbitration_required=eid in arbitration_ids,
                        require_gpt_core_review=cfg["require_gpt_core_review"])
        if final is not None:
            audit["objects"][eid] = final
    audit["errors"] = {eid:{stage:errors[eid] for stage,errors in audit["stage_errors"].items() if eid in errors}
                       for eid in sorted({eid for errors in audit["stage_errors"].values() for eid in errors})}
    audit["counts"] = dict(Counter(r["status"] for r in audit["objects"].values()))
    audit["unresolved"] = sorted(set(frozen["instances"])-set(audit["objects"]))
    audit["coverage"] = {"total_instances":len(frozen["instances"]),"renderable":len(pending),
                         "confirmed":audit["counts"].get("confirmed",0),
                         "needs_review":sum(r["requires_external_review"] for r in audit["objects"].values()),
                         "sam_hint_instances":sum(bool(_primary_hints(s)) for s in hints.values()),
                         "legacy_sheet_instances":sum(not frozen["evidence"][eid].get("view_images") for eid in pending)}
    checkpoint()
    record_details("vlm_annotation",{k:audit[k] for k in ("model","review_model","calls","cache_hits",
                   "input_tokens","output_tokens","seconds","counts","coverage","stage_stats")})
    return audit

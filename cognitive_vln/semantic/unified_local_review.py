"""One independent SAM verification per conversation, even during batched generation."""
import json

from ..io import write_json
from .local_category_agreement import gpt_category

PROTOCOL = "sam_single_target_verification_v4"
OBJECT_PROMPT = """Verify one SAM candidate using only its red marked regions across all views.
The proposed category is a hypothesis. Inspect the evidence before deciding.
Images are numbered from 1. view_pairs gives view reference, context and crop.
Survey pages and legacy sheets give image number and references. Cyan is context only.
First assess clarity across ALL views without relying on the proposed label.
Use clear only if visible features in one or more views distinguish the target
from plausible alternatives or clearly establish non_object. Size and sharpness
alone are insufficient. Use unclear if the combined evidence lacks distinctive
features, including when only a generic surface, edge or fragment is visible.
Use uncertain for borderline visual evidence. If clarity is unclear or uncertain,
set category_correct to uncertain and corrected_category to null.
If only the name is ambiguous, use clear with category_correct uncertain.
Always report the three independent checks below as well. Use uncertain for
each check you cannot assess. Never infer a category from an unclear view.
category_correct: does the proposed category describe the marked object?
Use correct for a fitting name, incorrect for a different identifiable category,
non_object only if all views clearly show background, reflection, depiction or noise.
For incorrect give the correct short English physical noun in corrected_category.
Otherwise set corrected_category to null. Never guess.
mask_correct: do the outlines cover the important visible parts of one target without substantial contamination? Ignore minor edge errors.
If incorrect, list exact bad view references in invalid_views. Otherwise leave it empty.
instance_consistent: do the views show the same physical instance?
Use correct, incorrect or uncertain for each check. Use uncertain whenever evidence
is insufficient. Do not supply coordinates, explanations or other objects.
"""

REFLECTION_CHECK = (
    "These overlaps are only hints. The two masks may describe the same physical object. "
    "Distinguish a reflected image from a real object in front of or visible through glass. "
    "Use non_object if all views clearly show only reflections. For mixed views, mark "
    "mask_correct incorrect and list clearly reflected views in invalid_views. "
    "Use uncertain when indistinguishable."
)

CHECKS = ("category_correct", "mask_correct", "instance_consistent")
ANSWERS = {"correct": True, "incorrect": False, "uncertain": None}


def object_schema():
    fields = {"clarity": {"enum": ["clear", "unclear", "uncertain"]}}
    fields.update({k: {"enum": list(ANSWERS)} for k in CHECKS})
    fields["category_correct"]["enum"].append("non_object")
    fields["corrected_category"] = {"type": ["string", "null"], "maxLength": 64}
    fields["invalid_views"] = {"type": "array", "items": {"type": "string"}}
    return {"type": "object", "properties": fields, "required": list(fields),
            "additionalProperties": False}


def reflection_context(instance, refs):
    """Limit optical warnings to the marked target and views actually shown."""
    candidates = {}
    for obs in instance.get("attributes", []):
        values = obs["values"]
        ref = obs["frame"]
        if ref in refs and (values.get("possible_reflection") or values.get("possible_reflection_hint")):
            candidates.setdefault(ref, set()).update(values.get("reflection_sources", []))
    if not candidates:
        return {}
    return {
        "possible_reflectors_by_view": {ref: sorted(types) for ref, types in candidates.items()},
        "reflection_check": REFLECTION_CHECK,
    }


def max_mask_fraction(instance):
    """Use foreground area on the original RGB grid, never the crop bounds."""
    from ..pipeline.world import rgb_mask_area
    areas = []
    for obs in instance.get("attributes", []):
        v = obs.get("values", {})
        fraction = v.get("mask_rgb_area_fraction")
        if fraction is None and v.get("rgb_width") and v.get("rgb_height"):
            size = (v["rgb_width"], v["rgb_height"])
            pixels = v.get("mask_rgb_pixels")
            fraction = (pixels / (size[0] * size[1]) if pixels is not None
                        else rgb_mask_area(v.get("polygon", []), size)[1])
        if type(fraction) in (int, float) and 0 <= fraction <= 1:
            areas.append(fraction)
    return max(areas, default=None)


def parse_verdict(row, proposed, refs, *, area=None, large_threshold=0.10):
    if not isinstance(row, dict):
        raise ValueError("expected one SAM verdict")
    clarity = row.get("clarity")
    if clarity not in ("clear", "unclear", "uncertain"):
        raise ValueError("missing or invalid Qwen clarity")
    non_object = row.get("category_correct") == "non_object"
    checks = {k: ANSWERS.get(row.get(k)) if isinstance(row.get(k), str) else None for k in CHECKS}
    if non_object:
        checks["category_correct"] = False
    # An uncertain answer is terminal even with a stray name or malformed refs.
    uncertain = None in checks.values() or set(row) != set(object_schema()["properties"])
    bad = row.get("invalid_views")
    if (not isinstance(bad, list) or not all(isinstance(r, str) for r in bad)
            or len(set(bad)) != len(bad) or set(bad) - set(refs)):
        uncertain, bad = True, []
    correction = row.get("corrected_category")
    label = proposed
    if checks["category_correct"] is False and not non_object and not uncertain:
        try:
            label = gpt_category(correction)
        except (TypeError, ValueError):
            label = None
        if not label or len(label) > 64 or label == proposed:
            uncertain = True
    elif correction is not None:
        uncertain = True
    if not non_object:
        uncertain |= (not proposed or checks["instance_consistent"] is not True
                      or bool(bad) != (checks["mask_correct"] is False)
                      or not set(refs) - set(bad))
    status = "uncertain" if uncertain else "rejected" if non_object else "confirmed"
    quality_action = None
    if clarity != "clear":
        bad = []
        status = "uncertain"
        if clarity == "unclear":
            if area is None:
                quality_action = "missing_mask_area"
            elif area >= large_threshold:
                quality_action = "large_unclear_mask"
            else:
                status = "rejected"
                quality_action = "unrecognizable"
        uncertain = status == "uncertain"
    confirmed = status == "confirmed"
    return {"clarity": clarity, "max_mask_fraction": area, "quality_action": quality_action,
            "status": status, "category": label if confirmed else None,
            "qwen_category": label if confirmed else None, "proposed_category": proposed,
            "corrected_category": correction if confirmed else None,
            "validation_protocol": PROTOCOL, "checks": checks,
            "category_agreement": ("exact" if label == proposed else "corrected") if confirmed else status,
            "object_type": "independent_object" if confirmed else "unclear",
            "alternative_categories": [], "issues": ["weak_evidence"] if uncertain else [],
            "suspect_refs": bad if uncertain else [], "invalid_views": bad,
            "remove_refs": {r: "incorrect outline" for r in bad} if confirmed else {},
            "judged_refs": list(refs), "evidence_refs": [r for r in refs if r not in bad],
            "evidence_ref_source": "provided_views", "visual_cues": {}}


def review_unified(worker, path, frozen, pending, cfg, proposals, local, cache, stats, output, errors):
    from .landmark_mapping import (_batch_evidence, compact_validation_context, decode_json,
                                   cached_review_batch)
    from .group_identity_review import deduplicate_images
    from .offline_review_batching import local_batches
    from .review_ledger import active_review_ledger, review_fingerprint, reuse, remember
    ledger = active_review_ledger()
    threshold = cfg["large_mask_area_fraction"]
    batch_size = cfg.get("landmark_local_batch_size") or cfg["batch_size"]
    for group in local_batches(frozen, pending, cfg, batch_size):
        items = {}
        for eid in group:
            name = proposals[eid]["proposed_category"]
            if not name:
                errors[eid] = "missing SAM category"
                continue
            refs, images, context = _batch_evidence(frozen, path, [eid], cfg["review_views"],
                survey=True, include_projected_context="risk")
            images = deduplicate_images(images, context)
            evidence = compact_validation_context(context, include_metric=False)[eid]
            evidence.update(reflection_context(frozen["instances"][eid], refs[eid]))
            prompt = OBJECT_PROMPT + json.dumps({"proposed_category": name, "views": evidence},
                                                ensure_ascii=False, separators=(",", ":"))
            area = max_mask_fraction(frozen["instances"][eid])
            key = review_fingerprint(frozen["instances"][eid], refs[eid], images, context[eid],
                "qwen_mask_category", prompt, worker.meta, {"validation_protocol": PROTOCOL, "area": area, "large_threshold": threshold}) if ledger is not None else None
            hit = reuse(ledger, key)
            if hit is not None:
                local[eid] = hit
                stats["review_ledger_hits"] += 1
                continue
            req = {"images": images, "prompt": prompt, "enable_thinking": False,
                   "max_new_tokens": cfg["landmark_audit_max_new_tokens"], "json_schema": object_schema()}
            items[eid] = (req, refs[eid], name, key, area)
            stats["validation_requests_planned"] += 1
            stats["validation_images_total"] += len(images)
            stats["validation_images_max"] = max(stats["validation_images_max"], len(images))
            stats["validation_instances_max"] = 1
            stats["validation_observation_refs_max"] = max(stats["validation_observation_refs_max"], len(refs[eid]))
        answers = cached_review_batch(worker, {k: v[0] for k,v in items.items()}, cache, stats)
        for eid, (_, refs, name, key, area) in items.items():
            try:
                response = answers[eid]
                if response.get("reached_token_cap"):
                    stats["validation_token_cap"] += 1
                    raise ValueError("incomplete SAM verdict")
                verdict = parse_verdict(decode_json(response["text"]), name, refs,
                                        area=area, large_threshold=threshold)
            except (ValueError, TypeError, KeyError) as error:
                errors[eid] = str(error)
                continue
            local[eid] = verdict
            remember(ledger, key, verdict, review_type="qwen_mask_category", model=worker.meta, refs=refs)
        write_json(output/"landmark_review_progress.json", {"reviewed": list(local), "errors": errors})
    print(f"Qwen SAM verification: {len(pending)} targets, {len(errors)} missing verdicts", flush=True)


def resolve_decisions(frozen, local, ids, repairs):
    from .observation_repair import repair_plan
    reasons = {eid: [] for eid in ids}
    for eid in ids:
        v = local.get(eid)
        if not v:
            reasons[eid].append("missing_or_invalid_qwen_verdict")
        elif v["status"] == "uncertain":
            reasons[eid].append(v.get("quality_action") or "qwen_uncertain")
        elif v.get("remove_refs"):
            try:
                repairs[eid] = repair_plan(frozen["instances"][eid], frozen["evidence"][eid],
                                           v, v["judged_refs"])
            except (ValueError, TypeError, KeyError):
                v.update(status="uncertain", category=None, issues=["weak_evidence"],
                         suspect_refs=v["invalid_views"])
                reasons[eid].append("unresolved_observation_repair")
    return reasons

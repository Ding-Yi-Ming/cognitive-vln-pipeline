"""Freeze category-free RGB-D instances; annotate them with an independent local VLM.

The frozen artifact and its visual sheets are model-independent, reusable by
both Qwen3.8-27B and Qwen3.5-9B. Unresolved entities stay in the audit, not in
the active semantic graph. Semantic inference cannot modify metric geometry.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from ..io import digest, file_digest, read_json, write_json
from ..run_identity import code_revision, require_current_revision
from ..sam31_detector import UNLABELED, segmentation_mode
from ..worker import ModelWorker
from ..performance import timed, record_details
from ..pipeline.material_risk import reviewed_point_allowed
from ..pipeline.point_landmarks import point_only
from ..pipeline.teacher import DEFAULT_GPT_MODEL
from ..mapping.object_vocabulary import object_category, normalize_label
from .targeted_object_review import panel

# The frozen geometry contract is used only within the producing code revision.
PROTOCOL = "sam31_geometry_then_vlm_v1"
ANNOTATION_PROTOCOL = "sam31_vlm_evidence_review_v2"
EVIDENCE_STYLE = "separate_context_outline_dimmed_crop_v2"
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


def use_qwen_label_model(config, model):
    labeling = config.setdefault("instance_labeling", {})
    labeling.pop("landmark_reviewer", None)
    labeling["model"] = model


def settings(config):
    cfg = {"model": MODELS[0], "model_python": ".model/bin/python",
           "model_root": "models", "batch_size": 4, "views_per_instance": 5,
           "context_resolution": 648, "crop_resolution": 768,
           "max_new_tokens": 1024, "timeout_s": 900,
           "strategy": "verified", "review_model": None, "primary_views": 3,
           "review_views": 3, "arbitration_views": 5,
           "arbitration_thinking": True, "arbitration_max_new_tokens": 4096,
           "require_gpt_core_review": True, "checkpoint_every": 16,
           "discovery_max_new_tokens": 128, "landmark_audit_max_new_tokens": 4096,
           "landmark_local_response": "validate", "landmark_local_batch_size": None,
           "landmark_gpt_review": True, "landmark_gpt_model": DEFAULT_GPT_MODEL,
           "landmark_gpt_max_new_tokens": None, "landmark_gpt_timeout_s": 180,
           "identity_group_review": True, "pre_review_geometry_merge": True,
           "near_visual_premerge": True,
           "native_incremental_supplement": True,
           "reuse_online_semantics": False, "landmark_local_max_images": None,
           "risk_based_gpt_review": False, "unified_local_review": False,
           "large_mask_area_fraction": 0.10,
           **config.get("instance_labeling", {})}
    threshold = cfg["large_mask_area_fraction"]
    if type(threshold) not in (int, float) or not 0 < threshold <= 1:
        raise ValueError("invalid instance_labeling.large_mask_area_fraction")
    if cfg["model"] not in MODELS:
        raise ValueError("instance_labeling.model must be Qwen3.8-27B or Qwen3.5-9B")
    if cfg["strategy"] not in {"verified", "single_pass", "landmark"}:
        raise ValueError("invalid instance_labeling.strategy")
    reviewer = cfg.get("landmark_reviewer", "qwen_then_gpt")
    if reviewer not in {"gpt", "qwen_then_gpt"}:
        raise ValueError("invalid instance_labeling.landmark_reviewer")
    if cfg["strategy"] == "landmark" and reviewer == "gpt" and not cfg["landmark_gpt_review"]:
        raise ValueError("GPT landmark review requires landmark_gpt_review")
    # Historical run configs can be replayed, but letter-constrained decoding is retired.
    if cfg["landmark_local_response"] in {"choice", "compact", "json"}:
        cfg["landmark_local_response"] = "validate"
    if cfg["landmark_local_response"] != "validate":
        raise ValueError("invalid instance_labeling.landmark_local_response")
    if cfg["landmark_local_batch_size"] is not None and (
            type(cfg["landmark_local_batch_size"]) is not int or cfg["landmark_local_batch_size"] <= 0):
        raise ValueError("invalid instance_labeling.landmark_local_batch_size")
    if cfg["landmark_local_max_images"] is not None and (
            type(cfg["landmark_local_max_images"]) is not int or cfg["landmark_local_max_images"] <= 0):
        raise ValueError("invalid instance_labeling.landmark_local_max_images")
    for key in ("reuse_online_semantics","risk_based_gpt_review","unified_local_review"):
        if type(cfg[key]) is not bool:
            raise ValueError(f"invalid instance_labeling.{key}")
    if cfg["review_model"] is not None and cfg["review_model"] not in MODELS:
        raise ValueError("invalid instance_labeling.review_model")
    if not isinstance(cfg["landmark_gpt_model"], str) or not cfg["landmark_gpt_model"].strip():
        raise ValueError("invalid instance_labeling.landmark_gpt_model")
    if cfg["landmark_gpt_max_new_tokens"] is not None and (
            type(cfg["landmark_gpt_max_new_tokens"]) is not int or cfg["landmark_gpt_max_new_tokens"] <= 0):
        raise ValueError("invalid instance_labeling.landmark_gpt_max_new_tokens")
    if type(cfg["landmark_gpt_timeout_s"]) is not int or cfg["landmark_gpt_timeout_s"] <= 0:
        raise ValueError("invalid instance_labeling.landmark_gpt_timeout_s")
    for key in ("arbitration_thinking", "require_gpt_core_review", "landmark_gpt_review", "identity_group_review", "pre_review_geometry_merge", "near_visual_premerge", "native_incremental_supplement"):
        if type(cfg[key]) is not bool:
            raise ValueError(f"invalid instance_labeling.{key}")
    for key in ("batch_size", "views_per_instance", "context_resolution",
                "crop_resolution", "max_new_tokens", "timeout_s",
                "primary_views", "review_views", "arbitration_views",
                "arbitration_max_new_tokens", "checkpoint_every",
                "discovery_max_new_tokens", "landmark_audit_max_new_tokens"):
        if type(cfg[key]) is not int or cfg[key] <= 0:
            raise ValueError(f"invalid instance_labeling.{key}")
    return cfg


def annotation_settings_sha256(config):
    cfg = settings(config)
    payload = {"annotation_protocol": ANNOTATION_PROTOCOL, "settings": cfg}
    if cfg["strategy"] == "landmark":
        # The same model/config with changed visual instructions is a different
        # semantic map. Prompt text already participates in per-request caching.
        from .local_category_agreement import PROTOCOL as AGREEMENT_PROTOCOL, COMPATIBLE_PAIRS, REVIEW_CLASSES
        payload["local_category_agreement"] = {"protocol": AGREEMENT_PROTOCOL, "vocabulary": REVIEW_CLASSES,
                                               "compatible_pairs": sorted(sorted(p) for p in COMPATIBLE_PAIRS)}
        from .landmark_mapping import (FIXED_DETECTION_PROTOCOL,
                                       VALIDATION_PROTOCOL, VALIDATION_INPUT_PROTOCOL, VALIDATION_PROMPT, GPT_REPAIR_PROMPT, GPT_ROUTING_PROTOCOL, MIXED_RECOVERY_PROMPT)
        from .cross_category_review import (PROTOCOL as CONFLICT_PROTOCOL, PROMPT as CONFLICT_PROMPT,
                                            GEOMETRY_IDENTITY_PROTOCOL)
        from .identity_containment import IDENTITY_CONTAINMENT, OBSERVATION_INHERITANCE_CONTAINMENT
        from .instance_view_selection import PROTOCOL as VIEW_PROTOCOL
        payload["instance_view_protocol"] = VIEW_PROTOCOL
        if cfg["reuse_online_semantics"]:
            from .online_review_reuse import PROTOCOL as ONLINE_REUSE_PROTOCOL
            payload["online_semantic_reuse_protocol"]=ONLINE_REUSE_PROTOCOL
        if cfg["pre_review_geometry_merge"]:
            from .pre_review_geometry import PROTOCOL as PRE_REVIEW_PROTOCOL
            payload["pre_review_geometry_protocol"] = PRE_REVIEW_PROTOCOL
            if config.get("mapping",{}).get("render_primary_instances",False):
                from .pre_review_cross_source import PROTOCOL as CROSS_PRE_PROTOCOL
                from .near_identity_premerge import PROTOCOL as NEAR_PROTOCOL, WITHIN_M, CROSS_M
                payload["pre_review_cross_source_protocol"]=digest({"protocol":CROSS_PRE_PROTOCOL,
                    "near_protocol":NEAR_PROTOCOL,"within_m":WITHIN_M,"cross_m":CROSS_M})
        if config.get("mapping",{}).get("render_primary_instances",False):
            from .cross_source_identity import PAIR_PROMPT
            payload["render_primary_instances"] = True
            if cfg["native_incremental_supplement"]:
                from .native_incremental import (PROTOCOL as NATIVE_PROTOCOL, COVERAGE_DISTANCE_M,
                                                 POSITION_DISTANCE_M, POINT_POSITION_DISTANCE_M)
                payload["native_incremental_supplement"]={"protocol":NATIVE_PROTOCOL,
                    "distance_m":COVERAGE_DISTANCE_M,"position_distance_m":POSITION_DISTANCE_M,
                    "point_position_distance_m":POINT_POSITION_DISTANCE_M,
                    "containment":IDENTITY_CONTAINMENT}
            if cfg["identity_group_review"]:
                from .group_identity_review import PROTOCOL as GROUP_PROTOCOL, PROMPT as GROUP_PROMPT, MAX_MEMBERS
                payload["source_identity_protocol"] = digest({"protocol":GROUP_PROTOCOL,
                    "prompt":GROUP_PROMPT,"max_members":MAX_MEMBERS})
            else:
                payload["source_identity_protocol"] = digest({"protocol":"render_primary_identity_v1",
                    "prompt":PAIR_PROMPT.replace("drawn on different image sources","drawn on the same or different image sources")})
        if cfg["unified_local_review"]:
            from .unified_local_review import PROTOCOL as UNIFIED_PROTOCOL, OBJECT_PROMPT, REFLECTION_CHECK, object_schema
            payload["unified_local_review"] = digest({"protocol":UNIFIED_PROTOCOL,"objects":OBJECT_PROMPT,
                                                      "reflection_check":REFLECTION_CHECK,"schema":object_schema()})
        payload["cross_category_review"] = digest({"protocol":CONFLICT_PROTOCOL,"prompt":CONFLICT_PROMPT,
                                                  "final_protocol":GEOMETRY_IDENTITY_PROTOCOL,
                                                  "containment":IDENTITY_CONTAINMENT,
                                                  "observation_inheritance_containment":OBSERVATION_INHERITANCE_CONTAINMENT})
        from .mixed_instance_recovery import PROTOCOL as MIXED_RECOVERY_PROTOCOL
        payload["mixed_recovery"] = {"protocol":MIXED_RECOVERY_PROTOCOL, "prompt":MIXED_RECOVERY_PROMPT}
        from .observation_repair import REPAIR_PROTOCOL
        payload["observation_repair_protocol"] = REPAIR_PROTOCOL
        payload["gpt_routing_protocol"] = GPT_ROUTING_PROTOCOL
        payload["landmark_prompt_sha256"] = digest({
            "detection_protocol": FIXED_DETECTION_PROTOCOL,
            "validation_protocol": VALIDATION_PROTOCOL, "validation_input_protocol": VALIDATION_INPUT_PROTOCOL, "validation": VALIDATION_PROMPT, "repair":GPT_REPAIR_PROMPT})
    return digest(payload)


def automatic_mode(mapping):
    """Legacy predicate for the pure point-grid baseline."""
    return segmentation_mode(mapping) == "automatic"


def representative_observations(row, *, challenge=False, risks=None):
    """Rank clear depth-backed observations; prefer distinct viewing angles."""
    from ..pipeline.surface_voxels import GRAPH_FIELD, decode_surface
    chosen, candidates = [], {}
    observations = row.get("attributes", [])
    surface = set().union(*(decode_surface(obs["values"].get(GRAPH_FIELD) or "")
                           for obs in observations if not obs["values"].get("possible_reflection")))
    seen_surface = set()
    for obs in observations:
        v = obs["values"]
        ref, poly = obs["frame"], v.get("polygon")
        if ref not in row["views"] or not isinstance(poly, list) or len(poly) < 3:
            continue
        if any(not isinstance(p, (list, tuple)) or len(p) != 2 or
               any(not isinstance(x, (int,float)) or not isfinite(x) or not 0 <= x <= 1
                   for x in p) for p in poly):
            continue
        n = v.get("depth_supported_pixels", 0)
        if n < 5 and v.get("localization_mode") != "semantic_point_only_v1":
            continue
        # Prefer actual visible support and non-clipped, range-backed masks.
        # Text proposals break ties, never outrank a substantially clearer view.
        fraction = min(1., n/max(1, v.get("mask_pixels", n)))
        clipped = any(x <= .01 or x >= .99 or y <= .01 or y >= .99 for x,y in poly)
        quality = (min(n, 20000)/20000.)**.5 * fraction * (.70 if clipped else 1.)
        if v.get("localization_mode") == "semantic_point_only_v1":
            quality = float(v.get("confidence", 0.)) * (.70 if clipped else 1.)
        observed = decode_surface(v.get(GRAPH_FIELD) or "") if not v.get("possible_reflection") else frozenset()
        if surface:
            # Complete far views should outrank very large but clipped close-ups.
            coverage = len(observed) / len(surface)
            quality = .65*coverage + .35*quality
        # The original outline is still shown to the reviewer; prefer a
        # mask that actually covers the retained surface with less pollution.
        refined = v.get("fusion_surface_refinement")
        if refined:
            quality *= refined["retained_cells"] / max(1, refined["original_cells"])
        rank = (quality, v.get("proposal_source") == "text", n, v.get("confidence", 0))
        direction = None
        if v.get("camera_xyz") is not None and v.get("center_xyz") is not None:
            d = np.asarray(v["camera_xyz"])-np.asarray(v["center_xyz"])
            if np.linalg.norm(d) > 1e-6:
                direction = d/np.linalg.norm(d)
        if ref not in candidates or rank > candidates[ref][0]:
            candidates[ref] = (rank, direction, poly, observed)
    while candidates:
        def key(ref):
            rank, direction, _, observed = candidates[ref]
            diversity = min((1-float(np.dot(direction, d)) for _,d,_ in chosen
                             if direction is not None and d is not None), default=1.)
            if surface:
                novelty = len(observed - seen_surface) / len(surface)
                return (rank[0] + .35*novelty + .05*(diversity >= .13), rank, diversity, ref)
            return (diversity >= .13, rank, diversity, ref)
        ref = max(candidates, key=key)
        _, direction, poly, observed = candidates.pop(ref)
        seen_surface.update(observed)
        chosen.append((ref, direction, poly))
    ordered=[(ref,poly) for ref,_,poly in chosen]
    if challenge and len(ordered)>2:
        from .observation_repair import surface_risks, selected_index
        risks=surface_risks(row) if risks is None else risks
        def risk(item):
            i=selected_index(row,*item)
            r=risks.get(i,{})
            return (r.get("unique_fraction",0),r.get("unique_voxels",0))
        suspect=max(ordered,key=risk)
        if risk(suspect)[1]>0:
            ordered.remove(suspect)
            ordered.insert(1,suspect)
    return ordered


@timed("freeze_semantic_instances")
def freeze_instances(entities, image_for, output, config, *, identity, metadata, view_catalog=None):
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    sheets = root/"instance_label_evidence"
    sheets.mkdir(exist_ok=True)
    cfg = settings(config)
    records = {}
    projected, projection_report = {}, None
    if cfg["strategy"]=="landmark" and view_catalog is not None:
        from .instance_view_selection import best_projected_contexts
        cameras, depth_for = view_catalog
        projected, projection_report = best_projected_contexts(entities,cameras,depth_for)
        projection_report["failed_images"] = []
    items=sorted(entities.items())
    if any(row["category"] != UNLABELED for _,row in items):
        raise ValueError("cannot freeze a semantically pre-labeled instance")
    workers=config.get("mapping",{}).get("semantic_evidence_workers",4)
    if type(workers) is not int or not 1<=workers<=8:
        raise ValueError("mapping.semantic_evidence_workers must be an integer in [1, 8]")

    def render(item):
        eid,row=item
        failed_image=None
        actual, panels, view_images = [], [], {}
        from .observation_repair import selected_index, observation_key, surface_risks
        risks=surface_risks(row) if cfg["strategy"]=="landmark" else {}
        ordered=representative_observations(row,challenge=cfg["strategy"]=="landmark",risks=risks)
        for ref, poly in ordered:
            try:
                source = image_for(ref)
                full, crop, details, outline = panel(source, poly, cfg["context_resolution"],
                    cfg["crop_resolution"], dim_crop_background=True, include_undimmed_crop=True)
            except (OSError, KeyError, ValueError):
                continue
            paths = {}
            for role, im in (("context", full), ("outlined_crop", outline), ("dimmed_crop", crop)):
                path = sheets/f"{eid}-{len(actual):02d}-{role}.jpg"
                im.save(path, quality=95)
                paths[role] = {"path": str(path.relative_to(root)), "sha256": file_digest(path)}
            view_images[ref] = {"images": paths, "native_pixels": details["source_pixels"],
                                "native_crop_pixels": details["native_crop_pixels"]}
            index=selected_index(row,ref,poly)
            if index is not None:
                view_images[ref].update(observation_index=index,
                    observation_key=observation_key(row["attributes"][index]),
                    surface_risk=risks.get(index,{}))
            actual.append(ref)
            panels.append((full,crop))
            if len(actual) == cfg["views_per_instance"]:
                break
        record = {"views": actual, "view_images": view_images}
        if cfg["strategy"]=="landmark":
            from .observation_repair import survey_evidence
            survey,pages=survey_evidence(row,ordered,image_for,sheets,eid,actual[:cfg["review_views"]],risks)
            for page in pages:
                page["path"]=str(Path(page["path"]).relative_to(root))
            record.update(survey_views=survey,survey_pages=pages)
            if eid in projected:
                from .instance_view_selection import save_projected_context
                try:
                    context=save_projected_context(eid,projected[eid],image_for,sheets,cfg["context_resolution"])
                    context["path"]=str((sheets/context["path"]).relative_to(root))
                    record["projected_contexts"]=[context]
                except (OSError,ValueError,KeyError) as exc:
                    failed_image={"id":eid,"reason":str(exc)}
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
        return eid,record,failed_image

    # Only disjoint entity-specific files are written by workers. Publish
    # records and projection failures in the same stable order as serial mode.
    def collect(results):
        for eid,record,failed_image in results:
            records[eid]=record
            if failed_image is not None:
                projection_report["failed_images"].append(failed_image)
    evidence_started=perf_counter()
    if workers==1 or len(items)<2:
        collect(map(render,items))
    else:
        with ThreadPoolExecutor(max_workers=workers,thread_name_prefix="instance-evidence") as executor:
            # Limit queued work and simultaneous full-resolution image memory.
            for offset in range(0,len(items),2*workers):
                collect(executor.map(render,items[offset:offset+2*workers]))
    evidence_seconds=perf_counter()-evidence_started
    artifact = {"protocol": PROTOCOL, "identity": identity, "metadata": metadata,
                "code_revision":code_revision(),
                "instances": entities, "evidence": records, "evidence_style":EVIDENCE_STYLE}
    recovery_started=perf_counter()
    if cfg["strategy"]=="landmark" and view_catalog is not None:
        from .mixed_instance_recovery import capture_recovery_views
        refs = {ref for rec in records.values() for ref in
                set(rec.get("view_images",{})) | set(rec.get("survey_views",{}))}
        refs.update(obs["frame"] for row in entities.values() if point_only(row)
                    for obs in row["attributes"])
        artifact["recovery_views"] = capture_recovery_views(view_catalog,image_for,refs)
    if projection_report is not None:
        projection_report["saved"]=sum(len(r.get("projected_contexts",[])) for r in records.values())
        artifact["projection_report"]=projection_report
        write_json(root/"instance_view_selection_audit.json",projection_report)
    recovery_seconds=perf_counter()-recovery_started
    path = root/"frozen_instances.json"
    write_json(path, artifact)
    pipeline_report={"workers":min(workers,max(1,len(items))),"instances":len(items),
                     "visual_evidence_seconds":evidence_seconds,"recovery_views_seconds":recovery_seconds,
                     "projection_seconds":projection_report["seconds"] if projection_report else 0.}
    write_json(root/"instance-evidence-pipeline.json",pipeline_report)
    record_details("instance_evidence_pipeline",pipeline_report)
    return path


def load_frozen(path, *, identity=None):
    path = Path(path).resolve()
    frozen = read_json(path)
    require_current_revision(frozen)
    if frozen.get("protocol") != PROTOCOL or (
            identity is not None and frozen.get("identity") != identity):
        raise ValueError("frozen instances do not belong to the current source capture")
    if set(frozen["instances"]) != set(frozen["evidence"]):
        raise ValueError("incomplete instance evidence manifest")
    for eid, rec in frozen["evidence"].items():
        row = frozen["instances"][eid]
        if row["category"] != UNLABELED or not set(rec["views"]) <= set(row["views"]):
            raise ValueError("invalid frozen instance or view provenance")
        if rec.get("cross_source_supplements"):
            from .pre_review_cross_source import validate_supplements
            validate_supplements(rec,path.parent)
        if rec["views"]:
            image = (path.parent/rec["image"]).resolve()
            if path.parent not in image.parents or file_digest(image) != rec["image_sha256"]:
                raise ValueError("frozen instance evidence changed")
        seen_projected=set()
        for context in rec.get("projected_contexts",[]):
            image=(path.parent/context["path"]).resolve()
            ref=context["ref"]
            if (context.get("kind")!="depth_supported_projection_context_only" or
                ref in row["views"] or ref in seen_projected or
                not 0<float(context["coverage"])<=1 or
                not 0<int(context["visible_voxels"])<=int(context["total_voxels"]) or
                int(context["visible_pixels"])<3 or
                len(context.get("source_sha256",""))!=64 or
                path.parent not in image.parents or file_digest(image)!=context["sha256"]):
                raise ValueError("invalid frozen projected context")
            seen_projected.add(ref)
        for page in rec.get("survey_pages",[]):
            image=(path.parent/page["path"]).resolve()
            if path.parent not in image.parents or file_digest(image)!=page["sha256"]:
                raise ValueError("frozen survey evidence changed")
            if not set(page["refs"]) <= set(rec.get("survey_views",{})):
                raise ValueError("invalid frozen survey references")
        if "view_images" in rec or frozen.get("evidence_style") == EVIDENCE_STYLE:
            image_sets = rec.get("view_images", {})
            if set(image_sets) != set(rec["views"]):
                raise ValueError("incomplete per-view evidence")
            for entry in image_sets.values():
                if set(entry["images"]) != {"context", "outlined_crop", "dimmed_crop"}:
                    raise ValueError("incomplete visual evidence formats")
                for value in entry["images"].values():
                    image = (path.parent/value["path"]).resolve()
                    if path.parent not in image.parents or file_digest(image) != value["sha256"]:
                        raise ValueError("frozen per-view evidence changed")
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


def _annotate_single_pass(path, output, config, *, worker_factory=ModelWorker):
    path, output = Path(path).resolve(), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frozen = load_frozen(path)
    cfg = settings(config)
    pending = [eid for eid, r in sorted(frozen["evidence"].items()) if r["views"]]
    audit = {"protocol":PROTOCOL,"annotation_protocol":"single_pass_v1",
             "settings_sha256":annotation_settings_sha256(config),
             "input_sha256":file_digest(path),"model":cfg["model"],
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


@timed("vlm_instance_labeling")
def annotate(path, output, config, *, worker_factory=ModelWorker, identity=None):
    if settings(config)["strategy"] == "landmark":
        if (settings(config)["native_incremental_supplement"]
                and config.get("mapping",{}).get("render_primary_instances",False)):
            from .native_incremental import annotate_incremental
            return annotate_incremental(path,output,config,worker_factory=worker_factory,identity=identity)
        from .landmark_mapping import annotate_landmarks
        from .pre_review_geometry import prepare_review_input
        from .pre_review_cross_source import prepare_cross_source
        within_path = prepare_review_input(path, output, config, identity=identity)
        review_path,cross_report = prepare_cross_source(within_path,output,config)
        audit = annotate_landmarks(review_path, output, config, worker_factory=worker_factory)
        report_path=Path(output)/"pre_review_geometry_audit.json"
        if settings(config)["pre_review_geometry_merge"] and report_path.is_file():
            audit["pre_review_geometry"] = read_json(report_path)
        audit["pre_review_cross_source"]=cross_report
        audit["review_frozen_instances"]=str(review_path)
        write_json(Path(output)/"annotation_audit.json",audit)
        return audit
    if settings(config)["strategy"] == "single_pass":
        return _annotate_single_pass(path, output, config, worker_factory=worker_factory)
    from .verified_instance_labeling import annotate_verified
    return annotate_verified(path, output, config, worker_factory=worker_factory)


def apply_labels(frozen, audit):
    """Only confirmed semantics enter the active graph; raw geometry is untouched."""
    if audit.get("native_incremental"):
        from .native_incremental import apply_incremental
        return apply_incremental(frozen,audit)
    from .observation_repair import repaired_rows, recover_reviewed_surface
    # Public callers may still pass the original frozen artifact. Reproduce
    # the exact pre-review mask inheritance before applying semantic repairs.
    from .pre_review_geometry import replay_premerge
    frozen=replay_premerge(frozen,audit.get("pre_review_geometry"))
    from .pre_review_cross_source import replay_cross_source
    frozen=replay_cross_source(frozen,audit.get("pre_review_cross_source"))
    rows=repaired_rows(frozen,audit)
    result={}
    # Apply this only to the new normal geometry profile, not historical
    # frozen maps or the diagnostic full-prompt replay. A residual fragment
    # may still be named as a pillow by the VLM; keep that verdict in the
    # audit, rather than creating an independent navigation node.
    from .navigation_attachment_policy import ATTRIBUTE_ONLY_PROMPTS
    metadata=frozen.get("metadata",{})
    carrier_profile=(metadata.get("detector",{}).get("landmark_detection_protocol")
                     == "sam31_fixed_landmark_v4_carrier_attributes"
                     and bool(metadata.get("prompt_classes"))
                     and not (ATTRIBUTE_ONLY_PROMPTS & set(metadata["prompt_classes"])))
    for eid, verdict in audit["objects"].items():
        if verdict["status"] != "confirmed":
            continue
        row=deepcopy(rows[eid])
        category=verdict["category"]
        if carrier_profile and category in ATTRIBUTE_ONLY_PROMPTS:
            continue
        if point_only(row) and not reviewed_point_allowed(category, row["attributes"]):
            row = recover_reviewed_surface(row, category, frozen)
            if row is None:
                continue
        row["category"]=category
        row["kind"]="portal" if category in {"door","doorway"} else "landmark"
        row["vlm_annotation"]={**verdict,"model":audit["model"],"protocol":audit.get("annotation_protocol", PROTOCOL),
                               "model_identity":digest(audit.get("model_meta",{})),
                               **({"review_model":audit["review_model"],
                                   "review_model_identity":digest(audit.get("review_model_meta",{}))}
                                  if "review_model" in audit else {})}
        # Compatibility with existing geometric group/ownership review. These
        # are inherited labels, NOT independent SAM class votes.
        for obs in row["attributes"]:
            v=obs["values"]
            # SAM proposal_hint/proposal_alternatives remain distinct evidence.
            v["raw_category"]=UNLABELED
            v["category"]=category
            v["category_source"]="inherited_instance_vlm"
        old=row.pop("detector_evidence",{})
        row["mask_geometry_evidence"]=old
        row["detector_evidence"]={"tier":"candidate","reasons":["mask_score_not_semantic_confidence"],
                                  "category_source":"vlm","confidence_is_calibrated":False}
        if verdict.get("review_stage") in {"gpt","online_gpt_native"}:
            row["gpt_object_review"] = "confirmed"
        if verdict.get("review_stage")=="online_gpt_native":
            row["vlm_annotation"]["semantic_origin"]="online_gpt"
            row["vlm_annotation"]["model"]="online_gpt"
        result[eid]=row
    # A subordinate item is still an actual measured item, not a duplicate.
    # Preserve its category, location, and citation as parent metadata without
    # changing the carrier's mask union or adding an independent map node.
    from .landmark_geometry import subordinate_metadata
    for eid, plan in audit.get("identity_merges",{}).items():
        if plan.get("cross_source") and plan["reference"] in result:
            result[plan["reference"]].setdefault("cross_source_aliases",[]).append(
                {"id":eid,"position":rows[eid]["position"],
                 "evidence_refs":[o["frame"] for o in rows[eid]["attributes"]]})
        if plan.get("visual_identity_review") and plan["reference"] in result:
            # Keep supplemental exact visual evidence separate from geometry
            # observations, so pose, surface and bounds cannot change.
            target=result[plan["reference"]]
            target.setdefault("supplementary_visual_observations",[]).extend(
                {"source_instance":eid,"frame":o["frame"],"polygon":o["values"].get("polygon"),
                 "identity_pair":plan.get("pair_id")}
                for o in rows[eid]["attributes"])
        if plan.get("relation")!="attachment" or plan["reference"] not in result:
            continue
        if audit["objects"].get(eid,{}).get("subordinate_of")!=plan["reference"]:
            continue
        result[plan["reference"]].setdefault("subordinate_details",[]).append(
            subordinate_metadata(eid,rows[eid],plan))
    return result


def label_world(world, frozen_path, output, config, *, identity=None, worker_factory=ModelWorker):
    if settings(config)["strategy"]=="landmark":
        audit=annotate(frozen_path,output,config,worker_factory=worker_factory,identity=identity)
        frozen=load_frozen(audit.get("review_frozen_instances",frozen_path),identity=identity)
    else:
        frozen=load_frozen(frozen_path,identity=identity)
        audit=annotate(frozen_path,output,config,worker_factory=worker_factory)
    if frozen["instances"] and not audit["objects"]:
        raise RuntimeError("No valid VLM verdicts; frozen instances retained, check annotation_audit.json")
    world.entities=apply_labels(frozen,audit)
    return {k:v for k,v in audit.items() if k not in {"objects","errors","missing_images","unresolved",
                "passes","sam_evidence","stage_errors","local_verdicts","primary_local_verdicts","cross_category_review","post_gpt_identity_review","pre_gpt_identity_review","identity_merges","gpt_verdicts","gpt_required_ids","gpt_required_reasons","online_semantic_reuse_ids","observation_repairs","mixed_instance_recovery","core_geometry_review","cross_source_identity_review","pre_review_geometry","pre_review_cross_source","native_incremental"}} | {
        "frozen_instances":str(frozen_path),"unresolved_count":len(audit["unresolved"]),
        "missing_images_count":len(audit["missing_images"])}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",required=True)
    parser.add_argument("--output",required=True)
    parser.add_argument("--config",default="configs/main.json")
    parser.add_argument("--model",choices=MODELS)
    parser.add_argument("--strategy", choices=("landmark","verified","single_pass"))
    parser.add_argument("--review-model", choices=MODELS)
    args=parser.parse_args(argv)
    config=read_json(args.config)
    if args.model:
        use_qwen_label_model(config, args.model)
    if args.strategy:
        config.setdefault("instance_labeling",{})["strategy"]=args.strategy
    if args.review_model:
        labeling=config.setdefault("instance_labeling",{})
        labeling.pop("landmark_reviewer", None)
        labeling["review_model"]=args.review_model
    annotate(args.input,args.output,config)


if __name__=="__main__":
    main()

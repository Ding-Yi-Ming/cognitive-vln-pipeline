"""Offline object-only replay on a frozen, reviewed map; using SAM 3.1."""
import argparse
from collections import Counter
from json import dumps
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from PIL import Image

from ..io import append_jsonl, file_digest, read_json, relpath, write_json
from ..pipeline.cli import locked
from ..pipeline.world import World
from ..pipeline.view_pipeline import OrderedViewPipeline, admit_view
from ..worker import ResidentLabelWorker
from ..sam31_detector import IMAGE_SIZE, cached_sam_detection, prefetch_fixed_sam, open_detector, segmentation_mode, independent_labeling, detector_mode, prompt_policy
from .instance_labeler import freeze_instances, load_frozen, label_world, use_qwen_label_model, MODELS
from .landmark_mapping import (enabled as landmark_enabled, prepare_fixed_detection,
    fixed_landmark_prompts, configure_fixed_landmark_mapping, mark_fixed_proposals, FIXED_DETECTION_PROTOCOL)
from ..mapping.build import load_depth
from ..mapping.coverage import assert_connected_graph
from ..mapping.detector_images import DetectorImages
from ..mapping.original_photos import is_original, semantic_frames
from ..mapping.landmark_tiers import is_core_review_category
from ..mapping.geometry import Floor
from ..mapping.semantic import previous_base_anchors, LANDMARK_HIERARCHY_PROTOCOL, SPARSE_DECISION_ANCHOR_POLICY
from ..mapping.object_vocabulary import detector_request, sam31_mapping_detections, prompt_vocabulary, VOCABULARY_REVISION, object_category, object_prompt_audit
from ..pipeline.object_fusion import PROTOCOL, detector_status, LARGE_OBJECTS
from ..pipeline.spatial_dedup import continuous_furniture_replay_match
from ..pipeline.mask_graph_fusion import consolidate_mapping_instances, compact_spatial_audit, METHOD, PROTOCOL as MASK_GRAPH_PROTOCOL
from .annotation import audit_region_connectivity
from .map import Observations, make_entity, rebuild_semantics, summarize
from .approach_refine import refine_object_approaches
from .object_regions import bind_object_regions
from .live_semantics import same_instance
from .targeted_object_review import run_targeted_review, ensure_final_core_regions
from .semantic_keyframes import SemanticKeyframes, pose_signature, rgb_profile
from .coverage_acquisition import PROTOCOL as ACQUISITION_PROTOCOL, acquisition_decision


REVIEWED = {"confirmed", "corrected", "gpt_observed"}


def object_stats(entities):
    rows = [e for e in entities.values() if e.get("status") not in REVIEWED]
    confidences = [e["confidence"] for e in rows if e.get("confidence") is not None]
    return {"entities": len(entities), "unreviewed": len(rows),
            "below_0_5": sum(c < .5 for c in confidences),
            "confidence_count": len(confidences),
            "reliable": sum(e.get("detector_evidence", {}).get("tier") == "reliable" for e in rows),
            "candidate": sum(e.get("detector_evidence", {}).get("tier") == "candidate" for e in rows),
            "gpt_review_confirmed": sum(e.get("gpt_object_review") == "confirmed" for e in entities.values()),
            "gpt_review_uncertain": sum(e.get("gpt_object_review") == "uncertain" for e in entities.values()),
            "global_landmarks": sum(e.get("navigation_role") == "global_landmark" for e in entities.values()),
            "point_only_entities": sum(e.get("localization_mode") == "semantic_point_only_v1" for e in entities.values()),
            "categories": dict(Counter(e["category"] for e in rows)),
            "note": "Detection counts and confidence are not measured class accuracy."}


def _extend_reviewed_furniture(entity, item, eid, observer):
    """Preserve reviewed identity/label/position while retaining new masks.

    A subsequent approach refinement can use the fuller footprint. Do not
    overwrite a GPT decision or count replayed copies of the same mask twice.
    """
    detections = entity.setdefault("detections", [])
    def key(obs):
        # Frame plus the measured mask and label, not confidence (which can
        # be slightly different during a new inference).
        v = obs["values"]
        return (obs["frame"], v.get("category"), dumps(v.get("polygon"), separators=(",", ":")),
                dumps(v.get("bounds_xyz"), separators=(",", ":")))
    seen = {key(obs) for obs in detections}
    for obs in item.get("attributes", []):
        identity = key(obs)
        if identity not in seen:
            detections.append(obs)
            seen.add(identity)
    refs = list(dict.fromkeys([*entity.get("evidence_refs", []), *sorted(item.get("views", []))]))
    entity["evidence_refs"] = refs
    views = {v["frame"]: v for v in entity.get("views", [])}
    for ref in refs:
        if ref not in views and ":" in ref:
            view = observer.viewpoint(ref, entity["position"])
            if view:
                views[ref] = view
    entity["views"] = list(views.values())
    entity["instance_observations"] = len({obs["frame"] for obs in detections})
    entity["merged_entity_ids"] = sorted(set(entity.get("merged_entity_ids", [])) |
        {"resolution_" + i for i in item.get("merged_entity_ids", [eid])})


from ..performance import timed, record_details

@timed("replace_objects")
def replace_objects(data, world, capture, *, reviewer=None, independent_labels=False, region_reviewer=None):
    """Keep original region geometry and prior GPT-confirmed objects unchanged."""
    nodes, edges = data["geometry"]["nodes"], data["geometry"]["edges"]
    floors = [Floor.load(f) for f in data["floor_maps"]]
    observer = Observations(data["frames"], capture, nodes, floors)
    old = data["semantic"]["entities"]
    old_graph = data["decision_graph"]
    preserve_base = data["source"].get("object_label_source") in {"sam31_fixed", "yoloe_fixed"}
    retained = (previous_base_anchors(nodes, old_graph, old,
                layered=data["source"].get("landmark_hierarchy_protocol")==LANDMARK_HIERARCHY_PROTOCOL)
                if preserve_base else set())
    # The replay caller sets object_label_source for the new fixed vocabulary
    # before replacing the old entities. An old dense anchor policy is migrated
    # to the sparse policy; already-sparse structural anchors stay stable.
    # An independent-label ablation must not inherit another label model’s objects.
    # Structural geometry/regions and portal records remain in the frozen map.
    entities = {k: e for k, e in old.items() if e.get("status") in REVIEWED and not independent_labels}
    verified = list(entities.values())
    # Match against the frozen reviewed geometry, not geometry extended by
    # an earlier replay object. Otherwise a sequence of new observations
    # could accidentally chain across distinct reviewed furniture.
    reviewed_furniture = [(ident, entity, {"category": entity["category"],
                            "detections": list(entity.get("detections", []))})
                          for ident, entity in entities.items()]
    reviewed_furniture_links = []
    for eid, item in world.entities.items():
        pos = item["position"]
        category = item["category"]
        # Do not reintroduce a duplicate after consolidating a large sofa:
        # its new median may be >0.5m from the reviewed fragment.
        matches = [(ident, entity) for ident, entity, prior in reviewed_furniture
                   if continuous_furniture_replay_match(item, prior, world.object_policy)]
        if len(matches) == 1:
            ident, entity = matches[0]
            _extend_reviewed_furniture(entity, item, eid, observer)
            reviewed_furniture_links.append({"reviewed_id": ident, "replay_id": eid,
                                             "category": category})
            continue
        duplicate = any(same_instance(item,e,.15,
                         same_label=object_category(category)==object_category(e["category"]),
                         policy=world.object_policy) for e in verified
                         if category not in LARGE_OBJECTS and e["category"] not in LARGE_OBJECTS)
        if duplicate:
            continue
        ident = "resolution_" + eid
        if ident in entities:
            raise ValueError("new replay entity conflicts with reviewed identity")
        refs = sorted(item["views"])
        entity = make_entity(ident, category, category, [], pos, refs, observer,
                             detector_status(item["detector_evidence"]) if "detector_evidence" in item else
                             "multi_view_detection" if len(refs) > 1 else "unconfirmed_detection",
                             "sam31_object_replay_rgbd",
                             item["confidence"], detections=item.get("attributes", []))
        if "detector_evidence" in item:
            entity["detector_evidence"] = item["detector_evidence"]
        entity["detections"] = item.get("attributes", [])
        for key in ("supplementary_visual_observations","cross_source_aliases"):
            if key in item:
                entity[key]=item[key]
        if "vlm_annotation" in item:
            entity["vlm_annotation"] = item["vlm_annotation"]
            entity["mask_geometry_evidence"] = item.get("mask_geometry_evidence", {})
            entity["review_evidence"] = item["vlm_annotation"]["evidence_refs"]
            annotation = item["vlm_annotation"]
            # Evidence-bound carrier details are semantics, never detections
            # or geometry; the attribute values remain searchable map atoms.
            from .navigation_attachment_policy import validate_carrier_attributes
            details = validate_carrier_attributes(annotation.get("visual_attributes",{}),
                                                  category, entity["review_evidence"])
            if details:
                entity["attributes"].update({key:v["value"] for key,v in details.items()})
                entity["visual_attribute_evidence"] = {key:v["evidence_ref"] for key,v in details.items()}
            entity["status"] = ("uncertain" if annotation.get("protocol") == "vlm_discovery_metric_landmarks_v1"
                and annotation.get("requires_external_review") and item.get("gpt_object_review") != "confirmed"
                else "confirmed")
            if item.get("gpt_object_review") == "confirmed":
                entity["gpt_object_review"] = "confirmed"
        entity["instance_observations"] = len(refs)
        if "merged_entity_ids" in item:
            entity["merged_entity_ids"] = ["resolution_" + i for i in item["merged_entity_ids"]]
        if "glass_distance_supports" in item:
            entity["glass_distance_supports"] = item["glass_distance_supports"]
        entities[ident] = entity
    data["semantic"]["entities"] = entities
    data["source"]["reviewed_furniture_replay_links"] = reviewed_furniture_links
    # Old map metadata must not be reported as a new review in this replay.
    data["source"].pop("large_instance_review", None)
    # A new replay has a fresh candidate set; do not count the baseline
    # exclusions as exclusions from this run. The frozen map retains its audit.
    data.setdefault("semantic_observation_audit", {}).pop("object_region_binding", None)
    bind_object_regions(data, floors)
    review_audit = reviewer(data) if reviewer is not None else None
    visual_relations = {k: r for k, r in data["semantic"]["relations"].items()
                        if r.get("status") == "gpt_visual_relation"
                        and (not independent_labels or all(x in data["semantic"]["regions"] for x in (r["subject"],r["object"])))
                        and all(x in entities or x in data["semantic"]["regions"]
                                for x in (r["subject"], r["object"]))}
    require_bound=data["source"].get("object_label_source")=="sam31_fixed"
    bind_object_regions(data, floors, require_bound=require_bound)
    if region_reviewer is not None and require_bound:
        region_reviewer(data, review_audit)
    visual_relations = {k: r for k, r in visual_relations.items()
                        if all(x in entities or x in data["semantic"]["regions"]
                               for x in (r["subject"], r["object"]))}
    refine_object_approaches(data, floors, observer)
    rebuild_semantics(data, floors, retained_base_anchors=retained,
                      require_object_regions=require_bound, objects_already_bound=True)
    if preserve_base:
        new_graph = data["decision_graph"]
        new_high = set(new_graph["nodes"])
        if not retained <= new_high:
            raise ValueError("object replay cannot remove existing non-object high-level anchors")
        data["source"]["high_graph_object_replay_audit"] = {
            "previous_high_nodes": len(old_graph["nodes"]),
            "retained_base_nodes": sorted(retained),
            "current_base_nodes": len(new_graph["base_nodes"]),
            "current_object_nodes": len(new_graph["object_nodes"]),
            "removed_previous_high_nodes": sorted(set(old_graph["nodes"]) - new_high),
            "previous_base_provenance": "sparse_recorded" if old_graph.get("anchor_policy")==SPARSE_DECISION_ANCHOR_POLICY else "dense_policy_reselected",
            "anchor_policy": new_graph["anchor_policy"],
            "new_high_nodes": len(new_high),
        }
    data["semantic"]["relations"].update({k:r for k,r in visual_relations.items()
        if all(x in entities or x in data["semantic"]["regions"] for x in (r["subject"], r["object"]))})
    assert_connected_graph(nodes, edges, data["decision_graph"])
    data["region_connectivity_audit"] = audit_region_connectivity(data)
    return review_audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True, help="Frozen baseline map with detector metadata")
    parser.add_argument("--capture", required=True, help="Original capture containing config and metric depth")
    parser.add_argument("--config", default="configs/main.json", help="Detector resolution and weights")
    parser.add_argument("--output", required=True, help="New output directory; never overwrite capture/map")
    parser.add_argument("--current-vocabulary", action="store_true",
                        help="Use the current vocabulary and geometry-first evidence (implicit for SAM)")
    parser.add_argument("--vocabulary-tier", choices=("full","core","detail"),
                        help="Select a fixed official vocabulary (SAM defaults to core)")
    parser.add_argument("--detector-backend", choices=("sam31",), default="sam31",
                        help="Run SAM 3.1 text-prompt segmentation")
    parser.add_argument("--sam31-mode", choices=("hybrid","automatic","text"))
    parser.add_argument("--label-model", choices=MODELS)
    parser.add_argument("--freeze-only", action="store_true", help="Export measured instances and visual sheets without final labeling (no Qwen discovery)")
    parser.add_argument("--frozen-instances", help="Reuse exact class-agnostic 3D instances and visual sheets; no SAM rerun")
    parser.add_argument("--external-instance-review", help="Complete external visual verdict JSON for the exact frozen input; no local instance labeler")
    parser.add_argument("--detector-weights", help="SAM 3.1 checkpoint path (sam3.1_multiplex.pt)")
    parser.add_argument("--detector-python", help="Separate SAM 3.1 Python interpreter")
    parser.add_argument("--sam31-all-views", action="store_true",
                        help="Historical dense pose sampling instead of semantic keyframes")
    parser.add_argument("--sam31-cache-dir", help="Exact-image inference cache (default: sibling sam31-view-cache)")
    review_options = parser.add_mutually_exclusive_group()
    review_options.add_argument("--targeted-object-review", dest="targeted_review", action="store_true",
                                help="Verify a bounded set of risky/uncertain objects using GPT")
    review_options.add_argument("--skip-targeted-object-review", dest="targeted_review", action="store_false",
                                help="Detector-only ablation; SAM normally enables targeted review")
    parser.set_defaults(targeted_review=True)
    args = parser.parse_args(argv)
    if args.external_instance_review and (not args.frozen_instances or args.freeze_only or args.label_model):
        parser.error("--external-instance-review requires --frozen-instances, without --freeze-only or --label-model")
    baseline, capture, output = Path(args.map).resolve(), Path(args.capture).resolve(), Path(args.output).resolve()
    if output == capture or capture in output.parents or output == baseline.parent or (output.exists() and any(output.iterdir())):
        raise FileExistsError("object replay requires a fresh output directory outside the capture")
    from ..performance import run_metrics
    with run_metrics(output, "replay-objects"):
        from ..run_identity import require_current_revision
        data = read_json(baseline)
        revision=require_current_revision(data["source"])
        require_current_revision(read_json(capture/"capture.json"),revision)
        cfg = read_json(capture/"config.json")
        config = read_json(args.config)
        if cfg["scene"] != data["source"]["scene"]:
            raise ValueError("capture and baseline refer to different scenes")
        old_detector = data["source"]["object_detector"]
        mapping = cfg["mapping"]
        detector_cfg = config["mapping"]
        # The capture config records acquisition-time settings. Fusion is a
        # replay-time choice; use the requested experiment policy in both
        # geometry and the downstream identity review.
        render_primary = detector_cfg.get("render_primary_instances", False)
        if type(render_primary) is not bool:
            raise ValueError("mapping.render_primary_instances must be boolean")
        mapping.update(
            render_primary_instances=render_primary,
            detector_weights=args.detector_weights or detector_cfg.get("detector_weights"),
            detector_python=args.detector_python or detector_cfg.get("detector_python", ".sam31/bin/python"),
            detector_rgb_resolution=detector_cfg.get("detector_rgb_resolution"),
            detector_imgsz=IMAGE_SIZE,
            sam31_workers=detector_cfg.get("sam31_workers",1),
            sam31_pipeline=detector_cfg.get("sam31_pipeline",True),
            object_evidence=detector_cfg.get("object_evidence", {}),
            semantic_keyframes=detector_cfg.get("semantic_keyframes", {}),
            detector_expand_observed_cues=False,
            detector_vocabulary_tier=args.vocabulary_tier or detector_cfg.get("detector_vocabulary_tier", "core"),
        )
        mapping.pop("detector_classes", None)
        mapping.pop("instance_fusion_method", None)
        mapping["sam31_mode"] = args.sam31_mode or detector_cfg.get("sam31_mode", "text")
        identity={"scene":cfg["scene"],"frames_sha256":file_digest(capture/"frames.json")}
        # Only reuse geometry already frozen by MaskClustering.
        if args.frozen_instances:
            saved = load_frozen(args.frozen_instances,identity=identity)
            saved_mode = detector_mode(saved["metadata"]["detector"])
            if args.sam31_mode and args.sam31_mode != saved_mode:
                raise ValueError("--sam31-mode does not match frozen instance provenance")
            mapping["sam31_mode"] = saved_mode
            saved_audit = saved["metadata"].get("spatial_audit") or {}
            if saved_audit.get("method") != METHOD or saved_audit.get("protocol") != MASK_GRAPH_PROTOCOL:
                raise ValueError("frozen instances were not fused by MaskClustering; replay the raw SAM cache")
            saved_render_primary = saved_audit.get("source_policy") == "render_primary_v1"
            if saved_render_primary != render_primary:
                raise ValueError("frozen source fusion policy differs from requested config; replay the raw SAM cache")
        independent = independent_labeling(mapping)
        if args.freeze_only and (not independent or args.frozen_instances):
            raise ValueError("--freeze-only requires fresh hybrid or automatic SAM mode")
        if args.frozen_instances and not independent:
            raise ValueError("--frozen-instances requires hybrid or automatic SAM mode")
        if args.label_model:
            use_qwen_label_model(config, args.label_model)
        if not args.targeted_review:
            labeling=config.setdefault("instance_labeling",{})
            labeling.pop("landmark_reviewer", None)
            labeling["landmark_gpt_review"]=False
        discovery_cfg={**config,"mapping":mapping}
        fixed_landmarks=landmark_enabled(discovery_cfg)
        if fixed_landmarks and not args.frozen_instances:
            configure_fixed_landmark_mapping(mapping)
            classes = fixed_landmark_prompts()
        else:
            classes = (saved["metadata"].get("prompt_classes", []) if args.frozen_instances else
                       [] if segmentation_mode(mapping) == "automatic" else prompt_vocabulary(mapping, [], {}))
        backend = "sam31"
        # The map references only acquired mapping views; no evaluation poses.
        frames = data["frames"]
        raw = read_json(capture/"frames.json")
        acquisition_protocol=next((d["protocol"] for f in raw for d in f.get("semantic_acquisition",{}).values() if "protocol" in d),ACQUISITION_PROTOCOL)
        acquired = {f["id"]: f for f in raw}
        calibrated = semantic_frames(raw)
        if any(acquired.get(k) != f and calibrated.get(k) != f for k, f in frames.items()):
            raise ValueError("map frames do not match the original acquired frame manifest")
        if not args.frozen_instances:
            frames = {k:calibrated[k] for k in frames}
            data["frames"] = frames
        split = read_json(capture/"split.json")
        mapping_ids = {str(t["id"]) for t in split["mapping"]}
        if not frames or any(str(f["episode_id"]) not in mapping_ids for f in frames.values()):
            raise ValueError("object replay is restricted to original mapping task observations")
        before = object_stats(data["semantic"]["entities"])
        world = World(cfg["scene"], mapping, cfg["sensors"])
        seen, refs = set(), []
        successful_original=set()
        kept, excluded = Counter(), Counter()
        sam_audit = Counter()
        sampling = Counter()
        keyframes = SemanticKeyframes.from_mapping(mapping) if backend == "sam31" and not args.sam31_all_views else None
        cache = (Path(args.sam31_cache_dir).resolve() if args.sam31_cache_dir
                 else output.parent/"sam31-view-cache") if backend == "sam31" else None
        if cache is not None and (cache == capture or capture in cache.parents or
                                  cache == baseline.parent or cache == output):
            raise ValueError("SAM cache must not write into frozen capture/map or replay output")
        timings = Counter()
        image_paths = {}
        replay_start = perf_counter()
        detector_seconds = 0.0
        with locked(output), ExitStack() as stack:
            label_summary=None
            gpt_labels=config.get("instance_labeling",{}).get("landmark_reviewer")=="gpt"
            resident=stack.enter_context(ResidentLabelWorker(output/"qwen-residency.jsonl")) if fixed_landmarks and not gpt_labels and not args.freeze_only and not args.external_instance_review else None
            if args.frozen_instances:
                frozen_path=Path(args.frozen_instances).resolve()
                meta_frozen=saved["metadata"]
                if meta_frozen["object_policy"] != world.object_policy:
                    raise ValueError("frozen instances use different object geometry policy")
                refs=meta_frozen["refs"]
                detector_meta=meta_frozen["detector"]
                range_report=meta_frozen["range_report"]
                spatial_audit=meta_frozen["spatial_audit"]
                sam_audit.update(meta_frozen.get("proposal_audit",{}))
                keyframes=None
                # Spatial review can reuse native RGB from the first replay.
                image_paths={ref:frozen_path.parent/"detector_rgb"/ref.split(":")[0]/(ref.split(":")[1]+".jpg") for ref in refs}
                sampling["frozen_instances_reused"]=1
                write_json(output/"sam31_range_audit.json",range_report)
                write_json(output/"spatial-merge-audit.json",spatial_audit)
            else:
                images = stack.enter_context(DetectorImages(cfg, frames, capture, output, data["source"]["scene_identity"]))
                detection_paths = prepare_fixed_detection(discovery_cfg,frames,images,capture,output,
                    dense=args.sam31_all_views,depth_loader=load_depth) if fixed_landmarks else {}
                detector = stack.enter_context(open_detector(mapping, output/"detector.log", **({"directed_only": True} if fixed_landmarks else {})))
                if fixed_landmarks:
                    prefetch=prefetch_fixed_sam(detector,mapping,detection_paths,classes,cache,
                        output/"detector.log",imgsz=images.imgsz)
                    write_json(output/"sam31-prefetch.json",prefetch)
                    record_details("sam31_prefetch",prefetch)
                    for key,value in prefetch.get("counts",{}).items():
                        sampling["prefetch_"+key]=value
                    print(f"SAM fixed prefetch: {prefetch}",flush=True)
                    timings["sam31_prefetch_wall_seconds"]+=prefetch["wall_seconds"]
                sampling_path=output/"semantic_sampling.jsonl"
                sampling_path.write_text("",encoding="utf-8")
                def commit_admission(ctx,result):
                    range_result,new_entities=result
                    ref=ctx["ref"]
                    accepted=range_result["accepted_categories"]
                    if ctx["reason"]=="original_rgbd" and any(is_core_review_category(c) for c in accepted):
                        successful_original.add(ref)
                    if ctx["reason"]=="coverage_probe":
                        sampling["probe_views"]+=1
                        sampling["probe_accepted_proposals"]+=len(accepted)
                        sampling["probe_new_entities_before_spatial_merge"]+=new_entities
                    append_jsonl(sampling_path,{"view":ref,"reason":ctx["reason"],
                        "raw_proposals":ctx["raw"].get("raw_proposal_count"),
                        "vocabulary_excluded":len(ctx["removed"]),"range_rejections":len(range_result["rejected"]),
                        "accepted_categories":accepted,"new_entities_before_spatial_merge":new_entities})
                    t=perf_counter()
                    append_jsonl(output/"detections.jsonl", {"view":ref,"image":str(ctx["image"]),
                                 **ctx["raw"],"range_filter":range_result})
                    timings["audit_write_seconds"]+=perf_counter()-t
                    kept.update(accepted)
                    excluded.update(str(r["category"]) for r in ctx["removed"])
                    refs.append(ref)
                    sampling["original_selected_views" if ctx["reason"]=="original_rgbd" else "simulator_selected_views"]+=1
                    if keyframes is None:
                        seen.add(ctx["sig"])
                    if len(refs)%100==0:
                        print(f"Replayed {len(refs)} original mapping views; "
                              f"{sampling['redundant_views']} redundant, {sampling['cache_hits']} cached; "
                              f"{perf_counter()-replay_start:.1f}s elapsed",flush=True)

                pipeline=stack.enter_context(OrderedViewPipeline(commit_admission,
                    enabled=mapping.get("sam31_pipeline",True)))
                for fid, frame in frames.items():
                    for view, record in frame["views"].items():
                        ref=f"{fid}:{view}"
                        original=is_original(record)
                        sampling["original_candidates" if original else "captured_views"]+=1
                        fallback=False
                        plan=acquisition_decision(frame,view,args.sam31_all_views)
                        if plan is not None:
                            sampling["coverage_plan_selected" if plan["selected"] else "coverage_plan_skipped"]+=1
                            if not plan["selected"]:
                                sampling["redundant_views"]+=1
                                sampling["rgb_not_acquired"]+=int(plan["reason"]=="rgb_not_acquired")
                                append_jsonl(sampling_path,{"view":ref,**plan})
                                continue
                        if not args.sam31_all_views and record.get("semantic_replaced_by"):
                            pipeline.drain()
                            replacement=f"{fid}:{record['semantic_replaced_by']}"
                            if replacement in successful_original:
                                sampling["simulator_views_replaced"]+=1
                                append_jsonl(sampling_path,{"view":ref,"reason":"matched_original_rgbd","replacement":replacement})
                                continue
                            fallback=True
                            sampling["original_fallback_views"]+=1
                        sig = ("original",record["photo_id"]) if original else pose_signature(record["camera"]) if keyframes is None else None
                        if keyframes is None and pipeline.context is not None and pipeline.context["sig"]==sig:
                            pipeline.drain()
                        if frame.get("geometry_reused_from") or (keyframes is None and sig in seen):
                            pipeline.drain()
                            sampling["duplicate_poses"] += 1
                            append_jsonl(sampling_path,{"view":ref,"reason":"reused_geometry" if frame.get("geometry_reused_from") else "duplicate_pose"})
                            continue
                        depth = None
                        reason="original_rgbd" if original else "original_rgbd_fallback" if fallback else "dense_pose"
                        if plan is not None and not fallback:
                            reason=plan["reason"]
                        if plan is None and keyframes is not None and not original and not fallback:
                            t = perf_counter()
                            depth = load_depth(relpath(capture, record["depth"]))
                            rgb = rgb_profile(relpath(capture, record["rgb"]))
                            priority = frame.get("event") in {"decision", "decision_after_survey", "task_end", "post_task_end"}
                            selected = keyframes.keep(record["camera"], depth, rgb, priority)
                            timings["keyframe_selection_seconds"] += perf_counter()-t
                            reason=keyframes.last_reason
                            if not selected:
                                pipeline.drain()
                                sampling["redundant_views"] += 1
                                append_jsonl(sampling_path,{"view":ref,"reason":reason})
                                continue
                        t = perf_counter()
                        ref = f"{fid}:{view}"
                        if fallback and fixed_landmarks:
                            image=images.archived_fallback(frame,view,record)
                            detection_paths[ref]=str(image)
                        else:
                            image = detection_paths[ref] if fixed_landmarks else images.path(frame, view, record)
                        timings["image_render_seconds"] += perf_counter()-t
                        view_classes, extra = classes, {}
                        if fixed_landmarks:
                            sampling["landmark_selected_views"] += 1
                            sampling["landmark_text_prompts"] += len(view_classes)
                            sampling["landmark_fixed_full_views"] += 1
                            extra = {"hybrid_auto_policy": "never"}
                        request = detector_request(image, detector.meta["weights"], view_classes, imgsz=images.imgsz, **extra)
                        t = perf_counter()
                        old_calls = sampling["model_calls"]
                        raw = cached_sam_detection(detector,request,cache,sampling)
                        timings["detector_wall_seconds"] += perf_counter()-t
                        if sampling["model_calls"] > old_calls:
                            detector_seconds += raw["seconds"]
                        sam_audit.update(raw_proposals=raw["raw_proposal_count"],
                                         invalid_masks=raw["invalid_masks"],
                                         low_confidence_excluded=raw.get("low_confidence_excluded", 0),
                                         same_mask_suppressed=len(raw["same_mask_suppressed"]),
                                         max_detections_excluded=len(raw["max_detections_excluded"]))
                        sam_audit.update(raw.get("hybrid_counts",{}))
                        active, removed = sam31_mapping_detections(raw, view_classes)
                        if fixed_landmarks:
                            active=mark_fixed_proposals(active)
                            append_jsonl(output/"vlm_localization_audit.jsonl",{"view":ref,
                                "detection_protocol":FIXED_DETECTION_PROTOCOL,"sam_prompt_count":len(view_classes),
                                "discovery_status":"disabled"})
                        ref = f"{fid}:{view}"
                        image_paths[ref] = image
                        # CPU admission of the previous view runs during this SAM call.
                        pipeline.drain()
                        if depth is None:
                            depth_path=relpath(capture,record["depth"])
                            depth=lambda depth_path=depth_path: load_depth(depth_path)
                        camera=record["camera"]
                        pipeline.submit({"ref":ref,"sig":sig,"reason":reason,"raw":raw,
                                         "removed":removed,"image":image},
                            lambda active=active,ref=ref,depth=depth,camera=camera,image=image:
                                admit_view(world,active,ref,depth,camera,image))
                pipeline.drain()
                pipeline_report=pipeline.report()
                timings["fusion_seconds"] += pipeline_report["cpu_admission_seconds"]
                timings["cpu_admission_wait_seconds"] = pipeline_report["cpu_wait_seconds"]
                timings["overlapped_cpu_seconds_estimate"] = pipeline_report["overlapped_cpu_seconds_estimate"]
                timings["sam31_pipeline_wall_seconds"] = pipeline_report["wall_seconds"]
                write_json(output/"sam31-pipeline.json",pipeline_report)
                record_details("sam31_pipeline",pipeline_report)
                range_report = world.sam31_range_report()
                write_json(output/"sam31_range_audit.json", range_report)
                spatial_audit = consolidate_mapping_instances(
                    world.entities,world.object_policy,frames,data.get("geometry",{}).get("nodes",{}),
                    render_primary=mapping.get("render_primary_instances",False))
                write_json(output/"spatial-merge-audit.json", spatial_audit)
                detector_meta={**detector.meta, "backend":backend, "input":images.metadata(),
                               **({"landmark_detection_protocol":FIXED_DETECTION_PROTOCOL} if fixed_landmarks else {})}
                if independent:
                    detector.close()
                    images.__exit__(None,None,None)
                    from .instance_view_selection import acquired_catalog
                    catalog=acquired_catalog(frames,detection_paths,capture,load_depth) if fixed_landmarks else None
                    evidence_images={**detection_paths,**image_paths}
                    frozen_path=freeze_instances(world.entities,lambda ref:evidence_images[ref],output,config,view_catalog=catalog,
                        identity=identity,metadata={"detector":detector_meta,"refs":refs,
                          "range_report":range_report,"spatial_audit":spatial_audit,"object_policy":world.object_policy,"prompt_classes":classes,"proposal_audit":dict(sam_audit)})
            write_json(output/"sam31_proposal_audit.json",dict(sam_audit))
            if args.freeze_only:
                print(f"Frozen instance evidence: {frozen_path}",flush=True)
                return
            if args.external_instance_review:
                from .external_instance_review import apply_external_review
                label_summary=apply_external_review(world,frozen_path,args.external_instance_review,
                                                    output/"instance_labels",identity=identity)
            elif independent:
                label_summary=label_world(world,frozen_path,output/"instance_labels",config,identity=identity,
                    **({"worker_factory":resident.acquire} if resident else {}))
            if resident:
                resident.close()
            data["capture_root"] = str(capture)
            data["source"]["instance_labeling"]=label_summary
            data["source"]["object_label_source"] = "sam31_fixed"
            reviewer=(lambda current: run_targeted_review(current, capture, config,
                output/"gpt_object_review", backend, image_paths=image_paths)) if args.targeted_review else None
            review_audit = replace_objects(data, world, capture, reviewer=reviewer,
                independent_labels=independent, region_reviewer=lambda current, earlier:
                    ensure_final_core_regions(current,capture,config,output/"gpt_final_core_regions",
                        image_paths=image_paths,earlier=(earlier or {}).get("object_region_fallback")))
            review_summary = ({"status": "disabled"} if review_audit is None else
                              {k: review_audit[k] for k in ("protocol","status","eligible","selected_count","reviewed_count","unreviewed_count","counts","requests","conflict_eligible","conflict_reviewed_count","presented_count","api_attempts","cache_hits","region_boundary_eligible","region_boundary_selected","region_boundary_resolved","region_boundary_review","object_region_fallback","structural_portal_review","shared_max_calls","object_max_calls","mandatory_core_review","mandatory_spatial_review","effective_shared_max_calls","total_requests","total_api_attempts","total_cache_hits")})
            performed_review = bool(review_audit and review_audit["updates"])
            data["source"]["targeted_object_review"] = review_summary
            after = object_stats(data["semantic"]["entities"])
            meta = detector_meta
            data["source"]["object_detector"] = meta
            data["source"].update(instance_fusion_protocol=PROTOCOL,
                instance_fusion_method=METHOD,
                object_vocabulary_revision=VOCABULARY_REVISION, object_evidence_policy=world.object_policy,
                object_candidate_classes=classes, object_prompt_reference_audit=object_prompt_audit(classes),
                object_prompt_classes=classes, object_prompt_policy=prompt_policy(mapping),
                sam31_range_filter=range_report,
                sam31_spatial_merge=compact_spatial_audit(spatial_audit))
            data["source"]["object_resolution_replay"] = {
                "baseline_sha256": file_digest(baseline), "input": meta["input"],
                "detector_backend": backend, "model_ablation": (old_detector or {}).get("backend") != backend,
                "baseline_detector": old_detector,
                "unique_detector_poses": len(refs), "gpt_object_review": performed_review,
                "targeted_object_review": review_summary,
                "original_evaluation_poses_used": False, "current_vocabulary_and_fusion": True,
                "fusion_protocol": PROTOCOL}
            data.setdefault("semantic_observation_audit", {}).update(
                detector_refs=refs, detector_errors=[], excluded_detector_categories=dict(excluded),
                retained_unconfirmed=after["unreviewed"], semantic_complete=False,
                new_object_review_performed=performed_review, sam31_range_filter=range_report)
            if backend == "sam31":
                data["source"]["object_resolution_replay"]["semantic_sampling"] = {
                    **dict(sampling), "selected_views": len(refs),
                    "policy": "dense_pose" if keyframes is None else acquisition_protocol if sampling["coverage_plan_selected"] else keyframes.policy}
                if keyframes is not None:
                    data["source"]["object_resolution_replay"]["semantic_sampling"].update(
                        redundant_candidates=keyframes.redundant_candidates,range_m=keyframes.range_m,range_margin_m=keyframes.range_margin_m,
                                       probe_every=keyframes.probe_every,
                        max_probes=keyframes.max_probes,probe_views=sampling["probe_views"],
                        probe_accepted_proposals=sampling["probe_accepted_proposals"],
                        probe_new_entities_before_spatial_merge=sampling["probe_new_entities_before_spatial_merge"])
            write_json(output/"approach_revisit_requests.json",data.get("approach_revisit_requests",[]))
            write_json(output/"map.json", data)
            report = {"before": before, "after": after, "detector": meta,
                      "processed_views": len(refs), "kept_detections": dict(kept),
                      "excluded_detections": dict(excluded), "map": summarize(data),
                      "targeted_object_review": review_summary, "instance_labeling":label_summary}
            report.update(semantic_sampling=data["source"]["object_resolution_replay"]["semantic_sampling"],
                          stage_seconds=dict(timings), sam31_proposal_audit=dict(sam_audit),
                          sam31_range_filter=range_report,
                          sam31_spatial_merge=data["source"]["sam31_spatial_merge"],
                          detector_seconds=detector_seconds, replay_seconds_before_export=perf_counter() - replay_start)
            write_json(output/"comparison.json", report)
            record_details("replay_internal", {**dict(timings), "detector_seconds": detector_seconds})
            write_json(output/"vocabulary.json", classes)
            write_json(output/"objects-3d.json", data["semantic"]["entities"])
            print(f"Replayed {len(refs)} views, {before['entities']} -> {after['entities']} entities; "
                  f"see {output/'comparison.json'}", flush=True)


"""Offline object-only replay on a frozen, reviewed map; legacy or current fusion."""
import argparse
from collections import Counter
from contextlib import ExitStack
from math import dist
from pathlib import Path
from time import perf_counter

from ..io import append_jsonl, digest, file_digest, read_json, relpath, write_json
from ..pipeline.cli import locked
from ..pipeline.world import World
from ..worker import ModelWorker
from ..v2.build import load_depth
from ..v2.coverage import assert_connected_graph
from ..v2.detector_images import DetectorImages
from ..v2.geometry import Floor
from ..v2.semantic import previous_base_anchors, LANDMARK_HIERARCHY_PROTOCOL
from ..v2.object_vocabulary import detector_request, filter_detections, prompt_vocabulary, VOCABULARY_REVISION, object_category, object_prompt_audit
from ..pipeline.object_fusion import PROTOCOL, detector_status
from ..pipeline.spatial_dedup import consolidate_spatial_entities, SAM31_SPATIAL_MERGE_M
from .annotation import audit_region_connectivity
from .map import Observations, make_entity, rebuild_semantics, summarize
from .live_semantics import same_instance
from .targeted_object_review import run_targeted_review


REVIEWED = {"confirmed", "corrected", "gpt_observed"}


from .semantic_keyframes import SemanticKeyframes, pose_signature, rgb_profile


def cached_sam_detection(detector,request,cache,stats):
    """Resume exact-image inference, never reuse masks across camera views."""
    if cache is None:
        stats["model_calls"]+=1
        return detector.call(request)
    key=digest({"cache_protocol":"sam31_exact_image_v1","detector":detector.meta,
                "parameters":{k:v for k,v in request.items() if k!="image"},
                "image_sha256":file_digest(request["image"])})
    path=cache/(key+".json")
    if path.is_file():
        try:
            stored=read_json(path)
            raw=stored["response"]
            if stored["key"]==key and stored["response_sha256"]==digest(raw):
                stats["cache_hits"]+=1
                return raw
        except (OSError,ValueError,TypeError,KeyError):
            pass
    stats["model_calls"]+=1
    raw=detector.call(request)
    write_json(path,{"key":key,"response_sha256":digest(raw),"response":raw})
    return raw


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
            "categories": dict(Counter(e["category"] for e in rows)),
            "note": "Detection counts and confidence are not measured class accuracy."}


def replace_objects(data, world, capture, backend="yoloe", *, reviewer=None):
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
    # before replacing the old entities. Only old object-only anchors may go.
    entities = {k: e for k, e in old.items() if e.get("status") in REVIEWED}
    verified = list(entities.values())
    for eid, item in world.entities.items():
        pos = item["position"]
        if pos is None and world.legacy_fusion:
            continue
        category = item["category"]
        if world.legacy_fusion:
            duplicate = any(e["category"] == category and e["position"] is not None
                            and pos is not None and dist(e["position"], pos) < .35 for e in verified)
        else:
            duplicate = any(same_instance(item,e,.15,
                             same_label=object_category(category)==object_category(e["category"]),
                             policy=world.object_policy) for e in verified)
        if duplicate:
            continue
        ident = "resolution_" + eid
        if ident in entities:
            raise ValueError("new replay entity conflicts with reviewed identity")
        refs = sorted(item["views"])
        entity = make_entity(ident, category, category, [], pos, refs, observer,
                             detector_status(item["detector_evidence"]) if "detector_evidence" in item else
                             "multi_view_detection" if len(refs) > 1 else "unconfirmed_detection",
                             ("sam31_object_replay_rgbd" if backend == "sam31" else "yoloe_resolution_replay_rgbd"),
                             item["confidence"])
        if "detector_evidence" in item:
            entity["detector_evidence"] = item["detector_evidence"]
        entity["detections"] = item.get("attributes", [])
        entity["instance_observations"] = len(refs)
        if "merged_entity_ids" in item:
            entity["merged_entity_ids"] = ["resolution_" + i for i in item["merged_entity_ids"]]
        entities[ident] = entity
    data["semantic"]["entities"] = entities
    review_audit = reviewer(data) if reviewer is not None else None
    visual_relations = {k: r for k, r in data["semantic"]["relations"].items()
                        if r.get("status") == "gpt_visual_relation"
                        and all(x in entities or x in data["semantic"]["regions"]
                                for x in (r["subject"], r["object"]))}
    rebuild_semantics(data, floors, retained_base_anchors=retained)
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
            "previous_base_provenance": "recorded" if "base_nodes" in old_graph else "legacy_inferred",
            "new_high_nodes": len(new_high),
        }
    data["semantic"]["relations"].update(visual_relations)
    assert_connected_graph(nodes, edges, data["decision_graph"])
    data["region_connectivity_audit"] = audit_region_connectivity(data)
    return review_audit


def detector_settings(args, cfg, old_detector):
    """SAM uses its separate checkpoint; explicit historical YOLO keeps the identity lock."""
    mapping = cfg["mapping"]
    if args.detector_backend == "sam31":
        from ..sam31_detector import CHECKPOINT, IMAGE_SIZE
        weights = Path(args.detector_weights or f"models/{CHECKPOINT}").resolve()
        if weights.name != CHECKPOINT:
            raise ValueError(f"SAM 3.1 requires {CHECKPOINT}")
        if not weights.is_file():
            raise FileNotFoundError(f"{weights}; run scripts/download_models.sh --sam31-only")
        python = args.detector_python or ".sam31/bin/python"
        mapping["detector_imgsz"] = IMAGE_SIZE
        mapping["detector_weights"] = str(weights)
        return "sam31", python, "sam31-detector", weights, 600
    weights = Path(mapping["detector_weights"]).resolve()
    if file_digest(weights) != old_detector["weights_sha256"]:
        raise ValueError("resolution ablation must use the exact baseline YOLO weights")
    return "yoloe", cfg["student"]["model_python"], "detector", weights, 120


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
    parser.add_argument("--detector-backend", choices=("yoloe", "sam31"), default="sam31",
                        help="SAM 3.1 by default; explicitly select yoloe only for historical ablations")
    parser.add_argument("--detector-weights", help="SAM 3.1 checkpoint path (sam3.1_multiplex.pt)")
    parser.add_argument("--detector-python", help="Separate SAM 3.1 Python interpreter")
    parser.add_argument("--sam31-merge-m", type=float, default=None,
                        help="SAM same-category XYZ merge radius in metres (default 0.40)")
    parser.add_argument("--sam31-all-views", action="store_true",
                        help="Historical dense pose sampling instead of semantic keyframes")
    parser.add_argument("--sam31-cache-dir", help="Exact-image inference cache (default: sibling sam31-view-cache)")
    review_options = parser.add_mutually_exclusive_group()
    review_options.add_argument("--targeted-object-review", dest="targeted_review", action="store_true",
                                help="Verify a bounded set of risky/uncertain objects using GPT")
    review_options.add_argument("--skip-targeted-object-review", dest="targeted_review", action="store_false",
                                help="Detector-only ablation; SAM normally enables targeted review")
    parser.set_defaults(targeted_review=None)
    args = parser.parse_args(argv)
    if args.detector_backend == "sam31":
        # Current experiments use SAM only; no implicit loading of historical YOLO.
        args.current_vocabulary = True
        if args.vocabulary_tier is None:
            args.vocabulary_tier = "core"
    if args.targeted_review is True and not args.current_vocabulary:
        parser.error("--targeted-object-review requires --current-vocabulary")
    if args.detector_backend != "sam31" and (args.detector_weights or args.detector_python or args.sam31_merge_m is not None or args.sam31_all_views or args.sam31_cache_dir):
        parser.error("SAM-specific options require --detector-backend sam31")
    if args.sam31_merge_m is not None and not (0 < args.sam31_merge_m < float("inf")):
        parser.error("--sam31-merge-m must be finite and positive")
    if args.vocabulary_tier is not None and not args.current_vocabulary:
        parser.error("--vocabulary-tier requires --current-vocabulary")
    baseline, capture, output = Path(args.map).resolve(), Path(args.capture).resolve(), Path(args.output).resolve()
    if output == capture or capture in output.parents or output == baseline.parent or (output.exists() and any(output.iterdir())):
        raise FileExistsError("object replay requires a fresh output directory outside the capture")
    data = read_json(baseline)
    cfg = read_json(capture/"config.json")
    config = read_json(args.config)
    if cfg["scene"] != data["source"]["scene"]:
        raise ValueError("capture and baseline refer to different scenes")
    old_detector = data["source"]["object_detector"]
    classes = data["source"]["object_candidate_classes"]
    if not old_detector or not classes:
        raise ValueError("baseline must include detector identity and original vocabulary")
    mapping = cfg["mapping"]
    for key in ("detector_weights", "detector_rgb_resolution", "detector_imgsz"):
        if key in config["mapping"]:
            mapping[key] = config["mapping"][key]
        else:
            mapping.pop(key, None)
    modern = args.current_vocabulary or data["source"].get("instance_fusion_protocol")==PROTOCOL
    if modern and not args.current_vocabulary:
        mapping["object_evidence"] = data["source"].get("object_evidence_policy", {})
    if args.current_vocabulary:
        mapping["object_evidence"] = config["mapping"].get("object_evidence", {})
        mapping["detector_expand_observed_cues"] = False
        mapping.pop("detector_classes", None)
        mapping["detector_vocabulary_tier"] = args.vocabulary_tier or config["mapping"].get("detector_vocabulary_tier", "full")
        classes = prompt_vocabulary(mapping, [], {})
    backend, python, worker_mode, weights, timeout = detector_settings(args, cfg, old_detector)
    # The map references only acquired mapping views; no evaluation poses.
    frames = data["frames"]
    acquired = {f["id"]: f for f in read_json(capture/"frames.json")}
    if any(acquired.get(k) != f for k, f in frames.items()):
        raise ValueError("map frames do not match the original acquired frame manifest")
    split = read_json(capture/"split.json")
    mapping_ids = {str(t["id"]) for t in split["mapping"]}
    if not frames or any(str(f["episode_id"]) not in mapping_ids for f in frames.values()):
        raise ValueError("object replay is restricted to original mapping task observations")
    before = object_stats(data["semantic"]["entities"])
    world = World(cfg["scene"], mapping, cfg["sensors"], legacy_fusion=not modern)
    seen, refs = set(), []
    kept, excluded = Counter(), Counter()
    sam_audit = Counter()
    sampling = Counter()
    keyframes = SemanticKeyframes() if backend == "sam31" and not args.sam31_all_views else None
    cache = (Path(args.sam31_cache_dir).resolve() if args.sam31_cache_dir
             else output.parent/"sam31-view-cache") if backend == "sam31" else None
    if cache is not None and (cache == capture or capture in cache.parents or
                              cache == baseline.parent or cache == output):
        raise ValueError("SAM cache must not write into frozen capture/map or replay output")
    timings = Counter()
    image_paths = {}
    targeted_enabled = args.targeted_review if args.targeted_review is not None else backend == "sam31"
    replay_start = perf_counter()
    detector_seconds = 0.0
    with locked(output), ExitStack() as stack:
        images = stack.enter_context(DetectorImages(cfg, frames, capture, output, data["source"]["scene_identity"]))
        detector = stack.enter_context(ModelWorker(python, worker_mode, weights, output/"detector.log", timeout=timeout))
        if backend == "yoloe":
            for key in ("weights_sha256", "ultralytics", "prompt_free"):
                if detector.meta.get(key) != old_detector.get(key):
                    raise ValueError(f"baseline detector {key} changed; not a resolution-only comparison")
        elif detector.meta.get("backend") != "sam31" or detector.meta.get("prompt_free") is not False:
            raise ValueError("expected text-prompt SAM 3.1 worker")
        if targeted_enabled and detector.meta["prompt_free"]:
            raise ValueError("targeted object review requires a fixed text-prompt detector")
        for fid, frame in frames.items():
            for view, record in frame["views"].items():
                sampling["captured_views"] += 1
                sig = pose_signature(record["camera"])
                if sig in seen:
                    sampling["duplicate_poses"] += 1
                    continue
                seen.add(sig)
                depth = None
                if keyframes is not None:
                    t = perf_counter()
                    depth = load_depth(relpath(capture, record["depth"]))
                    rgb = rgb_profile(relpath(capture, record["rgb"]))
                    priority = frame.get("event") in {"decision", "decision_after_survey", "task_end", "post_task_end"}
                    selected = keyframes.keep(record["camera"], depth, rgb, priority)
                    timings["keyframe_selection_seconds"] += perf_counter()-t
                    if not selected:
                        sampling["redundant_views"] += 1
                        continue
                t = perf_counter()
                image = images.path(frame, view, record)
                timings["image_render_seconds"] += perf_counter()-t
                request = detector_request(image, weights, classes, imgsz=images.imgsz)
                t = perf_counter()
                old_calls = sampling["model_calls"]
                raw = (cached_sam_detection(detector,request,cache,sampling) if backend == "sam31"
                       else detector.call(request))
                timings["detector_wall_seconds"] += perf_counter()-t
                if backend == "sam31":
                    if sampling["model_calls"] > old_calls:
                        detector_seconds += raw["seconds"]
                    sam_audit.update(raw_proposals=raw["raw_proposal_count"],
                                     invalid_masks=raw["invalid_masks"],
                                     low_confidence_excluded=raw.get("low_confidence_excluded", 0),
                                     same_mask_suppressed=len(raw["same_mask_suppressed"]),
                                     max_detections_excluded=len(raw["max_detections_excluded"]))
                active, removed = filter_detections(raw, None if detector.meta["prompt_free"] else classes,
                                                     preserve_prompt_labels=not args.current_vocabulary and not detector.meta["prompt_free"])
                ref = f"{fid}:{view}"
                image_paths[ref] = image
                t = perf_counter()
                if depth is None:
                    depth = load_depth(relpath(capture, record["depth"]))
                world.detect(active, ref, depth, record["camera"], None)
                timings["fusion_seconds"] += perf_counter()-t
                t = perf_counter()
                append_jsonl(output/"detections.jsonl", {"view": ref, "image": str(image), **raw})
                timings["audit_write_seconds"] += perf_counter()-t
                kept.update(r["category"] for r in active["detections"])
                excluded.update(str(r["category"]) for r in removed)
                refs.append(ref)
                if len(refs) % 100 == 0:
                    print(f"Replayed {len(refs)} original mapping views; "
                          f"{sampling['redundant_views']} redundant, {sampling['cache_hits']} cached; "
                          f"{perf_counter()-replay_start:.1f}s elapsed", flush=True)
        data["capture_root"] = str(capture)
        if backend == "sam31":
            spatial_audit = consolidate_spatial_entities(
                world.entities, world.object_policy,
                args.sam31_merge_m if args.sam31_merge_m is not None else SAM31_SPATIAL_MERGE_M)
            write_json(output/"spatial-merge-audit.json", spatial_audit)
        # Activate the current core-landmark hierarchy BEFORE rebuilding the
        # graph, including for historical frozen maps without role metadata.
        if args.current_vocabulary and not detector.meta["prompt_free"]:
            data["source"]["object_label_source"] = "sam31_fixed" if backend == "sam31" else "yoloe_fixed"
        if targeted_enabled:
            review_audit = replace_objects(data, world, capture, backend, reviewer=lambda current:
                run_targeted_review(current, capture, config, output/"gpt_object_review",
                                    backend, image_paths=image_paths))
        else:
            replace_objects(data, world, capture, backend)
            review_audit = None
        review_summary = ({"status": "disabled"} if review_audit is None else
                          {k: review_audit[k] for k in ("protocol","status","eligible","selected_count","reviewed_count","unreviewed_count","counts","requests")})
        performed_review = bool(review_audit and review_audit["updates"])
        data["source"]["targeted_object_review"] = review_summary
        after = object_stats(data["semantic"]["entities"])
        meta = {**detector.meta, "backend": backend, "input": images.metadata()}
        data["source"]["object_detector"] = meta
        if args.current_vocabulary:
            data["source"].update(instance_fusion_protocol=PROTOCOL,
                object_vocabulary_revision=VOCABULARY_REVISION, object_evidence_policy=world.object_policy,
                object_candidate_classes=classes, object_prompt_reference_audit=object_prompt_audit(classes), object_prompt_classes=[] if detector.meta["prompt_free"] else classes,
                object_prompt_policy="fixed")
        if backend == "sam31":
            data["source"]["object_label_source"] = "sam31_fixed"
            data["source"]["sam31_spatial_merge"] = {k: v for k, v in spatial_audit.items() if k != "clusters"}
        data["source"]["object_resolution_replay"] = {
            "baseline_sha256": file_digest(baseline), "input": images.metadata(),
            "detector_backend": backend, "model_ablation": backend == "sam31",
            "baseline_detector": old_detector,
            "unique_detector_poses": len(refs), "gpt_object_review": performed_review,
            "targeted_object_review": review_summary,
            "original_evaluation_poses_used": False, "current_vocabulary_and_fusion": args.current_vocabulary,
            "fusion_protocol": PROTOCOL if modern else "rgbd_instance_bounds_multiview_v1"}
        data.setdefault("semantic_observation_audit", {}).update(
            detector_refs=refs, detector_errors=[], excluded_detector_categories=dict(excluded),
            retained_unconfirmed=after["unreviewed"], semantic_complete=False,
            new_object_review_performed=performed_review)
        if backend == "sam31":
            data["source"]["object_resolution_replay"]["semantic_sampling"] = {
                **dict(sampling), "selected_views": len(refs),
                "policy": "dense_pose" if keyframes is None else "rgbd_semantic_keyframes_v1"}
        write_json(output/"map.json", data)
        report = {"before": before, "after": after, "detector": meta,
                  "processed_views": len(refs), "kept_detections": dict(kept),
                  "excluded_detections": dict(excluded), "map": summarize(data),
                  "targeted_object_review": review_summary}
        if backend == "sam31":
            sampling_report = {**dict(sampling), "selected_views": len(refs),
                               "policy": "dense_pose" if keyframes is None else "rgbd_semantic_keyframes_v1"}
            report["semantic_sampling"] = sampling_report
            report["stage_seconds"] = dict(timings)
            report["sam31_proposal_audit"] = dict(sam_audit)
            report["sam31_spatial_merge"] = data["source"]["sam31_spatial_merge"]
            report["detector_seconds"] = detector_seconds
            report["replay_seconds_before_export"] = perf_counter() - replay_start
        write_json(output/"comparison.json", report)
        write_json(output/"vocabulary.json", classes)
        write_json(output/"objects-3d.json", data["semantic"]["entities"])
        print(f"Replayed {len(refs)} views, {before['entities']} -> {after['entities']} entities; "
              f"see {output/'comparison.json'}", flush=True)

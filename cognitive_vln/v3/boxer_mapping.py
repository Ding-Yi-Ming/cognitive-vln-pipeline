"""Production object mapping: existing SAM 3.1 proposals + official Boxer.

Keep the reference-free navigable geometry and region review independent of
object predictions. Only the external official fuser assigns 3D instances.
"""
import argparse
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

from ..io import read_json, write_json
from ..sam31_detector import cached_sam_detection, open_detector, segmentation_mode
from ..v2.build import load_depth
from ..v2.coverage import assert_connected_graph
from ..v2.detector_images import DetectorImages
from ..v2.geometry import Floor
from ..v2.landmark_tiers import core_risk_needs_visual_review
from ..v2.object_vocabulary import (OBJECT_PROTOCOL, VOCABULARY_REVISION, detector_request,
    prompt_vocabulary, sam31_mapping_detections, known_object_category)
from ..v2.semantic import previous_base_anchors, LANDMARK_HIERARCHY_PROTOCOL
from .boxer_boxes import REVISION, get_view, proposal
from .landmark_mapping import _prepare_detection_images, fixed_landmark_prompts
from .semantic_keyframes import pose_signature
from .map import Observations, make_entity, rebuild_semantics, summarize
from .review import representative_refs
from .object_regions import bind_object_regions
from .annotation import audit_region_connectivity
from .approach_refine import refine_object_approaches

PROTOCOL = "sam31_official_boxer_offline_v1"
METHOD = "official_boxer"


def validate_capture(data, capture):
    capture = Path(capture)
    originals = {f["id"]: f for f in read_json(capture/"frames.json")}
    allowed = {str(r["id"]) for r in read_json(capture/"split.json")["mapping"]}
    if not data["frames"] or any(originals.get(fid) != frame or str(frame["episode_id"]) not in allowed
           for fid, frame in data["frames"].items()):
        raise ValueError("Boxer requires original mapping-only observations")
    meta = read_json(capture/"capture.json")
    if (meta["scene"] != data["source"]["scene"] or
            meta.get("scene_identity") != data["source"].get("scene_identity")):
        raise ValueError("capture scene identity differs from map")


def collect_sam(data, capture, cfg, output, *, dense, cache, on_start=None, on_view=None, refs=None):
    """Keep SAM's original pre-geometry text proposals, including overflow."""
    mapping = cfg["mapping"]
    proposal_mode = mapping.get("boxer", {}).get("sam_proposals", "masks")
    if proposal_mode not in {"boxes", "masks"}:
        raise ValueError("mapping.boxer.sam_proposals must be boxes or masks")
    native_boxes = proposal_mode == "boxes"
    mode = segmentation_mode(mapping)
    if mode == "automatic":
        raise ValueError("Boxer mapping requires SAM text category proposals (text/hybrid)")
    classes = (fixed_landmark_prompts() if mapping.get("detector_vocabulary_tier", "full") == "full"
               and "detector_classes" not in mapping else prompt_vocabulary(mapping, [], {}))
    if mapping.get("detector_expand_observed_cues", False):
        raise ValueError("Boxer mapping uses fixed SAM vocabulary, not task-derived prompts")
    with DetectorImages(cfg, data["frames"], capture, output, data["source"]["scene_identity"]) as images:
        if refs is None:
            paths = _prepare_detection_images(cfg, data["frames"], images, capture, dense=dense,
                                              depth_loader=load_depth)
        else:
            if (not isinstance(refs, list) or not refs or
                    any(not isinstance(ref, str) for ref in refs) or len(set(refs)) != len(refs)):
                raise ValueError("test refs must be a nonempty JSON list of distinct mapping views")
            paths = {}
            for ref in sorted(refs):
                fid, view = ref.rsplit(":",1)
                paths[ref]=str(images.path(data["frames"][fid],view,get_view(data,ref)))
        image_meta = images.metadata()
    if not paths:
        raise ValueError("no acquired semantic views selected")
    paths = dict(sorted(paths.items()))
    if on_start is not None:
        on_start(paths, classes)
    rows, stats = {}, Counter()
    started = perf_counter()
    with open_detector(mapping, output/"detector.log", directed_only=True,
                       **({"boxes_only": True} if native_boxes else {})) as detector:
        meta = {**detector.meta, "input": image_meta, "prompt_classes": classes}
        for i, (ref, path) in enumerate(paths.items(), 1):
            request = detector_request(path, detector.meta["weights"], classes, imgsz=images.imgsz,
                                       **({"hybrid_auto_policy":"never"} if mode == "hybrid" and not native_boxes else {}))
            response = cached_sam_detection(detector, request, cache, stats)
            active, excluded = sam31_mapping_detections(response, classes)
            if native_boxes and (response.get("proposal_geometry") != "box" or
                    response.get("segmentation_head_enabled") is not False or
                    any("polygon" in p or "box2d_xyxy_normalized" not in p for p in active["detections"])):
                raise ValueError("native SAM box path returned incompatible evidence")
            # In the existing hybrid mode, category is a class-agnostic
            # placeholder and proposal_hint contains the actual text label.
            if any(proposal(p)["label"] not in classes for p in active["detections"]):
                raise ValueError(f"SAM response contains an unprompted label: {ref}")
            rows[ref] = {"response": active}
            if on_view is not None:
                # Send immediately after SAM completes this image. The OS
                # pipe bounds how far SAM can run ahead of the consumer.
                on_view(ref, active)
            stats["vocabulary_excluded"] += len(excluded)
            stats["proposals"] += len(active["detections"])
            if i == 1 or i % 50 == 0 or i == len(paths):
                print(f"SAM 3.1 {i}/{len(paths)} views; {stats['proposals']} raw queries", flush=True)
    # Store the exact image that generated each proposal (not a low-res
    # thumbnail and not a previously reviewed entity's surviving mask).
    manifest = output/"inference.json"
    write_json(manifest, {"rows": rows, "images": paths})
    return manifest, meta, {"selected_views":len(paths), "policy":"fixed_test_refs" if refs is not None else "dense_pose" if dense else "semantic_keyframes",
                            "sam_stage_seconds":perf_counter()-started,
                            **dict(stats)}


def detection_and_boxes(data, capture, cfg, attempt, *, dense, cache, refs=None):
    """One SAM producer, one persistent official Boxer runner, one final fuse."""
    opt = cfg["mapping"].get("boxer", {})
    streaming = opt.get("streaming", True)
    source_map = attempt/"input_map.json"
    write_json(source_map, {"source":{"scene":data["source"]["scene"]},"frames":data["frames"]})
    manifest = attempt/"inference.json"
    result = attempt/"boxes"
    plan = attempt/"stream_plan.json"
    command = [str(opt.get("python",".boxer/bin/python")), "-u", "-m", "cognitive_vln.v3.boxer_boxes",
        "--map",str(source_map),"--capture",str(Path(capture).resolve()),
        "--stream-plan" if streaming else "--sam-inference",str(plan if streaming else manifest),
        "--boxer-root",str(opt.get("root","../boxer")),"--output",str(result),
        "--device",str(opt.get("device","cuda"))]
    for key, default in (("thresh3d",.5),("fusion_conf",.55),("fusion_iou",.3),
                         ("min_detections",4),("overlay_views",20)):
        command.extend(["--"+key.replace("_","-"),str(opt.get(key,default))])
    env = os.environ.copy()
    env.setdefault("PYTHONHASHSEED", "0")
    if opt.get("cuda_visible_devices") is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(opt["cuda_visible_devices"])
    process = None
    started = perf_counter()
    def start(paths, classes):
        nonlocal process
        write_json(plan, {"images":paths,"prompt_classes":classes})
        write_json(attempt/"run.json", {"command":command,"streaming":True,
            "boxer_cuda_visible_devices":env.get("CUDA_VISIBLE_DEVICES"),"status":"started"})
        process = subprocess.Popen(command, stdin=subprocess.PIPE, text=True, encoding="utf-8", env=env)

    def publish(ref, active):
        if process.poll() is not None:
            raise RuntimeError(f"Boxer streaming worker exited ({process.returncode}); inspect its log")
        message = {"ref":ref,"proposals":[proposal(p) for p in active["detections"]],
                   "sam_ready_monotonic_s":perf_counter()}
        process.stdin.write(json.dumps(message, ensure_ascii=False, allow_nan=False)+"\n")
        process.stdin.flush()

    try:
        manifest, detector, sampling = collect_sam(data, capture, cfg, attempt, dense=dense, cache=cache,
            on_start=start if streaming else None, on_view=publish if streaming else None, refs=refs)
        sampling["detector_refs"] = list(read_json(manifest)["rows"])
        detector["backend"] = "sam31"
        detector["geometry_backend"] = METHOD
        write_json(attempt/"run.json",{"command":command,"detector":detector,"sampling":sampling,
            "streaming":streaming,"boxer_cuda_visible_devices":env.get("CUDA_VISIBLE_DEVICES"),
            "status":"sam_complete"})
        if streaming:
            process.stdin.close()
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, command)
        else:
            subprocess.run(command,check=True,env=env)
        write_json(attempt/"run.json",{"command":command,"detector":detector,"sampling":sampling,
            "streaming":streaming,"boxer_cuda_visible_devices":env.get("CUDA_VISIBLE_DEVICES"),
            "status":"completed"})
        write_json(attempt/"pipeline_timing.json", {"streaming":streaming,
            "sam_stage_seconds":sampling["sam_stage_seconds"],
            "sam_and_boxer_wall_seconds":perf_counter()-started})
        return manifest, detector, sampling, result
    finally:
        # No orphan GPU process if SAM aborts, or if a broken pipe exposes a
        # failed Boxer worker. Never silently rerun serially/change settings.
        if process is not None:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            if not process.stdin.closed:
                try:
                    process.stdin.close()
                except BrokenPipeError:
                    pass


def install_boxes(data, capture, boxes_dir, detector, sampling, *, review=None):
    """Replace ALL previous object identities with the official fusion output."""
    summary = read_json(boxes_dir/"summary.json")
    if (summary["method"] != METHOD or summary["upstream_revision"] != REVISION
            or summary.get("runner") != "run_boxer.py --cache2d --fuse"
            or summary.get("runner_executed") != bool(summary["queries"] or summary.get("streaming"))
            or summary["input"] != "raw_sam_rgbd" or summary["views"] != sampling["selected_views"]
            or sorted(summary["view_refs"]) != sorted(sampling["detector_refs"])):
        raise ValueError("not a complete native SAM/Boxer replay")
    fused = read_json(boxes_dir/"fused_boxes.json")
    if fused["scene"] != data["source"]["scene"] or len(fused["objects"]) != summary["fused_boxes"]:
        raise ValueError("Boxer fusion scene or output count mismatch")
    predictions = read_json(boxes_dir/"per_view_boxes.json")
    if len(predictions) != summary["queries"]:
        raise ValueError("incomplete Boxer predictions")
    lookup = {(r["view"], r["job_index"], r["query_index"]):r for r in predictions if r["accepted"]}
    if len(lookup)!=summary["accepted_boxes"] or not all(r["view"] in summary["view_refs"] for r in predictions):
        raise ValueError("inconsistent accepted predictions")
    old, graph = data["semantic"]["entities"], data["decision_graph"]
    nodes, edges = data["geometry"]["nodes"], data["geometry"]["edges"]
    retained = previous_base_anchors(nodes, graph, old,
        layered=data["source"].get("landmark_hierarchy_protocol")==LANDMARK_HIERARCHY_PROTOCOL)
    floors = [Floor.load(f) for f in data["floor_maps"]]
    observer = Observations(data["frames"], capture, nodes, floors)
    entities, used = {}, set()
    pending = {}
    if review is not None:
        from .boxer_review import PROTOCOL as REVIEW_PROTOCOL
        if (review.get("protocol") != REVIEW_PROTOCOL or review.get("status") != "completed"
                or set(review.get("final", {})) != {b["id"] for b in fused["objects"]}):
            raise ValueError("Boxer semantic review incomplete or mismatched")
    for box in fused["objects"]:
        keys = [tuple(q) for q in box["source_queries"]]
        if not keys or len(keys) != box["support_count"] or len(set(keys)) != len(keys) or used.intersection(keys):
            raise ValueError("invalid or duplicated Boxer fusion provenance")
        used.update(keys)
        evidence = [lookup[q] for q in keys]
        refs = sorted({r["view"] for r in evidence})
        if refs != box["evidence_refs"]:
            raise ValueError("Boxer evidence references are inconsistent")
        distinct = len({pose_signature(get_view(data, ref)["camera"]) for ref in refs})
        eid = box["id"]
        verdict = review["final"][eid] if review is not None else None
        if verdict is not None:
            if verdict["status"] not in {"confirmed","pending","rejected"}:
                raise ValueError("unknown Boxer review decision")
            if verdict["status"] != "confirmed":
                pending[eid] = {"box":box,"review":verdict}
                continue
            if (not known_object_category(verdict.get("category"))
                    or verdict.get("geometry") != "supported"
                    or verdict.get("review_stage") not in {"qwen","gpt"}
                    or not verdict.get("evidence_refs")
                    or not set(verdict["evidence_refs"]) <= set(refs)):
                raise ValueError("invalid confirmed Boxer review evidence")
        label = verdict["category"] if verdict is not None else box["category"]
        # A geometric fusion is not semantic verification. Only multi-view,
        # label-consistent detections qualify as reliable; others stay possible.
        risky=core_risk_needs_visual_review({"category":label},sam31=True)
        reliable = verdict is not None or (distinct >= 2 and all(r["category"] == label for r in evidence) and not risky)
        detections = [{"frame":r["view"], "values":{"category":r["category"],
            "confidence":r["confidence"], "bounds_xyz":r["bounds_xyz"],
            "boxer_center_xyz":r["position"], "geometry_source":"boxer_prediction",
            "box2d_xyxy_normalized":r["box2d_xyxy_normalized"]}} for r in evidence]
        if eid in entities:
            raise ValueError("duplicate official instance ID")
        entity = make_entity(eid, label, label, [], box["position"], refs, observer,
            "confirmed" if verdict is not None else "multi_view_detection" if reliable else "unconfirmed_detection",
            "boxer_sam31_rgbd", box["confidence"], detections=detections)
        entity.update(bounds_xyz=box["bounds_xyz"], boxer_obb=box, detections=detections,
            instance_observations=distinct,
            detector_evidence={"tier":"reliable" if reliable else "candidate",
                "independent_views":distinct,"observed_labels":box["detector_label_votes"],
                "reasons":[] if reliable else (["unreviewed_risky_sam_category"] if risky else ["single_view_or_label_disagreement"])})
        if verdict is not None:
            entity.update(semantic_source="boxer_"+verdict["review_stage"]+"_visual_review",
                          boxer_visual_review=verdict,
                          vlm_annotation={"protocol":REVIEW_PROTOCOL, "status":"confirmed",
                              "category":label,"review_stage":verdict["review_stage"],
                              "evidence_refs":verdict["evidence_refs"],
                              "requires_external_review":False})
            if verdict["review_stage"] == "gpt":
                entity["gpt_object_review"] = "confirmed"
                entity["review_evidence"] = verdict["evidence_refs"]
        entity["representative_views"] = representative_refs(entity)
        entities[eid] = entity
    data["semantic"]["entities"] = entities
    # Preserve uncertain and rejected geometry separately, never as searchable
    # navigation targets. All raw candidate observations remain on disk.
    data["semantic"]["boxer_nonadmitted_candidates"] = pending
    data["capture_root"] = str(Path(capture).resolve())
    source = data["source"]
    # Do not inherit old object review identities, scores, or surface audits.
    for key in list(source):
        if key.startswith(("sam31_", "instance_label", "targeted_object", "reviewed_furniture",
                           "object_region_", "high_graph_object_replay", "large_instance")) or key in {
            "object_evidence_policy","object_prompt_reference_audit","object_resolution_replay"}:
            source.pop(key)
    source.update(object_label_source="boxer_fixed", object_detector=detector,
                  object_vocabulary_protocol=OBJECT_PROTOCOL, object_vocabulary_revision=VOCABULARY_REVISION,
                  object_candidate_classes=detector["prompt_classes"], object_prompt_classes=detector["prompt_classes"],
                  object_prompt_policy="fixed_sam31_text", instance_fusion_protocol=PROTOCOL,
                  instance_fusion_method=METHOD, boxer=summary, object_review_mode="qwen_gpt" if review is not None else "none",
                  semantic_sampling=sampling, object_approach_protocol="observed_visibility_multi_landing_v2")
    source.pop("boxer_review",None)
    if review is not None:
        source["boxer_review"] = {k:review[k] for k in ("protocol","status","candidate_count","counts")}
    region_audit={k:v for k,v in data.get("semantic_observation_audit",{}).items()
                  if k.startswith("region_") or k in {"reviewed_regions","feature_based_regions","regions_without_visual_evidence"}}
    data["semantic_observation_audit"] = {**region_audit,"detector_refs":sampling["detector_refs"],
        "acquired_views":sum(len(f["views"]) for f in data["frames"].values()),
        "semantic_complete":False,"boxer_fused_instances":len(fused["objects"]),
        "boxer_admitted_instances":len(entities),"boxer_nonadmitted_instances":len(pending),
        "object_prompt_count":len(detector["prompt_classes"])}
    # Existing region/approach code never promotes a predicted center to a
    # measured surface: the only depth-supported positions are checked against
    # captured depth, and the original navigable geometry remains authoritative.
    bind_object_regions(data, floors, require_bound=False)
    refine_object_approaches(data, floors, observer)
    rebuild_semantics(data, floors, retained_base_anchors=retained,
                      require_object_regions=False, objects_already_bound=True)
    assert_connected_graph(nodes, edges, data["decision_graph"])
    data["region_connectivity_audit"] = audit_region_connectivity(data)
    return data


def run_and_install(data, capture, cfg, output, *, dense=False, cache=None, review_regions=False):
    validate_capture(data, capture)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    # Never overwrite previous failed runs or active frozen data.
    i = 0
    while (attempt := output/f"attempt_{i:03d}").exists():
        i += 1
    attempt.mkdir()
    manifest, detector, sampling, result = detection_and_boxes(data, capture, cfg, attempt, dense=dense,
        cache=Path(cache) if cache else output.parent/"sam31-view-cache")
    if review_regions:
        # Preserve the independent structural/region boundary review, not the
        # old object-label/instance reviewer. Replays never rerun region review.
        from .region_boundary_review import run_region_boundary_review
        from .portal_review import run_portal_review
        paths = read_json(manifest)["images"]
        run_region_boundary_review(data,capture,cfg,attempt/"region_boundaries",
            image_paths=paths,max_calls=2,ensure_core=False)
        audit=run_portal_review(data,capture,cfg,attempt/"structural_portals",
            image_paths=paths,max_calls=1)
        data["source"]["structural_portal_review"]={k:v for k,v in audit.items()
            if k not in {"selected","updates","errors"}}
    from .boxer_review import run_box_review
    audit = run_box_review(data,capture,cfg,manifest,result,attempt/"object_review")
    return install_boxes(data, capture, result, detector, sampling, review=audit)


def replay_main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map", required=True)
    p.add_argument("--capture", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--config", default="configs/main.json")
    p.add_argument("--vocabulary-tier", choices=("full","core","detail"))
    p.add_argument("--sam31-all-views", action="store_true")
    p.add_argument("--sam31-mode", choices=("hybrid","text"))
    p.add_argument("--sam31-cache-dir")
    p.add_argument("--test-refs", help="JSON list of acquired view refs; run detection, fusion and configured review without installing a partial map")
    p.add_argument("--serial-boxer", action="store_true", help="Compare with processing all SAM views before Boxer starts")
    p.add_argument("--sam-proposals", choices=("boxes","masks"), help="Native boxes or legacy mask-based ablation")
    p.add_argument("--skip-boxer-review", action="store_true", help="Unreviewed geometry-only diagnostic; only allowed with --test-refs")
    args = p.parse_args(argv)
    if args.skip_boxer_review and not args.test_refs:
        p.error("--skip-boxer-review requires --test-refs")
    capture, output, baseline = (Path(v).resolve() for v in (args.capture,args.output,args.map))
    if output == capture or capture in output.parents or output == baseline.parent or (output.exists() and any(output.iterdir())):
        raise FileExistsError("object replay requires a fresh output directory outside capture and map")
    data = read_json(baseline)
    if data.get("schema_version") != 7 or data["source"].get("whole_map_review_mode") != "gpt":
        raise ValueError("object replay requires a frozen region-reviewed map")
    if not args.test_refs:
        from .evaluate import validate_frozen_map
        validate_frozen_map(data, "map_only")
    cfg = read_json(capture/"config.json")
    new_config = read_json(args.config)
    new = new_config["mapping"]
    cfg["review"] = deepcopy(new_config.get("review", cfg.get("review",{})))
    for key in ("detector_weights","detector_python","detector_classes","detector_vocabulary_tier",
                "detector_expand_observed_cues","detector_rgb_resolution","detector_imgsz","semantic_keyframes",
                "sam31_mode","boxer"):
        if key in new:
            cfg["mapping"][key] = deepcopy(new[key])
        else:
            cfg["mapping"].pop(key,None)
    if args.vocabulary_tier:
        cfg["mapping"]["detector_vocabulary_tier"] = args.vocabulary_tier
        cfg["mapping"].pop("detector_classes",None)
    if args.sam31_mode:
        cfg["mapping"]["sam31_mode"] = args.sam31_mode
    if args.serial_boxer:
        cfg["mapping"].setdefault("boxer",{})["streaming"] = False
    if args.sam_proposals:
        cfg["mapping"].setdefault("boxer",{})["sam_proposals"] = args.sam_proposals
    if args.skip_boxer_review:
        cfg["mapping"].setdefault("boxer",{}).setdefault("review",{})["enabled"] = False
    from ..performance import run_metrics
    with run_metrics(output, "replay-objects"):
        if args.test_refs:
            validate_capture(data, capture)
            # A fresh SAM cache by default, so a live timing comparison is
            # not accidentally a comparison against cached SAM responses.
            result = detection_and_boxes(data, capture, cfg, output, dense=False,
                cache=Path(args.sam31_cache_dir) if args.sam31_cache_dir else output/"sam31-cache",
                refs=read_json(args.test_refs))
            from .boxer_review import run_box_review, settings as review_config
            if review_config(cfg)["enabled"]:
                manifest, _, _, boxes_dir = result
                run_box_review(data,capture,cfg,manifest,boxes_dir,output/"object_review")
            return
        result = run_and_install(data, capture, cfg, output/"boxer", dense=args.sam31_all_views,
                                 cache=args.sam31_cache_dir)
        write_json(output/"construction.json", summarize(result))
        write_json(output/"map.json", result)

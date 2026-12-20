"""The single public entry point for the current mapping and evaluation protocol."""
import argparse
from pathlib import Path
import sys

from .io import file_digest, read_json, write_json
from .performance import run_metrics
from .run_identity import capture_revisions, code_revision, require_current_revision
from .mapping.exploration_goals import POLICY_VERSION
from .pipeline.cli import immutable
from .mapping import build, manual, reference_audit
from .mapping.object_vocabulary import OBJECT_PROTOCOL, VOCABULARY_REVISION, prompt_vocabulary
from .pipeline.object_fusion import evidence_policy
from .sam31_detector import (
    CHECKPOINT, IMAGE_SIZE, checkpoint, detector_mode, independent_labeling, matches_detector_weights,
    prompt_policy, segmentation_mode,
)
from .mapping.range_observations import EVIDENCE_PROTOCOL
from .mapping.stair_graph import ELEVATION_CONNECTOR_PROTOCOL
from .semantic import evaluate, map as review, region_refine, replay_objects, instance_labeler, review_frozen_portals
from .semantic.semantic_keyframes import SemanticKeyframes
from .semantic import directional_bindings, sol_navigation

CONFIG = "configs/main.json"


def map_scene(argv):
    parser = argparse.ArgumentParser(description="Run random-task GPT mapping, freeze geometry, and require full GPT review.")
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume", action="store_true", help="Continue an existing run within its original random task budget")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--tasks-only", action="store_true",
                       help="Save the online task capture without global exploration, offline processing or freeze")
    scope.add_argument("--continue-global", action="store_true",
                        help="With --resume, continue an incomplete global pass from its last recorded pose")
    parser.add_argument("--capture-only", action="store_true",
                        help="Stop after online capture, before offline processing or freeze")
    parser.add_argument("--teacher-max-calls", type=int)
    parser.add_argument("--no-detector", action="store_true", help="Use GPT and RGB-D without SAM 3.1")
    parser.add_argument("--sam31-all-views", action="store_true", help="Use dense SAM 3.1 pose sampling for a current-version experiment")
    parser.add_argument("--sam31-mode",choices=("hybrid","automatic","text"))
    parser.add_argument("--label-model",choices=instance_labeler.MODELS)
    args = parser.parse_args(argv)
    if args.continue_global and not args.resume:
        parser.error("--continue-global requires --resume")
    root = Path(args.output).resolve()
    capture, geometry, final = (root/n for n in ("capture", "geometry", "map"))
    if (final/"map.json").exists():
        raise FileExistsError("final map already exists; choose a new output directory")
    if not args.resume and (capture/"capture.json").exists():
        raise FileExistsError("capture exists; use --resume or a new output directory")
    cfg = read_json(args.config)
    revision=code_revision()
    initial_revision=revision
    if args.resume:
        if not (capture/"capture.json").exists():
            raise ValueError("resume requires an existing capture")
        saved=read_json(capture/"capture.json")
        initial_revision=capture_revisions(saved)[0]
        if saved.get("exploration_policy_version")!=POLICY_VERSION or read_json(capture/"config.json")!=cfg:
            raise ValueError("resume requires identical mapping settings and observation policy")
    options={"code_revision":initial_revision,"teacher_max_calls":args.teacher_max_calls,
             "no_detector":args.no_detector,"sam31_all_views":args.sam31_all_views,
             "sam31_mode":args.sam31_mode,"label_model":args.label_model}
    root.mkdir(parents=True,exist_ok=True)
    if args.resume and not (root/"mapping_options.json").is_file():
        raise ValueError("run options missing; start a new run")
    immutable(root/"mapping_options.json",options)
    from .mapping.run import MappingRun
    capture_args = ["--config", args.config, "--output", str(capture)]
    if args.tasks_only:
        capture_args.append("--tasks-only")
    if args.teacher_max_calls is not None:
        capture_args.extend(["--teacher-max-calls", str(args.teacher_max_calls)])
    if args.no_detector:
        capture_args.append("--no-detector")
    with run_metrics(root, "map"), MappingRun(root,cfg,EVIDENCE_PROTOCOL) as run:
        if args.resume and (capture/"capture.json").exists():
            capture_meta=read_json(capture/"capture.json")
            collect_more=capture_meta["tasks"]<cfg["mapping_tasks"]
            if not (args.continue_global or collect_more):
                collect_more=bool(capture_meta["interrupted_phase"])
            if args.continue_global or collect_more:
                manual.main(capture_args + ["--resume"] + (["--continue-global"] if args.continue_global else []))
                if args.continue_global and not args.capture_only and not read_json(capture/"capture.json")["mapping_coverage_ready"]:
                    raise ValueError("continued capture is not exportable; inspect coverage_progress.json")
        else:
            if args.continue_global:
                raise ValueError("global continuation requires an existing capture")
            manual.main(capture_args)
        if args.tasks_only:
            meta = read_json(capture/"capture.json")
            traces = build.read_traces(capture/"teacher_trajectories.jsonl")
            manual.validate_task_traces(traces,cfg["mapping_tasks"])
            if (not traces or len(traces)!=meta["tasks"] or len(traces)!=cfg["mapping_tasks"]
                    or meta.get("interrupted_phase") or traces[-1]["post_task"]["termination"]!="skipped_by_request"):
                raise ValueError("expected a completed task-only capture without global exploration")
            return
        if args.capture_only:
            return
        def compatible(path):
            source=read_json(path).get("source",{})
            mapping = {**cfg["mapping"], "sam31_mode":args.sam31_mode or segmentation_mode(cfg["mapping"])}
            independent=independent_labeling(mapping) and not args.no_detector
            from .semantic.landmark_mapping import (enabled as landmark_enabled, full_offline_prompts,
                                              configure_fixed_landmark_mapping, FIXED_DETECTION_PROTOCOL)
            fixed_landmarks = landmark_enabled({**cfg, "mapping": mapping})
            if fixed_landmarks:
                configure_fixed_landmark_mapping(mapping)
                expected_classes = full_offline_prompts()
            else:
                expected_classes=[] if segmentation_mode(mapping) == "automatic" else prompt_vocabulary(mapping,build.read_traces(capture/"teacher_trajectories.jsonl"),
                                                   {r["id"]:r for r in read_json(capture/"frames.json")})
            detector=source.get("object_detector")
            weights=checkpoint(cfg["mapping"]) if not args.no_detector else None
            detector_match=(detector is None if args.no_detector else
                            detector is not None and detector.get("backend")=="sam31"
                            and Path(detector.get("weights","")).resolve()==weights
                            and (not weights.is_file() or matches_detector_weights(weights, detector, path))
                            and detector_mode(detector)==segmentation_mode(mapping)
                            and detector.get("input",{}).get("rgb_resolution")==cfg["mapping"].get("detector_rgb_resolution")
                            and detector.get("input",{}).get("imgsz")==cfg["mapping"].get("detector_imgsz",IMAGE_SIZE)
                            and source.get("sam31_spatial_merge") is not None
                            and (not fixed_landmarks or detector.get("landmark_detection_protocol") == FIXED_DETECTION_PROTOCOL))
            expanded=mapping.get("detector_expand_observed_cues", False)
            label_source=("sam31_fixed" if not args.no_detector and (independent or not expanded) else "mixed_visual")
            keyframes = SemanticKeyframes.from_mapping(mapping) if not (args.no_detector or args.sam31_all_views) else None
            sampling_policy=("disabled" if args.no_detector else
                             "dense_pose" if args.sam31_all_views else "fixed_h3_or_keyframe_selection_v1" if fixed_landmarks else keyframes.policy)
            label_cfg = {**cfg, "instance_labeling": dict(cfg.get("instance_labeling", {}))}
            if args.label_model:
                instance_labeler.use_qwen_label_model(label_cfg, args.label_model)
            return (source.get("code_revision")==revision
                    and source.get("exploration_policy_version")==POLICY_VERSION
                    and source.get("object_vocabulary_protocol")==OBJECT_PROTOCOL
                    and source.get("object_prompt_policy")==prompt_policy(mapping)
                    and (not independent or (source.get("instance_labeling") or {}).get("settings_sha256")
                         == instance_labeler.annotation_settings_sha256(label_cfg))
                    and source.get("object_label_source")==label_source
                    and source.get("object_candidate_classes")==expected_classes and detector_match
                    and source.get("instance_fusion_protocol")==build.INSTANCE_FUSION_PROTOCOL
                    and (args.no_detector or source.get("instance_fusion_method")
                         ==build.INSTANCE_FUSION_METHOD)
                    and source.get("object_vocabulary_revision")==VOCABULARY_REVISION
                    and source.get("object_evidence_policy")==evidence_policy(cfg["mapping"])
                    and source.get("mapping_evidence_protocol")==EVIDENCE_PROTOCOL
                    and source.get("elevation_connector_protocol")==ELEVATION_CONNECTOR_PROTOCOL
                    and source.get("semantic_sampling",{}).get("policy")==sampling_policy
                    and (keyframes is None or all(
                        source.get("semantic_sampling",{}).get(k)==getattr(keyframes,k)
                        for k in ("probe_every","max_probes","range_m","range_margin_m","near_only")))
                    and source.get("frames_sha256")==file_digest(capture/"frames.json")
                    and source.get("teacher_trace_sha256")==file_digest(capture/"teacher_trajectories.jsonl"))
        if (geometry/"map.json").exists() and not compatible(geometry/"map.json"):
            raise ValueError("incompatible intermediate map; use a fresh output directory")
        if not (geometry/"map.json").exists():
            run.agent.run_tool("REQUEST_SAM_DETECTION",lambda:build.main(["--config",args.config,"--capture",str(capture),"--output",str(geometry)]+
                       (["--no-detector"] if args.no_detector else [])+
                       (["--sam31-all-views"] if args.sam31_all_views else [])+
                       (["--sam31-mode",args.sam31_mode] if args.sam31_mode else [])+
                       (["--label-model",args.label_model] if args.label_model else [])))
        review.main(["--map",str(geometry/"map.json"),"--config",args.config,"--output",str(final)])



def rebuild_map(argv):
    """Re-run offline detection and final review without new robot movement."""
    parser=argparse.ArgumentParser(description=rebuild_map.__doc__)
    parser.add_argument("--capture",required=True,help="Existing complete capture directory")
    parser.add_argument("--output",required=True,help="New experiment directory")
    parser.add_argument("--config",default=CONFIG,help="Source of offline detector and object-review settings")
    parser.add_argument("--vocabulary-tier", choices=("full","core","detail"), help="Override the configured official detector vocabulary tier")
    parser.add_argument("--no-detector",action="store_true")
    parser.add_argument("--sam31-cache-dir",help="Shared exact-image SAM cache for offline rebuild")
    parser.add_argument("--sam31-all-views",action="store_true",help="Use dense SAM 3.1 pose sampling for a current-version experiment")
    parser.add_argument("--sam31-mode",choices=("hybrid","automatic","text"))
    parser.add_argument("--label-model",choices=instance_labeler.MODELS)
    args=parser.parse_args(argv)
    root=Path(args.output).resolve()
    capture=Path(args.capture).resolve()
    if root==capture or capture in root.parents or (root.exists() and any(root.iterdir())):
        raise FileExistsError("rebuild requires a fresh output directory outside the capture")
    saved=read_json(capture/"capture.json")
    require_current_revision(saved)
    if saved.get("exploration_policy_version")!=POLICY_VERSION:
        raise ValueError("capture uses another observation policy; start a new run")
    with run_metrics(root, "rebuild-map"):
        cfg=read_json(capture/"config.json")
        current_cfg=read_json(args.config)
        detector_cfg=current_cfg["mapping"]
        # A frozen capture owns sensor geometry, not the current offline review budget.
        cfg["targeted_object_review"]=current_cfg.get("targeted_object_review",{})
        cfg["review"]=current_cfg.get("review",cfg.get("review",{}))
        cfg["instance_labeling"]=current_cfg.get("instance_labeling",{})
        cfg.pop("map_agent",None)
        for key in ("mapping_agent","portal_review","spatial_understanding","perception"):
            if key in current_cfg:cfg[key]=current_cfg[key]
        if args.label_model:
            instance_labeler.use_qwen_label_model(cfg, args.label_model)
        cfg["mapping"]["detector_weights"]=detector_cfg.get("detector_weights",f"models/{CHECKPOINT}")
        for key in ("detector_python","detector_classes","detector_vocabulary_tier","detector_expand_observed_cues","detector_rgb_resolution","experimental_detector_rerender","detector_imgsz","object_evidence","semantic_keyframes","sam31_mode"):
            if key in detector_cfg:
                cfg["mapping"][key]=detector_cfg[key]
            else:
                cfg["mapping"].pop(key,None)
        if args.sam31_mode:
            cfg["mapping"]["sam31_mode"]=args.sam31_mode
        if args.vocabulary_tier is not None:
            cfg["mapping"]["detector_vocabulary_tier"] = args.vocabulary_tier
            cfg["mapping"].pop("detector_classes", None)
        from .semantic.landmark_mapping import enabled as landmark_enabled, configure_fixed_landmark_mapping
        if landmark_enabled(cfg):
            configure_fixed_landmark_mapping(cfg["mapping"])
        if segmentation_mode(cfg["mapping"]) != "automatic":
            prompt_vocabulary(cfg["mapping"], [], {})
        root.mkdir(parents=True,exist_ok=True)
        effective=root/"rebuild_config.json"
        write_json(effective,cfg)
        from .mapping.map_agent import agent_dir
        from .mapping.processing_ledger import snapshot_processing_ledger
        snapshot_processing_ledger(agent_dir(capture),agent_dir(root))
        from .mapping.run import MappingRun
        from .semantic.offline_handoff import restore_online_semantics
        with MappingRun(root,cfg,EVIDENCE_PROTOCOL) as run:
            restore_online_semantics(agent_dir(capture),run.agent.store)
            run.agent.run_tool("REQUEST_SAM_DETECTION",lambda:build.main(["--config",str(effective),"--capture",str(capture),"--output",str(root/"geometry")]+
                       (["--sam31-cache-dir",args.sam31_cache_dir] if args.sam31_cache_dir else [])+
                       (["--no-detector"] if args.no_detector else [])+
                       (["--sam31-all-views"] if args.sam31_all_views else [])))
            review.main(["--config",str(effective),"--map",str(root/"geometry"/"map.json"),"--output",str(root/"map")])


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="cognitive-vln", description=__doc__)
    parser.add_argument("command", choices=["map", "rebuild-map", "evaluate", "evaluate-sol", "rebind-directions", "reference-audit", "refine-regions", "replay-objects", "label-instances", "review-portals", "convert-training-map"],
                        help="map: complete GPT mapping; rebuild-map: offline capture replay; evaluate: frozen-map navigation; evaluate-sol: Sol navigation with optional current RGB; rebind-directions: verify directional approaches; reference-audit: independent post-freeze GT audit; refine-regions: region-only map ablation; replay-objects: current-version object replay; convert-training-map: independent official MP3D training maps only")
    if not argv or argv[0] in ("-h","--help"):
        parser.print_help()
        return
    command = parser.parse_args(argv[:1]).command
    if command == "convert-training-map":
        from .semantic import official_training_map
        return official_training_map.main(argv[1:])
    return {"map":map_scene,"rebuild-map":rebuild_map,"evaluate":evaluate.main,"evaluate-sol":sol_navigation.main,"rebind-directions":directional_bindings.main,"reference-audit":reference_audit.main,"refine-regions":region_refine.main,"replay-objects":replay_objects.main,"label-instances":instance_labeler.main,"review-portals":review_frozen_portals.main}[command](argv[1:])


if __name__ == "__main__":
    main()


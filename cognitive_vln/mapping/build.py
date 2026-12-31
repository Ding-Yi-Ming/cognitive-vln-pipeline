"""Reconstruct and freeze a geometry map from captured RGB-D."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from ..io import append_jsonl, digest, file_digest, read_json, relpath, write_json
from ..pipeline.cli import locked
from ..run_identity import require_current_revision
from .exploration_goals import POLICY_VERSION
from ..pipeline.world import World
from ..pipeline.view_pipeline import OrderedViewPipeline, admit_view
from ..pipeline.mask_graph_fusion import consolidate_mapping_instances, compact_spatial_audit, METHOD as INSTANCE_FUSION_METHOD
from ..sam31_detector import cached_sam_detection, prefetch_fixed_sam, open_detector, segmentation_mode, independent_labeling, prompt_policy
from ..semantic.instance_labeler import freeze_instances, label_world, use_qwen_label_model
from ..semantic.landmark_mapping import (enabled as landmark_enabled, prepare_fixed_detection,
    fixed_landmark_prompts, full_offline_prompts, configure_fixed_landmark_mapping, mark_fixed_proposals, FIXED_DETECTION_PROTOCOL)
from ..semantic.semantic_keyframes import SemanticKeyframes, pose_signature, rgb_profile
from ..semantic.coverage_acquisition import PROTOCOL as ACQUISITION_PROTOCOL, acquisition_decision
from ..worker import WorkerUnavailable, ResidentLabelWorker
from .geometry import Floor, component_sets, geometry
from .stair_graph import ELEVATION_CONNECTOR_PROTOCOL, connector_catalog
from .range_observations import EVIDENCE_PROTOCOL, make_fusion, replay_clouds
from .fusion_checkpoint import load_checkpoint, validate_aliases
from .hazards import apply_marks, replay_detector_marks
from .black_void import replay_black_void
from .geometry_repair import replay_decision
from .coverage import assert_connected_graph, assess, completion_status, validate_task_traces
from .task_selection import next_random_task
from .frontier import FrontierHistory
from .semantic import bind, decision_graph
from .detector_images import DetectorImages
from .original_photos import semantic_frames, is_original
from .landmark_tiers import is_core_review_category
from ..pipeline.object_fusion import PROTOCOL as INSTANCE_FUSION_PROTOCOL
from .object_vocabulary import (OBJECT_PROTOCOL, VOCABULARY_REVISION, prompt_vocabulary, detector_request,
                                sam31_mapping_detections, object_prompt_audit)



def read_traces(path):
    return [json.loads(row) for row in path.read_text().splitlines() if row.strip()]


def load_depth(path):
    value=np.load(path,allow_pickle=False)
    if isinstance(value,np.lib.npyio.NpzFile):
        with value as data:
            return data["depth"]
    return value


def topology_audit(floors,nodes,edges):
    graph=Counter(n["floor"] for n in nodes.values())
    covers=[]
    for floor in floors:
        seeds=[row["cell"] for row in nodes.values() if row["floor"]==floor.id]
        area=int(floor.nav.sum())
        if seeds:
            gaps=cKDTree(seeds).query(np.argwhere(floor.nav))[0]*floor.cell
        else:
            gaps=np.asarray([])
        remaining={ident for ident,row in nodes.items() if row["floor"]==floor.id}
        components=[]
        while remaining:
            current=min(remaining)
            pending=[current]
            remaining.remove(current)
            count=0
            while pending:
                here=pending.pop()
                count+=1
                for edge in nodes[here]["adjacent"]:
                    other=edges[edge]["to"]
                    if other in remaining:
                        remaining.remove(other)
                        pending.append(other)
            components.append(count)
        covers.append({"floor":floor.id,"height_m":floor.y,"free_m2":float(floor.free.sum()*floor.cell**2),
                      "traversable_m2":float(area*floor.cell**2),"graph_nodes":graph[floor.id],
                      "observed_components":len(component_sets(floor)),"graph_components":len(components),
                      "largest_graph_component_fraction":max(components,default=0)/max(1,graph[floor.id]),
                      "max_node_coverage_gap_m":float(gaps.max()) if gaps.size else None,
                      "p95_node_coverage_gap_m":float(np.quantile(gaps,.95)) if gaps.size else None})
    by_id={f.id:f for f in floors}
    for edge in edges.values():
        f=by_id[nodes[edge["from"]]["floor"]]
        g=by_id[nodes[edge["to"]]["floor"]]
        pts=[tuple(p) for p in edge["cells"]]
        assert pts[0]==tuple(nodes[edge["from"]]["cell"]) and pts[-1]==tuple(nodes[edge["to"]]["cell"])
        if f.id!=g.id:
            a,b=tuple(np.asarray(pts[0])+f.origin),tuple(np.asarray(pts[-1])+g.origin)
            assert len(pts)==2 and f.contains(pts[0]) and g.contains(pts[-1])
            assert (a,g.id,b) in f.cross_links and (b,f.id,a) in g.cross_links
        else:
            assert all(f.contains(p) for p in pts)
            assert all(b in dict(f.neighbors(a)) for a,b in zip(pts,pts[1:]))
    return covers


from ..performance import timed, record_details

@timed("geometry_and_detection")
def build(args,cfg):
    root=Path(args.output).resolve()
    capture=Path(args.capture).resolve()
    meta=read_json(capture/"capture.json")
    require_current_revision(meta)
    if meta.get("exploration_policy_version")!=POLICY_VERSION:
        raise ValueError("capture uses another observation policy; start a new run")
    raw=read_json(capture/"frames.json")
    validate_aliases(raw)
    frames={r["id"]:r for r in raw}
    traces=read_traces(capture/"teacher_trajectories.jsonl")
    if (meta["tasks"]!=len(traces) or not 1<=len(traces)<=cfg["mapping_tasks"]
                            or len({t["episode_id"] for t in traces})!=len(traces)):
        raise ValueError("capture count and mapping task budget disagree")
    start=perf_counter()
    with locked(root), ExitStack() as stack:
        if (root/"map.json").exists():
            raise FileExistsError("this export already contains a frozen map")
        mapping=cfg["mapping"]
        mode="sensor_connected"
        if mapping.get("geometry_mode")!=mode or cfg.get("protocol")!="r2r_ce_official_v1-3":
            raise ValueError("only the current official sensor-connected mapping protocol is supported")
        if (meta.get("uses_reference_geometry") is not False
            or meta.get("mapping_geometry_validation")!=mode
            or meta.get("task_mapping_protocol")!="task_integrated_semantic_then_global_v3"
            or meta.get("mapping_evidence_protocol")!=EVIDENCE_PROTOCOL):
            raise ValueError("a fresh capture from the current semantic exploration protocol is required")
        validate_task_traces(traces,cfg["mapping_tasks"])
        for t in traces:
            total=len(t["steps"])-1
            if t["task_end_step"]>cfg["execution"]["max_actions"]:
                raise ValueError("original task exceeded its official action budget")
            if t["post_task"]["scope"]=="global_completion":
                if total-t["task_end_step"]>mapping["post_task_exploration"]["final_global_max_actions"]:
                    raise ValueError("final map sweep exceeded its separate action budget")
            elif total>cfg["execution"]["max_actions"]:
                raise ValueError("task plus local exploration exceeded its action budget")
        for t in traces:
            for check in t.get("route_station_checks",[]):
                frame=frames.get(check["frame"])
                if (not frame or frame["episode_id"]!=t["episode_id"]
                        or frame["pose"]["position"]!=check["position"]
                        or set(frame["views"])!=set(check["captured_views"])):
                    raise ValueError("route evidence station references an unacquired observation")
            for deferred in t.get("deferred_frontiers",[]):
                ident,view=deferred["evidence_ref"].split(":",1)
                if ident not in frames or frames[ident]["episode_id"]!=t["episode_id"] or view not in frames[ident]["views"]:
                    raise ValueError("deferred frontier lacks an acquired in-task evidence reference")
            for survey in t.get("route_surveys",[]):
                for ident in survey["frames"].values():
                    if ident not in frames or frames[ident]["episode_id"]!=t["episode_id"] or "front" not in frames[ident]["views"]:
                        raise ValueError("survey references an unacquired frame")
        split=read_json(capture/"split.json")
        if len(split["mapping"])!=cfg["mapping_tasks"] or len(split["evaluation"])!=cfg["evaluation_tasks"]:
            raise ValueError("fixed random mapping/evaluation manifest count mismatch")
        next_random_task(split["mapping"],traces)
        executed={t["episode_id"] for t in traces}
        if not executed<={r["id"] for r in split["mapping"]} or executed&{r["id"] for r in split["evaluation"]}:
            raise ValueError("mapping tasks outside the fixed disjoint random manifest")
        checkpoint_start=perf_counter()
        fusion=load_checkpoint(capture,cfg,meta["scene_identity"],raw)
        checkpoint_used=fusion is not None
        checkpoint_seconds=perf_counter()-checkpoint_start
        if not checkpoint_used:
            fusion=make_fusion(cfg)
        print("Reusing validated online fusion checkpoint" if checkpoint_used else
              "Replaying geometry from raw sensor evidence",flush=True)
        geometry_seconds=0.
        if not checkpoint_used:
            for index,frame in enumerate(raw,1):
                pose=frame["pose"]["position"]
                fusion.visit(pose)
                if not frame.get("geometry_reused_from"):
                    geometry_start=perf_counter()
                    for record in frame["views"].values():
                        depth=load_depth(relpath(capture,record["depth"]))
                        fusion.observe(depth,record["camera"],pose)
                    replay_clouds(fusion,frame,capture)
                    replay_black_void(fusion,frame,load_depth,capture)
                    replay_detector_marks(fusion,frame,load_depth,capture)
                    geometry_seconds+=perf_counter()-geometry_start
                if index%100==0:
                    print(f"Replayed geometry for {index}/{len(raw)} poses",flush=True)
            for trace in traces:
                for decision in trace["decisions"]:
                    apply_marks(fusion,frames,decision,load_depth,capture)
                    replay_decision(fusion,decision,frames)
                fusion.motion(trace["steps"])
        print("Checking connected geometry and elevation frontiers",flush=True)
        preflight_start=perf_counter()
        floors=fusion.finalize()
        settings={**mapping,"robot_clearance_m":fusion.safety}
        history_path=capture/"frontier_history.json"
        history=read_json(history_path) if history_path.exists() else {}
        floors,validation,_=assess(floors,traces[0]["steps"][0]["position"],settings,
            fusion=fusion,stair_marks=traces[-1].get("reported_stairs",[]),previous_passages=history.get("records",{}).values())
        progress=read_json(capture/"coverage_progress.json")
        validation.update(completion_status(validation,progress,traces,cfg["mapping_tasks"]))
        if history_path.exists():
            tracker=FrontierHistory(history,
                max_no_gain_attempts=mapping.get("frontier",{}).get("max_no_gain_attempts",3))
            from .exploration_goals import audit_history
            audit_history(validation,tracker)
        write_json(root/"exploration_audit.json",validation)
        hazard_observations=fusion.hazards.report()
        write_json(root/"hazard_observations.json",hazard_observations)
        write_json(root/"geometry_repair_audit.json",fusion.repair_history)
        if not validation["ready"]:
            raise ValueError("sensor-connected map is not exportable: inspect exploration_audit.json for safety/protocol blockers")
        if validation["coverage_status"]=="partial":
            print("Exporting connected partial map; unresolved frontiers remain unknown, not traversable.",flush=True)
        print("Validating the navigation graph",flush=True)
        nodes,edges=geometry(floors,traces)
        for floor in floors:
            floor.record_binding_walls(fusion.elevation)
        if not nodes:
            raise ValueError("observations yielded no clearance-checked traversable cells")
        assert_connected_graph(nodes,edges)
        audit=topology_audit(floors,nodes,edges)
        preflight_seconds=perf_counter()-preflight_start
        # Real photographs are semantic evidence only. Never feed them into
        # geometry/hazard fusion, motion, topology or route station validation.
        frames=semantic_frames(raw)
        raw_semantic=list(frames.values())
        # Establish exportability before spending time rendering or segmenting RGB.
        detector_refs=[]
        errors=[]
        excluded_labels=Counter()
        sampling=Counter()
        detector_seconds=0.
        keyframe_seconds=0.
        proposal_report=Counter()
        detector_meta=None
        dense=getattr(args,"sam31_all_views",False)
        semantic=World(meta["scene"],mapping,cfg["sensors"])
        independent=independent_labeling(mapping) and not args.no_detector
        fixed_landmarks=landmark_enabled(cfg)
        from .map_agent import active_agent,agent_dir
        from .landmark_measurement import directed_mapping_proposals
        from .processing_ledger import ProcessingLedger,sensor_record,detector_identity,combine_responses,identity,evidence_id,snapshot_processing_ledger
        agent=active_agent()
        ledger_root=agent.store.root if agent is not None else agent_dir(root)
        snapshot_processing_ledger(agent_dir(capture),ledger_root)
        ledger=ProcessingLedger(ledger_root)
        online_refs=ledger.online_evidence_refs()
        archived_refs={f"{fid}:{view}" for fid,frame in frames.items() for view,record in frame["views"].items() if record.get("rgb") and record.get("depth")}
        if online_refs-archived_refs:raise ValueError("online raw observations absent from committed capture: "+str(sorted(online_refs-archived_refs)))
        manifest={"frames_sha256":file_digest(capture/"frames.json"),"traces_sha256":file_digest(capture/"teacher_trajectories.jsonl"),"online_evidence_refs":sorted(online_refs),"state_revision":agent.store.state["revision"] if agent else None}
        manifest_path=root/"offline_run_manifest.json"
        if manifest_path.is_file():
            prior=read_json(manifest_path)
            if any(prior.get(k)!=manifest[k] for k in ("frames_sha256","traces_sha256","online_evidence_refs")):raise ValueError("offline capture inputs changed; use a new output directory")
            manifest=prior
        else:write_json(manifest_path,manifest)
        # Final measured geometry is now available. Freeze it before detector or label workers.
        from ..semantic.station_review import freeze_after_exploration
        freeze = freeze_after_exploration(agent, root, capture, cfg, traces, meta, frames,
                                         floors, nodes, edges, validation, manifest)
        if fixed_landmarks:
            configure_fixed_landmark_mapping(mapping)
            classes=full_offline_prompts()
        else:
            classes=[] if segmentation_mode(mapping) == "automatic" else prompt_vocabulary(mapping,traces,frames)
        label_images={}
        label_summary=None
        gpt_labels=cfg.get("instance_labeling",{}).get("landmark_reviewer")=="gpt"
        resident=stack.enter_context(ResidentLabelWorker(root/"qwen-residency.jsonl")) if not args.no_detector and fixed_landmarks and not gpt_labels else None
        if not args.no_detector:
            # Resume replays the whole semantic pass from cached inference.
            # Keep the range audit aligned with this pass, not earlier attempts.
            (root/"sam31_range_rejections.jsonl").write_text("",encoding="utf-8")
            keyframes=None if dense else SemanticKeyframes.from_mapping(mapping)
            sampling_path=root/"semantic_sampling.jsonl"
            sampling_path.write_text("",encoding="utf-8")
            seen_views=set()
            successful_original=set()
            images=stack.enter_context(DetectorImages(cfg,frames,capture,root,meta["scene_identity"]))
            detection_paths = prepare_fixed_detection(cfg,frames,images,capture,root,dense=dense,
                depth_loader=load_depth,forced_refs=online_refs,require_rgbd=True) if fixed_landmarks else {}
            detector=stack.enter_context(open_detector(mapping,root/"detector.log", **({"directed_only": True} if fixed_landmarks else {})))
            detector_meta={**detector.meta,"input":images.metadata(),
                           **({"landmark_detection_protocol":FIXED_DETECTION_PROTOCOL} if fixed_landmarks else {})}
            cache=(Path(args.sam31_cache_dir).resolve() if getattr(args,"sam31_cache_dir",None)
                   else root.parent/"sam31-view-cache")
            if cache==capture or capture in cache.parents:
                raise ValueError("SAM cache must be outside the capture")
            if fixed_landmarks:
                # Full-vocabulary prefetch bypasses per-category completion.
                # The ledger is the only scheduling authority in this path.
                write_json(root/"sam31-prefetch.json",{"status":"disabled","reason":"ledger_missing_categories_only"})
            consecutive_errors=0
            admitted_ledger_groups=set()
            admitted_online_evidence=set()
            def admission_error(ctx, error):
                nonlocal consecutive_errors
                if isinstance(error, (TimeoutError, WorkerUnavailable)):
                    raise RuntimeError("SAM 3.1 worker failed after retry; completed inference is cached for --resume") from error
                if not isinstance(error, (RuntimeError, ValueError, OSError)):
                    raise error
                errors.append({"frame":ctx["ident"],"view":ctx["view"],"reason":type(error).__name__})
                append_jsonl(sampling_path,{"view":ctx["ref"],"reason":"error","error":type(error).__name__})
                consecutive_errors+=1
                if consecutive_errors>=3:
                    raise RuntimeError(f"SAM 3.1 failed on three consecutive views at {ctx['ref']}; "
                                       "completed inference is cached for --resume") from error

            def commit_admission(ctx, result):
                nonlocal consecutive_errors
                range_result,new_entities=result
                ref=ctx["ref"]
                if range_result["rejected"]:
                    append_jsonl(root/"sam31_range_rejections.jsonl",
                                 {"view":ref,"detections":range_result["rejected"]})
                if ctx.get("ledger_group"):
                    admitted_ledger_groups.add(ctx["ledger_group"])
                    admitted_online_evidence.add(ctx["ledger_group"][0])
                if ref not in detector_refs:detector_refs.append(ref)
                sampling["original_selected_views" if ctx.get("reason")=="original_rgbd" else "simulator_selected_views"]+=1
                accepted=range_result["accepted_categories"]
                if ctx["reason"]=="original_rgbd" and any(is_core_review_category(c) for c in accepted):
                    successful_original.add(ref)
                if ctx["reason"]=="coverage_probe":
                    sampling["probe_views"]+=1
                    sampling["probe_accepted_proposals"]+=len(accepted)
                    sampling["probe_new_entities_before_spatial_merge"]+=new_entities
                append_jsonl(sampling_path,{"view":ref,"reason":ctx["reason"],
                    "raw_proposals":ctx["raw_proposals"],
                    "vocabulary_excluded":ctx["excluded"],"range_rejections":len(range_result["rejected"]),
                    "accepted_categories":accepted,"new_entities_before_spatial_merge":new_entities})
                if dense:
                    seen_views.add(ctx["signature"])
                consecutive_errors=0

            pipeline=stack.enter_context(OrderedViewPipeline(commit_admission,on_error=admission_error,
                enabled=mapping.get("sam31_pipeline",True)))
            print(f"SAM 3.1 object detection on {len(raw)} recorded poses (CPU admission pipeline: {pipeline.enabled})",flush=True)
            for index,frame in enumerate(raw_semantic,1):
                ident=frame["id"]
                priority=frame.get("event") in {"decision","decision_after_survey","task_end","post_task_end"}
                for view,record in frame["views"].items():
                    ref=f"{ident}:{view}"
                    original=is_original(record)
                    sampling["original_candidates" if original else "captured_views"]+=1
                    fallback=False
                    plan=acquisition_decision(frame,view,dense)
                    forced=ref in online_refs
                    if fixed_landmarks:
                        # Only actual archived calibrated RGB-D, never geometry-only aliases.
                        if ref not in detection_paths:
                            sampling["coverage_plan_skipped"]+=1
                            append_jsonl(sampling_path,{"view":ref,"reason":"not_selected_for_offline_detection"})
                            continue
                        # prepare_fixed_detection owns selection (including the
                        # legacy keyframe fallback). Do not override H3 or run a
                        # second independent selector in the detection loop.
                        if forced:
                            plan={"selected":True,"reason":"online_evidence_override"}
                        elif plan is None:
                            plan={"selected":True,"reason":"dense_pose" if dense else "selected_keyframe"}
                        elif not plan.get("selected"):
                            raise ValueError("offline selection disagrees with acquired H3 plan: "+ref)
                        if not original:
                            eid=evidence_id(ref,record.get("source") or "measured_capture")
                            if ledger.photo_status(eid)=="online_completed":
                                sampling["offline_online_completed_skips"]+=1
                                append_jsonl(sampling_path,{"view":ref,"reason":"online_completed_replay_only"})
                                continue
                    elif forced:plan={"selected":True,"reason":"online_evidence_override"}
                    if plan is not None:
                        sampling["coverage_plan_selected" if plan["selected"] else "coverage_plan_skipped"]+=1
                        if not plan["selected"]:
                            sampling["redundant_views"]+=1
                            sampling["rgb_not_acquired"]+=int(plan["reason"]=="rgb_not_acquired")
                            append_jsonl(sampling_path,{"view":ref,**plan})
                            continue
                    if not fixed_landmarks and not dense and not forced and record.get("semantic_replaced_by"):
                        pipeline.drain()
                        replacement=f"{ident}:{record['semantic_replaced_by']}"
                        if replacement in successful_original:
                            sampling["simulator_views_replaced"]+=1
                            append_jsonl(sampling_path,{"view":ref,"reason":"matched_original_rgbd","replacement":replacement})
                            continue
                        fallback=True
                        sampling["original_fallback_views"]+=1
                    camera=record["camera"]
                    signature=("original",record["photo_id"]) if original else pose_signature(camera) if dense else None
                    ctx={"ident":ident,"view":view,"ref":ref,"signature":signature}
                    # A failed pending view must not suppress a later duplicate.
                    if dense and pipeline.context is not None and pipeline.context["signature"]==signature:
                        pipeline.drain()
                    if frame.get("geometry_reused_from") or (not fixed_landmarks and dense and signature in seen_views):
                        pipeline.drain()
                        sampling["duplicate_views"]+=1
                        append_jsonl(sampling_path,{"view":ref,"reason":"reused_geometry" if frame.get("geometry_reused_from") else "duplicate_pose"})
                        continue
                    try:
                        depth=load_depth(relpath(capture,record["depth"]))
                        reason="original_rgbd" if original else "original_rgbd_fallback" if fallback else "dense_pose"
                        selected=True
                        if plan is not None and not fallback:
                            reason=plan["reason"]
                        if plan is None and keyframes is not None and not original and not fallback:
                            selection_start=perf_counter()
                            rgb=rgb_profile(relpath(capture,record["rgb"]))
                            selected=keyframes.keep(camera,depth,rgb,priority)
                            keyframe_seconds+=perf_counter()-selection_start
                            reason=keyframes.last_reason
                    except (TimeoutError,WorkerUnavailable,RuntimeError,ValueError,OSError) as error:
                        pipeline.drain()
                        admission_error(ctx,error)
                        continue
                    if not selected:
                        pipeline.drain()
                        sampling["redundant_views"]+=1
                        append_jsonl(sampling_path,{"view":ref,"reason":reason})
                        continue
                    try:
                        detector_start=perf_counter()
                        view_classes, extra = classes, {}
                        if fixed_landmarks:
                            sampling["landmark_selected_views"] += 1
                            sampling["landmark_text_prompts"] += len(view_classes)
                            sampling["landmark_full_vocabulary_candidate_views"] += 1
                            extra = {"hybrid_auto_policy": "never"}
                        if fallback and fixed_landmarks:
                            image=images.archived_fallback(frame,view,record)
                            detection_paths[ref]=str(image)
                        else:
                            image=detection_paths[ref] if fixed_landmarks else images.path(frame,view,record)
                        request=detector_request(image,detector.meta["weights"],view_classes,imgsz=images.imgsz,**extra)
                        if independent:
                            label_images[ref]=request["image"]
                        if fixed_landmarks:
                            raw_rgb=relpath(capture,record["rgb"]);raw_depth=relpath(capture,record["depth"])
                            evidence=sensor_record(record.get("source"),record["rgb"],record["depth"],file_digest(raw_rgb),file_digest(raw_depth),camera)
                            eid,aid=ledger.register(ref,evidence,image)
                            did=detector_identity(detector.meta,request)
                            photo_status=ledger.photo_status(eid)
                            view_classes=ledger.offline_categories(eid,aid,did,classes)
                            request={**request,"classes":view_classes}
                            # Interrupted/partial online photos recover only their original missing tasks.
                            # Completed photos were skipped before reaching the detector.
                            source="offline" if photo_status=="not_processed" else "online"
                            missing,responses=ledger.detect(eid,aid,did,view_classes,source,lambda categories:
                                cached_sam_detection(detector,{**request,"classes":categories},cache,sampling))
                            sampling["offline_missing_category_tasks"]+=len(missing)
                            sampling["offline_skipped_category_tasks"]+=len(view_classes)-len(missing)
                            if not set(missing).intersection(classes):sampling["offline_skipped_all_core_views"]+=1
                            response=combine_responses(responses,eid=eid,aid=aid,did=did)
                            ctx["ledger_group"]=(eid,aid,did)
                            active,excluded=directed_mapping_proposals(response,fixed_landmark_prompts(include_attribute_only=True),
                                [v["category"] for v in ledger.photo_requests(eid)],agent.store.state if agent else {},ref)
                        else:
                            response=cached_sam_detection(detector,request,cache,sampling)
                            active,excluded=sam31_mapping_detections(response,view_classes)
                        if fixed_landmarks:
                            append_jsonl(root/"vlm_localization_audit.jsonl",{"view":ref,
                                "detection_protocol":FIXED_DETECTION_PROTOCOL,"sam_prompt_count":len(missing),"photo_status_before":photo_status,"fixed_prompt_count":len(classes),"requested_prompt_count":len(view_classes),
                                "discovery_status":"disabled"})
                        proposal_report.update(raw_proposals=response.get("raw_proposal_count",0),
                            invalid_masks=response.get("invalid_masks",0),
                            low_confidence_excluded=response.get("low_confidence_excluded",0),
                            same_mask_suppressed=len(response.get("same_mask_suppressed",[])),
                            max_detections_excluded=len(response.get("max_detections_excluded",[])))
                        proposal_report.update(response.get("hybrid_counts",{}))
                        excluded_labels.update(str(r.get("category")) for r in excluded)
                        if excluded:
                            append_jsonl(root/"excluded_detections.jsonl",
                                         {"view":ref,"detections":excluded})
                        detector_seconds+=perf_counter()-detector_start
                    except (TimeoutError,WorkerUnavailable,RuntimeError,ValueError,OSError) as error:
                        pipeline.drain()
                        admission_error(ctx,error)
                        continue
                    pipeline.drain()
                    ctx.update(reason=reason,raw_proposals=response.get("raw_proposal_count"),
                               excluded=len(excluded))
                    pipeline.submit(ctx, lambda active=active,ref=ref,depth=depth,camera=camera,image=image:
                                    admit_view(semantic,active,ref,depth,camera,image,source="sam31_rgbd",calibrated=fixed_landmarks))
                if index%50==0 or index==len(raw):
                    pipeline.drain()
                    print(f"SAM 3.1: {index}/{len(raw)} poses, {sampling['model_calls']} model calls, "
                          f"{sampling['cache_hits']} cached, {len(errors)} errors",flush=True)
            pipeline.drain()
            if fixed_landmarks:
                # Completed online photos are replayed into the same World without
                # running SAM or reusing their provisional fused instances.
                for entry in ledger.unreplayed_inputs(admitted_ledger_groups,"online"):
                    eid,aid,did=entry["evidence"],entry["artifact"],entry["detector"]
                    record=entry["record"];ref=record["ref"]
                    if eid in admitted_online_evidence:
                        raise ValueError("multiple artifact/model revisions for online observation: "+ref)
                    fid,view=ref.split(":",1)
                    original_record=frames[fid]["views"][view]
                    image=relpath(capture,original_record["rgb"])
                    depth_path=relpath(capture,original_record["depth"])
                    if (file_digest(image)!=entry["sha"] or entry["sha"]!=record["rgb_sha256"]
                            or file_digest(depth_path)!=record["depth_sha256"]
                            or any(original_record["camera"].get(k)!=v for k,v in record["camera"].items())):
                        raise ValueError("online raw mask RGB-D/calibration changed: "+ref)
                    response=combine_responses(ledger.responses(eid,aid,did),eid=eid,aid=aid,did=did)
                    active,excluded=directed_mapping_proposals(response,fixed_landmark_prompts(include_attribute_only=True),
                        [v["category"] for v in ledger.photo_requests(eid)],agent.store.state if agent else {},ref)
                    fid,view=ref.split(":",1)
                    ctx={"ident":fid,"view":view,"ref":ref,"signature":None,"reason":"online_raw_replay",
                         "ledger_group":(eid,aid,did),"raw_proposals":response.get("raw_proposal_count",0),"excluded":len(excluded)}
                    # The canonical geometry uses the original measured camera;
                    # review image paths remain the paired archived RGB.
                    detection_paths[ref]=str(image)
                    if independent:label_images[ref]=str(image)
                    depth=load_depth(depth_path)
                    pipeline.submit(ctx,lambda active=active,ref=ref,depth=depth,camera=record["camera"],image=image:
                                    admit_view(semantic,active,ref,depth,camera,image,source="sam31_rgbd",calibrated=fixed_landmarks))
                    pipeline.drain()
                    sampling["online_raw_groups_replayed"]+=1
            if fixed_landmarks and errors:
                raise RuntimeError("Incomplete RGB-D detection/admission; resume the run instead of publishing a partial map")
            pipeline_report=pipeline.report()
            detector_seconds+=pipeline_report["cpu_admission_seconds"]+pipeline_report["ordered_commit_seconds"]
            write_json(root/"sam31-pipeline.json",pipeline_report)
            record_details("sam31_pipeline",pipeline_report)
            if not detector_refs:
                raise RuntimeError("No SAM 3.1 evidence was produced; inspect detector.log")
        sampling_report={**dict(sampling),"selected_views":len(detector_refs),
                         "policy":"disabled" if args.no_detector else
                         "dense_pose" if dense else "fixed_h3_or_keyframe_selection_v1" if fixed_landmarks else meta.get("semantic_acquisition",{}).get("protocol",ACQUISITION_PROTOCOL) if sampling["coverage_plan_selected"] else keyframes.policy}
        if not args.no_detector and keyframes is not None:
            sampling_report.update(redundant_candidates=keyframes.redundant_candidates,
                                   range_m=keyframes.range_m,range_margin_m=keyframes.range_margin_m,near_only=keyframes.near_only,
                                   probe_every=keyframes.probe_every,max_probes=keyframes.max_probes,
                                   probe_views=sampling["probe_views"],
                                   probe_accepted_proposals=sampling["probe_accepted_proposals"],
                                   probe_new_entities_before_spatial_merge=sampling["probe_new_entities_before_spatial_merge"])

        range_report=semantic.sam31_range_report()
        write_json(root/"sam31_range_audit.json",range_report)
        write_json(root/"sam31_proposal_audit.json",dict(proposal_report))

        detector_owned = (detector_meta is not None and (independent or not detector_meta.get("prompt_free"))
                          and (independent or not mapping.get("detector_expand_observed_cues", False)))
        spatial = None
        if detector_meta is not None:
            from ..semantic.map_knowledge_state import atomic_json
            fusion_input={"manifest":ledger.summary()["manifest_sha256"],"admitted_entities":digest(semantic.entities),"frames":manifest["frames_sha256"],"traces":manifest["traces_sha256"],"policy":semantic.object_policy,"algorithm":INSTANCE_FUSION_METHOD,"render_primary":mapping.get("render_primary_instances",False)}
            fusion_key=identity(fusion_input)
            checkpoint=root/("canonical-fusion-"+fusion_key+".json")
            prior=ledger.stage("fusion",fusion_key)
            if fixed_landmarks and prior and prior["status"]=="succeeded" and checkpoint.is_file() and prior.get("output_sha256")==file_digest(checkpoint):
                saved=read_json(checkpoint);semantic.entities=saved["entities"];spatial=saved["spatial"]
            else:
                ledger.record_stage("fusion",fusion_key,"running",{"source":"offline","input":fusion_input})
                fusion_started=perf_counter()
                try:
                    spatial=consolidate_mapping_instances(semantic.entities,semantic.object_policy,frames,nodes,render_primary=mapping.get("render_primary_instances",False))
                    atomic_json(checkpoint,{"entities":semantic.entities,"spatial":spatial})
                    ledger.record_stage("fusion",fusion_key,"succeeded",{"source":"offline","input":fusion_input,"output_sha256":file_digest(checkpoint),"seconds":perf_counter()-fusion_started})
                except Exception as error:
                    ledger.record_stage("fusion",fusion_key,"failed_retryable",{"source":"offline","input":fusion_input,"error":str(error)[:500],"seconds":perf_counter()-fusion_started})
                    raise
            write_json(root/"spatial-merge-audit.json", spatial)
        if independent:
            # Release SAM before reviewing the frozen instance evidence.
            detector.close()
            images.__exit__(None,None,None)
            identity={"scene":meta["scene"],"frames_sha256":file_digest(capture/"frames.json")}
            from ..semantic.instance_view_selection import acquired_catalog
            catalog=acquired_catalog(frames,detection_paths,capture,load_depth) if fixed_landmarks else None
            evidence_images={**detection_paths,**label_images} if fixed_landmarks else label_images
            from ..semantic.online_review_reuse import collect_mask_seeds
            online_mask_seeds=collect_mask_seeds(agent.store.state) if agent is not None else {}
            frozen=freeze_instances(semantic.entities,lambda ref:evidence_images[ref],root,cfg,view_catalog=catalog,
                identity=identity,metadata={"detector":detector_meta,"refs":detector_refs,
                    "range_report":range_report,"spatial_audit":spatial,"object_policy":semantic.object_policy,"prompt_classes":classes,"proposal_audit":dict(proposal_report),
                    "online_mask_seeds":online_mask_seeds})
            label_summary=label_world(semantic,frozen,root/"instance_labels",cfg,identity=identity,
                **({"worker_factory":resident.acquire} if resident else {}))
        if resident:
            resident.close()
        rooms,entities,relations=bind(nodes,edges,frames,traces,semantic.entities,advanced=True,atomic_objects=True,
                                     include_gpt_object_cues=not detector_owned, frozen_rooms=freeze["semantic"]["regions"])
        if agent is not None and cfg.get("perception",{}).get("defer_instance_fusion",False):
            from .deferred_objects import final_landmark_lineage
            write_json(root/"deferred-landmark-lineage.json",final_landmark_lineage(agent.store.state,entities))
        high=decision_graph(nodes,edges,entities)
        assert_connected_graph(nodes,edges,high)
        connectors=connector_catalog(nodes)
        validation["verified_elevation_connectors"]=len(connectors)
        write_json(root/"exploration_audit.json",validation)
        processing=ledger.summary()
        write_json(root/"processing_audit.json",processing)
        meta={**meta,"processing_ledger_protocol":"processing_ledger_v6","processing_ledger":processing,"offline_input_manifest":manifest,"instance_fusion_protocol":INSTANCE_FUSION_PROTOCOL,
              "instance_fusion_method":INSTANCE_FUSION_METHOD,"object_vocabulary_protocol":OBJECT_PROTOCOL,
              "object_vocabulary_revision":VOCABULARY_REVISION,"object_evidence_policy":semantic.object_policy,
              "object_detector":detector_meta,"object_candidate_classes":classes,"semantic_sampling":sampling_report,
              "sam31_range_filter":range_report, "sam31_proposal_audit":dict(proposal_report),
              "object_prompt_reference_audit":object_prompt_audit(classes),
              "instance_labeling":label_summary,
              "object_prompt_policy":prompt_policy(mapping),
              "object_label_source":"sam31_fixed" if detector_owned else "mixed_visual",
              "object_prompt_classes":classes if detector_meta and not detector_meta.get("prompt_free") else [],"elevation_connector_protocol":ELEVATION_CONNECTOR_PROTOCOL,"mapping_start_xyz":traces[0]["steps"][0]["position"],"frames_sha256":file_digest(capture/"frames.json"),
              "teacher_trace_sha256":file_digest(capture/"teacher_trajectories.jsonl")}
        if spatial is not None:
            meta["sam31_spatial_merge"] = compact_spatial_audit(spatial)
        out={"schema_version":2,"source":meta,"capture_root":str(capture),
             "floor_maps":[f.dictionary() for f in floors],"geometry":{"nodes":nodes,"edges":edges,"elevation_connectors":connectors},
             "decision_graph":high,"semantic":{"regions":rooms,"entities":entities,"relations":relations},
             "frames":frames,"semantic_observation_audit":{"detector_refs":detector_refs,"acquired_views":sum(len(f["views"]) for f in frames.values()),"detector_errors":errors,"excluded_detector_categories":dict(excluded_labels),
             "object_prompt_count":len(meta["object_prompt_classes"]),"sam31_range_filter":range_report,"semantic_complete":False},"settings":{"cell_m":fusion.cell,"robot_clearance_m":fusion.safety,
                                         "regular_spacing_m":.85,"narrow_spacing_m":.55,"geometry_mode":mode},
             "exploration_audit":validation,"hazard_observations":hazard_observations,
             "geometry_repair_audit":fusion.repair_history}
        from ..semantic.station_review import attach_freeze
        attach_freeze(out,freeze)
        write_json(root/"map.json",out)
        stats={"source":meta,"floors":audit,"nodes":len(nodes),"directed_edges":len(edges),
               "elevation_connectors":sum(len(n.get("elevation_connections",[])) for n in nodes.values())//2, "high_nodes":len(high["nodes"]),"high_directed_edges":len(high["edges"]),
               "landmarks":len(entities),"rooms":len(out["semantic"]["regions"]),"region_relations":len(relations),
               "depth_detector_errors":errors,"sha256":file_digest(root/"map.json"),
               "geometry_checkpoint_used":checkpoint_used,
               "timings":{"checkpoint_validation_seconds":checkpoint_seconds,
                          "geometry_replay_seconds":geometry_seconds,
                          "geometry_preflight_seconds":preflight_seconds,
                          "detector_and_semantic_seconds":detector_seconds,
                          "semantic_keyframe_seconds":keyframe_seconds},
               "seconds":perf_counter()-start}
        write_json(root/"construction.json",stats)
        record_details("geometry_and_detector",stats["timings"])
        print(json.dumps(stats,ensure_ascii=False),flush=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="configs/main.json")
    parser.add_argument("--capture",required=True)
    parser.add_argument("--output",required=True)
    parser.add_argument("--no-detector",action="store_true")
    parser.add_argument("--sam31-cache-dir",help="Reuse an existing exact-image SAM inference cache")
    parser.add_argument("--sam31-all-views",action="store_true",help="Use dense pose sampling in a current-version experiment")
    parser.add_argument("--sam31-mode",choices=("hybrid","automatic","text"))
    parser.add_argument("--label-model",choices=("Qwen3.8-27B","Qwen3.5-9B"))
    args=parser.parse_args(argv)
    cfg=read_json(args.config)
    if args.sam31_mode:
        cfg["mapping"]["sam31_mode"]=args.sam31_mode
    if args.label_model:
        use_qwen_label_model(cfg, args.label_model)
    build(args,cfg)


"""Reconstruct and freeze one V2 map from captured RGB-D."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from ..io import append_jsonl, file_digest, read_json, relpath, write_json
from ..pipeline.cli import locked
from ..pipeline.world import World
from ..pipeline.spatial_dedup import consolidate_spatial_entities
from ..sam31_detector import open_detector
from .geometry import Floor, component_sets, geometry
from .stair_graph import ELEVATION_CONNECTOR_PROTOCOL, connector_catalog
from .range_observations import EVIDENCE_PROTOCOL, make_fusion, replay_clouds
from .fusion_checkpoint import load_checkpoint, validate_aliases
from .hazards import apply_marks, replay_detector_marks
from .geometry_repair import replay_decision
from .coverage import assert_connected_graph, assess, completion_status, validate_task_traces
from .task_selection import next_random_task
from .frontier import FrontierHistory
from .semantic import bind, decision_graph
from .detector_images import DetectorImages
from ..pipeline.object_fusion import PROTOCOL as INSTANCE_FUSION_PROTOCOL
from .object_vocabulary import (OBJECT_PROTOCOL, VOCABULARY_REVISION, prompt_vocabulary, detector_request,
                                filter_detections, object_prompt_audit)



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


def build(args,cfg):
    root=Path(args.output).resolve()
    capture=Path(args.capture).resolve()
    meta,raw=read_json(capture/"capture.json"),read_json(capture/"frames.json")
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
            or meta.get("task_mapping_protocol")!="random_task_semantic_local_then_global"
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
        detector_seconds=0.
        semantic=World(meta["scene"],mapping,cfg["sensors"])
        detector=None
        classes=prompt_vocabulary(mapping,traces,frames)
        detector_meta=None
        if not args.no_detector:
            detector=stack.enter_context(open_detector(mapping,root/"detector.log"))
            detector_meta=dict(detector.meta)
            images=stack.enter_context(DetectorImages(cfg,frames,capture,root,meta["scene_identity"]))
            detector_meta["input"]=images.metadata()
        # All acquired images are eligible for detection, primarily at novel pose/direction.
        # This is cheap detector work, not GPT image tokens. Keep evidence from small objects.
        seen_views=set()
        detector_refs=[]
        errors=[]
        excluded_labels=Counter()
        for index,(ident,frame) in enumerate(frames.items()):
            pose=frame["pose"]["position"]
            replay=not checkpoint_used and not frame.get("geometry_reused_from")
            if not checkpoint_used:
                fusion.visit(pose)
            for view,record in frame["views"].items():
                camera=record["camera"]
                depth=None
                if replay:
                    geometry_start=perf_counter()
                    depth=load_depth(relpath(capture,record["depth"]))
                    fusion.observe(depth,camera,pose)
                    geometry_seconds+=perf_counter()-geometry_start
                signature=tuple(round(float(v)/.20) for v in camera["position"])+tuple(
                    round(float(v)/.08) for v in camera["rotation_xyzw"])
                if detector and signature not in seen_views:
                    detector_start=perf_counter()
                    try:
                        if depth is None:
                            depth=load_depth(relpath(capture,record["depth"]))
                        response=detector.call(detector_request(
                            images.path(frame,view,record),detector.meta["weights"],classes,imgsz=images.imgsz))
                        active, excluded=filter_detections(response,classes)
                        excluded_labels.update(str(r.get("category")) for r in excluded)
                        if excluded:
                            # Preserve raw detections for audit without publishing them as entities.
                            append_jsonl(root/"excluded_detections.jsonl",
                                         {"view":f"{ident}:{view}","detections":excluded})
                        semantic.detect(active,f"{ident}:{view}",depth,record["camera"],None,source="sam31_rgbd")
                        detector_refs.append(f"{ident}:{view}")
                        seen_views.add(signature)
                    except (RuntimeError,ValueError,OSError,TimeoutError) as error:
                        errors.append({"frame":ident,"view":view,"reason":type(error).__name__})
                    finally:
                        detector_seconds+=perf_counter()-detector_start
            if replay:
                geometry_start=perf_counter()
                replay_clouds(fusion,frame,capture)
                replay_detector_marks(fusion,frame,load_depth,capture)
                geometry_seconds+=perf_counter()-geometry_start
            if (index+1)%50==0:
                print(f"Integrated {index+1}/{len(frames)} RGB-D/range poses",flush=True)
        if detector is not None and errors and not detector_refs:
            raise RuntimeError("all SAM 3.1 object detector requests failed; inspect detector.log")
        if not checkpoint_used:
            for trace in traces:
                for decision in trace["decisions"]:
                    apply_marks(fusion,frames,decision,load_depth,capture)
                    replay_decision(fusion,decision,frames)
                fusion.motion(trace["steps"])
        floors=fusion.finalize()
        settings={**mapping,"robot_clearance_m":fusion.safety}
        history_path=capture/"frontier_history.json"
        history=read_json(history_path) if history_path.exists() else {}
        floors,validation,_=assess(floors,traces[0]["steps"][0]["position"],settings,
            fusion=fusion,previous_passages=history.get("records",{}).values())
        progress=read_json(capture/"coverage_progress.json")
        validation.update(completion_status(validation,progress,traces,cfg["mapping_tasks"]))
        if history_path.exists():
            tracker=FrontierHistory(history,
                max_no_gain_attempts=mapping.get("frontier",{}).get("max_no_gain_attempts",3))
            validation.update(tracker.summary(validation["actionable_frontiers"]))
        write_json(root/"exploration_audit.json",validation)
        hazard_observations=fusion.hazards.report()
        write_json(root/"hazard_observations.json",hazard_observations)
        write_json(root/"geometry_repair_audit.json",fusion.repair_history)
        if not validation["ready"]:
            raise ValueError("sensor-connected map is not exportable: inspect exploration_audit.json for safety/protocol blockers")
        if validation["coverage_status"]=="partial":
            print("Exporting connected partial map; unresolved frontiers remain unknown, not traversable.",flush=True)
        nodes,edges=geometry(floors,traces)
        if not nodes:
            raise ValueError("observations yielded no clearance-checked traversable cells")
        detector_owned = (detector_meta is not None and not detector_meta.get("prompt_free")
                          and not mapping.get("detector_expand_observed_cues", False))
        spatial = None
        if detector is not None:
            spatial = consolidate_spatial_entities(semantic.entities, semantic.object_policy)
            write_json(root/"spatial-merge-audit.json", spatial)
        rooms,entities,relations=bind(nodes,edges,frames,traces,semantic.entities,advanced=True,atomic_objects=True,
                                     include_gpt_object_cues=not detector_owned)
        high=decision_graph(nodes,edges,entities)
        audit=topology_audit(floors,nodes,edges)
        assert_connected_graph(nodes,edges,high)
        connectors=connector_catalog(nodes)
        validation["verified_elevation_connectors"]=len(connectors)
        write_json(root/"exploration_audit.json",validation)
        meta={**meta,"instance_fusion_protocol":INSTANCE_FUSION_PROTOCOL,"object_vocabulary_protocol":OBJECT_PROTOCOL,
              "object_vocabulary_revision":VOCABULARY_REVISION,"object_evidence_policy":semantic.object_policy,
              "object_detector":detector_meta,"object_candidate_classes":classes,
              "object_prompt_reference_audit":object_prompt_audit(classes),
              "object_prompt_policy":"observed_cues" if mapping.get("detector_expand_observed_cues",False) else "fixed",
              "object_label_source":"sam31_fixed" if detector_owned else "mixed_visual",
              "object_prompt_classes":classes if detector_meta and not detector_meta.get("prompt_free") else [],"elevation_connector_protocol":ELEVATION_CONNECTOR_PROTOCOL,"mapping_start_xyz":traces[0]["steps"][0]["position"],"frames_sha256":file_digest(capture/"frames.json"),
              "teacher_trace_sha256":file_digest(capture/"teacher_trajectories.jsonl")}
        if spatial is not None:
            meta["sam31_spatial_merge"] = {k: v for k, v in spatial.items() if k != "clusters"}
        out={"schema_version":2,"source":meta,"capture_root":str(capture),
             "floor_maps":[f.dictionary() for f in floors],"geometry":{"nodes":nodes,"edges":edges,"elevation_connectors":connectors},
             "decision_graph":high,"semantic":{"regions":rooms,"entities":entities,"relations":relations},
             "frames":frames,"semantic_observation_audit":{"detector_refs":detector_refs,"acquired_views":sum(len(f["views"]) for f in frames.values()),"detector_errors":errors,"excluded_detector_categories":dict(excluded_labels),
             "object_prompt_count":len(meta["object_prompt_classes"]),"semantic_complete":False},"settings":{"cell_m":fusion.cell,"robot_clearance_m":fusion.safety,
                                         "regular_spacing_m":.85,"narrow_spacing_m":.55,"geometry_mode":mode},
             "exploration_audit":validation,"hazard_observations":hazard_observations,
             "geometry_repair_audit":fusion.repair_history}
        write_json(root/"map.json",out)
        stats={"source":meta,"floors":audit,"nodes":len(nodes),"directed_edges":len(edges),
               "elevation_connectors":sum(len(n.get("elevation_connections",[])) for n in nodes.values())//2, "high_nodes":len(high["nodes"]),"high_directed_edges":len(high["edges"]),
               "landmarks":len(entities),"rooms":len(rooms),"region_relations":len(relations),
               "depth_detector_errors":errors,"sha256":file_digest(root/"map.json"),
               "geometry_checkpoint_used":checkpoint_used,
               "timings":{"checkpoint_validation_seconds":checkpoint_seconds,
                          "geometry_replay_seconds":geometry_seconds,
                          "detector_and_semantic_seconds":detector_seconds},
               "seconds":perf_counter()-start}
        write_json(root/"construction.json",stats)
        print(json.dumps(stats,ensure_ascii=False),flush=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="configs/main.json")
    parser.add_argument("--capture",required=True)
    parser.add_argument("--output",required=True)
    parser.add_argument("--no-detector",action="store_true")
    args=parser.parse_args(argv)
    build(args,read_json(args.config))


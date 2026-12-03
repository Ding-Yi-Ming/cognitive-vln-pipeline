"""Reconstruct and freeze one V2 map from captured RGB-D."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from ..io import file_digest, read_json, relpath, write_json
from ..pipeline.cli import locked
from ..pipeline.world import World
from ..worker import ModelWorker
from .geometry import Floor, Fusion, component_sets, geometry
from .coverage import assert_connected_graph, assess, completion_status, validate_task_traces
from .task_selection import next_random_task
from .semantic import bind, decision_graph


def read_traces(path):
    return [json.loads(row) for row in path.read_text().splitlines() if row.strip()]


def legacy_capture(root):
    data=read_json(root/"snapshot-10/map.json")
    frames=[]
    for ident,entry in data["observations"].items():
        frames.append({"id":ident,"pose":{k:entry[k] for k in ("position","rotation_xyzw")},
                       "views":{"front":{k:entry[k] for k in ("rgb","depth","camera")}}})
    return {"scene":data["scene"],"scene_identity":data["scene_identity"],"teacher":"V1 recorded RGB-D",
            "tasks":10,"frames":len(frames),"views":len(frames)}, frames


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
    for edge in edges.values():
        f=floors[nodes[edge["from"]]["floor"]]
        pts=[tuple(p) for p in edge["cells"]]
        assert pts[0]==tuple(nodes[edge["from"]]["cell"]) and pts[-1]==tuple(nodes[edge["to"]]["cell"])
        assert all(f.contains(p) for p in pts)
        assert all(b in dict(f.neighbors(a)) for a,b in zip(pts,pts[1:]))
    return covers


def build(args,cfg):
    root=Path(args.output).resolve()
    capture=Path(args.capture).resolve()
    if args.legacy:
        meta,raw=legacy_capture(capture)
    else:
        meta,raw=read_json(capture/"capture.json"),read_json(capture/"frames.json")
    frames={r["id"]:r for r in raw}
    traces=read_traces(capture/"teacher_trajectories.jsonl")
    if not args.legacy and (meta["tasks"]!=len(traces) or not 1<=len(traces)<=cfg["mapping_tasks"]
                            or len({t["episode_id"] for t in traces})!=len(traces)):
        raise ValueError("capture count and mapping task budget disagree")
    start=perf_counter()
    with locked(root), ExitStack() as stack:
        if (root/"map.json").exists():
            raise FileExistsError("this export already contains a frozen map")
        mapping=cfg["mapping"]
        mode=getattr(args,"geometry_mode",None) or mapping.get("geometry_mode","sensor_legacy")
        if mode not in {"sensor_legacy","sensor_connected"}:
            raise ValueError("reference-assisted geometry is forbidden; use sensor_connected")
        if mode=="sensor_connected" and (args.legacy or meta.get("uses_reference_geometry") is not False
                                         or meta.get("mapping_geometry_validation")!="sensor_connected"
                                         or meta.get("task_mapping_protocol")!="random_task_local_then_global"):
            raise ValueError("sensor-connected export requires a new reference-free capture")
        if mode=="sensor_connected":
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
        fusion=Fusion(mapping["cell_m"],cfg["sensors"]["radius_m"],mapping["safety_margin_m"],mapping["max_depth_m"])
        semantic=World(meta["scene"],mapping,cfg["sensors"])
        detector=None
        if not args.no_detector:
            detector=stack.enter_context(ModelWorker(cfg["student"]["model_python"],"detector",
                                                     mapping["detector_weights"],root/"detector.log"))
        decision_frames=[key for key,row in frames.items() if row.get("event")=="decision"]
        use=set(decision_frames[::2] + [t["decisions"][-1]["frame"] for t in traces if t["decisions"]]) if not args.legacy else set()
        use.update(key for t in traces for survey in t.get("route_surveys",[]) for key in survey["frames"].values())
        errors=[]
        for index,(ident,frame) in enumerate(frames.items()):
            pose=frame["pose"]["position"]
            if mode=="sensor_connected":
                fusion.visit(pose)
            for view,record in frame["views"].items():
                depth=load_depth(relpath(capture,record["depth"]))
                fusion.observe(depth,record["camera"],pose)
                if detector and ident in use:
                    try:
                        response=detector.call({"image":str(relpath(capture,record["rgb"]))})
                        semantic.detect(response,f"{ident}:{view}",depth,record["camera"],None)
                    except (RuntimeError,ValueError,OSError,TimeoutError) as error:
                        errors.append({"frame":ident,"view":view,"reason":type(error).__name__})
            if (index+1)%50==0:
                print(f"Integrated {index+1}/{len(frames)} RGB-D poses",flush=True)
        for trace in traces:
            fusion.motion(trace["steps"])
        floors=fusion.finalize()
        validation=None
        if mode=="sensor_connected":
            settings={**mapping,"robot_clearance_m":fusion.safety}
            floor,validation,_=assess(floors,traces[0]["steps"][0]["position"],settings)
            progress=read_json(capture/"coverage_progress.json")
            validation.update(completion_status(validation,progress,traces,cfg["mapping_tasks"]))
            write_json(root/"exploration_audit.json",validation)
            if not validation["ready"]:
                raise ValueError("final global sensor evidence unresolved: inspect exploration_audit.json; no frozen map written")
            floors=[floor]
        nodes,edges=geometry(floors)
        if not nodes:
            raise ValueError("observations yielded no clearance-checked traversable cells")
        rooms,entities,relations=bind(nodes,edges,frames,traces,semantic.entities,advanced=not args.legacy)
        high=decision_graph(nodes,edges,entities)
        audit=topology_audit(floors,nodes,edges)
        if validation is not None:
            assert_connected_graph(nodes,edges,high)
        if validation is not None:
            meta={**meta,"mapping_start_xyz":traces[0]["steps"][0]["position"],"frames_sha256":file_digest(capture/"frames.json"),
                  "teacher_trace_sha256":file_digest(capture/"teacher_trajectories.jsonl")}
        out={"schema_version":2,"source":meta,"capture_root":str(capture),
             "floor_maps":[f.dictionary() for f in floors],"geometry":{"nodes":nodes,"edges":edges},
             "decision_graph":high,"semantic":{"regions":rooms,"entities":entities,"relations":relations},
             "frames":frames,"settings":{"cell_m":fusion.cell,"robot_clearance_m":fusion.safety,
                                         "regular_spacing_m":.85,"narrow_spacing_m":.55,"geometry_mode":mode},
             "exploration_audit":validation}
        write_json(root/"map.json",out)
        stats={"source":meta,"rebuild_only":args.legacy,"floors":audit,"nodes":len(nodes),"directed_edges":len(edges),
               "high_nodes":len(high["nodes"]),"high_directed_edges":len(high["edges"]),
               "landmarks":len(entities),"rooms":len(rooms),"region_relations":len(relations),
               "depth_detector_errors":errors,"sha256":file_digest(root/"map.json"),
               "seconds":perf_counter()-start}
        write_json(root/"construction.json",stats)
        print(json.dumps(stats,ensure_ascii=False),flush=True)


def load_map(path):
    out=read_json(path)
    if out["schema_version"]!=2:
        raise ValueError("expected a V2 map")
    return out,[Floor.load(row) for row in out["floor_maps"]]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="configs/v2.json")
    parser.add_argument("--capture",required=True)
    parser.add_argument("--output",required=True)
    parser.add_argument("--legacy",action="store_true")
    parser.add_argument("--no-detector",action="store_true")
    parser.add_argument("--geometry-mode",choices=["sensor_legacy","sensor_connected"],
                        help="sensor-only geometry; reference comparison is a separate post-freeze command")
    args=parser.parse_args()
    build(args,read_json(args.config))


if __name__=="__main__":
    main()

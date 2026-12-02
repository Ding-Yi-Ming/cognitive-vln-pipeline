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
    if not args.legacy and (meta["tasks"]!=5 or len(traces)!=5 or len({t["episode_id"] for t in traces})!=5):
        raise ValueError("formal V2 requires exactly five completed capture records for this scene")
    start=perf_counter()
    with locked(root), ExitStack() as stack:
        if (root/"map.json").exists():
            raise FileExistsError("this export already contains a frozen map")
        mapping=cfg["mapping"]
        fusion=Fusion(mapping["cell_m"],cfg["sensors"]["radius_m"],mapping["safety_margin_m"],mapping["max_depth_m"])
        semantic=World(meta["scene"],mapping,cfg["sensors"])
        detector=None
        if not args.no_detector:
            detector=stack.enter_context(ModelWorker(cfg["student"]["model_python"],"detector",
                                                     mapping["detector_weights"],root/"detector.log"))
        decision_frames=[key for key,row in frames.items() if row.get("event")=="decision"]
        use=set(decision_frames[::2] + [t["decisions"][-1]["frame"] for t in traces if t["decisions"]]) if not args.legacy else set()
        errors=[]
        for index,(ident,frame) in enumerate(frames.items()):
            pose=frame["pose"]["position"]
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
        nodes,edges=geometry(floors)
        if not nodes:
            raise ValueError("observations yielded no clearance-checked traversable cells")
        rooms,entities,relations=bind(nodes,edges,frames,traces,semantic.entities,advanced=not args.legacy)
        high=decision_graph(nodes,edges,entities)
        audit=topology_audit(floors,nodes,edges)
        out={"schema_version":2,"source":meta,"capture_root":str(capture),
             "floor_maps":[f.dictionary() for f in floors],"geometry":{"nodes":nodes,"edges":edges},
             "decision_graph":high,"semantic":{"regions":rooms,"entities":entities,"relations":relations},
             "frames":frames,"settings":{"cell_m":fusion.cell,"robot_clearance_m":fusion.safety,
                                         "regular_spacing_m":.85,"narrow_spacing_m":.55}}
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
    args=parser.parse_args()
    build(args,read_json(args.config))


if __name__=="__main__":
    main()

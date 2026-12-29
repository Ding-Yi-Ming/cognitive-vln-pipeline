"""Audit SRDF's public HM3D round-three subset on our semantic ScaleVLN graphs."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import json
import math
from pathlib import Path
import sys

import numpy as np

from cognitive_vln.map_policy.config import read
from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface
from cognitive_vln.map_policy.scale_navigation import physical_graph, replay_routes, source_routes


def building(args):
    scale, out, scene = args
    cfg = read(scale / "config.json")
    root = scale / "source" / scene
    raw = read(root / "map.json")
    if raw["scene"] != scene or Path(raw["mesh"]).parent.name != scene:
        raise ValueError("Wrong training map")
    surface = Surface(cfg, str(Path(raw["mesh"]).with_suffix(".glb")))
    graph, index, paths = physical_graph(cfg, raw, surface)
    prior = GeometryGraph.load(cfg, scene)
    if (prior.ids != graph.ids or not np.array_equal(prior.xyz, graph.xyz)
            or any(prior.links[u].keys() != adj.keys() for u, adj in graph.links.items())):
        raise ValueError("Different graph for " + scene)
    layout = read(scale / "data/scale" / scene / "layout.json")
    src = out / (scene + ".raw")
    originals = {tuple(p): t for _, p, h, t in source_routes(root / "episodes.jsonl", scene)}
    counts = Counter()
    for _, p, _, text in source_routes(src, scene):
        counts["eligible"] += 1
        old = originals.get(tuple(p))
        if old:
            counts.update(paired=1, old_words=len(old.replace(".", " ").split()),
                          new_words=len(text.replace(".", " ").split()),
                          old_clauses=old.count("."), new_clauses=text.count("."))
    records, proof, excluded = replay_routes(cfg, src, scene, graph, index, paths, surface, layout)
    if len(records) + sum(excluded.values()) != counts["eligible"]:
        raise ValueError("Incomplete SRDF audit")
    counts.update({"reject_" + k: v for k, v in excluded.items()})
    with (out / (scene + ".jsonl")).open("w") as stream:
        for (key, text, trace, stops), (key2, p, h, expected) in zip(records, proof):
            nodes = trace["nodes"]
            if (key != key2 or text != expected or
                    [graph.ids[u][5:] for u in nodes if graph.ids[u].startswith("view/")] != p):
                raise ValueError("Path changed during replay")
            row = dict(id=key.replace("scale/", "srdf/", 1), source="srdf", scene=scene, nodes=nodes,
                       text=text, stops=sorted(stops), heading=math.degrees(h))
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    counts["replayed"] += len(records)
    return scene, counts


def prepare(scale, release, out):
    out.mkdir()
    scenes = {p.parent.name for p in (scale / "data/scale").glob("*/proof.json")}
    if len(scenes) != 120:
        raise ValueError("Unexpected semantic map roster")
    buildings = Counter()
    with ExitStack() as stack:
        files = {s: stack.enter_context((out / (s + ".raw")).open("w")) for s in scenes}
        for e in read(release):
            s = e["scan"]
            if (not e["path_id"].startswith("hm3d_" + s + "_")
                    or not math.isfinite(e["heading"]) or not e["instructions"]):
                raise ValueError("Unidentified SRDF route")
            for text in e["instructions"]:
                buildings[s] += 1
                if s in files:
                    files[s].write(json.dumps([e["path"], e["heading"], text]) + "\n")
    counts = Counter(released=sum(buildings.values()), scenes=len(buildings))
    print(counts, "on semantic maps", sum(buildings[s] for s in scenes))
    tasks = [(scale, out, s) for s in sorted(scenes) if buildings[s]]
    counts["eligible_scenes"] = len(tasks)
    with ProcessPoolExecutor(3) as pool:
        for scene, stats in pool.map(building, tasks):
            if stats["eligible"] != buildings[scene]:
                raise ValueError("Lost annotations in " + scene)
            counts.update(stats)
            print(scene, stats["eligible"], stats["replayed"])
    print(counts)
    (out / "alignment.json").write_text(json.dumps(counts))
    for s in scenes:
        (out / (s + ".raw")).unlink()


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))

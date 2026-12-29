"""Join real ScaleVLN instructions only at a shared, pose-compatible viewpoint."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import random
import sys

from cognitive_vln.map_policy.config import read
from cognitive_vln.map_policy.geometry_graph import GeometryGraph
from keypoint_augment import bearing, evidence, grounded_steps
from keypoint_long_routes import compose_text, first_entry_cost
from keypoint_motion import signed
from keypoint_paths import PointIndex, teaching_plan
from keypoint_transfer_pool import targets


def join_routes(first, second, index, names):
    graph = index.graph
    a, b = first["nodes"], second["nodes"]
    if a[-1] != b[0] or set(a) & set(b[1:]) or set(a) & set(second["stops"]):
        return None
    path = [*a, *b[1:]]
    if len(path) > 118 or len(set(path)) != len(path):
        return None
    arrival = bearing(graph.xyz[a[-2]], graph.xyz[a[-1]])
    if abs(signed(arrival - second["heading"])) > 25:
        return None
    text = compose_text(first["text"], second["text"])
    if not text or len(text.split()) > 120:
        return None
    length = sum(graph.links[u][v].length for u, v in zip(path, path[1:]))
    if length < 12:
        return None
    shortcut = [a[0], *index.path(a[0], b[-1])]
    if min(math.dist(graph.xyz[a[-1]], graph.xyz[u]) for u in shortcut) < 2.4:
        return None
    route, ends, _ = teaching_plan(graph, tuple(path))
    if route != tuple(path) or first_entry_cost(route, ends, second["stops"]) < 2:
        return None
    row = dict(text=text, heading=first["heading"], nodes=path)
    marks = grounded_steps(row, graph, names)
    if not marks or len(marks) != len(first["landmark_steps"]) + len(second["landmark_steps"]):
        return None
    return text, path, length, arrival


def building(job):
    scale, scene, out, rows = job
    graph = GeometryGraph.load({"run": str(scale)}, scene)
    names = evidence(graph, read(scale / "data/scale" / scene / "layout.json"))
    index = PointIndex(graph)
    starts = defaultdict(list)
    for r in rows:
        starts[r["nodes"][0]].append(r)
    rng = random.Random("continuations/" + scene)
    counts = Counter()
    seen = set()
    with (out / (scene + ".jsonl")).open("w") as dest:
        for a in rows:
            options = starts[a["nodes"][-1]]
            rng.shuffle(options)
            for b in options:
                result = join_routes(a, b, index, names)
                if result is None:
                    continue
                text, path, length, arrival = result
                if tuple(path) in seen:
                    continue
                seen.add(tuple(path))
                y = targets(index, path, b["stops"], rng)
                if not y or len(y["labels"]) < 2:
                    raise ValueError("Continuation is executable without a turn")
                eid = f"joined/{scene}/" + a["id"].split("/")[-1] + "-" + b["id"].split("/")[-1]
                angle = math.radians(a["heading"])/2
                item = dict(id=eid, text=text, parents=[a["id"], b["id"]], meters=length,
                            bearing_difference=signed(arrival-b["heading"]), **y,
                            rotation=[0., -math.sin(angle), 0., math.cos(angle)])
                counts.update(kept=1, points=len(y["labels"]), words=len(text.split()),
                              multi=1, meters=length, edges=len(path)-1)
                dest.write(json.dumps(item, separators=(",", ":")) + "\n")
                break
    return scene, counts


def prepare(scale, out):
    out.mkdir()
    lab = {r["scene"] for r in read(scale / "data/scale/replay.json")["scenes"]}
    tasks = [(scale, s, out, [r for r in rows if r["source"] == "scale"])
             for s, rows in read(scale / "commands.json").items() if s in lab]
    with ProcessPoolExecutor(2) as pool:
        scenes = dict(pool.map(building, tasks))
    counts = sum(scenes.values(), Counter())
    counts["scenes"] = sum(bool(c["kept"]) for c in scenes.values())
    print(counts)
    (out / "verified.json").write_text(json.dumps(dict(scale=str(scale), totals=counts, scenes=scenes)))


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))

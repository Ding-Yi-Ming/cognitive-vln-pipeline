"""Keep reusable ScaleVLN training candidates, distinguishing route from endpoint evidence."""

import argparse
import json
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from check_scale_instructions import mentions, normalize
from export_scale_maps import Surface, physical
from keypoint_paths import PointIndex, _routes, teaching_plan
from scale_map_sources import read, save
from scipy.spatial import cKDTree


def reconstruct(index, path):
    if index.path(path[0], path[-1]) == path[1:]:
        return [path[-1]]
    route, ends, cost = teaching_plan(index.graph, tuple(path))
    if list(route) != path:
        return []
    points = []
    step = 0
    while step < len(path) - 1:
        j = max(i for i in range(step + 1, ends[step] + 1) if cost[i] == cost[step] - 1)
        if index.path(path[step], path[j]) != path[step + 1 : j + 1]:
            raise ValueError("Executor disagrees with teaching plan")
        points.append(path[j])
        step = j
    return points


def tier(bits, provisional):
    """Only clean, anchored examples. The two exports never share an example."""
    if not bits & 1:
        return None
    if provisional:
        if bits & 16 or not bits & 4:
            return None
        return "weak_ordered" if bits & 2 else "weak_endpoint_only"
    if bits & 16:
        return "ordered" if bits & 8 else "endpoint_only"
    return None


def prepare(out, dest, k, spec, provisional=False):
    if (out / "user-paused.json").exists() or (dest / "user-paused.json").exists():
        raise RuntimeError("Paused")
    cfg = read(out.parent / "scale-full/config.json")
    source = read(out / "maps" / spec["kind"] / k / "geometry.json")
    graph = physical(source, cfg)
    idx = PointIndex(graph)
    surface = Surface(cfg, Path(spec["mesh"]))
    tree = cKDTree(graph.xyz)
    near = {}
    ids = dict(np.load(out / "replay/ids" / (k + ".npy"), allow_pickle=False).tolist())
    eligible = {i: bits for i, bits in ids.items() if tier(bits, provisional)}
    rows = []
    counts = Counter()
    seen = set()
    parts = {(p[0], p[-1]): p[1:] for p in source["segments"]}
    cache = Path((out / "cache").read_text().strip())
    with (cache / "routes" / (k + ".jsonl")).open() as f:
        for line in f:
            i, code, path, h, text, name = json.loads(line)
            if i not in eligible:
                continue
            bits = eligible.pop(i)
            if code:
                raise ValueError("Blocked route")
            views = [source["views"][a] for a in path]
            route = [views[0]]
            for a, b in zip(views, views[1:]):
                route.extend(parts[a, b])
            goal = route[-1]
            if goal not in near:
                x = graph.xyz[goal]
                near[goal] = sorted(
                    n
                    for n in tree.query_ball_point(x, 3.01)
                    if surface.distance(graph.xyz[n], x) < 3.0
                )
            if goal not in near[goal] or route[0] in near[goal]:
                raise ValueError("Invalid terminal set")
            points = reconstruct(idx, route)
            if not points:
                counts["nonidentical_replay"] += 1
                continue
            if len(points) > 117 or ((len(points) > 1) != bool(bits & 32)):
                raise ValueError("Unreproducible decision horizon")
            identity = (tuple(route), h, normalize(text))
            if identity in seen:
                raise ValueError("Duplicate episode")
            seen.add(identity)
            level = tier(bits, provisional)
            counts[level] += 1
            counts["multi"] += int(len(points) > 1)
            counts["at_least_two_categories"] += int(len(set(mentions(text))) >= 2)
            rows.append(
                {
                    "row": i,
                    "source_id": name,
                    "scene": k,
                    "source": spec["kind"],
                    "tier": level,
                    "text": text,
                    "rotation": [0.0, -math.sin(h / 2), 0.0, math.cos(h / 2)],
                    "route": route,
                    "points": points,
                    "stops": near[goal],
                }
            )
    if eligible:
        raise ValueError("Missing eligible IDs")
    path = dest / spec["kind"] / (k + ".jsonl")
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
    tmp.replace(path)
    return k, counts


def run(out, dest, workers, provisional=False):
    roster = read(out / "buildings.json")
    if provisional:
        roster = {k: r for k, r in roster.items() if r["kind"] == "auto"}
    if (dest / "inventory.json").exists():
        raise FileExistsError("Use a separate destination for each selection")
    total = {"manual": Counter(), "auto": Counter()}
    for kind in total:
        (dest / kind).mkdir(exist_ok=True)
    _routes()
    result = {}
    with ProcessPoolExecutor(workers) as pool:
        tasks = [pool.submit(prepare, out, dest, k, s, provisional) for k, s in roster.items()]
        for i, task in enumerate(tasks, 1):
            k, c = task.result()
            result[k] = c
            total[roster[k]["kind"]].update(c)
            if i % 100 == 0:
                print(i, k, total, flush=True)
    save(dest / "inventory.json", {"counts": total, "buildings": result})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument(
        "--provisional-only",
        action="store_true",
        help="Export only supplemental examples with weak endpoint evidence.",
    )
    args = p.parse_args()
    run(args.out, args.dest, args.workers, args.provisional_only)

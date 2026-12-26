"""Recompute training-only goal sets in Habitat for both English corpora."""

import json
import sys
from pathlib import Path

from scipy.spatial import cKDTree

from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface
from rxr_fit_pool import jobs, read


def build(config, manifest):
    c, info = read(config), read(manifest)
    if c["navigation"]["success_m"] != 3 or set(info["train"]) & set(info["unseen"]):
        raise ValueError("Unexpected goal radius or building split")
    result = {"r2r": {}, "rxr": {}}
    for scene in sorted(info["train"]):
        graph = GeometryGraph.load(c, scene)
        nodes = list(graph.links)
        index = cKDTree(graph.xyz[nodes])
        tasks = jobs(scene)
        surface = Surface(c, tasks[0][1]["asset"])
        cache = {}
        for source, e in tasks:
            key, goal = e["id"], tuple(e["goal"])
            if (e["scene"] != scene or e["asset"] != tasks[0][1]["asset"]
                    or key in result[source] or key.startswith("rxr/") != (source == "rxr")):
                raise ValueError("Invalid training example")
            if goal not in cache:
                cache[goal] = sorted(int(nodes[j]) for j in index.query_ball_point(goal, 3.01)
                                     if surface.distance(graph.xyz[nodes[j]], goal) < 3)
            result[source][key] = [scene, cache[goal]]
        print(scene, {k: len(v) for k, v in result.items()}, flush=True)
    return {s: dict(split="train", records=rows) for s, rows in result.items()}


if __name__ == "__main__":
    config, manifest, target = map(Path, sys.argv[1:])
    target.write_text(json.dumps(build(config, manifest)))

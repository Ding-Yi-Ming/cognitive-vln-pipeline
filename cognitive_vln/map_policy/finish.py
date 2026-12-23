"""Training-only outcomes for STOP now or immediately after any legal move."""

import sys
from pathlib import Path

import numpy as np

from .config import directory, read, write
from .geometry_graph import GeometryGraph, Surface


def build(c):
    root = directory(c)
    jobs = read(root / "jobs.json")
    splits = read(Path(c["data"]["memory_root"]).parent / "split_manifest.json")
    train = {s for s in jobs if "train" in jobs[s]}
    if train != set(splits["train"]) or train.intersection(
        splits["val_unseen"] + splits["test"]
    ):
        raise ValueError("Expected only train buildings for outcome supervision")
    radius = c["navigation"]["success_m"]
    out = root / "outcomes"
    out.mkdir(exist_ok=True)
    total = 0
    for scene in sorted(train):
        episodes = jobs[scene]["train"]
        surface = Surface(c, episodes[0]["asset"])
        graph = GeometryGraph.load(c, scene)
        nodes = np.array(list(graph.links), dtype=int)
        xyz = graph.xyz[nodes]
        hits = {}
        for e in episodes:
            if e["scene"] != scene or e["asset"] != episodes[0]["asset"]:
                raise ValueError("Mixed train buildings")
            key = e["trajectory"]
            if key in hits:
                continue
            # Conservative spatial prefilter. The label uses the navmesh, including walls.
            near = nodes[np.linalg.norm(xyz - e["goal"], axis=-1) < radius + 1.0]
            hits[key] = [
                int(i)
                for i in near
                if surface.distance(graph.xyz[i], e["goal"]) < radius
            ]
        write(
            out / (scene + ".json"), {e["id"]: hits[e["trajectory"]] for e in episodes}
        )
        total += len(episodes)
    print("Training-only outcome tables", len(train), total, flush=True)


if __name__ == "__main__":
    build(read(Path(sys.argv[1])))

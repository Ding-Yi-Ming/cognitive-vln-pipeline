"""Compute exact per-node STOP labels for offline diagnostics or training rewards.

The two partitions have separate invocations, files and consumers. No navigation
observation contains any field from these files.
"""
import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface


def build(config, split, output):
    cfg = json.loads(config.read_text())
    if cfg["navigation"]["success_m"] != 3 or split not in {"train", "val_unseen"}:
        raise ValueError("Invalid label request")
    source = Path(cfg["data"]["episode_root"]) / split / (split + ".json.gz")
    with gzip.open(source) as stream:
        raw = json.load(stream)["episodes"]
    scenes = defaultdict(list)
    for row in raw:
        scenes[Path(row["scene_id"]).stem].append(row)
    roster = json.loads((config.parent.parent / "english.json").read_text())
    expected = roster["train" if split == "train" else "unseen"]
    if set(scenes) != set(expected) or set(roster["train"]) & set(roster["unseen"]):
        raise ValueError("Building split mismatch")
    records = {}
    for n, (scene, jobs) in enumerate(sorted(scenes.items()), 1):
        graph = GeometryGraph.load(cfg, scene)
        surface = Surface(cfg, jobs[0]["scene_id"])
        cache = {}
        for row in jobs:
            key = str(row["episode_id"])
            if key in records:
                raise ValueError("Repeated episode")
            goal = tuple(row["goals"][0]["position"])
            if goal not in cache:
                cache[goal] = [int(node) for node in graph.links
                               if surface.distance(graph.xyz[node], goal) < 3]
            records[key] = [scene, cache[goal]]
        print("Habitat STOP sets", split, n, scene, len(records), flush=True)
    output.write_text(json.dumps(dict(split=split, records=records)))
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("partition", choices=("train", "val_unseen"))
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    build(args.config, args.partition, args.dest)

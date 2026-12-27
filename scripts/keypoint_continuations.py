"""Offline, training-only verification of sampled keypoint paths in Habitat."""

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile


SAMPLES = 3
ANCHOR_RADIUS = 1.5


def covers(path, marks, distance):
    """Accept ordered visits on the executed polyline, including between graph nodes."""
    if not marks:
        return False
    cursor = 0
    for mark in marks:
        while cursor < len(path):
            point = path[cursor]
            if (math.dist(point, mark) <= ANCHOR_RADIUS + 1.e-6
                    and distance(point, mark) <= ANCHOR_RADIUS):
                break
            cursor += 1
        else:
            return False
    return True


def verify(out, candidates):
    """Only pass potential successful train paths to the geometry environment."""
    if not candidates:
        return {}
    config = json.loads((out / "data/config.json").read_text())
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        result = Path(tmp) / "selections.json"
        subprocess.run(
            [config["data"]["simulator"], str(Path(__file__).resolve()), str(out), str(result)],
            input=json.dumps(candidates, allow_nan=False), text=True, check=True,
            env={**os.environ, "PYTHONPATH": str(Path.cwd()), "CUDA_VISIBLE_DEVICES": ""},
        )
        return json.loads(result.read_text())


def select(out, candidates):
    from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface
    from rxr_fit_pool import jobs

    config = json.loads((out / "data/config.json").read_text())
    split = json.loads((out / "english-original.json").read_text())
    radius = config["navigation"]["success_m"]
    allowed = set(split["train"]) - set(split["unseen"])
    if radius != 3.0 or not candidates.keys() <= allowed:
        raise ValueError("Only English training buildings can supply continuations")
    selected = {}
    for scene, records in candidates.items():
        episodes = {e["id"]: e for source, e in jobs(scene)
                    if source in ("r2r", "rxr") and e["id"] in records}
        if episodes.keys() != records.keys() or not records:
            raise ValueError("Missing training episode")
        graph = GeometryGraph.load(config, scene)
        asset = next(iter(episodes.values()))["asset"]
        surface = Surface(config, asset)
        for eid, options in records.items():
            episode = episodes[eid]
            if (episode["scene"] != scene or episode["asset"] != asset
                    or eid in selected or not 1 <= len(options) <= SAMPLES):
                raise ValueError("Mismatched training references")
            for rank, nodes in enumerate(options):
                path = [graph.xyz[nodes[0]]]
                for u, w in zip(nodes, nodes[1:]):
                    path.extend(graph.edge(u, w).path[1:])
                if not surface.distance(path[-1], episode["goal"]) < radius:
                    raise ValueError("Training STOP set disagrees with Habitat")
                if covers(path, episode["anchors"][1:-1], surface.distance):
                    selected[eid] = rank
                    break
    return selected


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(json.dumps(select(Path(sys.argv[1]), json.load(sys.stdin))))

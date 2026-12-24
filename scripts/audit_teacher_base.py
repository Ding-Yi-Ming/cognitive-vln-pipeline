"""Check existing R2R inputs and supervision against the repaired maps and raw CE data."""

import pickle
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from cognitive_vln.map_policy.ce_data import corpus
from cognitive_vln.map_policy.config import action_budget, directory, read, write
from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface
from cognitive_vln.map_policy.instruction_quality import review_training
from cognitive_vln.map_policy.replay import check_trace
from cognitive_vln.map_policy.route_alignment import ordered_match
from cognitive_vln.map_policy.targets import ReferenceRoute, route_targets


def check_scene(task):
    c, scene, split, eps = task
    graph = GeometryGraph.load(c, scene)
    graph.waypoints = lru_cache(maxsize=1024)(graph.waypoints)
    surface = Surface(c, eps[0]["asset"])
    nodes = np.array(list(graph.links), dtype=int)
    xyz = graph.xyz[nodes]
    radius = c["navigation"]["success_m"]
    with (directory(c) / f"{split}-{scene}.pkl").open("rb") as f:
        rows = pickle.load(f)
    current = {e["id"]: e for e in eps}
    if len(rows) != len(current) or {r[0] for r in rows} != current.keys():
        raise ValueError("Incomplete episode IDs")
    outcomes = (
        read(directory(c) / "outcomes" / (scene + ".json")) if split == "train" else {}
    )
    checked = {}
    stats = Counter(episodes=len(rows))
    for key, text, t in rows:
        e = current[key]
        if e["text"] != text or scene != e["scene"] or t["invalid"]:
            raise ValueError(f"Invalid base episode {key}")
        trajectory = e["trajectory"]
        if trajectory in checked:
            saved, hits = checked[trajectory]
            if saved is not t or (outcomes and set(outcomes[key]) != hits):
                raise ValueError("Inconsistent paraphrase replay")
            continue
        near = nodes[np.linalg.norm(xyz - e["goal"], axis=-1) < radius + 1]
        hits = {
            int(j) for j in near if surface.distance(graph.xyz[j], e["goal"]) < radius
        }
        if outcomes and set(outcomes[key]) != hits:
            raise ValueError("Inconsistent STOP outcomes")
        check_trace(graph, t, hits, action_budget(c))
        route = ReferenceRoute(graph, t["nodes"])
        if not ordered_match(
            route.points, e["locations"], surface, c["labels"]["corridor_m"]
        ):
            raise ValueError("Off-route trace")
        targets, steps = route_targets(t["nodes"], route.offsets)
        for x in t["samples"]:
            label = x["label"]
            if split == "train" and (
                label["route"] != targets
                or label["traversed"] != [i <= x["t"] for i in steps]
            ):
                raise ValueError("Inconsistent progress labels")
            if (
                not np.allclose(e["rotation"], x["initial_rotation"])
                or not np.isfinite(x["geometry"]).all()
            ):
                raise ValueError("Invalid orientation or geometry")
        checked[trajectory] = (t, hits)
        stats.update(routes=1, states=len(t["samples"]))
    print(scene, split, stats, flush=True)
    return scene, split, dict(stats)


def audit(c):
    original = corpus(c)
    jobs = read(directory(c) / "jobs.json")
    if any(
        group != {s: d[split] for s, d in jobs.items() if split in d}
        for split, group in original.items()
    ):
        raise ValueError("Input jobs differ from source episodes")
    if review_training(original["train"]) != read(
        directory(c) / "train-instruction-review.json"
    ):
        raise ValueError("Changed training exclusions")
    tasks = [
        (c, s, k, v) for k in ("train", "val_unseen") for s, v in original[k].items()
    ]
    counts = {k: Counter() for k in ("train", "val_unseen")}
    scenes = {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for scene, split, stats in pool.map(check_scene, tasks):
            counts[split].update(stats)
            scenes[scene] = stats
    print(counts, flush=True)
    write(Path(c["run"]) / "audit" / "base.json", {"counts": counts, "scenes": scenes})


if __name__ == "__main__":
    audit(read(Path(sys.argv[1])))

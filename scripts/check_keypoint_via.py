"""Reconstruct the actual training labels and direct paths for each proposed swap."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import random

import torch
from cognitive_vln.map_policy.config import read, write
from cognitive_vln.map_policy.geometry_graph import GeometryGraph
from cognitive_vln.static_map.common import load
from keypoint_augment import normalized
from keypoint_mixed_data import scale_demo, training_words
from keypoint_paths import PointIndex
from keypoint_plan_train import waypoint_sets
from keypoint_supervision import training_decisions
from keypoint_via_routes import certify, marker_names


def check_building(item):
    base, supplement, scene, previous, entries, semantic = item
    graph = GeometryGraph.load({"run": str(base)}, scene)
    index = PointIndex(graph)
    data = base / "data/scale" / scene
    layout = read(data / "layout.json")
    memory = load(data / "map.pt")
    n = len(graph.ids)
    if (memory["scene"] != scene or memory["ids"][:n] != graph.ids
            or not torch.equal(memory["memory"]["xyz"][:n], torch.as_tensor(graph.xyz))):
        raise ValueError(f"Different training map {scene}")
    names = {}
    if semantic:
        names = marker_names(graph, layout)
        for j, (key, _, _, box) in enumerate(layout["objects"]):
            if (memory["ids"][n+j] != "object/" + key
                    or math.dist(memory["memory"]["xyz"][n+j].tolist(), box[:3]) > 1.e-4):
                raise ValueError("Unmapped semantic object")
    elif layout["objects"] or layout["votes"]:
        raise ValueError("Unexpected semantics in an unlabelled building")
    random.seed(scene)
    totals, cache = Counter(), {}
    used = {tuple(r["nodes"]) for r in previous.values()}
    for row, words in training_words(supplement, scene, entries):
        kind = "landmarks" if semantic else "geometry"
        old = previous[row["replaces"]]
        if (row["source"] != kind or not row["id"].startswith(f"{kind}/{scene}/")
                or not torch.isfinite(words).all() or tuple(row["nodes"]) in used):
            raise ValueError("Duplicate path, incorrect labels or invalid text vectors")
        used.add(tuple(row["nodes"]))
        count = certify(row, old, graph, index, names)
        demo = scale_demo(scene, row, words, graph, cache)
        expected = set(row["stops"])
        # Independent of the teaching cost table: try every prefix against the executor.
        first = next(t for t, u in enumerate(demo.route) if u in expected)
        if index.path(demo.route[0], demo.route[first]) == list(demo.route[1:first+1]):
            raise ValueError("A single selection can reproduce the prefix to first arrival")
        labels = training_decisions(demo)
        times = [s["t"] for s in labels.samples]
        targets = waypoint_sets(demo, times, index, expected, 117)
        trail = [demo.route[0]]
        for t, options in zip(times[1:], targets, strict=True):
            if index.column[demo.route[t]] not in options:
                raise ValueError("A required label was masked")
            trail.extend(index.path(trail[-1], demo.route[t]))
        if trail != row["nodes"] or count != row["cost"] or count != len(times)-1:
            raise ValueError("Execution changed the original route")
        totals.update({kind: 1, "points": count, "edges": len(trail)-1})
    return totals


def audit(base, supplement, workers):
    coverage = read(supplement / "coverage.json")
    sem, geo = ({r["scene"] for r in read(base / "data/scale" / (k + ".json"))["scenes"]}
                for k in ("replay", "extra"))
    info = read(base / "english-pool/english.json")
    blocked = set(info["train"]) | set(info["unseen"])
    if (coverage["sample"] or coverage["split"] != "train" or coverage["base"] != str(base)
            or len(sem | geo) != coverage["reviewed"] or sem & geo
            or any({s, s[6:]} & blocked for s in sem | geo)):
        raise ValueError("Invalid training-only roster")
    commands = read(base / "commands.json")
    via = read(supplement / "commands.json")
    ids, known = set(), {normalized(r["text"]) for rows in commands.values() for r in rows}
    jobs = []
    for s, rows in via.items():
        if s not in sem | geo:
            raise ValueError("Unapproved building")
        previous = {r["id"]: r for r in commands[s]}
        for row in rows:
            key = normalized(row["text"])
            if key in known or row["replaces"] in ids:
                raise ValueError("Repeated training slot or command")
            known.add(key)
            ids.add(row["replaces"])
        jobs.append((base, supplement, s, previous, rows, s in sem))
    totals = Counter()
    with ProcessPoolExecutor(workers) as pool:
        for j, part in enumerate(pool.map(check_building, jobs), 1):
            totals.update(part)
            if j % 100 == 0:
                print(j, totals, flush=True)
    if (any(totals[s] != n for s, n in coverage["counts"].items())
            or len(ids) != read(supplement / "data/words/metadata.json")["count"]
            or totals["points"] != sum(int(k)*v for k, v in coverage["costs"].items())):
        raise ValueError("Unverified tasks or stale supervision")
    print("Verified", len(jobs), len(ids), totals)
    write(supplement / "verified.json", dict(coverage=coverage, totals=dict(totals)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("supplement", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    audit(args.base.resolve(strict=True), args.supplement.resolve(strict=True), args.workers)

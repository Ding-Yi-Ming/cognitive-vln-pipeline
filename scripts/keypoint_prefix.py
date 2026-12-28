"""Pair a checked multi-leg command with a shorter command from the same pose."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse

import numpy as np

from cognitive_vln.map_policy.config import read, write
from cognitive_vln.map_policy.geometry_graph import GeometryGraph
from keypoint_augment import normalized
from keypoint_long_routes import command_path, first_entry_cost
from keypoint_motion import geometry, instruction
from keypoint_paths import PointIndex, teaching_plan
from keypoint_via_routes import landmark_text, marker_names, phrases


def terminals(commands):
    """Only reuse a goal if the audited source gives it one unambiguous STOP set."""
    lookup = defaultdict(set)
    for row in commands:
        lookup[row["nodes"][-1]].add(tuple(sorted(set(row["stops"]))))
    return {node: set(next(iter(options))) for node, options in lookup.items() if len(options) == 1}


def cuts(long, graph, index, names):
    nodes = long["nodes"]
    if long["source"] == "landmarks":
        for j in reversed(range(1, len(long["visits"]))):
            visits = long["visits"][:j]
            end = visits[-1][0]
            if not phrases(index, names, nodes[:end+1], visits):
                continue
            labels = [label for _, label in visits]
            text = (landmark_text(labels, long["variant"]) if j > 1
                    else f"Walk to the {labels[0]} and stop nearby.")
            yield end, text
    elif long["source"] == "geometry":
        # The shortened instruction must be an exact prefix before STOP. Keep
        # real turns, with a single physical point matching the rounded words.
        legs, heading = long["legs"], long["heading"]
        variant = long["text"] == instruction(legs, True)
        if long["text"] != instruction(legs, variant):
            raise ValueError("Unexpected original motion wording")
        xyz = graph.xyz[index.rows]
        origin = graph.xyz[nodes[0]]
        endpoints = command_path(origin, heading, legs)
        for j in reversed(range(2, len(legs))):
            close = ((np.linalg.norm(xyz[:, [0, 2]] - endpoints[j], axis=1) <= .600001)
                     & (np.abs(xyz[:, 1] - origin[1]) <= .550001))
            matches = index.rows[close].tolist()
            if len(matches) != 1 or matches[0] not in nodes[2:-1]:
                continue
            end = nodes.index(matches[0])
            if geometry(graph, nodes[:end+1], heading, max_legs=9) == legs[:j]:
                yield end, instruction(legs[:j], variant)
    else:
        raise ValueError("Invalid source for a prefix")


def candidates(long, graph, index, names, stop_sets):
    for t, text in cuts(long, graph, index, names):
        nodes = long["nodes"][:t+1]
        goal = nodes[-1]
        stops = stop_sets.get(goal)
        if (len(nodes) < 3 or not stops or nodes[0] in stops or goal not in stops
                or not stops.isdisjoint(long["stops"]) or not set(nodes).isdisjoint(long["stops"])):
            continue
        if long["source"] == "landmarks" and len(long["visits"]) > 2:
            if t == long["visits"][1][0] and not stops.isdisjoint(nodes[:long["visits"][0][0]+1]):
                continue
        # A short command must actually permit fewer selections. This rules
        # out suffixes that only change the last point within one movement.
        path, end, cost = teaching_plan(graph, tuple(nodes))
        entry = first_entry_cost(path, end, stops)
        if (path != tuple(nodes) or cost[0] >= long["cost"] or entry >= long["entry_cost"]
                or index.tree(nodes[0])[0][index.column[goal]] < 3):
            continue
        yield dict(id=long["id"] + "/prefix", source=long["source"], parent=long["id"],
                   heading=long["heading"], nodes=nodes, text=text, stops=sorted(stops),
                   cost=cost[0], entry_cost=entry)


def inputs(base, via):
    coverage = read(via / "coverage.json")
    if (coverage["base"] != str(base) or coverage["split"] != "train" or coverage["sample"]
            or coverage != read(via / "verified.json")["coverage"]):
        raise ValueError("Unverified training source")
    info = read(base / "english-pool/english.json")
    blocked = set(info["train"]) | set(info["unseen"])
    semantic, geometry_scenes = ({r["scene"] for r in read(base / "data/scale" / (k + ".json"))["scenes"]}
                                 for k in ("replay", "extra"))
    original = read(base / "commands.json")
    routes = read(via / "commands.json")
    if (semantic & geometry_scenes or not set(routes) <= semantic | geometry_scenes
            or len(routes) != coverage["buildings"]
            or any({s, s[6:]} & blocked for s in routes)):
        raise ValueError("Prefix outside an approved training building")
    known = {normalized(r["text"]) for source in (original, routes)
             for rows in source.values() for r in rows}
    return known, [(base, s, entries, original[s], s in semantic) for s, entries in routes.items()]


def building(job):
    base, scene, routes, previous, semantic = job
    graph = GeometryGraph.load({"run": str(base)}, scene)
    index = PointIndex(graph)
    names = marker_names(graph, read(base / "data/scale" / scene / "layout.json")) if semantic else {}
    stops = terminals(previous)
    for row in routes:
        if (row["source"] == "landmarks") != semantic:
            raise ValueError("Unsupported evidence for building")
    return graph, index, names, stops


def select(job):
    _, scene, routes, previous, _ = job
    graph, index, names, stops = building(job)
    taken = {tuple(r["nodes"]) for r in previous + routes}
    result = []
    for long in routes:
        for row in candidates(long, graph, index, names, stops):
            path = tuple(row["nodes"])
            if path not in taken:
                taken.add(path)
                result.append(row)
                break
    return scene, result


def generate(base, via, destination, workers):
    known, jobs = inputs(base, via)
    commands = defaultdict(list)
    counts = Counter()
    with ProcessPoolExecutor(workers) as pool:
        for scene, rows in pool.map(select, jobs):
            # Reusing a new phrase in another training building is deliberate.
            # Within a building keep only one grounding for each phrase.
            local = set()
            for row in rows:
                key = normalized(row["text"])
                if key in known or key in local:
                    continue
                local.add(key)
                commands[scene].append(row)
                counts[row["source"]] += 1
    if not counts:
        raise ValueError("No paired training routes")
    stats = dict(base=str(base), via=str(via), split="train", counts=dict(counts),
                 buildings=len(commands), reviewed=len(jobs))
    destination.mkdir()
    write(destination / "config.json", dict(read(base / "config.json"), run=str(destination)))
    write(destination / "commands.json", dict(commands))
    write(destination / "coverage.json", stats)
    print("Selected", stats, flush=True)


def verify_building(task):
    import torch
    from keypoint_mixed_data import scale_demo, training_words
    from keypoint_plan_train import waypoint_sets
    from keypoint_supervision import training_decisions

    job, directory, rows = task
    _, scene, routes, previous, _ = job
    graph, index, names, stops = building(job)
    parents = {r["id"]: r for r in routes}
    used = {tuple(r["nodes"]) for r in previous + routes}
    cache, totals = {}, Counter()
    for row, words in training_words(directory, scene, rows):
        long = parents[row["parent"]]
        if (not torch.isfinite(words).all() or tuple(row["nodes"]) in used
                or row not in candidates(long, graph, index, names, stops)):
            raise ValueError("Invalid or repeated prefix")
        used.add(tuple(row["nodes"]))
        short = scale_demo(scene, row, words, graph, cache)
        # Check actual supervised points and movement, including alternative
        # last targets. The parent was already replayed in the via audit.
        labels = training_decisions(short)
        times = [s["t"] for s in labels.samples]
        options = waypoint_sets(short, times, index, set(row["stops"]), 117)
        path = [short.route[0]]
        for t, group in zip(times[1:], options, strict=True):
            u = short.route[t]
            if index.column[u] not in group:
                raise ValueError("Masked reference waypoint")
            path.extend(index.path(path[-1], u))
        if (path != long["nodes"][:len(path)] or path != row["nodes"]
                or len(times)-1 != row["cost"] or row["heading"] != long["heading"]
                or not set(row["stops"]).isdisjoint(long["stops"])):
            raise ValueError("Prefix or terminal reference mismatch")
        totals.update({row["source"]: 1, "points": len(times)-1, "edges": len(path)-1})
    return totals


def verify(base, via, destination, workers):
    known, jobs = inputs(base, via)
    coverage = read(destination / "coverage.json")
    meta = read(destination / "data/words/metadata.json")
    full = read(via / "data/words/metadata.json")
    if any(meta[k] != full[k] for k in ("repo", "weights", "revision")):
        raise ValueError("Text encoder changed")
    commands = read(destination / "commands.json")
    ids, tasks = set(), []
    for job in jobs:
        scene = job[1]
        rows = commands.pop(scene, [])
        if not rows:
            continue
        texts = set()
        for row in rows:
            text = normalized(row["text"])
            if row["id"] in ids or text in known or text in texts:
                raise ValueError("Duplicate, held-out or unrelated command")
            ids.add(row["id"])
            texts.add(text)
        tasks.append((job, destination, rows))
    if commands or len(ids) != meta["count"] or len(tasks) != coverage["buildings"]:
        raise ValueError("Wrong roster or size")
    totals = Counter()
    with ProcessPoolExecutor(workers) as pool:
        for result in pool.map(verify_building, tasks):
            totals.update(result)
    if (any(totals[src] != n for src, n in coverage["counts"].items())
            or len(ids) != sum(coverage["counts"].values())):
        raise ValueError("Incomplete replay")
    write(destination / "verified.json", dict(coverage=coverage, totals=dict(totals)))
    print("Verified", totals, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "verify"))
    parser.add_argument("base", type=Path)
    parser.add_argument("via", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    action = generate if args.action == "generate" else verify
    action(args.base.resolve(), args.via.resolve(), args.destination.resolve(), args.workers)

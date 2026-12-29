"""Independently replay five diffusion plans and diagnose missed goal visits.

Run with the simulator Python. This diagnostic reads only held-out trajectories.
Its labels must never be used for training or to change the official success rule.
"""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

from keypoint_candidate_sweep import choose, old_runs, read, references, replay


def classify(options, chosen):
    if options[chosen]["success"]:
        return "success"
    if any(o["success"] for o in options):
        return "wrong_pick"
    if any(o["waypoint"] for o in options):
        return "missed_waypoint"
    if any(o["visited"] for o in options):
        return "passed_node"
    if any(o["entered"] for o in options):
        return "passed_edge"
    return "never_near"


def inspect(row, index, positions, distance, evaluate):
    if not row["nodes"]:
        if row["success"]:
            raise ValueError("Successful episode without a start")
        return {"outcome": "no_start", "options": []}
    record = row["ranking"]
    if "first" in record:
        raise ValueError("Use keypoint_replan_audit for two-pass experiments")
    chosen = record["chosen"]
    if any(
        len(record[k]) != 5 for k in ("scores", "complete", "options")
    ) or chosen != choose(record["scores"], record["complete"], 5):
        raise ValueError("Inconsistent logged ranking")
    options = []
    for j, (points, valid) in enumerate(zip(record["options"], record["complete"])):
        route = replay(
            index, positions[row["nodes"][0]], [positions[p] for p in points], valid
        )
        nodes = route["nodes"]
        end = nodes[-1]
        # A movement cap may prevent some requested points from being reached.
        # Only count positions reached in the actual order of the plan.
        cursor = 0
        waypoints = []
        for point in points:
            try:
                cursor = nodes.index(point, cursor)
            except ValueError:
                if valid:
                    raise ValueError("Complete route missing a waypoint")
                break
            waypoints.append(point)
        metrics = evaluate(route)
        success = metrics["success"]
        if success != (route["status"] == "STOP" and distance(end) < 3):
            raise ValueError("Endpoint geometry and physical trajectory disagree")
        if j == chosen and (
            nodes != row["nodes"]
            or route["status"] != row["status"]
            or success != bool(row["success"])
        ):
            raise ValueError("Replay disagrees with the official trajectory")
        options.append(
            {
                "success": success,
                "stop": valid,
                "end": end,
                "score": record["scores"][j],
                "entered": metrics["entered"],
                "ne": metrics["ne"],
                "waypoint": any(distance(n) < 3 for n in waypoints),
                "visited": any(distance(n) < 3 for n in nodes),
            }
        )
    return {"outcome": classify(options, chosen), "options": options, "chosen": chosen}


def inspect_episode(row, index, positions, surface, e):
    from cognitive_vln.map_policy.scoring import score

    graph = index.graph
    distances = {}

    def distance(node):
        if node not in distances:
            distances[node] = surface.distance(graph.xyz[positions[node]], e["goal"])
        return distances[node]

    def evaluate(route):
        return score(surface, e, route, 3.0)

    return inspect(row, index, positions, distance, evaluate)


def audit(config, folder, split):
    from keypoint_paths import PointIndex

    from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface

    rows = old_runs(folder, split)
    for scene, episodes in references(config, split).items():
        graph = GeometryGraph.load(config, scene)
        positions = {n: i for i, n in enumerate(graph.ids)}
        index = PointIndex(graph)
        surface = Surface(config, episodes[0]["asset"])
        for e in episodes:
            eid = e["id"]
            row = rows.pop(eid)
            if row["scene"] != scene:
                raise ValueError("Wrong validation scene")
            yield dict(
                id=eid,
                scene=scene,
                **inspect_episode(row, index, positions, surface, e),
            )
    if rows:
        raise ValueError("Unmatched validation episodes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("split", choices=("r2r", "rxr-en"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    temp = args.out.with_suffix(".part")
    counts = Counter()
    with gzip.open(temp, "wt") as stream:
        for item in audit(read(args.config), args.folder, args.split):
            print(json.dumps(item, allow_nan=False), file=stream)
            counts[item["outcome"]] += 1
    temp.replace(args.out)
    print(args.folder, args.split, counts)

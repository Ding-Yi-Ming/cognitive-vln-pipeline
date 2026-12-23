"""Reconstruct and rescore the full unseen rollout from exported map edges."""

import argparse
import gzip
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from cognitive_vln.map_policy.ce_data import episodes
from cognitive_vln.map_policy.config import action_budget, directory, read, write
from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface
from cognitive_vln.map_policy.route_alignment import Aligner, AlignmentError
from cognitive_vln.map_policy.scoring import score
from cognitive_vln.map_policy.series import EPISODES


def replay(graph, start, decisions, threshold, limit):
    at = start
    nodes = [graph.ids[at]]
    path = [graph.xyz[at].tolist()]
    distance = 0.0
    status = None
    for step in decisions:
        if status or step["node"] != nodes[-1] or step["edge_index"] != len(nodes) - 1:
            raise ValueError(
                "Incorrect decision position or decision after termination"
            )
        choices = graph.waypoints(at)
        logits = step["move_logits"]
        if (
            [graph.ids[j] for j in choices] != step["candidates"]
            or len(choices) != len(logits)
            or not all(map(math.isfinite, logits))
            or not 0 <= step["stop_probability"] <= 1
        ):
            raise ValueError("Stale or invalid action scores and candidates")
        if step["stop_probability"] >= threshold:
            status = "STOP"
        elif not choices:
            status = "NO_WAYPOINT"
        if status:
            if step["decision"] != status or step["selected"] is not None:
                raise ValueError("Incorrect stop or empty choice")
            continue
        target = list(choices)[np.argmax(logits)]
        if step["decision"] != "GO_TO" or graph.ids[target] != step["selected"]:
            raise ValueError("Selected waypoint does not match scores")
        for j in choices[target].hops:
            if len(nodes) - 1 >= limit:
                status = "MOVE_LIMIT"
                break
            edge = graph.edge(at, j)
            distance += edge.length
            path.extend(edge.path[1:])
            nodes.append(graph.ids[j])
            at = j
    if not status:
        raise ValueError("Truncated rollout")
    return dict(nodes=nodes, path=path, length_m=distance, status=status)


def audit(c, source):
    budget = action_budget(c)
    radius = c["navigation"]["success_m"]
    threshold = c["policy"]["stop_threshold"]
    if read(directory(c) / "budget.json")["max_moves"] != budget:
        raise ValueError("Unexpected action budget")
    with gzip.open(source, "rt") as f:
        rows = list(map(json.loads, f))
    by_id = {r["episode"]: r for r in rows}
    if len(rows) != EPISODES or len(by_id) != EPISODES:
        raise ValueError("Missing or duplicated validation IDs")
    counts = Counter()
    for scene, eps in episodes(c, "val_unseen").items():
        # Build the graph from the published JSON and indexed memory again.
        graph = GeometryGraph.build(c, scene, True)
        surface = Surface(c, eps[0]["asset"])
        aligner = Aligner(graph, surface, c["labels"])
        for e in eps:
            row = by_id.pop(e["id"])
            if row["scene"] != scene:
                raise ValueError(f"Scene mismatch on {e['id']}")
            try:
                at = aligner.attach(e["start"])
            except AlignmentError as exc:
                if str(exc) != "NO_ATTACHMENT" or row["decisions"]:
                    raise
                run = dict(status="NO_ATTACHMENT", nodes=[], path=[], length_m=0.0)
                counts["unattached"] += 1
            else:
                run = replay(graph, at, row["decisions"], threshold, budget)
            if any(
                run[k] != row[k] for k in ("nodes", "path", "status")
            ) or not math.isclose(run["length_m"], row["length_m"], abs_tol=1e-6):
                raise ValueError(f"Trajectory mismatch on {scene}/{e['id']}")
            metrics = score(surface, e, run, radius)
            for key, value in metrics.items():
                recorded = row["metrics"][key]
                if (
                    recorded != value
                    if value is None or isinstance(value, bool)
                    else not math.isclose(value, recorded, abs_tol=1e-7)
                ):
                    raise ValueError(f"Score mismatch on {scene}/{e['id']}/{key}")
            counts.update(
                episodes=1,
                success=int(metrics["success"]),
                decisions=len(row["decisions"]),
                edges=max(0, len(run["nodes"]) - 1),
            )
        print(scene, dict(counts), flush=True)
    if by_id:
        raise ValueError("Unexpected validation IDs")
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("trajectories", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write(args.output, audit(read(args.config), args.trajectories))

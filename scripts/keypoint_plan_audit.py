"""Replay checks for a single precommitted route. No model or scoring dependencies."""

import gzip
import json
import math
from itertools import groupby


def verify_plan(run):
    nodes, decisions = run["nodes"], run["decisions"]
    if run["status"] == "NO_ATTACHMENT":
        if nodes or decisions or run.get("policy_calls", 0):
            raise ValueError("Unattached start executed a route")
        return
    if not nodes or not decisions or run["policy_calls"] != 1:
        raise ValueError("Expected exactly one departure plan")
    rank = run.get("ranking")
    if not rank:
        raise ValueError("Missing route ranking")
    scores, flags, options = rank["scores"], rank["complete"], rank["options"]
    if (len(scores) != 5 or len(options) != len(scores) or len(flags) != len(scores)
            or not all(map(math.isfinite, scores)) or not all(type(c) is bool for c in flags)):
        raise ValueError("Incomplete route ranking")
    chosen = max((i for i, ok in enumerate(flags) if ok), key=scores.__getitem__, default=0)
    if (rank["chosen"] != chosen or options[chosen] != run["departure_plan"]
            or flags[chosen] != (run["status"] == "STOP")):
        raise ValueError("Executed route differs from highest feasible score")
    points = [u for u, _ in groupby(run["departure_plan"])]
    cursor = 0
    if run["status"] == "STOP":
        if len(decisions) != len(points)+1:
            raise ValueError("STOP must follow the entire departure plan")
    elif run["status"] != "MOVE_LIMIT" or len(decisions) > len(points) or len(nodes) != 118:
        raise ValueError("Unexpected termination of a departure plan")
    for j, d in enumerate(decisions):
        suffix = points[j:]
        target = suffix[0] if suffix else None
        if (d["node"] != nodes[cursor] or d["edge_index"] != cursor or
                d["selected"] != target or d["plan"] != suffix or not d["predicted_at_departure"]):
            raise ValueError("Execution deviated from the initial route")
        if target is None:
            if d["decision"] != "STOP" or d["executed_edges"]:
                raise ValueError("Invalid STOP")
        else:
            if d["decision"] != "GO_TO":
                raise ValueError("Unexpected action")
            cursor += d["executed_edges"]
            if not (run["status"] == "MOVE_LIMIT" and j == len(decisions)-1):
                if d["executed_edges"] <= 0 or nodes[cursor] != target:
                    raise ValueError("Skipped a committed waypoint")
    if cursor != len(nodes)-1:
        raise ValueError("Unaccounted physical motion")


def plan_outcomes(dest):
    traces = {}
    with gzip.open(dest / "trajectories.jsonl.gz", "rt") as stream:
        for run in map(json.loads, stream):
            verify_plan(run)
            key = (run["scene"], run["episode"])
            success = run["metrics"]["success"]
            if key in traces or success != (run["status"] == "STOP" and run["metrics"]["ne"] < 3.):
                raise ValueError("Repeated episode or inconsistent score")
            traces[key] = (run["status"], run["nodes"], run.get("departure_plan"), success)
    return traces

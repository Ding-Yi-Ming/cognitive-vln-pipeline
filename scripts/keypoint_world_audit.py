"""Disentangle missing routes and selection failures on exactly the same episodes."""

import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from keypoint_candidate_sweep import choose, old_runs, read, references, replay, write
from keypoint_wait import exit_if_paused


def score_one(row, index, positions, surface, goal):
    if not row["nodes"]:
        if row["status"] != "NO_ATTACHMENT" or row["success"]:
            raise ValueError("Invalid disconnected start")
        return "unattached"
    r = row["ranking"]
    if len(r["options"]) != 5 or choose(r["scores"], r["complete"], 5) != r["chosen"]:
        raise ValueError("Incorrect decision trace")
    hits = []
    for i, option in enumerate(r["options"]):
        run = replay(
            index,
            positions[row["nodes"][0]],
            [positions[k] for k in option],
            r["complete"][i],
        )
        if i == r["chosen"] and (
            row["nodes"] != run["nodes"] or row["status"] != run["status"]
        ):
            raise ValueError("Inconsistent execution")
        hits.append(
            run["status"] == "STOP"
            and surface.distance(index.graph.xyz[positions[run["nodes"][-1]]], goal)
            < 3.0
        )
    if hits[r["chosen"]] != row["success"]:
        raise ValueError("Unexpected stop result")
    return "success" if row["success"] else ("misrank" if any(hits) else "no_hit")


def groups(e):
    text = e["text"].lower()
    meters = sum(math.dist(a, b) for a, b in zip(e["locations"], e["locations"][1:]))
    yield "all"
    yield "scene/" + e["scene"]
    yield "route_ge_15m" if meters >= 15 else "route_lt_15m"
    turns = re.findall(r"\b(?:left|right)\b", text)
    yield "left_right/" + str(min(len(turns), 2))
    if re.search(
        r"\b(?:beside|behind|next to|in front of|between|across from)\b", text
    ):
        yield "relative_object_words"


def audit(cfg, folder, control, output, split):
    from keypoint_paths import PointIndex

    from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface

    rows = old_runs(folder, split)
    reference = read(control)["episodes"] if control else {}
    counts, details = defaultdict(Counter), {}
    for scene, episodes in references(cfg, split).items():
        exit_if_paused(output.parent)
        graph = GeometryGraph.load(cfg, scene)
        positions = {k: i for i, k in enumerate(graph.ids)}
        index = PointIndex(graph)
        surface = Surface(cfg, episodes[0]["asset"])
        for e in episodes:
            row = rows.pop(e["id"])
            if row["scene"] != scene:
                raise ValueError("Scene mismatch")
            result = score_one(
                row,
                index,
                positions,
                surface,
                e["goal"],
            )
            details[e["id"]] = result
            for group in groups(e):
                bucket = counts[group]
                bucket.update(("n", result))
                bucket["available"] += int(result in ("success", "misrank"))
                if control:
                    prev = reference[e["id"]]
                    bucket[f"{prev}->{result}"] += 1
                    bucket["won"] += int(prev != "success" and result == "success")
                    bucket["lost"] += int(prev == "success" and result != "success")
    if rows or (control and reference.keys() != details.keys()):
        raise ValueError("Incomplete paired evaluation")
    print(output, dict(counts["all"]), flush=True)
    write(output, {"counts": counts, "episodes": details})


if __name__ == "__main__":
    cfg, folder, control, output, split = sys.argv[1:]
    audit(
        read(Path(cfg)),
        Path(folder),
        Path(control) if control != "-" else None,
        Path(output),
        split,
    )

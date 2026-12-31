"""Disentangle missing routes and selection failures on exactly the same episodes."""

import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from keypoint_candidate_sweep import choose, old_runs, read, references, replay, write
from keypoint_wait import exit_if_paused


def recorded_reference(folder, output, split):
    """Check the selected run's existing scores without loading obsolete map IDs."""
    joint = folder.parent
    summary = read(joint / "summary.json")
    tag = summary["tag"]
    if (read(joint.parent / "verify.exit") != 0
            or read(joint / "selection.json")["best"] != tag):
        raise ValueError("Reference run was not verified")
    path = (joint / tag / "analysis.json" if split == "r2r"
            else folder / f"analysis-{split}.json")
    report = read(path)
    labels = report["episodes"]
    rows = old_runs(folder, split)
    if rows.keys() != labels.keys():
        raise ValueError("Reference episode mismatch")
    outcomes = ("success", "no_hit", "misrank", "unattached")
    for eid, row in rows.items():
        label = labels[eid]
        if (label not in outcomes
                or (label == "success") != row["success"]
                or (row["success"] and row["status"] != "STOP")
                or (label == "unattached") != (row["status"] == "NO_ATTACHMENT")):
            raise ValueError(f"Reference outcome mismatch for {split}/{eid}")
    counts = Counter(labels.values())
    counts.update(n=len(rows), available=counts["success"] + counts["misrank"])
    saved = report["counts"]["all"]
    expected = summary["rxr" if split == "rxr-en" else split]["counts"]["success"]
    if (counts["success"] != expected
            or any(saved.get(k, 0) != counts[k] for k in (*outcomes, "n", "available"))):
        raise ValueError("Reference totals disagree with the selected run")
    # Prior transitions compare against an earlier model and do not belong here.
    report["counts"] = {name: {k: n for k, n in group.items()
                              if k not in ("won", "lost") and "->" not in k}
                        for name, group in report["counts"].items()}
    report["recorded_reference"] = str(path)
    write(output, report)
    return report["counts"]["all"]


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

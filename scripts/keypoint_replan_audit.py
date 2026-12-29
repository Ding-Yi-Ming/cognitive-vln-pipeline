"""Replay the new winner and the unmodified first set with the official stop distances."""

import gzip
import json
import math
import sys
from collections import Counter
from pathlib import Path

from keypoint_candidate_sweep import choose, old_runs, read, references, replay, write
from keypoint_wait import exit_if_paused


def replay_group(record, start, index, positions, distance):
    if (
        len(record["options"]) != 5
        or not math.isfinite(record["risk"])
        or record["chosen"] != choose(record["scores"], record["complete"], 5)
    ):
        raise ValueError("Inconsistent five-route decision")
    hits, stops = [], set()
    chosen = None
    for j, (points, valid) in enumerate(zip(record["options"], record["complete"])):
        run = replay(index, positions[start], [positions[p] for p in points], valid)
        if j == record["chosen"]:
            chosen = run
        if run["status"] == "STOP":
            stops.add(run["nodes"][-1])
        hits.append(run["status"] == "STOP" and distance(run["nodes"][-1]) < 3.0)
    return chosen, hits, stops


def compare(row, index, positions, distance):
    if not row["nodes"]:
        if row["success"] or row["status"] != "NO_ATTACHMENT":
            raise ValueError("Bad unattached outcome")
        return Counter(n=1, unattached=1)
    final = row["ranking"]
    first, retry = final["first"], final["retry"]
    start = row["nodes"][0]
    plan, hits, seen = replay_group(first, start, index, positions, distance)
    original = hits[first["chosen"]]
    coverage = hits[choose(first["mass"], first["complete"], 5)]
    miss = not any(hits)
    triggered = first["risk"] > 0 or not seen
    if triggered != (retry is not None):
        raise ValueError("Replanning inconsistent with group prediction")
    active = first
    success = original
    additional = switched = False
    if triggered:
        new_plan, new_hits, ends = replay_group(
            retry, start, index, positions, distance
        )
        if ends & seen:
            raise ValueError("Regeneration repeated a completed endpoint")
        additional = any(new_hits)
        switched = bool(ends) and (not seen or retry["risk"] < first["risk"])
        if switched:
            active = retry
            plan = new_plan
            success = new_hits[retry["chosen"]]
    if (
        switched != final["replaced"]
        or any(final[k] != v for k, v in active.items())
        or row["nodes"] != plan["nodes"]
        or row["status"] != plan["status"]
        or success != row["success"]
    ):
        raise ValueError("Logged execution differs from the pre-departure decision")
    return Counter(
        n=1,
        first_available=int(not miss),
        first_success=int(original),
        mass_success=int(coverage),
        first_miss=int(miss),
        requested=int(triggered),
        true_reject=int(triggered and miss),
        false_reject=int(triggered and not miss),
        missed_reject=int(miss and not triggered),
        switched=int(switched),
        new_coverage=int(miss and additional),
        available=int(not miss or additional),
        success=int(success),
        saved=int(success and not original),
        lost=int(original and not success),
        rescued_all_wrong=int(miss and success),
    )


def measure(folder, split, cfg, out, tag):
    from keypoint_paths import PointIndex

    from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface

    counts = Counter()
    rows = old_runs(folder, split)
    with gzip.open(out / f"review-{tag}.jsonl.gz", "wt") as f:
        for scene, episodes in references(cfg, split).items():
            exit_if_paused(out)
            graph = GeometryGraph.load(cfg, scene)
            positions = {k: i for i, k in enumerate(graph.ids)}
            index = PointIndex(graph)
            surface = Surface(cfg, episodes[0]["asset"])
            for e in episodes:
                row = rows.pop(e["id"])
                if row["scene"] != scene:
                    raise ValueError("Mismatched evaluation building")

                def distance(
                    u, goal=e["goal"], g=graph, pos=positions, surface=surface
                ):
                    return surface.distance(g.xyz[pos[u]], goal)

                stats = compare(row, index, positions, distance)
                counts.update(stats)
                f.write(json.dumps(dict(scene=scene, episode=e["id"], **stats)) + "\n")
    if (
        rows
        or counts["first_success"] + counts["saved"] - counts["lost"]
        != counts["success"]
        or counts["first_available"] + counts["new_coverage"] != counts["available"]
        or counts["first_miss"] + counts["first_available"] + counts["unattached"]
        != counts["n"]
    ):
        raise ValueError("Incomplete replay")
    print(tag, dict(counts), flush=True)
    return counts


def main(out, cfg):
    if cfg["navigation"]["success_m"] != 3 or cfg["policy"]["edge_budget"] != 117:
        raise ValueError("Unexpected evaluation setup")
    results = {}
    arm = out / "joint"
    for line in (arm / "epochs.jsonl").read_text().splitlines():
        epoch = json.loads(line)
        tag = epoch["tag"]
        results[tag] = measure(arm / tag, "r2r", cfg, out, tag)
        if results[tag]["success"] != epoch["r2r"]["counts"]["success"]:
            raise ValueError("Recorded navigation success differs from replay")
    for split in ("val_seen", "rxr-en"):
        results[split] = measure(arm / "best-eval", split, cfg, out, split)
    write(out / "review.json", results)


if __name__ == "__main__":
    main(Path(sys.argv[1]), read(Path(sys.argv[2])))

"""Compare two ways of picking from the same five routes, after formal selection."""

from collections import Counter
from pathlib import Path
import sys

from keypoint_candidate_sweep import choose, old_runs, read, references, replay, write
from keypoint_wait import exit_if_paused


def compare_one(row, index, positions, distance):
    if not row["nodes"]:
        if row["success"] or row["status"] != "NO_ATTACHMENT":
            raise ValueError("Unexpected unattached result")
        return Counter(n=1, unattached=1)
    record = row["ranking"]
    options, complete = record["options"], record["complete"]
    if len(options) != 5 or len(complete) != 5:
        raise ValueError("Expected the full five-route set")
    learned = choose(record["scores"], complete, 5)
    coverage = choose(record["coverage_scores"], complete, 5)
    if learned != record["chosen"]:
        raise ValueError("Incorrect logged winner")
    hits = []
    for i, (points, full) in enumerate(zip(options, complete)):
        run = replay(index, positions[row["nodes"][0]], [positions[u] for u in points], full)
        if i == learned and (run["nodes"] != row["nodes"] or run["status"] != row["status"]):
            raise ValueError("Different physical rollout")
        hits.append(run["status"] == "STOP" and distance(run["nodes"][-1]) < 3.)
    if hits[learned] != row["success"]:
        raise ValueError("Disagreement with formal success")
    return Counter(n=1, learned=int(hits[learned]), coverage=int(hits[coverage]),
                   anchor=int(hits[0]), available=int(any(hits)), different=int(learned != coverage),
                   learned_won=int(hits[learned] and not hits[coverage]),
                   learned_lost=int(hits[coverage] and not hits[learned]))


def measure(folder, split, cfg, out):
    from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface
    from keypoint_paths import PointIndex

    rows = old_runs(folder, split)
    counts = Counter()
    for scene, episodes in references(cfg, split).items():
        exit_if_paused(out)
        graph = GeometryGraph.load(cfg, scene)
        positions = {k: i for i, k in enumerate(graph.ids)}
        index = PointIndex(graph)
        surface = Surface(cfg, episodes[0]["asset"])
        for e in episodes:
            row = rows.pop(e["id"])
            if row["scene"] != scene:
                raise ValueError("Mismatched scene")
            counts.update(compare_one(row, index, positions,
                                      lambda u: surface.distance(graph.xyz[positions[u]], e["goal"])))
    if rows or counts["learned"] - counts["coverage"] != counts["learned_won"] - counts["learned_lost"]:
        raise ValueError("Incomplete paired comparison")
    print(folder.name, split, dict(counts), flush=True)
    return counts


def main(out, cfg):
    if cfg["navigation"]["success_m"] != 3 or cfg["policy"]["edge_budget"] != 117:
        raise ValueError("Unexpected evaluation setup")
    arm = out / "joint"
    results = {}
    for i in range(1, read(out / "config.json")["planned_epochs"] + 1):
        tag = f"joint-{i:02d}"
        results[tag] = measure(arm / tag, "r2r", cfg, out)
    for split in ("val_seen", "rxr-en"):
        results[split] = measure(arm / "best-eval", split, cfg, out)
    write(out / "coverage.json", results)


if __name__ == "__main__":
    main(Path(sys.argv[1]), read(Path(sys.argv[2])))

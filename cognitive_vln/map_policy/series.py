"""Compare already audited full rollouts without changing evaluation or checkpoint choice."""

import argparse
import math
from pathlib import Path

from .config import read, write

EPISODES = 1839


def decision(counts):
    if not counts or any(type(n) is not int or not 0 <= n <= EPISODES for n in counts):
        raise ValueError("Expected ordered success counts including baseline")
    # Compare integers before rounding percentages. A regression contributes its signed delta.
    if 5 * counts[-1] >= 4 * EPISODES:
        return "target_reached"
    if len(counts) >= 3 and 10 * (counts[-1] - counts[-3]) < EPISODES:
        return "pause_low_gain"
    return "continue"


def compare(directories):
    runs, counts = [], []
    reference = None
    for root in directories:
        if counts and decision(counts) != "continue":
            raise ValueError("Series continued after termination")
        revision = (root / "revision.txt").read_text().strip()
        if not revision or any(x["revision"] == revision for x in runs):
            raise ValueError("Missing or duplicate revision")
        report = read(root / "report.json")
        selected = report["checkpoints"]["best_rollout"]
        outcome = selected["rollout"]
        subset = read(root / "validation-subset.json")
        entries = read(root / "data/val_unseen-episodes.json")
        episodes = {eid: (r["scene"], r["start"]) for eid, r in entries.items()}
        if len(episodes) != EPISODES or sum(map(len, subset.values())) != 106:
            raise ValueError("Incomplete evaluation split")
        if reference is None:
            reference = (episodes, subset)
        if (episodes, subset) != reference:
            raise ValueError("Different starts, episodes or selection subset")
        k = outcome["counts"]["success"]
        if (
            outcome["episodes"] != EPISODES
            or outcome["split"] != "val_unseen"
            or outcome["max_moves"] != 117
            or not math.isclose(outcome["success"], k / EPISODES)
        ):
            raise ValueError("Invalid rollout result")
        counts.append(k)
        runs.append(
            {
                "run": root.name,
                "revision": revision,
                "epoch": selected["epoch"],
                "successes": k,
                "rate": k / EPISODES,
                "spl": outcome["spl"],
                "ndtw": outcome["ndtw"],
                "change_pp": 100 * (k - counts[-2]) / EPISODES
                if len(counts) > 1
                else None,
                "two_changes_pp": 100 * (k - counts[-3]) / EPISODES
                if len(counts) > 2
                else None,
            }
        )
    return {
        "primary": "best_rollout",
        "episodes": EPISODES,
        "runs": runs,
        "best": max(runs, key=lambda r: (r["successes"], r["spl"], r["ndtw"]))["run"],
        "decision": decision(counts),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.runs)
    write(args.out, result)
    print(result)

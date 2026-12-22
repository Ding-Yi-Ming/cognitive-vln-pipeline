"""Compare already audited full rollouts without changing evaluation or checkpoint choice."""

import argparse
import math
from pathlib import Path

from .config import read, write

EPISODES = 1839
MIN_ROUNDS = 5


def validation_rank(result):
    """Only the complete unseen split is eligible for selection and early stopping."""
    if not result or result["split"] != "val_unseen" or result["episodes"] != EPISODES:
        raise ValueError("Expected full val_unseen rollout")
    k = result["counts"]["success"]
    if (
        type(k) is not int
        or not 0 <= k <= EPISODES
        or not math.isclose(result["success"], k / EPISODES)
        or not all(0 <= result[key] <= 1 for key in ("spl", "ndtw"))
    ):
        raise ValueError("Invalid rollout result")
    return k, result["spl"], result["ndtw"]


def decision(counts):
    if not counts or any(type(n) is not int or not 0 <= n <= EPISODES for n in counts):
        raise ValueError("Expected ordered success counts including baseline")
    rounds = len(counts) - 1  # R0 is the baseline.
    if rounds < MIN_ROUNDS:
        return "continue"
    # Retain a model that met the target during the five required rounds.
    if 5 * max(counts[1:]) >= 4 * EPISODES:
        return "target_reached"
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
        entries = read(root / "data/val_unseen-episodes.json")
        episodes = {eid: (r["scene"], r["start"]) for eid, r in entries.items()}
        if len(episodes) != EPISODES:
            raise ValueError("Incomplete evaluation split")
        if reference is None:
            reference = episodes
        if episodes != reference:
            raise ValueError("Different starts or episodes")
        k, _, _ = validation_rank(outcome)
        if outcome["max_moves"] != 117:
            raise ValueError("Different rollout budget")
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
        "completed_rounds": len(counts) - 1,
        "minimum_rounds": MIN_ROUNDS,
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

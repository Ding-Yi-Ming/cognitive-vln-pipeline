"""Post-hoc comparison of independent rollouts with the same reference route."""

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path


def compare_phrasing(root):
    data = root / "data"
    entries = json.loads((data / "val_unseen-episodes.json").read_text())
    jobs = json.loads((data / "jobs.json").read_text())
    predictions = json.loads((root / "goal_audit/predictions.json").read_text())
    with gzip.open(
        root / "rollouts/val_unseen/best_rollout/trajectories.jsonl.gz", "rt"
    ) as stream:
        runs = {r["episode"]: r for r in map(json.loads, stream)}
    if runs.keys() != entries.keys() or len(runs) != 1839:
        raise ValueError("Expected complete Val Unseen trajectories")
    routes = defaultdict(list)
    for scene, tasks in jobs.items():
        for row in tasks.get("val_unseen", []):
            eid = row["id"]
            if entries[eid]["length_m"] is not None:
                routes[scene, row["trajectory"]].append(row)
    stats = defaultdict(Counter)
    for (scene, _), rows in routes.items():
        poses = {
            (
                entries[r["id"]]["start"],
                tuple(r["rotation"]),
                tuple(entries[r["id"]]["node_ids"]),
            )
            for r in rows
        }
        if len(rows) != 3 or len(poses) != 1:
            raise ValueError("Mismatched routes or initial poses")
        count = sum(runs[r["id"]]["metrics"]["success"] for r in rows)
        for i, j in combinations([r["id"] for r in rows], 2):
            a, b = runs[i], runs[j]
            ca, cb = a["metrics"]["success"], b["metrics"]["success"]
            top_a, top_b = [predictions[scene]["rows"][k]["raw"][0] for k in [i, j]]
            actions = [[v["selected"] for v in r["decisions"]] for r in (a, b)]
            first = next((t for t, (x, y) in enumerate(zip(*actions)) if x != y), None)
            if first is None and actions[0] != actions[1]:
                raise ValueError("Inconsistent terminal decisions")
            same = first is None
            stop = (
                not same
                and first > 0
                and None in (actions[0][first], actions[1][first])
            )
            bands = [
                "全部",
                "全成功" if count == 3 else "全失败" if count == 0 else "部分成功",
                "一成一败" if ca != cb else "两条成功" if ca else "两条失败",
            ]
            if ca != cb:
                failed = b if ca else a
                bands.append(
                    "一成一败且失败者未进入"
                    if failed["metrics"]["never_entered"]
                    else "一成一败且失败者进入过"
                )
            for band in bands:
                s = stats[band]
                s["n"] += 1
                s["different"] += int(top_a != top_b)
                s["different_move"] += int(actions[0][0] != actions[1][0])
                s["both"] += int(actions[0][0] != actions[1][0] and top_a != top_b)
                s["fork"] += int(not same and not stop and first > 0)
                s["stop"] += int(stop)
                s["same"] += int(same)
                s["mismatch"] += int(ca != cb)
    with (root / "同路线不同指令.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "同起点同参考路线的指令对",
                "对数",
                "起步终点首选不同",
                "起步终点与首个动作都不同",
                "首个动作不同",
                "首次分歧在后续移动",
                "首次分歧在后续停止",
                "全部动作相同",
                "成败不同",
            ]
        )
        for band, s in stats.items():
            n = s["n"]
            if s["different_move"] + s["fork"] + s["stop"] + s["same"] != n:
                raise ValueError("Pair classification incomplete")
            writer.writerow(
                [
                    band,
                    n,
                    *[
                        f"{s[key] / n:.2%}"
                        for key in [
                            "different",
                            "both",
                            "different_move",
                            "fork",
                            "stop",
                            "same",
                            "mismatch",
                        ]
                    ],
                ]
            )
            print(band, dict(s))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    compare_phrasing(parser.parse_args().root)

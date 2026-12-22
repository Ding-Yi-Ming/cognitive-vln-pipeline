"""Separate missed STOP decisions from passing through a goal between decisions."""

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from cognitive_vln.map_policy.config import read
from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface


def opportunities(folder, entries):
    cfg = read(folder / "data/config.json")
    radius = cfg["navigation"]["success_m"]
    jobs = read(folder / "data/jobs.json")
    tasks = {
        e["id"]: (scene, e)
        for scene, group in jobs.items()
        for e in group.get("val_unseen", [])
    }
    if (
        tasks.keys() != entries.keys()
        or len(entries) != 1839
        or entries != read(folder / "data/val_unseen-episodes.json")
    ):
        raise ValueError("Expected the same complete Val Unseen roster")
    last = None
    rows = {}
    with gzip.open(
        folder / "rollouts/val_unseen/best_rollout/trajectories.jsonl.gz", "rt"
    ) as stream:
        for run in map(json.loads, stream):
            key = run["episode"]
            scene, episode = tasks.pop(key)
            if scene != run["scene"] or entries[key]["scene"] != scene:
                raise ValueError("Wrong scene for episode")
            if scene != last:
                graph = GeometryGraph.load(cfg, scene)
                surface = Surface(cfg, episode["asset"])
                xyz = {node: graph.xyz[i] for i, node in enumerate(graph.ids)}
                last = scene
            decisions = run["decisions"]
            inside = [
                j
                for j, choice in enumerate(decisions)
                if surface.distance(xyz[choice["node"]], episode["goal"]) < radius
            ]
            peak = max((decisions[j]["stop_probability"] for j in inside), default=0)
            metrics = run["metrics"]
            if inside and not metrics["entered"]:
                raise ValueError("Decision point inconsistent with scored trace")
            if metrics["success"]:
                if (
                    not inside
                    or inside[-1] != len(decisions) - 1
                    or run["status"] != "STOP"
                ):
                    raise ValueError("Success must finish with a valid STOP")
                case = "成功"
            elif metrics["unattached"]:
                case = "未接入"
            elif metrics["never_entered"]:
                case = "从未进入"
            else:
                case = "有机会未停对" if inside else "仅途经"
            length = entries[key]["length_m"]
            rows[key] = case, len(inside), peak, length, run["length_m"]
    if tasks:
        raise ValueError("Missing trajectories")
    return rows


def summarize(name, rows):
    groups = defaultdict(list)
    for row in rows.values():
        length = row[3]
        if length is None:
            band = "未对齐"
        elif length < 8:
            band = "短于8米"
        elif length < 12:
            band = "8至12米（不含12）"
        else:
            band = "至少12米"
        groups["全部"].append(row)
        groups[band].append(row)
    for band, group in groups.items():
        counts = Counter(r[0] for r in group)
        missed = [r for r in group if r[0] == "有机会未停对"]
        yield [
            name,
            band,
            len(group),
            *(
                counts[k]
                for k in ("成功", "有机会未停对", "仅途经", "从未进入", "未接入")
            ),
            sum(r[1] >= 2 for r in missed),
            sum(r[2] < 0.05 for r in missed),
            sum(r[4] > r[3] + 3 for r in missed if r[3] is not None),
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    entries = read(args.current / "data/val_unseen-episodes.json")
    before, after = (
        opportunities(folder, entries) for folder in (args.baseline, args.current)
    )
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "停止机会诊断.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "模型",
                "分组",
                "指令数",
                "成功",
                "范围内曾有决策点但未成功",
                "仅途经范围且无决策点",
                "从未进入",
                "未接入",
                "范围内有至少两次决策机会仍未成功",
                "有机会但范围内最高STOP概率低于5%",
                "有机会但未成功且多走超过3米（仅对齐）",
            ]
        )
        for folder, rows in ((args.baseline, before), (args.current, after)):
            writer.writerows(summarize(folder.name.rsplit("_", 1)[-1].upper(), rows))
    transitions = Counter((before[i][0], after[i][0]) for i in entries)
    with (args.out / "停止变化.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["上一版", "本版", "指令数"])
        for (a, b), n in sorted(transitions.items()):
            writer.writerow([a, b, n])
    print(transitions)


if __name__ == "__main__":
    main()

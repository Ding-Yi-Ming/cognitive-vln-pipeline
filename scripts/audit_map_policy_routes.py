"""Offline four-stage route coverage and paired movement analysis for aligned tasks."""

import argparse
import csv
import gzip
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

from cognitive_vln.map_policy.config import read
from cognitive_vln.map_policy.geometry_graph import GeometryGraph
from cognitive_vln.map_policy.memory_adapter import MemoryAdapter
from cognitive_vln.map_policy.targets import ReferenceRoute, route_targets


def trajectories(folder):
    file = folder / "rollouts/val_unseen/best_rollout/trajectories.jsonl.gz"
    results = {}
    with gzip.open(file, "rt") as stream:
        for run in map(json.loads, stream):
            eid = run["episode"]
            if eid in results:
                raise ValueError("Duplicate trajectory")
            actions = run["decisions"]
            moves = [x["selected"] for x in actions if x["decision"] == "GO_TO"]
            results[eid] = (moves, run["metrics"], run["length_m"], run["status"])
    return results


def compare(baseline, current, predictions, destination):
    prev = trajectories(baseline)
    runs = trajectories(current)
    cfg = read(current / "data/config.json")
    entries = read(current / "data/val_unseen-episodes.json")
    if (
        len(entries) != 1839
        or prev.keys() != runs.keys()
        or runs.keys() != entries.keys()
    ):
        raise ValueError("Expected all paired episodes")
    if entries != read(baseline / "data/val_unseen-episodes.json"):
        raise ValueError("Different reference routes")
    groups = defaultdict(list)
    seen = set()
    for scene, predicted in read(predictions).items():
        graph = GeometryGraph.load(cfg, scene)
        memory = MemoryAdapter(cfg, scene).tensors("cpu")
        if memory.centers.tolist() != predicted["centers"] or memory.ids != graph.ids:
            raise ValueError("Map index mismatch")
        with (current / "data" / f"val_unseen-{scene}.pkl").open("rb") as stream:
            traces = pickle.load(stream)
        for key, _, trace in traces:
            if trace["invalid"]:
                continue
            if key in seen or entries[key]["scene"] != scene:
                raise ValueError("Episode mismatch")
            seen.add(key)
            row = trace["samples"][0]
            start = row["start"]
            nodes = trace["nodes"]
            targets, _ = route_targets(nodes, ReferenceRoute(graph, nodes).offsets)
            valid = memory.travel[start].isfinite()
            close = valid & (
                memory.travel[targets[-1]].float() < cfg["navigation"]["success_m"]
            )
            positions = memory.xyz[memory.paths[start]]
            error = (positions - memory.xyz[targets]).norm(dim=-1).mean(-1)
            hits = close & (error < 1.5)
            ranks = predicted["rows"][key]
            previous, old, _, _ = prev[key]
            moves, metrics, distance, status = runs[key]
            early = (
                status == "STOP"
                and len(moves) < len(previous)
                and moves == previous[: len(moves)]
            )
            positive = {row["candidate_ids"][j] for j in row["label"]["positive"]}
            length = entries[key]["length_m"]
            stats = [
                bool(moves and moves[0] in positive),
                length - distance > 3,
                early,
                bool(close.any()),
                bool(hits.any()),
                *(
                    bool(hits[ranks[name][:k]].any())
                    for name, k in [
                        ("raw", 1),
                        ("spread", 5),
                        ("routes", 1),
                        ("separated_routes", 5),
                    ]
                ),
            ]
            groups["全部"].append(stats)
            groups[
                "短路线" if length < 8 else "中路线" if length < 12 else "长路线"
            ].append(stats)
            groups[
                "成功"
                if metrics["success"]
                else "从未进入"
                if metrics["never_entered"]
                else "进入后失败"
            ].append(stats)
            if metrics["never_entered"]:
                if old["never_entered"]:
                    groups["两版均未进入"].append(stats)
                if old["success"]:
                    groups["上一版成功到本版未进入"].append(stats)
                if length >= 12:
                    groups["长路线未进入"].append(stats)
    if seen != {k for k, v in entries.items() if v["length_m"] is not None}:
        raise ValueError("Missing aligned episodes")
    with destination.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "对齐指令",
                "数量",
                "首步命中",
                "比示范少走超过3米",
                "与上一版移动前缀相同且提前停下",
                "有候选终点图距不足3米",
                "有候选同时满足终点图距不足3米和四阶段平均空间误差不足1.5米",
                "起步首选同时满足两项",
                "分散前5同时满足两项",
                "路线评分首选同时满足两项",
                "路线评分分散前5同时满足两项",
            ]
        )
        for name, stats in groups.items():
            print(name, len(stats), np.sum(stats, axis=0), flush=True)
            writer.writerow(
                [name, len(stats), *(f"{v:.2%}" for v in np.mean(stats, axis=0))]
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("current", type=Path)
    args = parser.parse_args()
    compare(
        args.baseline,
        args.current,
        args.current / "goal_audit/predictions.json",
        args.current / "路线候选诊断.csv",
    )

"""Post-hoc lexical coverage of physical landmarks. Never imported by the model."""

import argparse
import csv
import gzip
import json
import math
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path


def phrase(text):
    return " " + " ".join(re.findall(r"[a-z0-9]+", text.lower())) + " "


def coverage(objects, job):
    text = phrase(job["text"])
    hits = set()
    near = set()
    for name, points in objects.items():
        if name in text:
            hits.update(points)
            near.update(i for i, p in points.items() if math.dist(p, job["goal"]) < 3)
    if not near:
        return "仅命中远处物体" if hits else "整图无物体词命中"
    return (
        "近处命中且全图仅一个物体匹配"
        if len(hits) == 1
        else "近处命中且全图多个物体匹配"
    )


def audit(root):
    data = root / "data"
    map_root = Path(json.loads((data / "config.json").read_text())["data"]["map_root"])
    jobs = json.loads((data / "jobs.json").read_text())
    entries = json.loads((data / "val_unseen-episodes.json").read_text())
    with gzip.open(
        root / "rollouts/val_unseen/best_rollout/trajectories.jsonl.gz", "rt"
    ) as stream:
        metrics = {r["episode"]: r["metrics"] for r in map(json.loads, stream)}
    assert len(metrics) == 1839 and entries.keys() == metrics.keys()
    buckets = defaultdict(list)
    routes = defaultdict(list)
    for scene, splits in jobs.items():
        if not splits.get("val_unseen"):
            continue
        path = map_root / "reference_only/val_unseen" / scene / "map.json"
        objects = defaultdict(dict)
        source = json.loads(path.read_text())
        for i, obj in (
            source["semantic"]["entities"] | source["context_landmarks"]
        ).items():
            for raw in [obj["name"], obj["category"], *obj["aliases"]]:
                name = phrase(raw)
                if len(name.strip()) >= 3:
                    objects[name][i] = obj["position"]
        for row in splits["val_unseen"]:
            i = row["id"]
            band = coverage(objects, row)
            near = band.startswith("近处")
            buckets["全量"].append(i)
            buckets[band].append(i)
            buckets["目标3米内有命中" if near else "目标3米内无命中"].append(i)
            if entries[i]["length_m"] is not None:
                routes[scene, row["trajectory"]].append((i, near))
    assert len(set(buckets["全量"])) == len(buckets["全量"]) == 1839
    for group in routes.values():
        assert len(group) == 3
        for (i, a), (j, b) in combinations(group, 2):
            if a != b:
                buckets["同路线一条命中一条未命中（命中侧，按对计）"].append(
                    i if a else j
                )
                buckets["同路线一条命中一条未命中（未命中侧，按对计）"].append(
                    j if a else i
                )
    with (root / "地标词覆盖.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            [
                "物体名称、类别或别名整词匹配（目标三维直线距离）",
                "样本数",
                "成功数",
                "成功率",
                "进入率",
                "未进入数",
            ]
        )
        for label, ids in buckets.items():
            hits = sum(metrics[k]["success"] for k in ids)
            entered = sum(metrics[k]["entered"] for k in ids)
            never = sum(metrics[k]["never_entered"] for k in ids)
            writer.writerow(
                [
                    label,
                    len(ids),
                    hits,
                    f"{hits / len(ids):.2%}",
                    f"{entered / len(ids):.2%}",
                    never,
                ]
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    audit(parser.parse_args().root)

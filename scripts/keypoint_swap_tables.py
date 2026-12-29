"""Produce paired module-swap tables, with fixed denominators and within-building counts."""

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

SPLITS = {
    "T": "R2R 训练抽样",
    "P": "R2R 同路原句",
    "W": "R2R 同路新表述",
    "S": "R2R 同楼新路线",
    "R": "R2R 未见楼",
    "Y": "英语 RxR 训练抽样",
    "X": "英语 RxR 未见楼",
}
BLOCKS = {
    "map": "静态地图编码器",
    "text": "NeoBERT",
    "projection": "语言投影",
    "reader": "读图交互与空间投影",
    "goal": "目标查询和条件投影",
    "count": "点数及空计划",
    "decode": "扩散去噪",
    "critic": "评分器",
}


def paired(folder, split):
    with (
        gzip.open(folder / f"{split}.jsonl.gz", "rt") as f,
        gzip.open(folder / f"{split}-cases.jsonl.gz", "rt") as g,
    ):
        for a, b in zip_longest(map(json.loads, f), map(json.loads, g)):
            if not a or not b or a["id"] != b["id"] or a["scene"] != b["scene"]:
                raise ValueError("Inference and replay IDs differ")
            yield a["variants"], b


def tables(folder, epochs, splits):
    with (
        (folder / "swaps.csv").open("w", newline="", encoding="utf-8-sig") as f,
        (folder / "cases.csv").open("w", newline="", encoding="utf-8-sig") as g,
    ):
        out = csv.writer(f)
        cases = csv.writer(g)
        out.writerow(
            [
                "数据",
                "底座轮次",
                "换入轮次",
                "换入模块",
                "总数",
                "未接入",
                "成功数",
                "成功率",
                "相对底座净增",
                "救回",
                "丢失",
                "有可成功候选",
                "有但未选对",
                "初始目标命中",
                "只按目标覆盖排序命中",
                "净增楼数",
                "净减楼数",
            ]
        )
        cases.writerow(
            [
                "数据",
                "楼",
                "指令ID",
                "路线ID",
                "底座轮次",
                "底座成功",
                "底座有可成功候选",
                "底座初始目标命中",
                *["换入另一轮" + s + "后的成功" for s in BLOCKS.values()],
            ]
        )
        for split in splits:
            stats = json.loads((folder / f"{split}-score.json").read_text())
            n = stats["early"]["n"] + stats["early"]["no_start"]
            effects = defaultdict(Counter)
            risk = defaultdict(Counter)
            count = 0
            for variants, row in paired(folder, split):
                labels = row["labels"]
                count += 1
                for side, epoch in zip(("early", "late"), epochs):
                    ref = labels[side]
                    cases.writerow(
                        [
                            SPLITS[split],
                            row["scene"],
                            row["id"],
                            row["route"],
                            epoch,
                            ref["hit"],
                            ref["available"],
                            ref["goal"],
                            *[
                                labels.get(side + "_" + k, {}).get("hit", "")
                                for k in BLOCKS
                            ],
                        ]
                    )
                for k, v in labels.items():
                    baseline = k.split("_")[0]
                    effects[k][row["scene"]] += v["hit"] - labels[baseline]["hit"]
                # The logged maximum is the selected score only when every
                # candidate can finish. Compare all six models on the same rows.
                checks = (
                    "early",
                    "early_text",
                    "early_reader",
                    "late",
                    "late_text",
                    "late_reader",
                )
                if all(q[1] for k in checks for q in variants[k]["plans"]):
                    for k in checks:
                        confidence = variants[k]["confidence"][
                            int(k.startswith("late"))
                        ]
                        risk[k].update(
                            n=1,
                            hit=labels[k]["hit"],
                            high=int(confidence >= 0.9),
                            high_miss=int(confidence >= 0.9 and not labels[k]["hit"]),
                        )
            if count != stats["early"]["n"]:
                raise ValueError("Missing cases")
            for i, side in enumerate(("early", "late")):
                for key, title in [("", "原模型"), *BLOCKS.items()]:
                    k = side + "_" + key if key else side
                    if k not in stats:
                        continue
                    s = stats[k]
                    values = effects[k].values()
                    if sum(values) != s["won"] - s["lost"] or s["hit"] != stats[side][
                        "hit"
                    ] + sum(values):
                        raise ValueError("Inconsistent paired intervention")
                    out.writerow(
                        [
                            SPLITS[split],
                            epochs[i],
                            epochs[1 - i] if key else "",
                            title,
                            n,
                            s["no_start"],
                            s["hit"],
                            f"{100 * s['hit'] / n:.2f}%",
                            sum(values),
                            s["won"],
                            s["lost"],
                            s["available"],
                            s["available"] - s["hit"],
                            s["goal"],
                            s["mass"],
                            sum(d > 0 for d in values),
                            sum(d < 0 for d in values),
                        ]
                    )
            print(split, count, dict(risk), flush=True)
            (folder / f"{split}-paired.json").write_text(
                json.dumps({"high_scores": risk, "changes": effects}, indent=2)
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--epochs", type=int, nargs=2, required=True)
    p.add_argument("--splits", default="".join(SPLITS))
    args = p.parse_args()
    tables(args.folder, args.epochs, args.splits)

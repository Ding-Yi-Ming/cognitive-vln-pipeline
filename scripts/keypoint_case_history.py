"""Compare one representative per diffusion policy and report separate matched interventions.

Run from the repository root using Python 3.10+.
Read evaluation records only. Never write validation examples to training inputs.
"""

import argparse
import csv
import gzip
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

RUNS = Path("runs")
RESEARCH = RUNS / "v3_research"
SIZES = {"R": 1839, "X": 3669}


def read(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as stream:
        return json.load(stream)


def run(key):
    return RUNS / ("map_point_policy_joint_iteration_" + key)


def raw_episodes(split):
    path = (
        Path("data/r2r/R2R_VLNCE_v1-3/val_unseen/val_unseen.json.gz")
        if split == "R"
        else RUNS
        / "vln_paper_data/simplevln/official/eval/data/vln_data/eval_data/rxr/"
        "val_unseen/val_unseen_guide_en.json.gz"
    )
    eps = read(path)["episodes"]
    index = {str(e["episode_id"]): e for e in eps}
    if len(index) != len(eps) or len(index) != SIZES[split]:
        raise ValueError("Unexpected validation roster")
    return index


def unique(rows, key):
    out = {}
    for row in rows:
        name = key(row)
        if name in out:
            raise ValueError(f"Duplicate record for {name}")
        out[name] = row
    return out


# Only distinct completed training arms. Group 23 retained I09 even after
# its two GRPO updates. Counting its follow-up probe would overweight that run.
PRIMARY = (
    "23.I09",
    "26.11",
    "27-language",
    "27-small",
    "27-large",
    "28-supervised",
    "28-success_grpo",
    "32",
)
NAMES = {
    "23.I09": "23 示范监督",
    "26.11": "26 扩数据单路线",
    "27-language": "27 微调语言末两层",
    "27-small": "27 小评分器",
    "27-large": "27 大评分器",
    "28-supervised": "28 继续监督",
    "28-success_grpo": "28 成功奖励 GRPO",
    "32": "32 联合训练",
    "35": "35 全量训练",
    "36": "36 整组判断与重生成",
}
ARMS = {
    "27-language": ("27_lang", "language"),
    "27-small": ("27_rank", "small"),
    "27-large": ("27_rank", "large"),
    "28-supervised": ("28_policy", "supervised"),
    "28-success_grpo": ("28_policy", "success_grpo"),
    "32": ("32_joint", "joint"),
    "35": ("35_full", "joint"),
    "36": ("36_replan", "joint"),
}


def observed(folder, split):
    scores = read(folder / "metrics.json") if split == "X" else None
    files = (
        sorted(folder.glob("*.jsonl.gz"))
        if split == "X"
        else [folder / "trajectories.jsonl.gz"]
    )
    for path in files:
        for r in rows(path):
            i = str(r["episode"])
            m = r["metrics"] if scores is None else scores[i]
            if bool(m["success"]) != (
                r["status"] == "STOP" and m["ne"] is not None and m["ne"] < 3
            ):
                raise ValueError("Stopped outcome differs from original log")
            yield (
                i,
                r["scene"],
                {
                    **m,
                    "status": r["status"],
                    "nodes": r["nodes"],
                    "plan": r.get("departure_plan"),
                    "ranking": r.get("ranking"),
                },
            )


def selected_runs():
    """Choose the runs once for both splits, even if a new run finishes during analysis."""
    if read(run("26_volume") / "best.json")["tag"] != "joint-11":
        raise ValueError("Group 26 initialization changed")
    selected = {"23.I09": "I09"}
    folders = {"26.11": run("26_control")}
    for key, (name, arm) in ARMS.items():
        parent = run(name)
        if key in ("35", "36"):
            markers = ["runner.exit", "verify.exit"] + (
                ["review.exit"] if key == "36" else []
            )
            if not all(
                (parent / m).is_file() and read(parent / m) == 0 for m in markers
            ):
                continue
        folders[key] = parent / arm
    for key, root in folders.items():
        tag = read(root / "best.json")["tag"]
        if key == "32" and tag != "joint-01":
            raise ValueError("Rebuild the group 32 candidate replay for the new winner")
        checkpoint = read(root / "best-eval/checkpoint.json")
        if checkpoint["tag"] != tag or checkpoint["selection"] != "R2R val_unseen":
            raise ValueError(
                f"{key} was not replayed from the selected validation checkpoint"
            )
        if key == "26.11" and tag != "joint-11":
            raise ValueError("Wrong group 26 replay")
        if key != "26.11" and tag != read(root / "summary.json")["tag"]:
            raise ValueError(f"{key} did not finish the selected replay")
        selected[key] = tag
    if tuple(selected)[: len(PRIMARY)] != PRIMARY:
        raise ValueError("Incomplete training arm selection")
    return selected, folders


def read_results(split, eps, selected, folders):
    lens = read(RESEARCH / "coverage24" / f"traces-{split}.json")["I09"]
    scenes = {i: Path(v["scene_id"]).stem for i, v in eps.items()}
    if lens.keys() != eps.keys() or any(
        v["scene"] != scenes[i] for i, v in lens.items()
    ):
        raise ValueError("Inconsistent group 23 roster")
    raw = {
        "23.I09": {
            i: {
                "success": r["hit"],
                "ne": r["ne"],
                "entered": r["entry"],
                "unattached": r["noattach"],
            }
            for i, r in lens.items()
        }
    }
    for name, root in folders.items():
        path = root / "best-eval" / ("r2r" if split == "R" else "rxr-en")
        data = {}
        for i, scene, metrics in observed(path, split):
            if i in data or scenes[i] != scene:
                raise ValueError(f"Repeated or mismatched episode in {name}")
            data[i] = metrics
        result = read(path / ("rollout.json" if split == "R" else "result.json"))
        expected = (result if split == "R" else result["all"])["counts"]["success"]
        if (
            data.keys() != eps.keys()
            or sum(row["success"] for row in data.values()) != expected
        ):
            raise ValueError("Incomplete or inconsistent validation result " + name)
        raw[name] = data
    history = {
        name: {i: int(r["success"]) for i, r in raw[name].items()} for name in selected
    }
    if sum(history["23.I09"].values()) != {"R": 1105, "X": 1694}[split]:
        raise ValueError("Incorrect group 23 best trace")
    return history, raw, lens


def score_controls(split, eps, h, raw):
    suffix = "r2r" if split == "R" else "rxr-en"
    opts = unique(
        rows(RESEARCH / "adapt27" / f"score-ground-{suffix}.jsonl.gz"),
        lambda v: v["eid"],
    )
    if set(opts) != {i for i in eps if not raw["26.11"][i]["unattached"]}:
        raise ValueError("Missing candidate outcomes")
    counts = {}
    for i, record in opts.items():
        options = record["options"]
        if (
            record["text"] != eps[i]["instruction"]["instruction_text"]
            or record["scene"] != Path(eps[i]["scene_id"]).stem
            or len(options) != 5
        ):
            raise ValueError("Wrong candidates or instruction")
        hits = [int(x["hit"] and x["complete"]) for x in options]
        for name in ("26.11", "27-small", "27-large"):
            result = raw[name][i]
            index = 0
            if name != "26.11":
                group = result["ranking"]
                if group["options"] != [x["points"] for x in options] or group[
                    "complete"
                ] != [x["complete"] for x in options]:
                    raise ValueError("The two critics did not see the same routes")
                index = group["chosen"]
            if hits[index] != h[name][i] or options[index]["nodes"] != result["nodes"]:
                raise ValueError("Mismatched executed plan " + name)
        counts[i] = {
            "candidate_hits": sum(hits),
            "candidate_passed": any(x["entered"] for x in options),
        }
    return counts


def classify(bits):
    if not any(bits):
        return "全部失败"
    if all(bits):
        return "全部成功"
    return "有成有败"


def rows(path):
    with gzip.open(path, "rt") as f:
        yield from map(json.loads, f)


def grouping(eps):
    groups = defaultdict(list)
    for i, r in eps.items():
        key = json.dumps(
            [
                r[k]
                for k in (
                    "scene_id",
                    "trajectory_id",
                    "start_position",
                    "start_rotation",
                    "reference_path",
                    "goals",
                )
            ],
            sort_keys=True,
        )
        groups[key].append(i)
    if any(
        len(g) != 3
        or len({eps[i]["instruction"]["instruction_text"].strip().lower() for i in g})
        != 3
        for g in groups.values()
    ):
        raise ValueError(
            "Check three independent instructions for each reference route"
        )
    return {i: g for g in groups.values() for i in g}


def controls(split, h):
    pairs = [
        ("23 到 26 整体方案", "23.I09", "26.11"),
        ("26 到 27 微调语言末两层", "26.11", "27-language"),
        ("26 单路线到 27 小评分器", "26.11", "27-small"),
        ("26 单路线到 27 大评分器", "26.11", "27-large"),
        ("27 相同五条路线，小评分器到大评分器", "27-small", "27-large"),
        ("26 到 28 继续监督", "26.11", "28-supervised"),
        ("28 继续监督到成功奖励 GRPO", "28-supervised", "28-success_grpo"),
        ("26 到 32 整体方案", "26.11", "32"),
        ("27 大评分器到 32 联合训练", "27-large", "32"),
    ]
    if "35" in h:
        pairs.append(("32 到 35 全量训练", "32", "35"))
    if "36" in h and "35" in h:
        pairs.append(("35 到 36 整组判断与重生成", "35", "36"))
    return pairs


def row_stats(i, e, history, raw, lens, group, counts, split):
    keys = list(history)
    bits = [history[k][i] for k in keys]
    any_hit = sum(bits)
    siblings = group[i]
    text = e["instruction"]["instruction_text"]

    def match(pattern):
        return int(bool(re.search(r"\b(" + pattern + r")\b", text, re.IGNORECASE)))

    words = re.findall(r"[a-z]+(?:['-][a-z]+)*", text, re.IGNORECASE)
    dists = [
        raw[k][i]["ne"]
        for k in keys
        if raw[k][i]["ne"] is not None and math.isfinite(raw[k][i]["ne"])
    ]
    attach = {bool(raw[k][i]["unattached"]) for k in keys}
    if len(attach) != 1:
        raise ValueError("Attachment status changed")
    row = {
        "id": i,
        "scene": Path(e["scene_id"]).stem,
        "route": str(e["trajectory_id"]),
        "text": text.strip(),
        "status": classify(bits),
        "hits": any_hit,
        "pattern": "".join(map(str, bits)),
        "attached": int(not next(iter(attach))),
        "length": lens[i]["gt"],
        "words": len(words),
        "stairs": match(
            "stairs?|staircases?|stairways?|steps?|upstairs|downstairs|flights?|stairwells?"
        ),
        "ordinal": match("first|second|third|fourth|fifth|last|1st|2nd|3rd|4th|5th"),
        "turns": len(re.findall(r"\b(?:left|right)\b", text, re.IGNORECASE)),
        "floor_change": int(
            abs(e["goals"][0]["position"][1] - e["start_position"][1]) >= 1.5
        ),
        "siblings": " ".join(sorted((v for v in siblings if v != i), key=int)),
        "same_task_max": max(
            [sum(history[k][j] for k in keys) for j in siblings if j != i] or [-1]
        ),
        "entered": sum(int(raw[k][i]["entered"]) for k in keys),
        **counts.get(i, {"candidate_hits": None, "candidate_passed": None}),
        "near": sum(d < 4 and d >= 3 for d in dists),
        "best_ne": min(dists) if dists else None,
        "worst_ne": max(dists) if dists else None,
        "core": classify(bits[1:]),
        "only_success": keys[bits.index(1)] if any_hit == 1 else "",
        "only_failure": keys[bits.index(0)] if any_hit == len(keys) - 1 else "",
    }
    return row


def aggregate(table, history, split, pairs):
    def sumup(ids):
        rows = [table[i] for i in ids]
        active = [r for r in rows if r["attached"]]
        if not active:
            return {"n": len(rows), "active": 0}
        out = {"n": len(rows), "active": len(active)}
        for name in (
            "length",
            "words",
            "stairs",
            "turns",
            "floor_change",
            "ordinal",
            "entered",
        ):
            out[name] = round(statistics.mean(r[name] for r in active), 4)
        tests = {
            "long": lambda r: r["length"] >= 12,
            "turns2": lambda r: r["turns"] >= 2,
            "near4": lambda r: r["near"] > 0,
            "never_entered": lambda r: r["entered"] == 0,
            "sibling_once": lambda r: r["same_task_max"] >= 1,
            "sibling_all": lambda r: r["same_task_max"] == len(history),
            "no_successful_choices": lambda r: r["candidate_hits"] == 0,
            "all_five": lambda r: r["candidate_hits"] == 5,
            "span6": lambda r: (
                r["worst_ne"] is not None and r["worst_ne"] - r["best_ne"] >= 6
            ),
            "all_within4": lambda r: r["worst_ne"] is not None and r["worst_ne"] < 4,
        }
        if "joint_any" in active[0]:
            tests.update(
                no_joint_choice=lambda r: not r["joint_any"],
                no_choice_either=lambda r: (
                    not r["joint_any"] and not r["candidate_hits"]
                ),
            )
        out.update({name: sum(t(r) for r in active) for name, t in tests.items()})
        return out

    out = {
        "results": {k: sum(v.values()) for k, v in history.items()},
        "classes": {},
        "bins": {},
        "paired": [],
        "histogram": dict(sorted(Counter(r["hits"] for r in table.values()).items())),
    }
    for field in ("status", "core"):
        out["classes"][field] = {
            val: sumup([i for i, r in table.items() if r[field] == val])
            for val in ("全部失败", "有成有败", "全部成功")
        }
    for name, test in (
        ("长度小于12", lambda r: r["length"] < 12),
        ("长度至少12", lambda r: r["length"] >= 12),
        ("有楼梯词", lambda r: r["stairs"]),
        ("无楼梯词", lambda r: not r["stairs"]),
        ("有序数词", lambda r: r["ordinal"]),
        ("无序数词", lambda r: not r["ordinal"]),
        ("左右至少2次", lambda r: r["turns"] >= 2),
        ("左右少于2次", lambda r: r["turns"] < 2),
    ):
        out["bins"][name] = dict(
            Counter(r["status"] for r in table.values() if r["attached"] and test(r))
        )
    out["scene"] = {
        s: dict(
            Counter(
                r["status"] for r in table.values() if r["scene"] == s and r["attached"]
            )
        )
        for s in sorted({r["scene"] for r in table.values()})
    }
    for title, a, b in pairs:
        plus = [i for i in table if history[b][i] and not history[a][i]]
        minus = [i for i in table if history[a][i] and not history[b][i]]
        gains = Counter(table[i]["scene"] for i in plus)
        loss = Counter(table[i]["scene"] for i in minus)
        delta = {s: gains[s] - loss[s] for s in out["scene"]}
        out["paired"].append(
            {
                "title": title,
                "before": a,
                "after": b,
                "before_n": sum(history[a].values()),
                "after_n": sum(history[b].values()),
                "won": len(plus),
                "lost": len(minus),
                "net": len(plus) - len(minus),
                "long_won": sum(table[i]["length"] >= 12 for i in plus),
                "long_lost": sum(table[i]["length"] >= 12 for i in minus),
                "cross_scene": delta,
                "won_ids": sorted(plus, key=int),
                "lost_ids": sorted(minus, key=int),
            }
        )
    return out


def spreadsheet(v):
    if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + v
    return v


def turnover_reason(row, votes):
    if not row["attached"]:
        return "起点未接入"
    if row["status"] == "全部成功":
        return "所有方案均成功"
    if row["status"] == "全部失败":
        if row["candidate_hits"] or row["joint_any"] or row.get("full_hits"):
            return "五候选里有正确终点却未选中"
        if row["entered"]:
            return "执行曾进入目标范围但未停对"
        if row["candidate_passed"] or row["joint_entered"] or row.get("full_entered"):
            return "仅未选路线经过目标"
        return "所有已回放路线都没进入目标范围"
    if row["core"] == "全部成功":
        return "只有23组失败"
    if row["core"] == "全部失败":
        return "只有23组成功"
    anchor = votes["26.11"]
    selection = any(votes[key] != anchor for key in ("27-small", "27-large"))
    generation = any(
        votes[key] != anchor
        for key in ("27-language", "28-supervised", "28-success_grpo")
    )
    if selection and generation:
        return "选路与单路线训练均翻转"
    if selection:
        return "选路翻转，单路线训练一致"
    if generation:
        return "单路线训练翻转，选路一致"
    return "仅联合训练侧出现翻转"


def trajectory_change(first, second):
    """Compare actual directed walks. A shared prefix is stricter than passing near a goal."""
    a, b = first["nodes"], second["nodes"]
    if not a or not b or a[0] != b[0] or first["success"] == second["success"]:
        raise ValueError("Expected opposite outcomes at the same start")
    won, lost = (a, b) if first["success"] else (b, a)
    if won == lost:
        return "相同路径终止状态改变"
    if won == lost[: len(won)]:
        return "失败路线走过成功停点后继续"
    if lost == won[: len(lost)]:
        return "失败路线沿相同路径提前结束"
    if a[1] != b[1]:
        return "第一条边就不同"
    return "先同路再分岔"


def summarize_replays(table, history, folder, split):
    """Check the five candidates against each selected single-pass policy."""
    for key in ("32", "35"):
        if key not in history:
            continue
        data = unique(rows(folder / f"{key}-{split}.jsonl.gz"), lambda r: r["id"])
        if data.keys() != table.keys():
            raise ValueError(f"Incomplete diffusion replay roster for {key}")
        for i, item in data.items():
            r = table[i]
            options = item["options"]
            if item["scene"] != r["scene"] or len(options) != (
                5 if r["attached"] else 0
            ):
                raise ValueError(f"Inconsistent replay roster for {key}/{i}")
            if r["attached"] and options[item["chosen"]]["success"] != history[key][i]:
                raise ValueError(f"Replay disagrees with winner for {key}/{i}")
            prefix = "joint" if key == "32" else "full"
            r[prefix + "_hits"] = sum(o["success"] for o in options)
            r[prefix + "_entered"] = int(any(o["entered"] for o in options))
    for i, r in table.items():
        r["joint_any"] = int(r["joint_hits"] > 0)
        r["evidence"] = turnover_reason(r, {k: h[i] for k, h in history.items()})
    return dict(Counter(r["evidence"] for r in table.values()))


def compare_walks(raw, pairs):
    for rec in pairs:
        first, second = rec["before"], rec["after"]
        if "23.I09" in (first, second):
            # Group 23 has per-instruction metrics but no ordered node traces.
            continue
        changes = {}
        for eid in rec["won_ids"] + rec["lost_ids"]:
            changes[eid] = trajectory_change(raw[first][eid], raw[second][eid])
        rec["walks"] = dict(Counter(changes.values()))
        rec["walks_by_id"] = changes
        rec["failed_after_entry"] = sum(
            (raw[first][i] if i in rec["won_ids"] else raw[second][i])["entered"]
            for i in changes
        )
        rec["failed_within_four"] = sum(
            3 <= m["ne"] < 4
            for i in changes
            for m in (raw[first][i], raw[second][i])
            if not m["success"] and m["ne"] is not None
        )


def export(folder, split, eps, h, raw, lens, selected, counts, replays):
    groups = grouping(eps)
    table = {
        i: row_stats(i, eps[i], h, raw, lens, groups, counts, split)
        for i in sorted(eps, key=int)
    }
    evidence = summarize_replays(table, h, replays, split)
    pairs = controls(split, h)
    summary = aggregate(table, h, split, pairs)
    summary["selected"] = selected
    summary["evidence"] = evidence
    compare_walks(raw, summary["paired"])
    names = {
        "id": "指令ID",
        "scene": "建筑",
        "route": "路线ID",
        "status": "各组最佳权重表现",
        "hits": "成功方案数",
        "text": "原始英文指令",
        "pattern": "各组最佳成败顺序",
        "core": "26及其后续方案",
        "attached": "起点已接入",
        "length": "参考长度米",
        "words": "英文词数",
        "stairs": "含楼梯词",
        "turns": "左右提及数",
        "ordinal": "含序数词",
        "floor_change": "起终点高差至少1.5米",
        "siblings": "同路其他指令ID",
        "same_task_max": "其他说法最多成功方案数",
        "entered": "进过目标范围的方案数",
        "near": "失败且距离3至4米的方案数",
        "best_ne": "最小终点误差米",
        "worst_ne": "最大终点误差米",
        "candidate_hits": "27同五条中成功条数",
        "candidate_passed": "27任一候选曾进入",
        "joint_hits": "32组五条中成功条数",
        "joint_entered": "32任一候选曾进入",
        "evidence": "跨方案变化或失败位置",
        "only_success": "唯一成功方案",
        "only_failure": "唯一失败方案",
    }
    if "35" in h:
        names.update(full_hits="35组五条中成功条数", full_entered="35任一候选曾进入")
    keys = list(h)
    tag = "R2R" if split == "R" else "RxR-en"
    with (folder / (tag + "-cases.csv")).open(
        "w", encoding="utf-8-sig", newline=""
    ) as fp:
        writer = csv.writer(fp)
        writer.writerow(
            [
                *names.values(),
                *(NAMES[k] for k in keys),
                *(title + " 改前→改后" for title, _, _ in pairs),
            ]
        )
        for i, r in table.items():
            writer.writerow(
                [
                    *(spreadsheet(r[k]) for k in names),
                    *(h[k][i] for k in keys),
                    *(f"{h[a][i]}→{h[b][i]}" for _, a, b in pairs),
                ]
            )
    (folder / (tag + "-summary.json")).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    with (folder / (tag + "-pairs.csv")).open(
        "w", encoding="utf-8-sig", newline=""
    ) as fp:
        writer = csv.writer(fp)
        writer.writerow(
            [
                "实验对照",
                "改前成功",
                "改后成功",
                "救回",
                "丢失",
                "净增",
                "长途救回",
                "长途丢失",
                "救回指令ID",
                "丢失指令ID",
            ]
        )
        for p in summary["paired"]:
            writer.writerow(
                [
                    p["title"],
                    sum(h[p["before"]].values()),
                    sum(h[p["after"]].values()),
                    p["won"],
                    p["lost"],
                    p["net"],
                    p["long_won"],
                    p["long_lost"],
                    " ".join(p["won_ids"]),
                    " ".join(p["lost_ids"]),
                ]
            )
    print(tag, selected, summary["histogram"], flush=True)
    for i, r in table.items():
        r["ne"] = [
            round(raw[k][i]["ne"], 2)
            if raw[k][i]["ne"] is not None and math.isfinite(raw[k][i]["ne"])
            else None
            for k in keys
        ]
    return {
        "keys": [NAMES[k] for k in keys],
        "tags": list(selected.values()),
        "cases": list(table.values()),
        "pairs": summary["paired"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--replays", type=Path, default=RESEARCH / "case35/diffusion")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    view = {}
    selected, folders = selected_runs()
    for s in "RX":
        eps = raw_episodes(s)
        h, raw, lens = read_results(s, eps, selected, folders)
        counts = score_controls(s, eps, h, raw)
        view[s] = export(args.out, s, eps, h, raw, lens, selected, counts, args.replays)
    write_view(args.out, view)


def write_view(folder, view):
    payload = json.dumps(
        view, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    (folder / "display.json").write_text(payload)
    template = Path(__file__).with_suffix(".html").read_text()
    (folder / "versions.html").write_text(
        template.replace("__DATA__", payload.replace("<", r"\u003c"))
    )


if __name__ == "__main__":
    main()

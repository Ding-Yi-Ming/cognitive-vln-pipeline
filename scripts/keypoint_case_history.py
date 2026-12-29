"""Compare one representative per policy and report separate matched interventions.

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
ARCHIVE = Path("reports/navigation")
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


def csv_rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def unique(rows, key):
    out = {}
    for row in rows:
        name = key(row)
        if name in out:
            raise ValueError(f"Duplicate record for {name}")
        out[name] = row
    return out


def older():
    a = csv_rows(ARCHIVE / "baselines/LargeGRU-episodes-comparison.csv")
    b = csv_rows(ARCHIVE / "diagnostics/pretraining/预训练轨迹逐条对照.csv")
    c = csv_rows(ARCHIVE / "diagnostics/historical/07-1839条指令及结果.csv")
    history = {
        key: {r["指令编号"]: (r["建筑"], int(r[col + " 成功"])) for r in a}
        for key, col in (("256.E9", "256维第9轮"), ("512.E2", "512维第2轮"))
    }
    for label in ("R5", "R6"):
        history[label] = {
            r["指令ID"]: (r["建筑"], int(r[label + "结果"] == "success")) for r in b
        }
    if history["512.E2"] != {r["指令编号"]: (r["建筑"], int(r["导航成功"])) for r in c}:
        raise ValueError("Disagreement in archived 512 E2 results")
    return history


# One result per distinct route policy, never a vote per epoch. The two
# branches of group 23 diverged after the common supervised initialization.
PRIMARY = (
    "23.I09",
    "23.G11",
    "26.11",
    "27-language",
    "27-small",
    "27-large",
    "28-supervised",
    "28-success_grpo",
    "32",
)
PREVIOUS = ("256.E9", "512.E2", "R5", "R6")
NAMES = {
    "23.I09": "23 示范监督",
    "23.G11": "23 全路线 GRPO",
    "26.11": "26 扩数据单路线",
    "27-language": "27 微调语言末两层",
    "27-small": "27 小评分器",
    "27-large": "27 大评分器",
    "28-supervised": "28 继续监督",
    "28-success_grpo": "28 成功奖励 GRPO",
    "32": "32 联合训练",
    "256.E9": "旧 256 维",
    "512.E2": "旧 512 维",
    "R5": "旧 R5",
    "R6": "旧 R6",
}
ARMS = {
    "27-language": ("27_lang", "language"),
    "27-large": ("27_rank", "large"),
    "27-small": ("27_rank", "small"),
    "28-supervised": ("28_policy", "supervised"),
    "28-success_grpo": ("28_policy", "success_grpo"),
    "32": ("32_joint", "joint"),
}
PILOTS = {
    "33-expanded": ("33_transfer", "expanded"),
    "33-recovery": ("33_transfer", "recovery"),
    "33-combined": ("33_transfer", "combined"),
    "34-reader": ("34_reader", "joint"),
    "35-full": ("35_full", "joint"),
}


def classify(bits):
    if not any(bits):
        return "全部失败"
    if all(bits):
        return "全部成功"
    return "有成有败"


def rows(path):
    with gzip.open(path, "rt") as f:
        yield from map(json.loads, f)


def observed(folder, split):
    # Use the reproduced best evaluation only once even if the training directory
    # contains its original per-epoch trajectories too.
    if split == "R":
        for r in rows(folder / "trajectories.jsonl.gz"):
            m = r["metrics"]
            if bool(m["success"]) != (r["status"] == "STOP" and m["ne"] < 3):
                raise ValueError("Stopped outcome differs from original log")
            yield str(r["episode"]), r["scene"], m
    else:
        metrics = read(folder / "metrics.json")
        for f in sorted(folder.glob("*.jsonl.gz")):
            for r in rows(f):
                i = str(r["episode"])
                yield i, r["scene"], metrics[i]


def read_results(split, eps):
    ref = read(RESEARCH / "coverage24" / f"traces-{split}.json")
    lens = ref["I09"]
    history, raw, selected = {}, {}, {}
    scenes = {i: Path(v["scene_id"]).stem for i, v in eps.items()}

    def put(label, pairs):
        if (
            label in history
            or pairs.keys() != eps.keys()
            or any(
                scene != scenes[i] or ok not in (0, 1)
                for i, (scene, ok) in pairs.items()
            )
        ):
            raise ValueError("Incomplete or mismatched outcomes " + label)
        history[label] = {i: int(ok) for i, (_, ok) in pairs.items()}

    def add(label, path):
        data = {}
        attr = {}
        for i, scene, m in observed(path, split):
            if i in data:
                raise ValueError("Repeated validation episode")
            data[i] = (scene, m["success"])
            attr[i] = m
        put(label, data)
        if label in PRIMARY:
            raw[label] = attr
        evals = read(path / ("rollout.json" if split == "R" else "result.json"))
        if (
            sum(history[label].values())
            != (evals if split == "R" else evals["all"])["counts"]["success"]
        ):
            raise ValueError("Mismatch with saved count " + label)

    if split == "R":
        for label, table in older().items():
            if label in PREVIOUS:
                put(label, table)
    for label, table in ref.items():
        put("23." + label, {i: (r["scene"], r["hit"]) for i, r in table.items()})
        if "23." + label in PRIMARY:
            raw["23." + label] = {
                i: {"ne": r["ne"], "entered": r["entry"], "unattached": r["noattach"]}
                for i, r in table.items()
            }
    add(
        "26.11",
        run("26_volume") / "joint-11/r2r"
        if split == "R"
        else run("26_control") / "best-eval/rxr-en",
    )
    for k, (name, arm) in ARMS.items():
        root = run(name) / arm
        selected[k] = read(root / "summary.json")["tag"]
        add(k, root / "best-eval" / ("r2r" if split == "R" else "rxr-en"))
    if split == "R":
        add("27-base", run("27_lang") / "untrained")
        add("32-base", run("32_joint") / "untrained")
        for k, (name, arm) in {**ARMS, **PILOTS}.items():
            if k == "27-language":
                continue
            root = run(name) / arm
            if (root / "epochs.jsonl").is_file() and (
                root / "joint-01/r2r/rollout.json"
            ).is_file():
                if selected.get(k) == "joint-01":
                    history[k + "@1"] = history[k]
                else:
                    add(k + "@1", root / "joint-01/r2r")
    for k, name in (("35", "35_full"), ("36", "36_replan")):
        folder = run(name)
        if not (folder / "verify.exit").is_file() or read(folder / "verify.exit") != 0:
            continue
        root = folder / "joint"
        selected[k] = read(root / "summary.json")["tag"]
        add(k, root / "best-eval" / ("r2r" if split == "R" else "rxr-en"))
        if (
            k == "36"
            and (folder / "review.exit").is_file()
            and read(folder / "review.exit") == 0
        ):
            key = selected[k] if split == "R" else "rxr-en"
            outcomes = unique(
                rows(folder / f"review-{key}.jsonl.gz"), lambda v: v["episode"]
            )
            put(
                "36-first",
                {
                    i: (r["scene"], r.get("first_success", 0))
                    for i, r in outcomes.items()
                },
            )
            if any(r.get("success", 0) != history[k][i] for i, r in outcomes.items()):
                raise ValueError("Mismatch with replayed replanning decisions")
    if len({tuple(history[k][i] for i in eps) for k in PRIMARY}) != len(PRIMARY):
        raise ValueError("Duplicate outcome vectors, check for a repeated evaluation")
    return history, raw, lens, selected


def score_controls(split, eps, h, raw):
    # Outcomes recomputed using the exact five original options from group 27.
    suffix = "r2r" if split == "R" else "rxr-en"
    root = RESEARCH / "adapt27"
    opts = unique(rows(root / f"score-ground-{suffix}.jsonl.gz"), lambda v: v["eid"])
    extra = unique(rows(root / f"score-parts-{suffix}.jsonl.gz"), lambda v: v["eid"])
    if opts.keys() != extra.keys() or set(opts) != {
        i for i in eps if not raw["26.11"][i]["unattached"]
    }:
        raise ValueError("Missing candidate outcomes")
    for name in ("27-coverage", "27-success", "27-any"):
        h[name] = dict.fromkeys(eps, 0)
    counts = {}
    for i, r in opts.items():
        if (
            r["text"] != eps[i]["instruction"]["instruction_text"]
            or r["scene"] != extra[i]["scene"]
            or r["scene"] != Path(eps[i]["scene_id"]).stem
        ):
            raise ValueError("Wrong candidate to instruction pairing")
        g = r["options"]
        ok = [int(x["hit"] and x["complete"]) for x in g]
        if (
            len(ok) != 5
            or ok[0] != h["26.11"][i]
            or any(
                ok[extra[i][k]["chosen"]] != h["27-" + k][i] for k in ("small", "large")
            )
        ):
            raise ValueError("Mismatched five-route set")
        selected = {}
        for lab, s in [
            ("27-coverage", extra[i]["cov"]),
            ("27-success", extra[i]["large"]["hit"]),
        ]:
            index = max(range(5), key=lambda j: s[j] if g[j]["complete"] else -math.inf)
            h[lab][i] = ok[index]
            selected[lab] = index
        h["27-any"][i] = int(any(ok))
        a, b = selected["27-coverage"], extra[i]["large"]["chosen"]
        counts[i] = {
            "candidate_hits": sum(ok),
            "coverage_pick": a + 1,
            "learned_pick": b + 1,
            "coverage_ne": g[a]["ne"],
            "learned_ne": g[b]["ne"],
            "delta_m": g[b]["meters"] - g[a]["meters"],
        }
    return counts


def swap_controls(eps, h, raw, source, split):
    # The RxR replay saved the selected checkpoint as "first". A single
    # replay chose a different plan, but no options or binary labels changed.
    prefix, tag = ("", "1") if split == "R" else ("ordered_rxr_", "6")
    mismatch = read(source / f"{prefix}metrics{tag}.json")["mismatch"]
    if mismatch and not (split == "X" and mismatch == {"first_chosen": 1}):
        raise ValueError("Failed to reproduce the candidate sets or success bits")
    records = unique(rows(source / f"{prefix}percase{tag}.jsonl.gz"), lambda x: x["id"])
    if records.keys() != {i for i in eps if not raw["32"][i]["unattached"]}:
        raise ValueError("Incomplete swap cohort")
    table = {}
    for i, r in records.items():
        if r["scene"] != Path(eps[i]["scene_id"]).stem:
            raise ValueError("Wrong replay scene")
        labels = r["labels"]
        table[i] = (
            labels
            if split == "R"
            else {"start": labels["start"], "late": labels["first"]}
        )
    for i, e in table.items():
        if (
            h["32"][i] != e["late"]["hit"]
            or (split == "R" and h["32-base"][i] != e["start"]["hit"])
            or any(v["hit"] > v["avail"] for v in e.values())
        ):
            raise ValueError("Wrong joint evaluation reference")
    for k in next(iter(table.values())):
        for field in ("hit", "cov", "anchor", "avail"):
            h[k + "_" + field] = {
                i: table[i][k][field] if i in table else 0 for i in eps
            }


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
        ("23 等步数加入全路线 GRPO", "23.I10", "23.G10"),
        ("23 到 26 整体方案", "23.I09", "26.11"),
        ("26 单路线改为五条按目标概率选", "26.11", "27-coverage"),
        ("27 覆盖分改为小评分器", "27-coverage", "27-small"),
        ("27 覆盖分改为大评分器", "27-coverage", "27-large"),
        ("27 评分器加大，各取最佳", "27-small", "27-large"),
        ("27 大评分器去掉路线贴合分", "27-large", "27-success"),
        ("26 到 28 继续监督", "26.11", "28-supervised"),
        ("28 加入成功奖励 GRPO，各取最佳", "28-supervised", "28-success_grpo"),
        ("26 到 32 整体方案", "26.11", "32"),
    ]
    if split == "R":
        pairs.extend(
            [
                ("旧 256 到 512 整体方案", "256.E9", "512.E2"),
                ("旧 R5 到 R6 整体方案", "R5", "R6"),
                ("27 同输入只微调语言末两层", "27-base", "27-language"),
                ("27 等步数加大评分器", "27-small@1", "27-large@1"),
                ("28 等步数加入成功奖励 GRPO", "28-supervised@1", "28-success_grpo@1"),
                ("32 联合训练前后", "32-base", "32"),
            ]
        )
        for key, title in (
            ("33-expanded", "33 扩数据"),
            ("33-recovery", "33 全错纠正"),
            ("33-combined", "33 两项一起"),
            ("34-reader", "34 固定读图交互"),
            ("35-full", "35 地图和指令全量解冻"),
        ):
            if key + "@1" in h:
                pairs.append((title + "，同首轮", "32@1", key + "@1"))
        if "33-combined@1" in h:
            pairs.extend(
                [
                    (
                        "33 已扩数据再加全错纠正，同首轮",
                        "33-expanded@1",
                        "33-combined@1",
                    ),
                    ("33 已全错纠正再扩数据，同首轮", "33-recovery@1", "33-combined@1"),
                ]
            )
        if "late_hit" in h:
            pairs.extend(
                [
                    ("32 主路线改为五条按目标概率选", "late_anchor", "late_cov"),
                    ("32 同五条加学习评分", "late_cov", "late_hit"),
                ]
            )
            for lab, desc in (
                ("reader", "整个读图交互"),
                ("read_only", "指令读取地图"),
                ("ground_only", "指令更新节点"),
                ("space_only", "空间姿态和归一化"),
                ("tail", "语言末两层与归一化"),
                ("lang_adapter", "语言投影"),
                ("goal", "目标与路线共享投影"),
                ("count", "点数和空计划"),
                ("decode", "扩散去噪"),
            ):
                pairs.append(("32 换回" + desc, "late_hit", "restore_" + lab + "_hit"))
            pairs.append(
                ("32 换回读图并移除相对评分", "late_hit", "restore_reader_cov")
            )
    elif "late_hit" in h:
        pairs.extend(
            [
                ("32 联合训练前后，初始值为回放", "start_hit", "32"),
                ("32 主路线改为五条按目标概率选", "late_anchor", "late_cov"),
                ("32 同五条加学习评分", "late_cov", "32"),
            ]
        )
    if "35" in h:
        pairs.append(("32 到 35 全量解冻，各取最佳", "32", "35"))
    if "35" in h and "36" in h:
        pairs.append(("35 到 36 联合改动，继承最佳权重", "35", "36"))
    if "36-first" in h:
        pairs.append(("36 相同权重允许拒绝并重生成", "36-first", "36"))
    return pairs


def candidate_shift(old, new, available_before, available_after):
    if (old and not available_before) or (new and not available_after):
        raise ValueError("Success without a candidate")
    if old == new:
        return "成败不变"
    if not available_before:
        return "救回 · 新增可成功候选"
    if not available_after:
        return "丢失 · 变为五条全错"
    return ("救回" if new else "丢失") + " · 前后均有可成功候选"


def row_stats(i, e, history, raw, lens, group, counts, split):
    get = lambda names: [history[k][i] for k in names]
    bits = get(PRIMARY)
    any_hit = sum(bits)
    siblings = group[i]
    text = e["instruction"]["instruction_text"]

    def match(pattern):
        return int(bool(re.search(r"\b(" + pattern + r")\b", text, re.IGNORECASE)))

    words = re.findall(r"[a-z]+(?:['-][a-z]+)*", text, re.IGNORECASE)
    dists = [
        raw[k][i]["ne"]
        for k in PRIMARY
        if raw[k][i]["ne"] is not None and math.isfinite(raw[k][i]["ne"])
    ]
    attach = {bool(raw[k][i]["unattached"]) for k in PRIMARY}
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
        "length": round(lens[i]["gt"], 4),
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
            [sum(history[k][j] for k in PRIMARY) for j in siblings if j != i] or [-1]
        ),
        "entered": sum(int(raw[k][i]["entered"]) for k in PRIMARY),
        **counts.get(
            i,
            dict.fromkeys(
                [
                    "candidate_hits",
                    "coverage_pick",
                    "learned_pick",
                    "coverage_ne",
                    "learned_ne",
                    "delta_m",
                ]
            ),
        ),
        "near": sum(d < 4 and d >= 3 for d in dists),
        "best_ne": min(dists) if dists else None,
        "worst_ne": max(dists) if dists else None,
        "core": classify(get(PRIMARY[2:])),
        "all_status": classify(get((PREVIOUS if split == "R" else ()) + PRIMARY)),
        "only_success": PRIMARY[bits.index(1)] if any_hit == 1 else "",
        "only_failure": PRIMARY[bits.index(0)] if any_hit == len(PRIMARY) - 1 else "",
    }
    if "late_avail" in history:
        row["joint_any"] = history["late_avail"][i]
        row["initial_any"] = history["start_avail"][i]
        row["shift"] = candidate_shift(
            history["start_hit"][i],
            history["late_hit"][i],
            row["initial_any"],
            row["joint_any"],
        )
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
            "sibling_all": lambda r: r["same_task_max"] == len(PRIMARY),
            "no_successful_choices": lambda r: r["candidate_hits"] == 0,
            "all_five": lambda r: r["candidate_hits"] == 5,
            "span6": lambda r: (
                r["worst_ne"] is not None and r["worst_ne"] - r["best_ne"] >= 6
            ),
            "all_within4": lambda r: r["worst_ne"] is not None and r["worst_ne"] < 4,
        }
        if "late_avail" in history:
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
    for field in ("status", "core", "all_status"):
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


def export(folder, split, eps, h, raw, lens, selected, counts):
    groups = grouping(eps)
    table = {
        i: row_stats(i, eps[i], h, raw, lens, groups, counts, split)
        for i in sorted(eps, key=int)
    }
    pairs = controls(split, h)
    summary = aggregate(table, h, split, pairs)
    summary["selected"] = selected
    names = {
        "id": "指令ID",
        "scene": "建筑",
        "route": "路线ID",
        "status": "九方案表现",
        "hits": "成功方案数",
        "text": "原始英文指令",
        "pattern": "九方案成败顺序",
        "core": "26及后续七方案",
        "all_status": "含早期四版" if split == "R" else "全方案",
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
        "coverage_pick": "27覆盖分选第几条",
        "learned_pick": "27大评分器选第几条",
        "coverage_ne": "27覆盖分终点误差米",
        "learned_ne": "27大评分器终点误差米",
        "delta_m": "27改用大评分器后路程变化米",
        "only_success": "唯一成功方案",
        "only_failure": "唯一失败方案",
    }
    if "late_avail" in h:
        names.update(
            initial_any="32训练前五条中有成功候选",
            joint_any="32五条中有成功候选",
            shift="32联合训练变化",
        )
        summary["candidate_shift"] = dict(
            Counter(r["shift"] for r in table.values() if r["attached"])
        )
    keys = list(PRIMARY) + (list(PREVIOUS) if split == "R" else [])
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
            for k in PRIMARY
        ]
    return {
        "keys": [NAMES[k] for k in PRIMARY],
        "cases": list(table.values()),
        "pairs": summary["paired"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--swaps", type=Path)
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    view = {}
    for s in "RX":
        eps = raw_episodes(s)
        h, raw, lens, selected = read_results(s, eps)
        counts = score_controls(s, eps, h, raw)
        if args.swaps:
            swap_controls(eps, h, raw, args.swaps, s)
        view[s] = export(args.out, s, eps, h, raw, lens, selected, counts)
    payload = json.dumps(
        view, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    (args.out / "display.json").write_text(payload)
    template = Path(__file__).with_suffix(".html").read_text()
    (args.out / "versions.html").write_text(
        template.replace("__DATA__", payload.replace("<", r"\u003c"))
    )


if __name__ == "__main__":
    main()

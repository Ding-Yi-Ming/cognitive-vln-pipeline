"""Audit persistent and repeated failures across the nine selected diffusion policies."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from statistics import median

import keypoint_case_history as history


def flips(pattern):
    return sum(a != b for a, b in zip(pattern, pattern[1:]))


def walk_stats(traces, distance):
    """Use only recorded walks. Count transitions in historical order, then all pairs."""
    ends = [t["nodes"][-1] for t in traces]
    if len({t["nodes"][0] for t in traces}) != 1:
        raise ValueError("Inconsistent starting node")
    out = Counter()
    for a, b in zip(traces, traces[1:]):
        if a["success"] == b["success"]:
            continue
        err = float((b if a["success"] else a)["ne"])
        out[history.trajectory_change(a, b)] += 1
        out["flips"] += 1
        out["border"] += 3 <= err < 4
        out["far"] += err >= 6
        out["passed"] += bool((b if a["success"] else a)["entered"])
    spans = []
    cross = []
    for i, j in combinations(range(len(traces)), 2):
        a, b = ends[i], ends[j]
        d = 0.0 if a == b else distance(a, b)
        if not math.isfinite(d):
            raise ValueError("Stops from the same start are disconnected")
        spans.append(d)
        if traces[i]["success"] != traces[j]["success"]:
            cross.append(d)
    return {
        "span": max(spans),
        "cross": median(cross) if cross else None,
        "ends": ends,
        "distinct": len(set(ends)),
        "mode": max(Counter(ends).values()),
        "transitions": out,
    }


def policy_rows(split, page):
    # Fixed nine-arm cohort. Do not append later experiments implicitly.
    keys = history.PRIMARY + ("35",)
    roots = {"26.11": history.run("26_control")}
    for key in keys[2:]:
        name, arm = history.ARMS[key]
        roots[key] = history.run(name) / arm
    if page["keys"] != [history.NAMES[k] for k in keys]:
        raise ValueError("Expected the nine-arm history through group 35")
    tags = [history.read(p / "best.json")["tag"] for p in roots.values()]
    if page["tags"] != ["I09", *tags]:
        raise ValueError("Selected checkpoint changed")
    eps = history.raw_episodes(split)
    h, raw, _ = history.read_results(split, eps, keys, roots)
    return eps, h, raw


def profiles(folder, split):
    from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface

    page = history.read(folder / "display.json")[split]
    eps, votes, raw = policy_rows(split, page)
    labels = history.unique(page["cases"], lambda r: r["id"])
    if labels.keys() != eps.keys():
        raise ValueError("Missing historical records")
    groups = history.grouping(eps)
    config = history.read(history.run("26_volume") / "data/config.json")
    by_scene = defaultdict(list)
    for i, e in eps.items():
        by_scene[e["scene_id"]].append(i)

    for asset, tasks in by_scene.items():
        scene = Path(asset).stem
        graph = GeometryGraph.load(config, scene)
        positions = dict(zip(graph.ids, graph.xyz))
        surface = Surface(config, asset)

        @lru_cache(maxsize=50000)
        def distance(a, b, pos=positions, mesh=surface):
            return mesh.distance(pos[a], pos[b])

        for i in tasks:
            r = labels[i]
            p = r["pattern"]
            if p != "".join(str(v[i]) for v in votes.values()) or r["scene"] != scene:
                raise ValueError("Mismatched outcomes")
            sibs = [labels[j] for j in groups[i] if i != j]
            r.update(
                flips=flips(p),
                multi=3 <= r["hits"] <= 6,
                single_varies=len({p[j] for j in (1, 2, 5, 6)}) > 1,
                rerank_varies=len({p[j] for j in (1, 3, 4)}) > 1,
                critics_differ=p[3] != p[4],
                joint_varies=p[7] != p[8],
                sibling_scores=[s["hits"] for s in sibs],
                sibling_patterns=[s["pattern"] for s in sibs],
                same_route_fails=not any(x["hits"] for x in [r, *sibs]),
                coverage=[r[k] for k in ("candidate_hits", "joint_hits", "full_hits")],
            )
            if r["access"] != "reachable":
                yield r
                continue
            traces = [raw[k][i] for k in list(raw)[1:]]
            goal = eps[i]["goals"][0]["position"]
            for t in traces:
                ne = surface.distance(positions[t["nodes"][-1]], goal)
                if not math.isclose(ne, t["ne"], abs_tol=0.001) or (
                    t["status"] == "STOP" and ne < 3
                ) != bool(t["success"]):
                    raise ValueError(
                        f"Failed to reproduce {split} {i} at recorded endpoint"
                    )
            r.update(walk_stats(traces, distance))
            if r["transitions"]["flips"] != flips(p[1:]):
                raise ValueError("Mismatch in walk transition counts")
            nes = [raw[k][i]["ne"] for k in raw]
            failures = [ne for ne, outcome in zip(nes, p) if outcome == "0"]
            r.update(
                median_failure=median(failures) if failures else None,
                min_failure=min(failures, default=None),
                far_failures=sum(x >= 6 for x in failures),
                near_failures=sum(3 <= x < 4 for x in failures),
                non_stop=sum(t["status"] != "STOP" for t in traces),
                failure_in_range=sum(x < 3 for x in failures),
                failed_after_entry=r["entered"] - r["hits"],
            )
            yield r


def regroup(row, outcomes):
    """Keep the anchor fixed. Each of 12 complete four-draw blocks is used once."""
    from keypoint_candidate_sweep import choose

    scores, valid = row["scores"], row["complete"]
    if len(scores) != 50 or len(outcomes) != 50 or len(valid) != 50:
        raise ValueError("Incomplete sampling record")
    bits = []
    covered = []
    for j in range(1, 49, 4):
        ids = [0, *range(j, j + 4)]
        choice = choose([scores[k] for k in ids], [valid[k] for k in ids], 5)
        if j == 1 and choice != row["chosen"]["5"]:
            raise ValueError("Changed first selection")
        covered.append(int(any(outcomes[k] for k in ids)))
        bits.append(outcomes[ids[choice]])
    return {
        "covered_sets": sum(covered),
        "picked_sets": sum(bits),
        "sampled_pattern": "".join(map(str, bits)),
        "sampled_coverage": "".join(map(str, covered)),
    }


def sample_probe(split):
    """Offline coverage audit only. Reuse stored draws without changing any active run."""
    from keypoint_candidate_sweep import replay
    from keypoint_paths import PointIndex

    from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface

    config = history.read(history.run("26_volume") / "data/config.json")
    bank = history.run("29_sweep")
    if (
        history.read(bank / "sweep.json")["tag"] != "joint-11"
        or config["policy"]["edge_budget"] != 117
    ):
        raise ValueError("Wrong generator or execution budget")
    name = "r2r" if split == "R" else "rxr-en"
    eps = history.raw_episodes(split)
    saved = history.unique(
        history.rows(bank / (name + ".jsonl.gz")), lambda r: r["episode"]
    )
    # This archived critic scored each route independently. Verify that the stored
    # first five reproduce the selected 27-large run before reusing these scores.
    folder = history.run("27_rank") / "large/best-eval" / name
    for i, _, item in history.observed(folder, split):
        if not item["nodes"]:
            continue
        rank = item["ranking"]
        if (
            saved[i]["scores"][:5] != rank["scores"]
            or saved[i]["chosen"]["5"] != rank["chosen"]
        ):
            raise ValueError("Archive differs from the fixed large critic")
    original = history.unique(
        history.rows(
            history.RESEARCH / "adapt27" / ("score-ground-" + name + ".jsonl.gz")
        ),
        lambda r: r["eid"],
    )
    if saved.keys() != eps.keys() or original.keys() != {
        k for k, v in saved.items() if v["start"] is not None
    }:
        raise ValueError("Sample bank and evaluation roster differ")
    by_scene = defaultdict(list)
    for i in original:
        by_scene[eps[i]["scene_id"]].append(i)
    for asset, ids in by_scene.items():
        scene = Path(asset).stem
        graph = GeometryGraph.load(config, scene)
        pos = {k: i for i, k in enumerate(graph.ids)}
        surface = Surface(config, asset)
        index = PointIndex(graph)
        for i in ids:
            row = saved[i]
            plans, valid = row["options"], row["complete"]
            old = original[i]["options"]
            if (
                row["scene"] != scene
                or original[i]["scene"] != scene
                or len(plans) != 50
                or len(valid) != 50
                or plans[:5] != [x["points"] for x in old]
                or valid[:5] != [x["complete"] for x in old]
            ):
                raise ValueError(f"First five candidates changed for {i}")
            outcomes, stops = [], set()
            cache = {}
            for j, (plan, ok) in enumerate(zip(plans, valid)):
                key = tuple(plan), ok
                if key not in cache:
                    walk = replay(index, pos[row["start"]], [pos[n] for n in plan], ok)
                    hit = (
                        walk["status"] == "STOP"
                        and surface.distance(
                            walk["path"][-1], eps[i]["goals"][0]["position"]
                        )
                        < 3
                    )
                    if ok:
                        stops.add(walk["nodes"][-1])
                    cache[key] = walk["nodes"], hit
                nodes, hit = cache[key]
                if j < 5 and (
                    nodes != old[j]["nodes"]
                    or hit != bool(old[j]["hit"] and old[j]["complete"])
                ):
                    raise ValueError(f"Execution changed for {i}/{j}")
                outcomes.append(int(hit))
            yield (
                i,
                dict(
                    draw_hits=[sum(outcomes[:n]) for n in (5, 10, 20, 50)],
                    unique_stops=len(stops),
                    **regroup(row, outcomes),
                ),
            )


def save_samples(folder):
    for split in "RX":
        data = dict(sample_probe(split))
        print(split, len(data), flush=True)
        (folder / (split + "-samples.json")).write_text(json.dumps(data))


def add_probes(rows, split, case_dir, folder):
    probes = history.unique(
        history.rows(case_dir / "swap" / (split + "-cases.jsonl.gz")), lambda x: x["id"]
    )
    samples = history.read(folder / "sets" / (split + "-samples.json"))
    if samples.keys() != probes.keys() or probes.keys() != {
        r["id"] for r in rows if r["attached"]
    }:
        raise ValueError("Unequal attached rosters")
    for r in rows:
        if not r["attached"]:
            continue
        i = r["id"]
        r.update(samples[i])
        q = probes[i]["labels"]
        base = q["early"]
        if (
            int(r["pattern"][-1]) != base["hit"]
            or r["full_hits"] != base["votes"]
            or r["sampled_pattern"][0] != r["pattern"][4]
            or r["draw_hits"][0] != r["candidate_hits"]
        ):
            raise ValueError("Historical first pass did not reproduce")
        # Exclude the five routes already used by arm 27 in the nine-way table.
        r.update(
            variable=len(set(r["sampled_pattern"][1:])) == 2,
            all_covered="0" not in r["sampled_coverage"][1:],
            goal35=base["goal"],
            swap_changes=[
                k[6:]
                for k, v in q.items()
                if k.startswith("early_") and v["hit"] != base["hit"]
            ],
        )


def summarize(group):
    values = Counter()
    changes = Counter()
    moves = Counter()
    for r in group:
        hits = r["draw_hits"]
        changes.update(r["swap_changes"])
        moves.update(r["transitions"])
        values.update(
            n=1,
            long=r["length"] >= 12,
            all_three_failed=r["same_route_fails"],
            sibling_won=r["same_task_max"] > 0,
            sibling_perfect=r["same_task_max"] == 9,
            balanced=r["multi"],
            compact=r["span"] < 3,
            spread=r["span"] >= 6,
            far_even_best=(r["min_failure"] or 0) >= 6,
            far_median=(r["median_failure"] or 0) >= 6,
            near_median=r["median_failure"] is not None
            and 3 <= r["median_failure"] < 4,
            single_changes=r["single_varies"],
            scorer_changes=r["critics_differ"],
            candidate_ever=any(r["coverage"]),
            candidate_all=all(r["coverage"]),
            correct_goal35=r["goal35"],
            covered35=r["full_hits"] > 0,
            success35=int(r["pattern"][-1]),
            missed_both35=not (r["full_hits"] or r["goal35"]),
            oracle5=hits[0] > 0,
            oracle10=hits[1] > 0,
            oracle20=hits[2] > 0,
            oracle50=hits[3] > 0,
            varied=r["variable"],
            always_covered=r["all_covered"],
            varied_despite_coverage=r["variable"] and r["all_covered"],
        )
    return {"counts": values, "transitions": moves, "alternate_weights": changes}


def report(rows):
    valid = [r for r in rows if r["access"] == "reachable"]
    groups = {
        "never": [r for r in valid if not r["hits"]],
        "often": [r for r in valid if r["flips"] >= 4],
        "other_flips": [r for r in valid if 0 < r["flips"] < 4],
        "always": [r for r in valid if r["hits"] == 9],
        "balanced": [r for r in valid if r["multi"]],
        "prior_never": [r for r in valid if "1" not in r["pattern"][:-1]],
        "prior_often": [r for r in valid if flips(r["pattern"][:-1]) >= 4],
        "prior_always": [r for r in valid if "0" not in r["pattern"][:-1]],
        "reachable": valid,
    }
    return {
        "access": Counter(r["access"] for r in rows),
        "flips": Counter(r["flips"] for r in rows),
        "failed": Counter(r["evidence"] for r in groups["never"]),
        "groups": {k: summarize(v) for k, v in groups.items()},
    }


def label(r):
    if r["access"] == "no_start":
        return "原图起点未接入"
    if r["access"] == "no_goal_node":
        return "原图无合格停点"
    if r["access"] != "reachable":
        raise ValueError(r["access"])
    if r["flips"] >= 4:
        return "翻转至少4次"
    if r["flips"]:
        return "翻转1至3次"
    return "九次全对" if r["hits"] else "九次全错"


def export(rows, out):
    columns = [
        "指令ID",
        "建筑",
        "路线ID",
        "分类",
        "翻转次数",
        "成功次数",
        "依次为23、26、27语言、小评分、大评分、28监督、GRPO、32、35",
        "同路线另两条指令ID",
        "另两条各成功次数",
        "参考长度米",
        "合格停点数",
        "八版落点最远间距米",
        "九版终点误差米",
        "八版落点编号",
        "进过目标范围的方案数",
        "27、32、35各自五条中正确数",
        "35组首选目标合格",
        "固定26生成器前5、10、20、50条中各有几条正确",
        "另11组中有解组数",
        "另11组中选对组数",
        "另11组选择结果",
        "核对结果",
        "原指令",
    ]

    def show(seq):
        return " / ".join("—" if v is None else str(v) for v in seq)

    def marks(pattern):
        return pattern.translate(str.maketrans("01", "错对"))

    index = {r["id"]: r for r in rows}
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns)
        for r in sorted(rows, key=lambda r: (-r["flips"], r["hits"], int(r["id"]))):
            siblings = r["siblings"].split()
            detail = r.get("sampled_pattern", "")[1:]
            values = [
                r["id"],
                r["scene"],
                r["route"],
                label(r),
                r["flips"],
                r["hits"],
                marks(r["pattern"]),
                show(siblings),
                show([index[k]["hits"] for k in siblings]),
                round(r["length"], 2),
                r["feasible_stops"],
                round(r["span"], 2) if "span" in r else "",
                show(r["ne"]),
                show(r.get("ends", [])),
                r["entered"],
                show(r["coverage"]),
                r.get("goal35", ""),
                show(r.get("draw_hits", [])),
                r["sampled_coverage"][1:].count("1") if detail else "",
                detail.count("1") if detail else "",
                marks(detail),
                r["evidence"] if r["access"] == "reachable" else label(r),
                r["text"],
            ]
            w.writerow([history.spreadsheet(v) for v in values])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case_dir", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    folder = args.out
    (folder / "sets").mkdir(parents=True, exist_ok=True)
    save_samples(folder / "sets")
    for split in "RX":
        rows = list(profiles(args.case_dir / "nine", split))
        add_probes(rows, split, args.case_dir, folder)
        export(rows, folder / (split + "-consistency.csv"))
        summary = report(rows)
        (folder / (split + "-summary.json")).write_text(
            json.dumps(summary, indent=2, ensure_ascii=False)
        )
        print(split, summary["access"], summary["flips"])


if __name__ == "__main__":
    main()

"""Score fixed-geometry interventions after prediction. Never used to build training data."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import keypoint_case_history as hist
from keypoint_candidate_sweep import old_runs
from keypoint_paths import PointIndex
from keypoint_scene_audit import GT
from keypoint_swap_score import NAMES, labels

from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface

VARIANTS = ("original", "object", "region", "added", "placebo")


def change(rows, test, ref="original"):
    stats = Counter(n=len(rows), hit=0, won=0, lost=0, available=0, goal=0)
    for r in rows:
        if test not in r["variants"]:
            if r["variants"] or r["attached"]:
                raise ValueError("Missing trial")
            continue
        a = r["variants"][ref]["hit"]
        b = r["variants"][test]
        stats.update(
            hit=b["hit"],
            won=int(a < b["hit"]),
            lost=int(a > b["hit"]),
            available=b["available"],
            goal=b["goal"],
        )
    return dict(stats)


def summarize(rows):
    reach = [r for r in rows if r["access"] == "reachable"]
    never = [r for r in reach if not r["hits"]]
    groups = {
        "all": rows,
        "never": never,
        "missing": [r for r in never if r["raw"] and not r["retained_old"]],
        "first8": [r for r in reach if r["pattern"][:8] == "00000000"],
        "stable": [r for r in rows if r["hits"] == 9],
        "all_missing": [r for r in reach if r["raw"] and not r["retained_old"]],
    }
    results = {}
    for name, group in groups.items():
        results[name] = {label: change(group, label) for label in VARIANTS}
        results[name]["added_vs_random"] = change(group, "added", "placebo")
    return results


def closest(surface, point, ref):
    # Euclidean distance is only a lower bound, compare geodesics for final classification.
    best = math.inf
    for q in sorted(ref, key=lambda x: math.dist(point, x)):
        if math.dist(point, q) > best + 1e-4:
            break
        best = min(best, surface.distance(point, q))
    return round(best, 4) if math.isfinite(best) else None


def stop_regions(index, surface, start, goal, rooms, budget):
    graph = index.graph
    costs = index.tree(start)[0]
    valid = []
    for u in index.rows:
        if (
            not math.isfinite(costs[index.column[u]])
            or math.dist(graph.xyz[u], goal) >= 3
        ):
            continue
        d = surface.distance(graph.xyz[u], goal)
        if d < 3 and (u == start or len(index.path(start, u)) <= budget):
            valid.append((d, rooms[graph.ids[u]]))
    if not valid:
        return 0, [], None
    return len(valid), sorted({r for _, r in valid}), min(valid)[1]


def region_trace(rooms, targets, nearest, path):
    visited = [rooms[i] for i in path]
    return {
        "regions": targets,
        "nearest": nearest,
        "stop_region": visited[-1],
        "same_region": visited[-1] == nearest,
        "within_region": visited[-1] in targets,
        "visited_region": any(r in targets for r in visited),
        "visited_nearest": nearest in visited,
    }


def wrong_rooms(rooms, targets, ends):
    """Merge height bands only when the underlying MP3D room is identified."""
    if len(ends) != 8:
        raise ValueError("Eight historical paths required")
    labels = [rooms[n] for n in ends]
    if not targets or any(not v.startswith("mp3d_r") for v in targets + labels):
        return None
    valid = {v.split("_f")[0] for v in targets}
    stopped = [v.split("_f")[0] for v in labels]
    return {"all_out": valid.isdisjoint(stopped), "unique_rooms": len(set(stopped))}


def paired(a, s):
    episodes = hist.raw_episodes(s)
    members = hist.read(a.native / "membership.json")
    descriptions = hist.read(a.native / "source-old.json")
    refs = hist.read(GT[s])
    original = old_runs(a.parent / "joint/best-eval", NAMES[s])
    history = hist.unique(hist.read(a.history / (s + ".json")), lambda v: v["id"])
    scene_info = hist.read(a.native / (s + "-official.json"))
    if not (original.keys() == episodes.keys() == history.keys() == scene_info.keys()):
        raise ValueError("Mismatched episode rosters")
    c = hist.read(a.base / "data/config.json")
    if c["navigation"]["success_m"] != 3 or c["policy"]["edge_budget"] != 117:
        raise ValueError("Different evaluation protocol")
    saved = {}
    for i, h in history.items():
        item = original[i]
        if (
            item["scene"] != h["scene"]
            or bool(item["nodes"]) != bool(h["attached"])
            or int(item["success"]) != int(h["pattern"][-1])
        ):
            raise ValueError("Historical result differs")
        item["metrics"] = {"success": item["success"]}
        saved[i] = {
            k: h[k]
            for k in (
                "id",
                "scene",
                "route",
                "text",
                "pattern",
                "hits",
                "access",
                "attached",
                "siblings",
                "same_task_max",
                "length",
                "feasible_stops",
            )
        }
        saved[i].update(
            scene_info[i], variants={}, distance_to_demo=None, stop_node=None
        )
    expected = {k for k, r in original.items() if r["nodes"]}
    scene = None
    for row in hist.rows(a.trials / (s + ".jsonl.gz")):
        i = row["id"]
        expected.remove(i)
        e = episodes[i]
        if (
            row["scene"] != original[i]["scene"]
            or row["scene"] != Path(e["scene_id"]).stem
        ):
            raise ValueError("Mismatched scene")
        if scene != row["scene"]:
            scene = row["scene"]
            graph = GeometryGraph.load(c, scene)
            index = PointIndex(graph)
            rooms = {}
            for u in index.rows:
                key = graph.ids[u]
                (rooms[key],) = members[scene][key]
            cache = {}
            surface = Surface(c, e["scene_id"])
            print(s, scene, len(expected) + 1, flush=True)
        if graph.ids[row["start"]] != original[i]["nodes"][0] or set(
            row["variants"]
        ) != set(VARIANTS):
            raise ValueError("Intervention changed start or dropped trials")
        if (
            row["variants"]["original"]["choices"][0]
            != original[i]["ranking"]["chosen"]
        ):
            raise ValueError("Different scorer choice: " + i)
        out = labels(
            row,
            {"goal": e["goals"][0]["position"]},
            index,
            surface,
            {"original": original},
        )
        node = out["original"]["end"]
        goal = tuple(e["goals"][0]["position"])
        k = (row["start"], goal)
        if k not in cache:
            cache[k] = stop_regions(
                index, surface, row["start"], goal, rooms, c["policy"]["edge_budget"]
            )
        accepted, targets, nearest = cache[k]
        if saved[i]["feasible_stops"] != accepted:
            raise ValueError("Different success set")
        if accepted:
            region = region_trace(rooms, targets, nearest, original[i]["nodes"])
            region["primary_region"] = rooms[
                graph.ids[row["variants"]["original"]["goal"]]
            ]
            if not history[i]["hits"]:
                region["room_check"] = wrong_rooms(rooms, targets, history[i]["ends"])
            saved[i].update(region)
        saved[i].update(
            variants=out,
            stop_node=graph.ids[node],
            distance_to_demo=closest(surface, graph.xyz[node], refs[i]["locations"]),
        )
    if expected:
        raise ValueError("Incomplete replay")
    rows = list(saved.values())
    stats = summarize(rows)
    for k, v in stats.items():
        print(s, k, [(l, p["n"], p["hit"], p["won"], p["lost"]) for l, p in v.items()])
    for name, v in (("scores", saved), ("effects", stats)):
        (a.out / (s + "-" + name + ".json")).write_text(json.dumps(v, allow_nan=False))
    with (a.out / (s + "-never.csv")).open("w", encoding="utf-8-sig", newline="") as f:
        writer = None
        for i, x in saved.items():
            if x["hits"]:
                continue
            h = history[i]
            v = x["variants"]
            y = v.get("original", {})
            check = x.get("room_check") or {}
            line = {
                "指令编号": i,
                "场景": h["scene"],
                "路线": h["route"],
                "原文": hist.spreadsheet(h["text"]),
                "九次成功次数": h["hits"],
                "参考长度米": round(h["length"], 2),
                "同路线其他指令": h["siblings"],
                "同路线其他指令最高成功次数": h["same_task_max"],
                "同路线另外两条原文": hist.spreadsheet(
                    " / ".join(history[j]["text"] for j in h["siblings"].split())
                ),
                "35同路线其他说法有成功": any(
                    history[j]["pattern"][-1] == "1" for j in h["siblings"].split()
                ),
                "原始网格连通": x["connected"],
                "示范断点": x["gt_breaks"],
                "旧图可达性": h["access"],
                "旧图合格停点数": x["feasible_stops"],
                "八版落点全在合格房间之外": check.get("all_out"),
                "八版落点不同房间数": check.get("unique_rooms"),
                "八版落点": " ".join(t or "-" for t in (h.get("ends") or [])),
                "新图有合格停点": x["workable"],
                "原始同名地标": ", ".join(x["matched_names"]),
                "旧图保留同名实例数": len(x["retained_old"]),
                "新图保留同名实例数": len(x["retained_new"]),
                "35首选目标在3米内": y.get("goal"),
                "35五选命中条数": y.get("votes"),
                "35经过成功区": y.get("missed"),
                "35落点": x["stop_node"],
                "35落点距示范最近采样米": x["distance_to_demo"],
                "35终点误差米": h["ne"][-1],
                "35最近合格点所在区域": x.get("nearest"),
                "35所有合格点所在区域": " ".join(x.get("regions", [])),
                "35落点所在区域": x.get("stop_region"),
                "35首选目标区域": x.get("primary_region"),
                "35经过合格区域": x.get("visited_region"),
                "35落点区域描述": descriptions[x["scene"]][x["stop_region"]][2].replace(
                    "\n", " "
                )
                if x.get("stop_region")
                else "",
                "35最近合格点区域描述": descriptions[x["scene"]][x["nearest"]][
                    2
                ].replace("\n", " ")
                if x.get("nearest")
                else "",
                "仅补地标后成功": v.get("added", {}).get("hit"),
                "打乱新增地标后成功": v.get("placebo", {}).get("hit"),
                "打乱原物体后成功": v.get("object", {}).get("hit"),
                "打乱原区域后成功": v.get("region", {}).get("hit"),
            }
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(line))
                writer.writeheader()
            writer.writerow(line)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("base", "parent", "trials", "native", "history", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    for s in ("R", "X"):
        paired(a, s)

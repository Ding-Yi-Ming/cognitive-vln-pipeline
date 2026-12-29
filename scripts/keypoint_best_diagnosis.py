"""Held-out diagnostics only. Match wording variants and test competing goals at the same pose.

Run under simulator Python, from the repository root. No training or goal-aware reranking.
"""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import keypoint_case_history as history


def terms(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def mentions(text, entities, goal):
    """Conservative literal matches to named objects. Proximity is not a visibility test."""
    normalized = " " + terms(text) + " "
    near = set()
    all_labels = set()
    for name, xyz, keys in entities:
        if any(term in normalized for term in keys):
            all_labels.add(name)
            if math.dist(goal, xyz) < 3:
                near.add(name)
    return sorted(near), sorted(all_labels)


def maps(root, scene):
    sem = history.read(root / "reference_only" / "val_unseen" / scene / "map.json")[
        "semantic"
    ]
    result = []
    for e in sem["entities"].values():
        label = terms(e["category"])
        aliases = {terms(name) for name in (e["name"], e["category"], *e["aliases"])}
        keys = tuple(" " + s + " " for s in aliases if len(s) > 2)
        result.append((label, e["position"], keys))
    return result


def paired_words(table, groups, n):
    """Each reference route has one vote even if two alternative instructions match."""
    counts = Counter()
    deltas = defaultdict(list)
    for ids in groups:
        won = [table[i] for i in ids if table[i]["hits"] == n]
        lost = [table[i] for i in ids if not table[i]["hits"]]
        if not won or not lost:
            continue
        counts["routes"] += 1
        for key in ("words", "turns", "goal_mentions", "all_mentions"):
            a, b = (mean(x[key] for x in side) for side in (won, lost))
            deltas[key].append((a, b))
            counts[
                key + "_higher" if a > b else key + "_lower" if a < b else key + "_tied"
            ] += 1
    return {
        "counts": dict(counts),
        "means_won_lost": {
            key: [mean(col) for col in zip(*vals)] for key, vals in deltas.items()
        },
    }


def distinct_goals(eps):
    starts = defaultdict(dict)
    for eid, e in eps.items():
        pos = (e["scene_id"], tuple(e["start_position"]), tuple(e["start_rotation"]))
        starts[pos][e["trajectory_id"]] = tuple(e["goals"][0]["position"])
    result = {}
    for eid, e in eps.items():
        pos = (e["scene_id"], tuple(e["start_position"]), tuple(e["start_rotation"]))
        # Euclidean separation >= 6 m guarantees disjoint open 3 m goal balls.
        result[eid] = {
            k: v
            for k, v in starts[pos].items()
            if math.dist(v, e["goals"][0]["position"]) >= 6
        }
    return result


def competing_stops(config, eps, table, folders):
    from cognitive_vln.map_policy.geometry_graph import Surface

    rivals = distinct_goals(eps)
    ids = {i for i, g in rivals.items() if g and table[i]["attached"]}
    meshes = {e["scene_id"]: None for e in eps.values()}
    counts = {}
    for key, folder in folders.items():
        tally = Counter()
        remaining = ids.copy()
        for trace in history.rows(
            folder / "best-eval" / "r2r" / "trajectories.jsonl.gz"
        ):
            i = str(trace["episode"])
            if i not in ids:
                continue
            remaining.remove(i)
            e = eps[i]
            asset = e["scene_id"]
            if meshes[asset] is None:
                meshes[asset] = Surface(config, asset)
            dist = meshes[asset].distance
            stop = trace["path"][-1]
            stopped = trace["status"] == "STOP"
            hit = stopped and dist(stop, e["goals"][0]["position"]) < 3
            if hit != bool(trace["metrics"]["success"]):
                raise ValueError("Mismatched terminal pose")
            alternative = [
                t for t, g in rivals[i].items() if stopped and dist(stop, g) < 3
            ]
            if alternative and hit:
                raise ValueError("Accepted regions overlapped")
            table[i]["other_goal"][key] = alternative
            tally["correct" if hit else "rival" if alternative else "other"] += 1
        if remaining:
            raise ValueError("Missing competing-goal runs")
        counts[key] = dict(tally)
    return {
        "n": len(ids),
        "routes": len({table[i]["route"] for i in ids}),
        "per_model": counts,
        "by_status": {
            status: dict(
                Counter(
                    sum(bool(v) for v in table[i]["other_goal"].values())
                    for i in ids
                    if table[i]["status"] == status
                )
            )
            for status in ("全部失败", "有成有败", "全部成功")
        },
    }


def reachable(config, eps, table, groups, split, base):
    """Look for one legal STOP, independent of the generator. Never alter the scored route."""
    from keypoint_paths import PointIndex

    from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface

    source = base / "best-eval" / ("r2r" if split == "R" else "rxr-en")
    starts = {
        i: r["nodes"][0] if r["nodes"] else None
        for i, _, r in history.observed(source, split)
    }
    if starts.keys() != table.keys():
        raise ValueError("Incomplete start records")
    by_scene = defaultdict(list)
    for ids in sorted({tuple(g) for g in groups.values()}):
        if len({starts[i] for i in ids}) != 1:
            raise ValueError("Starting graph node differs between wordings")
        by_scene[table[ids[0]]["scene"]].append(ids)
    counts = Counter()
    for scene, tasks in by_scene.items():
        graph = GeometryGraph.load(config, scene)
        surface = Surface(config, eps[tasks[0][0]]["scene_id"])
        index = PointIndex(graph)
        positions = {graph.ids[u]: u for u in index.rows}
        xyz = {u: tuple(graph.xyz[u]) for u in index.rows}
        for ids in tasks:
            i = ids[0]
            goal = eps[i]["goals"][0]["position"]
            accepted = 0
            connected = possible = False
            if starts[i] is not None:
                start = positions[starts[i]]
                dist = index.tree(start)[0]
                for node, point in xyz.items():
                    if (
                        math.dist(point, goal) >= 3
                        or surface.distance(point, goal) >= 3
                    ):
                        continue
                    possible = True
                    if not math.isfinite(dist[index.column[node]]):
                        continue
                    connected = True
                    if (
                        node == start
                        or len(index.path(start, node))
                        <= config["policy"]["edge_budget"]
                    ):
                        accepted += 1
            if starts[i] is None:
                status = "no_start"
            elif accepted:
                status = "reachable"
            elif not possible:
                status = "no_goal_node"
            elif not connected:
                status = "no_directed_path"
            else:
                status = "over_direct_budget"
            for j in ids:
                table[j]["feasible_stops"] = accepted
                table[j]["access"] = status
                if not connected and table[j]["hits"]:
                    raise ValueError("Successful trajectory requires a connected stop")
                counts[status] += 1
    return dict(counts)


def run(folder):
    selected, folders = history.selected_runs()
    config = history.read(history.run("26_volume") / "data/config.json")
    view = history.read(folder / "display.json")
    out = {}
    scene_maps = {}
    for split in "RX":
        eps = history.raw_episodes(split)
        if view[split]["keys"] != [history.NAMES[k] for k in selected]:
            raise ValueError(
                "The selected training runs changed, regenerate the case table"
            )
        groups = history.grouping(eps)
        table = {r["id"]: r for r in view[split]["cases"]}
        if table.keys() != eps.keys():
            raise ValueError("Incomplete roster")
        for i, r in table.items():
            scene = r["scene"]
            if scene not in scene_maps:
                scene_maps[scene] = maps(Path(config["data"]["map_root"]), scene)
            near, names = mentions(
                r["text"], scene_maps[scene], eps[i]["goals"][0]["position"]
            )
            r.update(
                goal_mentions=len(near),
                all_mentions=len(names),
                near_labels=near,
                other_goal={},
            )
        result = paired_words(
            table, {tuple(ids) for ids in groups.values()}, len(selected)
        )
        result["reachability"] = reachable(
            config, eps, table, groups, split, folders["26.11"]
        )
        if split == "R":
            result["competing"] = competing_stops(config, eps, table, folders)
        result["cases"] = {
            i: {
                "near_labels": r["near_labels"],
                "other_goal": r["other_goal"],
                "feasible_stops": r["feasible_stops"],
                "access": r["access"],
            }
            for i, r in table.items()
        }
        out[split] = result
        print(split, {k: v for k, v in result.items() if k != "cases"}, flush=True)
    history.write_view(folder, view)
    (folder / "wording.json").write_text(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    run(p.parse_args().folder)

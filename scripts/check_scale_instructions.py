"""Audit ScaleVLN route execution and lexical evidence separately, never train on the checks."""

import argparse
import gzip
import json
import math
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from export_scale_maps import Surface, physical
from keypoint_paths import PointIndex
from scale_map_sources import read, save
from scale_provisional_objects import ALIAS
from scale_route_census import CODES

from cognitive_vln.map_policy.instruction_quality import opening, stair_cue
from cognitive_vln.map_policy.scale_navigation import (
    LANDMARKS,
    NAMES,
    ROOMS,
    heading_ok,
)

VOCAB = {word: word for word in LANDMARKS}
VOCAB.update(ALIAS)
VOCAB.update(NAMES)
VOCAB.update(
    {
        "kitchen table": "table",
        "bedside table": "table",
        "hallway": "hallway",
        "hall": "hallway",
        "stairwell": "stairs",
        "washing machine": "washing machine",
        "step": None,
        "tv stand": None,
    }
)
PATTERN = re.compile(
    r"\b(?:" + "|".join(re.escape(x) for x in sorted(VOCAB, key=lambda s: (-len(s), s))) + r")\b"
)
END = re.compile(r"\b(?:stop|stand|wait|end|remain|pause)\b")
SPACES = re.compile(r"\w+")


def category(name):
    key = VOCAB.get(name, name)
    return ALIAS.get(key, key)


def mentions(text):
    return [category(x) for x in PATTERN.findall(text.lower()) if VOCAB[x]]


def strong(obj):
    return obj["confidence"] >= 0.8 and len(obj["sites"]) >= 2


def evidence(raw, graph, distances, reliable):
    """Distance along directed paths to a real landing, plus final horizontal gap."""
    rows = {n: i for i, n in enumerate(graph.ids)}
    costs = defaultdict(dict)
    for obj in raw["semantic"]["entities"].values():
        if reliable and raw["source"]["pseudo_labels"] and not strong(obj):
            continue
        by_node = costs[category(obj["name"])]
        for target in obj["targets"]:
            j = rows[target["node"]]
            by_node[j] = min(by_node.get(j, math.inf), target["approach_range_m"])
    for reg in raw["semantic"]["regions"].values():
        if reg["label"] != "area":
            costs[category(reg["label"])].update({rows[n]: 0.0 for n in reg["nodes"]})
    result = {}
    for key, items in costs.items():
        v = np.full(len(graph.ids), np.inf, dtype=np.float32)
        for j, gap in items.items():
            np.minimum(v, distances[:, j] + gap, out=v)
        result[key] = v.tolist()
    return result


def ordered(names, route, near):
    if not names:
        return False
    cursor = 0
    for key in names:
        if key not in near:
            return False
        d = near[key]
        while cursor < len(route) and d[route[cursor]] > 3.5:
            cursor += 1
        if cursor == len(route):
            return False
    return True


def normalize(text):
    return " ".join(SPACES.findall(text.lower()))


@lru_cache(maxsize=1)
def reserved():
    data = Path("data")
    paths = [
        data / "r2r/R2R_VLNCE_v1-3" / s / (s + ".json.gz")
        for s in ("train", "val_seen", "val_unseen")
    ]
    paths.extend((data / "rxr").glob("**/*guide.json.gz"))
    result = set()
    for path in paths:
        with gzip.open(path, "rt") as f:
            for e in json.load(f)["episodes"]:
                result.add(normalize(e["instruction"]["instruction_text"]))
    return result


def turns(clauses, h, nodes, xyz):
    key = opening(clauses[0])
    d = xyz[nodes[1]] - xyz[nodes[0]]
    delta = (math.degrees(math.atan2(d[0], -d[2]) - h) + 180) % 360 - 180
    return key, delta, heading_ok(key, delta)


def walk(scene, out, cache, cfg, spec, dest):
    omit = reserved()
    if (out / "user-paused.json").exists() or (dest / "user-paused.json").exists():
        raise RuntimeError("Paused")
    folder = out / "maps" / spec["kind"] / scene
    geo, raw = read(folder / "geometry.json"), read(folder / "map.json")
    if raw["source"]["scene"] != scene or raw["source"]["dataset_split"] != "train":
        raise ValueError("Training data only")
    graph = physical(geo, cfg)
    idx = PointIndex(graph)
    dists = np.stack([idx.tree(i)[0] for i in range(len(graph.ids))])
    full = evidence(raw, graph, dists, False)
    good = evidence(raw, graph, dists, True) if spec["kind"] == "auto" else full
    index = geo["views"]
    parts = {(a[0], a[-1]): a[1:] for a in geo["segments"]}
    surf = Surface(cfg, Path(spec["mesh"]))
    xyz = graph.xyz
    totals, rejected, words, goals = Counter(), Counter(), Counter(), Counter()
    seen = set()
    options = defaultdict(set)
    cases, shown = [], Counter()
    rows = []
    rng = random.Random(scene)
    for line in (cache / "routes" / (scene + ".jsonl")).open():
        i, previous, path, h, text, source_id = json.loads(line)
        totals["records"] += 1
        ids = [index.get(a) for a in path]
        if None in ids:
            reason = "unattached"
        elif any(pair not in parts for pair in zip(ids, ids[1:])):
            reason = "blocked_edge"
        else:
            nodes = [ids[0]]
            for a, b in zip(ids, ids[1:]):
                nodes.extend(parts[a, b])
            u, v = nodes[0], nodes[-1]
            if (
                len(ids) != len(set(ids))
                or not 2 <= len(nodes) - 1 <= 117
                or not np.isfinite(dists[u, v])
            ):
                raise ValueError(f"Unexpected path or budget at {i}")
            close = (
                math.dist(xyz[u], xyz[v]) < 3.01
                and surf.distance(xyz[min(u, v)], xyz[max(u, v)]) < 3.0
            )
            reason = "within_goal" if close else "usable_geometry"
        if CODES[previous] != reason:
            raise ValueError(f"Changed geometry at {i} in {scene}: {reason} vs {CODES[previous]}")
        if previous:
            rejected[reason] += 1
            continue
        totals["geometry"] += 1
        text = " ".join(text.lower().split())
        clauses = [s.strip() for s in re.split(r"[.!?]", text) if s.strip()]
        if not clauses:
            raise ValueError("Empty instruction")
        cue, delta, ok = turns(clauses, h, nodes, xyz)
        totals["first_direction"] += cue is not None
        totals["start_conflict"] += not ok
        heights = [float(xyz[n, 1]) for n in nodes]
        stairs = stair_cue(text)
        if stairs:
            signs = [x if stairs == "up" else -x for x in heights]
            height_ok = max(x - min(signs[: j + 1]) for j, x in enumerate(signs)) >= 0.55
        else:
            height_ok = max(heights) - min(heights) <= 1.6 and not any(
                stair_cue(s) for s in clauses
            )
        totals["floor_warning"] += not height_ok
        normalized = normalize(text)
        duplicate = (tuple(ids), h, normalized) in seen
        seen.add((tuple(ids), h, normalized))
        totals["duplicates"] += duplicate
        totals["reserved"] += normalized in omit
        repeat = len(set(clauses)) != len(clauses)
        totals["repeated_clause"] += repeat
        clean = ok and height_ok and not duplicate and not repeat and normalized not in omit
        totals["basic"] += clean
        direct = idx.path(u, v) == nodes[1:]
        totals["needs_intermediate"] += not direct
        names = mentions(text)
        tail = mentions(clauses[-1])
        terminal = tail[-1] if tail and END.search(clauses[-1]) else None
        totals["mentions"] += bool(names)
        totals["has_room"] += any(x in ROOMS or x == "hallway" for x in names)
        totals["explicit_goal"] += bool(terminal)
        if terminal:
            words[terminal] += 1
            goals[v] += 1
        ordered_full = ordered(names, nodes, full)
        goal_ok = bool(terminal in full and full[terminal][v] <= 2.8)
        has_any = any(k in full and min(full[k][n] for n in nodes) <= 3.5 for k in set(names))
        totals["any"] += has_any
        totals["ordered"] += ordered_full
        totals["goal_supported"] += goal_ok
        weak_order = ordered(names, nodes, good) if good is not full else ordered_full
        good_goal = bool(terminal in good and good[terminal][v] <= 2.8)
        totals["qualified_goal"] += good_goal
        totals["qualified_ordered"] += weak_order
        matched = clean and ordered_full and goal_ok
        strict = clean and weak_order and good_goal
        totals["anchored"] += matched
        totals["qualified_anchored"] += strict
        totals["qualified_anchored_multi"] += strict and not direct
        totals["qualified_multi_word"] += strict and len(set(names)) >= 2
        totals["qualified_distinct_order"] += (
            strict and len(set(names)) >= 2 and not ordered(names[::-1], nodes, good)
        )
        totals["qualified_partial"] += clean and any(
            k in good and min(good[k][n] for n in nodes) <= 3.5 for k in set(names)
        )
        if strict:
            options[(u, h, normalized)].add(v)
        bits = (
            int(clean)
            | (int(ordered_full) << 1)
            | (int(goal_ok) << 2)
            | (int(weak_order) << 3)
            | (int(good_goal) << 4)
            | (int(not direct) << 5)
            | (int(len(set(names)) >= 2) << 6)
        )
        rows.append((i, bits))
        label = (
            "multi"
            if strict and not direct
            else "confirmed"
            if strict
            else "conflict"
            if not ok
            else "unsupported"
            if terminal and not goal_ok
            else "rest"
        )
        shown[label] += 1
        if rng.randrange(shown[label]) == 0:
            cases.append(
                {
                    "scene": scene,
                    "id": i,
                    "group": label,
                    "text": text,
                    "route": nodes,
                    "heading": h,
                    "source": source_id,
                    "relative_heading": round(delta, 1),
                    "words": names,
                    "terminal": terminal,
                    "costs": {
                        k: [
                            round(full[k][j], 2) if k in full and full[k][j] < 100 else None
                            for j in nodes
                        ]
                        for k in set(names)
                    },
                }
            )
    totals["ambiguous_start_text"] = sum(len(s) for s in options.values() if len(s) > 1)
    if goals:
        for name, near in (("shuffled_goal", full), ("shuffled_qualified_goal", good)):
            totals[name] = sum(
                cnt * sum(n for j, n in goals.items() if near[k][j] <= 2.8)
                for k, cnt in words.items()
                if k in near
            ) / sum(goals.values())
    totals.update(rejected)
    np.save(
        dest / "ids" / (scene + ".npy"),
        np.asarray(rows, dtype=np.int32).reshape(-1, 2),
        allow_pickle=False,
    )
    return scene, {
        "source": spec["kind"],
        "counts": totals,
        "samples": {r["group"]: r for r in cases},
    }


def run(out, dest, workers, only):
    items = read(out / "buildings.json")
    cfg = read(out.parent / "scale-full/config.json")
    cache = Path((out / "cache").read_text().strip())
    reserved()
    (dest / "ids").mkdir(parents=True, exist_ok=True)
    tasks = [(k, out, cache, cfg, s, dest) for k, s in items.items() if not only or k in only]
    if not tasks or (only and len(tasks) != len(only)):
        raise ValueError("Missing requested maps")
    previous = read(out.parent / "scale47-physical/result.json")["scenes"]
    result = {}
    total = {"manual": Counter(), "auto": Counter()}
    from keypoint_paths import _routes

    _routes()
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(walk, *t) for t in tasks]
        for f in futures:
            k, record = f.result()
            counts = record["counts"]
            if counts["records"] != sum(previous[k].values()) or counts["geometry"] != previous[
                k
            ].get("usable_geometry", 0):
                raise ValueError("Different source coverage")
            total[record["source"]].update(counts)
            result[k] = record
            if len(result) % 50 == 0:
                print("Checked", len(result), k, flush=True)
    save(dest / "audit.json", {"scenes": result, "total": total})
    print(total, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--only", nargs="+")
    args = p.parse_args()
    run(args.out, args.dest, args.workers, args.only)

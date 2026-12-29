"""Replay crossed checkpoints with Habitat after inference, keeping labels offline."""

import argparse
import gzip
import json
import math
import pickle
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from keypoint_candidate_sweep import read, references, replay
from keypoint_paths import PointIndex

from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface

NAMES = {
    "R": "r2r",
    "S": "val_seen",
    "X": "rxr-en",
    "T": "r2r_train",
    "Y": "rxr_train",
    "P": "r2r_original",
    "W": "r2r_alternate",
}
PROBES = ("T", "Y", "P", "W")


def truth(base, split, c):
    if split in PROBES:
        kind = NAMES[split].split("_")[0]
        gold = {}
        directory = base / "paired" if split in ("P", "W") else base
        for scene, key in read(directory / "english.json")["diagnostic"][kind]:
            gold[key] = scene
        groups = defaultdict(list)
        for scene in set(gold.values()):
            with (Path("runs/v3_research/c8-equal-data/jobs") / (scene + ".pkl")).open(
                "rb"
            ) as f:
                for src, e in pickle.load(f):
                    if kind == src and gold.get(e["id"]) == scene:
                        groups[scene].append(e)
        return groups, {k: None for k in gold}
    groups = references(c, NAMES[split])
    if split == "X":
        from c8_rxr_validation import input_pool

        starts = {
            e["id"]: e["node"]
            for rows in read(input_pool(c) / "inputs.json").values()
            for e in rows
        }
    else:
        name = "val_unseen" if split == "R" else "val_seen"
        starts = {
            k: v["start"] for k, v in read(base / f"data/{name}-episodes.json").items()
        }
    return groups, starts


def summarize(records, size):
    """All effects are paired on exactly the same episodes, including failures."""
    totals = defaultdict(Counter)
    for row in records:
        labels = row["labels"]
        for name, v in labels.items():
            ref = labels[name.split("_")[0]]
            change = v["hit"] - ref["hit"]
            totals[name].update(
                n=1,
                hit=v["hit"],
                won=int(change > 0),
                lost=int(change < 0),
                available=v["available"],
                anchor=v["anchor"],
                goal=v["goal"],
                mass=v["mass"],
                votes=v["votes"],
                unique=v["unique"],
                long=int(row["long"] and v["hit"]),
                length=v["length"],
                missed=v["missed"],
            )
    for d in totals.values():
        d.update(no_start=size - d["n"])
    return totals


def labels(row, episode, index, surface, reference):
    graph = index.graph
    start = row["start"]
    if start not in graph.links:
        raise ValueError("Invalid start")

    @lru_cache(None)
    def distance(u):
        return surface.distance(graph.xyz[u], episode["goal"])

    @lru_cache(None)
    def run(points, full, end):
        path = replay(index, start, points, full)
        if graph.ids[end] != path["nodes"][-1]:
            raise ValueError("Replay endpoint differs")
        success = full and distance(end) < 3
        passed = not success and any(
            math.dist(p, episode["goal"]) < 3
            and surface.distance(p, episode["goal"]) < 3
            for p in path["path"]
        )
        return int(success), int(passed), path["nodes"]

    res = {}
    for label, x in row["variants"].items():
        plans = x["plans"]
        if len(plans) != 5 or len(x["choices"]) not in (2, 3):
            raise ValueError("Expected five plans, one or two critics and coverage")
        hits = [run(tuple(p), f, u) for p, f, u in plans]
        side = int(label.split("_")[0] == "late")
        selected = x["choices"][side]
        if label in reference:
            original = reference[label][row["id"]]
            ranking = original["ranking"]
            if (
                ranking["complete"] != [f for p, f, u in plans]
                or ranking["options"]
                != [[graph.ids[i] for i in p] for p, f, u in plans]
                or original["nodes"] != hits[selected][2]
                or bool(original["metrics"]["success"]) != bool(hits[selected][0])
            ):
                raise ValueError(f"Checkpoint replay mismatch: {label}/{row['id']}")

        def pick(idx, hits=hits, plans=plans, x=x):
            hit, missed, _ = hits[idx]
            return {
                "hit": hit,
                "missed": missed,
                "end": plans[idx][2],
                "available": max(t[0] for t in hits),
                "anchor": hits[0][0],
                "votes": sum(t[0] for t in hits),
                "mass": hits[x["choices"][-1]][0],
                "goal": int(distance(x["goal"]) < 3),
                "unique": len({u for p, f, u in plans if f}),
                "length": len(plans[idx][0]),
            }

        res[label] = pick(selected)
        if label in ("early", "late"):
            res[label + "_critic"] = pick(x["choices"][1 - side])
    return res


def score(base, parent, folder, split, epochs):
    c = read(base / "data/config.json")
    if c["navigation"]["success_m"] != 3 or c["policy"]["edge_budget"] != 117:
        raise ValueError("Unexpected evaluation parameters")
    groups, starts = truth(base, split, c)
    gold = {e["id"]: e for rows in groups.values() for e in rows}
    if gold.keys() != starts.keys():
        raise ValueError("Truth and roster differ")
    reference = {}
    if split == "R":
        for side, epoch in zip(("early", "late"), epochs):
            path = parent / f"joint/joint-{epoch:02d}/r2r/trajectories.jsonl.gz"
            with gzip.open(path, "rt") as f:
                reference[side] = {r["episode"]: r for r in map(json.loads, f)}
            if reference[side].keys() != gold.keys():
                raise ValueError("Incomplete replay")
    expected = (
        set(gold)
        if split in PROBES
        else {i for i, v in starts.items() if v is not None}
    )
    recorded = []
    scene = None
    with gzip.open(folder / f"{split}.jsonl.gz", "rt") as f:
        for row in map(json.loads, f):
            key = row["id"]
            expected.remove(key)
            e = gold[key]
            if row["scene"] != e["scene"] or (
                split not in PROBES and starts[key] != row["start"]
            ):
                raise ValueError("Shifted episode")
            if scene != e["scene"]:
                scene = e["scene"]
                index = PointIndex(GeometryGraph.load(c, scene))
                surface = Surface(c, e["asset"])
            values = labels(row, e, index, surface, reference)
            recorded.append(
                {
                    "id": key,
                    "scene": scene,
                    "route": e["trajectory"],
                    "long": surface.distance(e["start"], e["goal"]) >= 12,
                    "labels": values,
                }
            )
    if expected or any(
        r[i]["nodes"]
        for r in reference.values()
        for i, u in starts.items()
        if u is None
    ):
        raise ValueError("Missing starts")
    total = summarize(recorded, len(gold))
    with gzip.open(folder / f"{split}-cases.jsonl.gz", "wt") as f:
        for record in recorded:
            f.write(json.dumps(record) + "\n")
    (folder / f"{split}-score.json").write_text(json.dumps(total, indent=2))
    print(
        split,
        len(gold),
        len(recorded),
        {k: v["hit"] for k, v in total.items()},
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "parent", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("--epochs", type=int, nargs=2, required=True)
    p.add_argument("--splits", default="RSTYX")
    args = p.parse_args()
    for split in args.splits:
        score(args.base, args.parent, args.folder, split, args.epochs)

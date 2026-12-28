"""Prepare the unchanged human demonstrations once for both frozen-policy experiments."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch

import train_k4 as k
from cognitive_vln.map_policy.config import read, write
from cognitive_vln.map_policy.geometry_graph import GeometryGraph
from keypoint_paths import PointIndex
from keypoint_plan_train import departures
from keypoint_wait import exit_if_paused

EXPECTED = {"r2r": 10176, "rxr": 17231}


def batches(demos, size=16):
    """Group by scene and instruction length. A batch never crosses a split."""
    groups = defaultdict(list)
    for d in demos.values():
        groups[d.scene].append(d)
    for scene, rows in sorted(groups.items()):
        rows.sort(key=lambda d: (len(d.words), d.eid))
        for offset in range(0, len(rows), size):
            yield scene, rows[offset:offset+size]


def prepare(base, cache, out):
    info = read(base / "english-original.json")
    c = read(base / "data/config.json")
    if (info != read(k.FOLDER / "english.json") or c["navigation"]["success_m"] != 3
            or c["policy"]["edge_budget"] != 117 or set(info["train"]) & set(info["unseen"])):
        raise ValueError("Training roster or navigation settings changed")
    k.seed_all(k.SEED)
    pools = k.load_training(k.FOLDER, info, c)
    if {s: len(p.demos) for s, p in pools.items()} != EXPECTED:
        raise ValueError("Expected the full English action-supervised roster")
    probes = k.training_probes(info, read(k.rxr_fit_pool.POOL / "roster.json"), pools, 1024)
    if json.loads(json.dumps(probes)) != read(base / "english.json"):
        raise ValueError("Probe selection drift")
    labels = read(Path(c["training"]["data"]) / "stops.json")
    index, seen, plan, check = {}, set(), [], Counter()
    for src, pool in pools.items():
        stops = k.success_sets(labels[src], pool)
        for scene, demos in batches(pool.demos):
            exit_if_paused(out)
            if scene not in info["train"]:
                raise ValueError("Nontraining scene")
            if scene not in index:
                index[scene] = PointIndex(GeometryGraph.load(c, scene))
            base_map = SimpleNamespace(index=index[scene], scene=scene, xyz=torch.empty(0))
            verify = not check[src] or len(plan) % 97 == 0
            starts, targets, choices, sites = departures(demos, base_map, verify, stops, 117)
            ids = [s.eid for s in starts]
            if len(set(ids)) != len(ids) or seen.intersection(ids):
                raise ValueError("Repeated training ID")
            seen.update(ids)
            check[src] += int(verify)
            rows = [dict(eid=s.eid, node=int(s.node), rotation=[float(x) for x in s.rotation],
                         route=list(map(int, d.route)), stops=sorted(map(int, stops[s.eid])),
                         words=s.words.detach().cpu().clone()) for d, s in zip(demos, starts, strict=True)]
            name = f"batch-{len(plan):05d}.pt"
            torch.save((rows, targets, choices, sites), cache / name)
            plan.append(dict(scene=scene, source=src, ids=ids, file=name))
            if len(plan) % 300 == 0:
                print("Prepared", len(plan), len(seen), flush=True)
    originals = {i for src, ids in read(base / "joint-01/schedule.json") for i in ids
                 if src in EXPECTED and not i.startswith("rewrite/")}
    if seen != originals or set(index) != set(info["train"]):
        raise ValueError("Source selections differ from base")
    write(out / "plan.json", plan)
    summary = dict(parent=str(base), source=EXPECTED, buildings=len(index), examples=len(seen),
                   batches=len(plan), checked=dict(check), cache=str(cache))
    write(out / "prepared.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prepare(args.base, args.cache, args.out)

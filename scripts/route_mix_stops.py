"""Build train-only endpoint labels with the exact evaluator distance call."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import pickle
import sys

from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface
from keypoint_wait import exit_if_paused


def calculate(args):
    cfg, jobs, sc, ids, out = args
    exit_if_paused(out)
    with (jobs / (sc + ".pkl")).open("rb") as f:
        records = {r["id"]: r for _, r in pickle.load(f) if r["id"] in ids}
    if set(records) != set(ids) or any(r["scene"] != sc for r in records.values()):
        raise ValueError("Unverified training task")
    graph = GeometryGraph.load(cfg, sc)
    nav = Surface(cfg, f"mp3d/{sc}/{sc}.glb")
    distinct, labels = {}, {}
    for eid, task in records.items():
        key = tuple(task["goal"])
        if key not in distinct:
            exit_if_paused(out)
            # The pathfinder snaps the goal. Euclidean distance to the raw
            # coordinate can exceed the official distance, so do not prefilter.
            distinct[key] = sorted(u for u in graph.links
                                   if nav.distance(graph.xyz[u], key) < cfg["navigation"]["success_m"])
        labels[eid] = distinct[key]
    (out / (sc + ".json")).write_text(json.dumps(labels))
    return sc, len(labels), len(distinct), len(graph.links)


def complete_stops(research, out, workers=4):
    """Enumerate training stops afresh, including non-primary navigation islands."""
    from keypoint_human_pool import COMPLETE

    read = lambda p: json.loads(p.read_text())
    folder = research / COMPLETE
    cfg = read(folder / "data/config.json")
    info = read(folder / "graphs.json")
    entries = read(folder / "attachment.json")["entries"]
    train = set(info["splits"]["train"])
    if (len(train) != 61 or train.intersection(info["splits"]["val_unseen"])
            or Path(cfg["run"]) != folder or cfg["navigation"]["success_m"] != 3
            or cfg["data"]["surface_protocol"] != info["protocol"]):
        raise ValueError("Invalid physical input set")
    tasks = defaultdict(set)
    for split in ("r2r", "rxr"):
        for eid, record in entries[split].items():
            sc = record["scene"]
            if sc not in train or not record["attached"] or record["native_connected"] != record["reachable"]:
                raise ValueError(f"Unverified start or connectivity in {sc}/{eid}")
            if record["reachable"]:
                tasks[sc].add(eid)
    if tasks.keys() != train:
        raise ValueError("Incomplete training coverage")
    jobs = research / "c8-equal-data/jobs"
    provenance = {}
    total = checks = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for sc, n, goals, sites in pool.map(
                calculate, [(cfg, jobs, sc, tasks[sc], out) for sc in sorted(train)]):
            rows = read(out / f"{sc}.json")
            if rows.keys() != tasks[sc] or not all(rows.values()):
                raise ValueError(f"Incomplete physical stop sets in {sc}")
            stat = (folder / "data" / f"{sc}.graph").stat()
            provenance[sc] = [stat.st_size, stat.st_mtime_ns]
            total += n
            checks += goals * sites
            print(sc, n, goals, sites, total, flush=True)
    (out / "summary.json").write_text(json.dumps(dict(
        tasks=total, distances=checks, complete=str(folder), graphs=provenance)))


def main(base, jobs, prepared, out):
    cfg = json.loads((base/"data/config.json").read_text())
    info = json.loads((base/"english-original.json").read_text())
    tasks = defaultdict(set)
    for b in json.loads((prepared/"plan.json").read_text()):
        sc = b["scene"]
        if sc not in info["train"] or sc in info["unseen"] or b["source"] not in ("r2r", "rxr"):
            raise ValueError("Only English training tasks are allowed")
        tasks[sc].update(b["ids"])
    total = checks = 0
    with ProcessPoolExecutor(max_workers=4) as pool:
        for sc, n, goals, sites in pool.map(calculate, [(cfg, jobs, sc, ids, out) for sc, ids in tasks.items()]):
            total += n
            checks += goals * sites
            print(sc, n, goals, sites, total, checks, flush=True)
    if total != json.loads((prepared/"prepared.json").read_text())["examples"]:
        raise ValueError("Incomplete enumeration")
    (out/"summary.json").write_text(json.dumps(dict(tasks=total, distances=checks)))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))

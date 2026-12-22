"""Sparse training decisions on full, navmesh-checked auxiliary trajectories."""

import pickle
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

from .auxiliary import SOURCES
from .candidates import RouteState
from .config import directory, read, write
from .geometry_graph import GeometryGraph, Surface
from .replay import dump
from .route_alignment import Aligner, AlignmentError
from .targets import ReferenceRoute, label_waypoints, route_targets, terminal_start


def decision_steps(first, rng):
    """Always supervise the first move, last approach and first correct STOP."""
    keep = {0, first - 1, first}
    for lo, hi in ((1, first // 2), (max(1, first // 2), first - 1)):
        if lo < hi:
            keep.add(rng.randrange(lo, hi))
    return keep


def sparse_trace(graph, aligner, e, c, rng):
    start = aligner.attach(e["start"])
    nodes, indices = aligner.route(e, start)
    distances = [aligner.surface.distance(graph.xyz[i], e["goal"]) for i in nodes]
    first = terminal_start(distances, indices, c["navigation"]["success_m"])
    route = ReferenceRoute(graph, nodes)
    targets, steps = route_targets(nodes, route.offsets)
    state = RouteState(graph, start, e["rotation"])
    keep = decision_steps(first, rng)
    samples, events = [], []
    for t, u in enumerate(nodes[: first + 1]):
        if t:
            state.advance(u)
        events.append(state.event)
        if t not in keep:
            continue
        y = label_waypoints(state, aligner.surface, route, t, t == first, c["labels"])
        if not y["stop"] and not y["positive"]:
            if not t:
                raise AlignmentError("NO_FIRST_MOVE")
            continue
        x = state.snapshot(t)
        x.pop("candidate_ms")
        x.pop("candidate_ids")
        x["label"] = dict(y, route=targets, traversed=[j <= t for j in steps])
        samples.append(x)
    return dict(samples=samples, events=events)


def scene_job(c, scene, source, expected):
    root = directory(c) / "auxiliary"
    cfg = c["training"]["auxiliary"]
    rng = random.Random(f"{c['seed']}/{scene}/{source}")
    with (root / f"{source}-{scene}.job").open("rb") as f:
        eps = pickle.load(f)
    graph = GeometryGraph.load(c, scene)
    surface = Surface(c, eps[0]["asset"])
    align = Aligner(graph, surface, c["labels"])
    # Cache by complete ordered anchor interval, including its demonstration.
    original = align.connect
    cached = lru_cache(maxsize=6000)(original)
    align.connect = lambda a, b, seq: cached(a, b, tuple(map(tuple, seq)))
    attach = lru_cache(maxsize=5000)(align.attach)
    align.attach = lambda p: attach(tuple(p))
    graph.waypoints = lru_cache(maxsize=1200)(graph.waypoints)
    if len(eps) != expected or any(
        e["scene"] != scene or e["asset"] != eps[0]["asset"] for e in eps
    ):
        raise ValueError("Invalid auxiliary shard")
    strata = cfg["epoch_parts"]
    order = [i for i, n in enumerate(strata) for _ in range(n)]
    rng.shuffle(order)
    rng.shuffle(eps)
    shards = [[] for _ in strata]
    failures = Counter()
    seen = set()
    for e in eps:
        try:
            trace = sparse_trace(graph, align, e, c, rng)
        except AlignmentError as error:
            failures[str(error)] += 1
            continue
        key = (e["text"], tuple(node for _, node in trace["events"]))
        if key in seen:
            failures["DUPLICATE_GRAPH_ROUTE"] += 1
            continue
        part = order[len(seen) % len(order)]
        seen.add(key)
        shards[part].append((e["id"], e["text"], trace))
    counts = []
    for i, rows in enumerate(shards, 1):
        dump(root / f"{source}-{scene}-{i}.pkl", rows)
        counts.append(
            dict(routes=len(rows), states=sum(len(t["samples"]) for _, _, t in rows))
        )
    return dict(
        scene=scene,
        source=source,
        failures=dict(failures),
        epochs=counts,
        aligned=len(seen),
    )


def run(c):
    root = directory(c) / "auxiliary"
    src = read(root / "sources.json")
    if src["settings"] != c["training"]["auxiliary"] or c["seed"] != src["seed"]:
        raise ValueError("Stale auxiliary configuration")
    tasks = sorted(
        (
            (n, scene, source)
            for source in SOURCES
            for scene, n in src["sources"][source]["scenes"].items()
        ),
        reverse=True,
    )
    allowed = set(
        read(Path(c["data"]["memory_root"]).parent / "split_manifest.json")["train"]
    )
    if not all(s in allowed for _, s, _ in tasks):
        raise ValueError("Unexpected auxiliary building")
    summary = []
    with ProcessPoolExecutor(max_workers=c["data"]["workers"]) as pool:
        pending = [
            pool.submit(scene_job, c, scene, source, n) for n, scene, source in tasks
        ]
        for f in as_completed(pending):
            item = f.result()
            print(
                len(summary) + 1,
                len(tasks),
                item["source"],
                item["scene"],
                item["aligned"],
                item["failures"],
                flush=True,
            )
            summary.append(item)
    ordered = sorted(summary, key=lambda x: (x["source"], x["scene"]))
    totals = {
        k: sum(i["aligned"] for i in ordered if i["source"] == k) for k in SOURCES
    }
    if not all(totals.values()):
        raise ValueError("Missing auxiliary source")
    write(root / "alignment.json", dict(totals=totals, shards=ordered))
    print(totals, flush=True)


if __name__ == "__main__":
    run(read(Path(sys.argv[1])))

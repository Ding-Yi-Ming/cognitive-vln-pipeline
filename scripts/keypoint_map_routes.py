"""Rebuild demonstrations from physical references on the actual full graph.

Run with Habitat. Validation geometry is audited separately, never loaded as labels.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from heapq import heappop, heappush
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface
from cognitive_vln.map_policy.route_alignment import Aligner, ordered_match
from keypoint_attach_starts import COUNTS, departure
from keypoint_candidate_sweep import read, references
from keypoint_paths import PointIndex
from keypoint_wait import exit_if_paused
from rxr_fit_pool import jobs

RXR_EVAL = "rxr_en_val_unseen"


def track(e):
    """Keep every dense position and insert each intermediate anchor in order."""
    anchors, loc = e["anchors"], e["locations"]
    if (not e["text"].strip() or len(anchors) < 2 or len(loc) < 2
            or not loc[0] == e["start"] == anchors[0] or anchors[-1] != e["goal"]
            or math.dist(loc[-1], anchors[-1]) > .5):
        raise ValueError(f"Broken raw demonstration {e['id']}")
    # Assign anchors to increasing dense sample indices by minimum total error.
    # A return through the same doorway must not collapse two different visits.
    cost = {0: (0., ())}
    for anchor in anchors[1:-1]:
        best = None
        next_cost = {}
        for i in range(1, len(loc)-1):
            if i-1 in cost and (best is None or cost[i-1] < best):
                best = cost[i-1]
            if best is not None:
                next_cost[i] = best[0] + math.dist(anchor, loc[i])**2, best[1] + (i,)
        cost = next_cost
    if not cost:
        raise ValueError(f"Invalid anchor count for {e['id']}")
    hits = dict(zip(min(cost.values())[1], anchors[1:-1]))
    result = []
    for i, point in enumerate(loc):
        result.append(point)
        if i in hits:
            result.append(hits[i])
    result.append(anchors[-1])
    return result


def fit(links, start, layers, *, shortest=False):
    """Map match without skipping samples. A node may span multiple observations.

    Each layer contains only physically close nodes. Multiple real edges in a
    single layer allow narrow passages with more nodes than reference samples.
    """
    paths = {start: (0., (start,))}
    for layer in layers:
        heap = []
        best = {}

        def relax(u, cost, path):
            if u not in layer:
                return
            moved = u != path[-1]
            if shortest:
                cost += int(moved)
            else:
                cost += layer[u] ** 2 + (.15 * links[path[-1]][u].length if moved else 0.)
            if u not in best or cost < best[u][0]:
                best[u] = cost, path + (u,) if moved else path
                heappush(heap, (cost, u))

        for u, (cost, path) in paths.items():
            relax(u, cost, path)
            for v in links[u]:
                relax(v, cost, path)
        while heap:
            cost, u = heappop(heap)
            if cost != best[u][0]:
                continue
            for v in links[u]:
                relax(v, cost, best[u][1])
        if not best:
            return None
        paths = best
    return min(paths.values())[1]


def expand(index, nodes):
    """Use the executor's actual predecessors, including indirect one-edge moves."""
    walk = [nodes[0]]
    for a, b in zip(nodes, nodes[1:]):
        if a != b:
            walk.extend(index.path(a, b))
    return walk


def certificate(graph, walk, trace, surface, limit):
    """Check every point on the real edge polylines, in both directions in time."""
    path = [graph.xyz[walk[0]]]
    for u, v in zip(walk, walk[1:]):
        path.extend(graph.links[u][v].path[1:])
    # A cheap constructive coupling usually suffices. If it fails, test all
    # monotone couplings with the project's discrete Fréchet decision test.
    i = j = 0
    while True:
        a, b = path[i], trace[j]
        if math.dist(a, b) > limit or surface.distance(a, b) > limit:
            return ordered_match(path, trace, surface, limit)
        if i == len(path)-1 and j == len(trace)-1:
            return True
        _, i, j = min((math.dist(path[p], trace[q]), p, q)
                      for p, q in ((i+1, j), (i, j+1), (i+1, j+1))
                      if p < len(path) and q < len(trace))


def short_move(index, surface, start, e, trace):
    """When both ends quantize to one node, require a real step along the demo."""
    g = index.graph
    delta = np.subtract(e["goal"], e["start"])
    span = np.linalg.norm(delta)
    if span == 0 or span >= 1.:
        return
    options = []
    for v in g.links[start]:
        step = g.xyz[v] - g.xyz[start]
        # Use the original measured displacement, not just the 3 m success
        # circle. A sideways or reversed step must not replace a collapsed move.
        if np.linalg.norm(step - delta) >= span or index.path(start, v) != [v]:
            continue
        if certificate(g, [start, v], trace, surface, .85):
            options.append((np.linalg.norm(step - delta), v))
    if options:
        return [start, min(options)[1]]


def exact_walk(index, surface, trace, start, goal, budget):
    """Exhaust the directed edge and trace product for unresolved trajectories."""
    from cognitive_vln.map_policy.action_alignment import ordered_actions
    g = index.graph

    def moves(u):
        # Every executor path decomposes into these budgeted single edges.
        return {v: SimpleNamespace(hops=(v,)) for v in g.links[u] if index.path(u, v) == [v]}

    graph = SimpleNamespace(xyz=g.xyz, edge=g.edge, waypoints=moves)
    return ordered_actions(graph, surface, trace, start, goal, 1.5, budget, 3.)


def align(index, surface, tree, start, e, budget):
    g = index.graph
    trace = track(e)
    points = np.asarray(trace, dtype=np.float32)
    neighbours = tree.query_ball_point(points, 1.50001)
    cache = {}

    def layer(i, limit):
        candidates = {}
        for j in neighbours[i]:
            u = int(index.rows[j])
            if math.dist(points[i], g.xyz[u]) > limit:
                continue
            if (i, u) not in cache:
                cache[i, u] = surface.distance(points[i], g.xyz[u])
            d = cache[i, u]
            if d <= limit:
                candidates[u] = d
        return candidates

    def record(walk, limit, method):
        error = surface.distance(g.xyz[walk[-1]], e["goal"])
        if (walk[0] != start or not 1 <= len(walk)-1 <= budget or not error < 3.
                or expand(index, walk) != walk):
            raise ValueError("Execution or goal and ordered trace disagree")
        return dict(status="aligned", route=walk, corridor_m=limit, method=method, error_m=error)

    # Prefer the original ordered anchors when every intervening path follows
    # the dense recording. This avoids alternating nearest nodes in a hallway.
    # Each visit, including a return to an earlier anchor, is preserved.
    proposed = [start]
    for q in e["anchors"][1:]:
        candidates = [(surface.distance(g.xyz[index.rows[j]], q), int(index.rows[j]))
                      for j in tree.query_ball_point(q, .85)]
        gap, v = min(candidates, default=(math.inf, None))
        if gap > .85 or not math.isfinite(index.tree(proposed[-1])[0][index.column[v]]):
            break
        proposed.append(v)
    else:
        anchored = expand(index, proposed)
        if 1 < len(anchored) <= budget+1 and certificate(g, anchored, trace, surface, 1.):
            return record(anchored, 1., "anchors")
    reason = "no_corridor"
    for limit in (1., 1.5):
        layers = [layer(i, limit) for i in range(1, len(trace))]
        nodes = fit(g.links, start, layers)
        if nodes is None:
            continue
        walk = expand(index, nodes)
        if len(walk) > budget+1:
            walk = expand(index, fit(g.links, start, layers, shortest=True))
        if len(walk) > budget+1:
            reason = "budget"
            continue
        if len(walk) < 2:
            step = short_move(index, surface, start, e, trace)
            if step is not None:
                return record(step, .85, "short")
            reason = "no_movement"
            break
        if not certificate(g, walk, trace, surface, limit):
            reason = "polyline"
            continue
        return record(walk, limit, "dense")
    if reason != "no_movement":
        exact = exact_walk(index, surface, trace, start, e["goal"], budget)
        if exact:
            if not certificate(g, exact, trace, surface, 1.5):
                raise ValueError("Failed to verify exact alignment")
            return record(exact, 1.5, "ordered_search")
    # Keep goal reachability evidence distinct from demonstration supervision.
    dist = index.tree(start)[0]
    for j in tree.query(e["goal"], k=len(index.rows))[1]:
        if not math.isfinite(dist[j]):
            continue
        u = int(index.rows[j])
        error = surface.distance(g.xyz[u], e["goal"])
        if error < 3.:
            path = [start] if u == start else [start] + index.path(start, u)
            if len(path) <= budget+1:
                loc = e["locations"]
                gaps = [surface.distance(a, b) for a, b in zip(loc, loc[1:])]
                k = int(np.argmax(gaps))
                return dict(status=reason, witness=path, error_m=error, worst_step=k,
                            raw_step_m=math.dist(loc[k], loc[k+1]),
                            surface_step_m=gaps[k] if math.isfinite(gaps[k]) else None)
    raise ValueError(f"No executable witness for {e['id']}")


def scene_job(args):
    sc, cfg, labels, records, out = args
    graph = GeometryGraph.load(cfg, sc)
    index = PointIndex(graph)
    tree = cKDTree(graph.xyz[index.rows])
    surface = Surface(cfg, records[0][1]["asset"])
    aligner = Aligner(graph, surface, labels)
    attach = lru_cache(None)(lambda point: departure(aligner, point)[0])
    cache, grouped = {}, defaultdict(dict)
    for split, e, saved, expected in records:
        exit_if_paused(out)
        eid = e["id"]
        node = attach(tuple(e["start"]))
        if (e["scene"] != sc or saved != {"scene": sc, "start": node}
                or eid in grouped[split] or not e["text"].strip()
                or e["asset"] != records[0][1]["asset"]):
            raise ValueError(f"Misaligned input at {sc}/{split}/{eid}")
        connected = math.isfinite(surface.distance(e["start"], e["goal"]))
        if connected != expected or connected != math.isfinite(surface.distance(graph.xyz[node], e["goal"])):
            raise ValueError(f"Changed component {sc}/{eid}")
        key = (split, node, tuple(map(tuple, e["anchors"])), tuple(map(tuple, e["locations"])))
        if key not in cache:
            if connected:
                row = align(index, surface, tree, node, e, cfg["policy"]["edge_budget"])
            else:
                loc = e["locations"]
                jump = next((i for i, (a, b) in enumerate(zip(loc, loc[1:]))
                             if not math.isfinite(surface.distance(a, b))), None)
                row = dict(status="native_disconnected", first_break=jump)
            cache[key] = row
        grouped[split][eid] = dict(node=node, trajectory=str(e["trajectory"]), **cache[key])
    (out / f"{sc}.json").write_text(json.dumps(grouped, allow_nan=False))
    return sc, {s: Counter(x["status"] for x in items.values()) for s, items in grouped.items()}


def rebuild(folder, out, workers):
    cfg = read(folder / "data/config.json")
    info = read(folder / "graphs.json")
    labels = read(Path("runs/map_point_policy_joint_c8/data/config.json"))["labels"]
    if (Path(cfg["run"]) != folder or cfg["navigation"]["success_m"] != 3
            or cfg["policy"]["edge_budget"] != 117 or labels["anchor_attachment_m"] != .85
            or info["protocol"] != cfg["data"]["surface_protocol"]):
        raise ValueError("Unexpected navigation settings")
    diag = read(folder / "attachment.json")["entries"]
    inputs = {s: read(folder / f"data/{name}-episodes.json")
              for s, name in (("r2r", "train"), ("rxr", "rxr_train"),
                              ("val_seen", "val_seen"), ("val_unseen", "val_unseen"))}
    inputs[RXR_EVAL] = {r["id"]: dict(scene=sc, start=r["node"])
                        for sc, items in read(folder / "rxr/inputs.json").items() for r in items}
    records = defaultdict(list)
    for sc in info["splits"]["train"]:
        records[sc].extend(jobs(sc))
    for split, name in (("val_seen", "val_seen"), ("val_unseen", "r2r"), (RXR_EVAL, "rxr-en")):
        for sc, items in references(cfg, name).items():
            records[sc].extend((split, e) for e in items)
    seen = defaultdict(set)
    stamps = {}
    tasks = []
    for sc, items in sorted(records.items()):
        rows = []
        for split, e in items:
            i = e["id"]
            d = diag[split][i]
            if (d["scene"] != sc or not d["attached"] or d["reachable"] != d["native_connected"]
                    or (sc in info["splits"]["val_unseen"]) != (split in ("val_unseen", RXR_EVAL))
                    or i in seen[split]):
                raise ValueError(f"Inconsistent attachment at {split}/{i}")
            seen[split].add(i)
            rows.append((split, e, inputs[split][i], d["reachable"]))
        stat = (folder / "data" / f"{sc}.graph").stat()
        stamps[sc] = [stat.st_size, stat.st_mtime_ns]
        tasks.append((sc, cfg, labels, rows, out))
    if (records.keys() != info["maps"].keys() or {s: len(ids) for s, ids in seen.items()} != COUNTS
            or any(ids != inputs[s].keys() or ids != diag[s].keys() for s, ids in seen.items())):
        raise ValueError("Incomplete English instruction coverage")
    totals = defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for sc, counts in pool.map(scene_job, tasks):
            for split, count in counts.items():
                totals[split].update(count)
            print(sc, {k: dict(v) for k, v in counts.items()}, flush=True)
    (out / "summary.json").write_text(json.dumps(dict(
        counts=totals, graphs=stamps, complete=str(folder)), indent=2))
    print(dict(totals), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    a = parser.parse_args()
    rebuild(a.folder.resolve(), a.out.resolve(), a.workers)

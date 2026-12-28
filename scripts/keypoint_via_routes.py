"""Multi-leg training tasks on already audited expansion maps. No new map features."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import random

import numpy as np

from cognitive_vln.map_policy.config import read, write
from cognitive_vln.map_policy.geometry_graph import GeometryGraph
from cognitive_vln.map_policy.scale_navigation import LANDMARKS, ROOMS, canonical
from keypoint_augment import normalized
from keypoint_long_routes import first_entry_cost, motion_filter
from keypoint_motion import geometry, instruction
from keypoint_paths import PointIndex, teaching_plan


def marker_names(graph, layout):
    """Each phrase refers to one local cluster of anchored items on this map."""
    from scipy.spatial import cKDTree

    tree = cKDTree(graph.xyz)
    items = defaultdict(list)
    for key in layout["anchors"]:
        _, raw, room, box = layout["objects"][int(key)]
        name = canonical(raw)
        if raw not in LANDMARKS or name in ROOMS | {"door", "window", "carpet", "stairs", "railing"}:
            continue
        label = layout["votes"].get(str(room))
        phrase = name + (" in the " + label if label else "")
        items[phrase].append((room, box[:3]))
    result = defaultdict(list)
    for phrase, anchors in sorted(items.items()):
        # Reject names that could send the agent to opposite ends of the building.
        if any(math.dist(p, q) > 2.4 for _, p in anchors for _, q in anchors):
            continue
        points = [point for _, point in anchors]
        near = {u for room, point in anchors for u in tree.query_ball_point(point, 1.9)
                if layout["owners"][u] == room and u in graph.links}
        for u in sorted(near):
            result[u].append((phrase, points))
    return dict(result)


def clears(graph, path, point, radius=2.4):
    """Distance to the continuous polyline, including the inside of every edge."""
    points = [graph.xyz[path[0]]]
    for a, b in zip(path, path[1:]):
        points.extend(graph.edge(a, b).path[1:])
    if len(points) == 1:
        return math.dist(points[0], point) > radius
    line = np.asarray(points)
    offset = point - line[:-1]
    delta = np.diff(line, axis=0)
    t = ((offset * delta).sum(1) / np.maximum((delta * delta).sum(1), 1.e-12)).clip(0, 1)
    return bool(np.all(np.linalg.norm(offset - t[:, None] * delta, axis=1) > radius))


def landmark_text(labels, variant):
    mid = " and then the ".join(labels[:-1])
    last = labels[-1]
    return (f"Walk to the {mid}. From there, go to the {last} and stop nearby.",
            f"Head over to the {mid}. Continue to the {last} and wait there.",
            f"Go by the {mid} on your way to the {last}. Stop next to it.")[variant]


def phrases(index, names, path, visits):
    """Prove event order and that taking the direct shortcut loses a required visit."""
    graph = index.graph
    result = []
    for j, (t, label) in enumerate(visits):
        points = [x for name, group in names.get(path[t], ()) if name == label for x in group]
        before = path[:1 + (visits[j-1][0] if j else 0)]
        if not points or not all(clears(graph, before, x) for x in points):
            return False
        if j < len(visits)-1:
            a, b = before[-1], path[visits[j+1][0]]
            shortcut = [a, *index.path(a, b)]
            if not all(clears(graph, shortcut, x) for x in points):
                return False
            if j == 0 and len(visits) > 2:
                direct = [a, *index.path(a, path[-1])]
                if not all(clears(graph, direct, x) for x in points):
                    return False
        result.append(label.split(" in the ")[0])
    return len(set(result)) == len(result)


def certify(row, old, graph, index, names):
    """Verify the original assignment, the shortcut, language and the replay budget."""
    src, nodes, stops = row["source"], row["nodes"], set(row["stops"])
    if (src not in ("landmarks", "geometry") or src != old["source"]
            or row["replaces"] != old["id"] or row["id"] != old["id"] + "/via"
            or nodes[-1] != old["nodes"][-1] or row["stops"] != old["stops"]
            or not math.isfinite(row["heading"]) or not 3 <= len(nodes) <= 118
            or len(set(nodes)) != len(nodes) or nodes[0] in stops or nodes[-1] not in stops):
        raise ValueError("Invalid replacement or goal set")
    if index.path(old["nodes"][0], nodes[-1]) != old["nodes"][1:]:
        raise ValueError("Only replace single-selection synthetic examples")
    length = float(index.tree(nodes[0])[0][index.column[nodes[-1]]])
    if length < 12 or abs(row["geodesic"] - length) > 1.e-4:
        raise ValueError("Wrong start-to-goal distance")
    path, end, cost = teaching_plan(graph, tuple(nodes))
    if tuple(nodes) != path or first_entry_cost(path, end, stops) < 2:
        raise ValueError("Direct or unexecutable task")
    if src == "geometry":
        if (row["node"] != nodes[0] or row["minimum_to_entry"] != first_entry_cost(path, end, stops)
                or motion_filter(row, graph, index, max_legs=9)):
            raise ValueError("Invalid motion evidence")
    else:
        visits = row["visits"]
        times = [t for t, _ in visits]
        if (len(times) not in (2, 3) or times != sorted(set(times)) or times[0] <= 0
                or row["variant"] not in (0, 1, 2)
                or times[-1] != len(nodes)-1 or stops.intersection(nodes[:times[-2]+1])
                or not phrases(index, names, nodes, visits)
                or row["text"] != landmark_text([s for _, s in visits], row["variant"])):
            raise ValueError("Invalid ordered marker evidence")
    return cost[0]


def generate_scene(job):
    base, scene, src, rows = job
    g = GeometryGraph.load({"run": str(base)}, scene)
    ix = PointIndex(g)
    rng = random.Random("via-v1/" + scene)
    semantic = src == "landmarks"
    names = marker_names(g, read(base / "data/scale" / scene / "layout.json")) if semantic else {}
    used = {tuple(r["nodes"]) for r in rows}
    singles = [r for r in rows if r["source"] == src and (not semantic or r["nodes"][-1] in names)
               and ix.path(r["nodes"][0], r["nodes"][-1]) == r["nodes"][1:]]
    if not singles:
        return scene, []
    # Retain a mixture of original short and multi-leg synthetic tasks.
    target = math.ceil(len(singles) * (.8 if semantic else .25))
    rng.shuffle(singles)
    starts = sorted({u for r in rows for u in r["nodes"] if g.ids[u].startswith("view/")})
    mids = sorted(names) if semantic else starts
    if not starts or not mids:
        return scene, []
    result = []
    distance = np.stack([ix.tree(u)[0] for u in starts])
    mid_dist = np.stack([ix.tree(u)[0] for u in mids]) if semantic else distance
    columns = [ix.column[u] for u in mids]
    for old in singles:
        if len(result) >= target:
            break
        goal = old["nodes"][-1]
        stops = set(old["stops"])
        end_dist = distance[:, ix.column[goal]]
        possible = np.flatnonzero((end_dist >= 12) & (end_dist <= 30))
        if not len(possible):
            continue
        for attempt in range(100 if semantic else 40):
            j = rng.choice(possible)
            start = starts[j]
            if start in stops:
                continue
            length = float(end_dist[j])
            leg = distance[j, columns]
            last = mid_dist[:, ix.column[goal]]
            options = np.flatnonzero((leg >= 3) & (last >= 3) & (leg + last >= length + .9)
                                     & (leg + last <= length * 1.6))
            if not len(options):
                continue
            k = rng.choice(options)
            if mids[k] in stops:
                continue
            via = [mids[k]]
            if attempt % 4 != 3:
                hop = mid_dist[k, columns]
                extra = np.flatnonzero((hop >= 3) & (last >= 3) & (leg[k] + hop >= leg + .8)
                                       & (hop + last >= last[k] + .8)
                                       & (leg[k] + hop + last <= length * 1.6))
                if len(extra):
                    via.append(mids[rng.choice(extra)])
            nodes, visits = [start], []
            for u in via + [goal]:
                if nodes[-1] == u or not np.isfinite(ix.tree(nodes[-1])[0][ix.column[u]]):
                    break
                nodes.extend(ix.path(nodes[-1], u))
                if semantic:
                    visits.append([len(nodes)-1, rng.choice(names[u])[0]])
            if (nodes[-1] != goal or len(nodes) > 118 or len(set(nodes)) != len(nodes)
                    or tuple(nodes) in used or np.ptp(g.xyz[nodes, 1]) > .55):
                continue
            if sum(g.links[u][v].length for u, v in zip(nodes, nodes[1:])) > length * 1.6:
                continue
            row = dict(id=old["id"] + "/via", replaces=old["id"], source=src, nodes=nodes,
                       stops=old["stops"], heading=old["heading"], geodesic=length)
            if semantic:
                if stops.intersection(nodes[:visits[-2][0]+1]):
                    continue
                if not phrases(ix, names, nodes, visits):
                    continue
                variant = rng.randrange(3)
                row.update(visits=visits, variant=variant,
                           text=landmark_text([s for _, s in visits], variant))
            else:
                legs = geometry(g, nodes, row["heading"], max_legs=9)
                if not legs:
                    continue
                row.update(node=start, minimum_to_entry=2, legs=legs, text=instruction(legs, rng.randrange(2)))
                if motion_filter(row, g, ix, max_legs=9):
                    continue
            path, end, cost = teaching_plan(g, tuple(nodes))
            required = first_entry_cost(path, end, stops)
            if path != tuple(nodes) or required < 2:
                continue
            if not semantic:
                row["minimum_to_entry"] = required
            row["cost"] = cost[0]
            row["entry_cost"] = required
            if certify(row, old, g, ix, names) != row["cost"]:
                raise ValueError("Teaching plan changed during replay")
            used.add(tuple(nodes))
            result.append(row)
            break
    return scene, result

def generate(base, out, workers, sample=0):
    scenes = base / "data/scale"
    roster = read(base / "english-pool/english.json")
    blocked = set(roster["train"]) | set(roster["unseen"])
    commands = read(base / "commands.json")
    known = {normalized(r["text"]) for rows in commands.values() for r in rows}
    jobs = []
    for manifest, src in (("replay", "landmarks"), ("extra", "geometry")):
        ids = sorted(r["scene"] for r in read(scenes / (manifest + ".json"))["scenes"])
        for s in ids[:sample or None]:
            if s in blocked or s[6:] in blocked or s not in commands:
                raise ValueError("Unexpected training split")
            jobs.append((base, s, src, commands[s]))
    if len({s for _, s, _, _ in jobs}) != len(jobs):
        raise ValueError("Building overlap")
    counts, costs, dataset = Counter(), Counter(), {}
    with ProcessPoolExecutor(workers) as pool:
        for k, (scene, rows) in enumerate(pool.map(generate_scene, jobs), 1):
            keep = []
            for r in rows:
                t = normalized(r["text"])
                if t in known:
                    continue
                known.add(t)
                keep.append(r)
                counts[r["source"]] += 1
                costs[r["cost"]] += 1
            if keep:
                dataset[scene] = keep
            if k % 25 == 0:
                print(k, dict(counts), flush=True)
    stats = dict(split="train", base=str(base), counts=dict(counts), costs=dict(costs),
                 reviewed=len(jobs), buildings=len(dataset), sample=sample)
    if not sample and (len(jobs) != 665 or set(counts) != {"geometry", "landmarks"}):
        raise ValueError("Unexpected expansion roster or missing supervision")
    print(stats, flush=True)
    out.mkdir()
    write(out / "config.json", dict(read(base / "config.json"), run=str(out)))
    write(out / "commands.json", dataset)
    write(out / "coverage.json", stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--sample", type=int, default=0, help="Probe this many buildings per source")
    args = parser.parse_args()
    generate(args.base.resolve(strict=True), args.out.resolve(), args.workers, args.sample)

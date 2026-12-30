"""Training-only minimal pairs on the physical graph, with no region names or IDs."""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from keypoint_direction_cases import right, rotation
from keypoint_paths import PointIndex
from keypoint_turn_pairs import APPROACH, FIRST_TURN
from keypoint_wait import exit_if_paused


# Localizable, countable furniture and landmarks with audited object rows.
NAMES = set("""chair|cabinet|table|picture|plant|sofa|shelf|bed|counter|toilet|nightstand|lamp|armchair|desk|bench|stool|sink|trash can|coffee table|dining chair|bathtub|fireplace|side table|television|mirror|dresser|ottoman|painting|refrigerator|dining table|bookshelf|office chair|wardrobe|sculpture|stove|rack|oven|table lamp|washing machine|tv stand|dishwasher|exercise machine|pool table|piano|vanity|storage cabinet|clothes dryer|floor lamp|treadmill|radiator|speaker|bar chair|vase|curtain|statue|potted plant""".split("|"))
OBJECT = (
    "Go to the closest {noun} and stop next to it.",
    "Walk over to the nearest {noun} and wait there.",
    "Stop beside the nearest {noun}.",
    "Find the closest {noun}. Walk to it and stop.",
)
SIDE = (
    "Go to the nearest {noun} on your {side} and stop beside it.",
    "Walk over to the closest {noun} to your {side} and wait there.",
    "Find the nearest {noun} on your {side}. Stop next to it.",
)
MOVE = (
    "Take a {side} and go about {d} meters, then wait.",
    "Face {side}. Move ahead roughly {d} metres and stop.",
    "Turn to the {side} and stop after about {d} meters.",
)


def inventory(config, train, out):
    # Read the same unencoded objects and the same approach links as the policy.
    from keypoint_model import GeometryGraph, GraphInputs

    data = {}
    for scene in train:
        exit_if_paused(out)
        source = GraphInputs(config, scene)
        graph = GeometryGraph.load(config, scene)
        m = source.memory(graph, "cpu")
        if graph.ids != m.ids:
            raise ValueError("Action map and object directory disagree")
        links = defaultdict(set)
        for o, p in m.links[:, m.link_features[:, -1].bool()].T.tolist():
            links[o].add(p)
        objects = {}
        for o in ((m.kind == 1) & m.valid).nonzero().flatten().tolist():
            text = source.d["records"]["texts"][o]
            match = re.search(r"(?mi)^Name: (.+)\.$", text)
            if not match:
                continue
            name = match[1].lower().strip()
            if name in NAMES:
                objects[o] = dict(name=name, id=m.ids[o], xyz=m.xyz[o].tolist(), links=sorted(links[o]))
        data[scene] = objects
    (out / "objects.json").write_text(json.dumps(data, allow_nan=False))


def path_check(index, surface, counts):
    g = index.graph

    @lru_cache(None)
    def edge(u, v):
        pts = g.edge(u, v).path
        if len(pts) < 2 or math.dist(g.xyz[u], pts[0]) > 1e-4 or math.dist(g.xyz[v], pts[-1]) > 1e-4:
            raise ValueError("Directed edge endpoints do not match")
        for a, b in zip(pts, pts[1:]):
            length = math.dist(a, b)
            d = surface.distance(a, b)
            if not math.isfinite(d) or abs(d - length) > .02:
                return False
            for x in np.linspace(a, b, max(2, math.ceil(length / .1) + 1), dtype=np.float32):
                if not surface.pf.is_navigable(x, .08):
                    return False
        return True

    @lru_cache(1024)
    def path(u, v):
        if u == v or not math.isfinite(index.tree(u)[0][index.column[v]]):
            return None
        points = [u, *index.path(u, v)]
        if len(points) > 118 or points[-1] != v:
            return None
        if not all(edge(a, b) for a, b in zip(points, points[1:])):
            counts["rejected_off_mesh"] += 1
            return None
        return points

    return path


def approach(index, xyz, tree, path, pivot, heading):
    """Check an incoming leg independently of the two branches at the junction."""
    pos = np.asarray(index.graph.xyz[pivot])
    f = np.array([heading[0], 0., heading[1]])
    error, i = tree.query(pos - 4 * f)
    if error > .42:
        return None
    start = int(index.rows[i])
    if index.tree(start)[0][index.column[pivot]] > 4.65:
        return None
    steps = path(start, pivot)
    if not steps:
        return None
    offset = np.array([p for u, v in zip(steps, steps[1:])
                       for p in index.graph.edge(u, v).path]) - xyz[i]
    last = offset[-1] - offset[-2]
    if (np.abs(offset[:, 1]).max() > .28 or np.diff(offset @ f).min() < -.16
            or np.abs(offset @ np.cross(f, [0, 1, 0])).max() > .6
            or last @ f <= .86 * np.linalg.norm(last)):
        return None
    return start


def straight_pairs(index, path, rng, limit):
    """Swap only the direction word of a turn command, then reverse the body frame."""
    xyz = np.asarray(index.graph.xyz)[index.rows]
    tree = cKDTree(xyz)
    angles = np.arange(12) * math.pi / 12
    rays = np.stack([np.cos(angles), np.zeros(12), np.sin(angles)], 1)
    emitted = 0
    for i in rng.permutation(len(xyz)):
        start = int(index.rows[i])
        original = emitted
        for d in rng.permutation([4, 5, 6]):
            offsets = np.stack([-rays, rays], axis=1) * d
            errors, cols = tree.query(xyz[i] + offsets)
            for k in np.argsort(errors.max(1)):
                if errors[k].max() > .45:
                    break
                ends = [int(index.rows[j]) for j in cols[k]]
                valid = True
                for j, end in enumerate(ends):
                    distance = index.tree(start)[0][index.column[end]]
                    if distance > d + .65:
                        valid = False
                        break
                    steps = path(start, end)
                    if not steps:
                        valid = False
                        break
                    pts = [p for u, v in zip(steps, steps[1:]) for p in index.graph.edge(u, v).path]
                    delta = np.asarray(pts) - xyz[i]
                    along = delta @ (offsets[k, j] / d)
                    if (np.abs(delta[:, 1]).max() > .28 or np.diff(along).min() < -.16
                            or np.abs(delta @ np.cross(rays[k], [0, 1, 0])).max() > .6):
                        valid = False
                        break
                if not valid:
                    continue
                forward = -right(rays[k, [0, 2]])
                template = str(rng.choice(MOVE))
                texts = [template.format(side=side, d=d) for side in ("left", "right")]
                for h, targets in ((forward, ends), (-forward, ends[::-1])):
                    yield dict(kind="straight_turn", start=start, rotation=rotation(h), via=[],
                               texts=texts, ends=targets, stops=[[v] for v in targets])
                    origin = approach(index, xyz, tree, path, start, h)
                    if origin is not None:
                        turn = str(rng.choice(["straight", "left", "right"]))
                        if turn == "straight":
                            prefix, initial = str(rng.choice(APPROACH)), h
                        else:
                            prefix = str(rng.choice(FIRST_TURN)).format(way=turn)
                            initial = right(h) if turn == "left" else -right(h)
                        yield dict(kind="via_" + turn, start=origin, rotation=rotation(initial),
                                   via=[start], texts=[prefix + " " + t for t in texts],
                                   ends=targets, stops=[[v] for v in targets])
                emitted += 1
                if emitted == limit:
                    return
                break
            if emitted != original:
                break


def compatible_pairs(candidates, names, positions, side):
    """Choose separated destinations. Same-name trials require an unambiguous left and right."""
    if side:
        grouped = defaultdict(list)
        for row in candidates:
            grouped[names[row[0]]].append(row)
        groups = grouped.values()
    else:
        groups = [candidates]
    for rows in groups:
        for i, (a, u) in enumerate(rows):
            for b, v in rows[i+1:]:
                if (names[a] == names[b]) != side or u == v:
                    continue
                if np.linalg.norm(positions[a] - positions[b]) < 6.4:
                    continue
                yield a, b


def object_pairs(index, objects, path, rng, limit):
    """Keep both routes, pose and sentence frame matched across a noun or side change."""
    if len(objects) < 2:
        return
    g = index.graph
    xyz = np.asarray(g.xyz, dtype=float)
    names = [r["name"] for r in objects]
    positions = np.asarray([r["xyz"] for r in objects])
    same = np.equal.outer(names, names)
    approaches = []
    for o in objects:
        if g.ids[o["row"]] != o["id"]:
            raise ValueError("Stale object row")
        approaches.append([u for u in o["links"] if u in index.column
                           and -.15 <= o["xyz"][1]-xyz[u, 1] <= 2.25
                           and np.linalg.norm((xyz[u]-o["xyz"])[[0, 2]]) <= 1.65])
    used = Counter()
    for start in rng.permutation(index.rows)[:max(900, 6 * limit)].tolist():
        offset = positions - xyz[start]
        dist = np.linalg.norm(offset[:, [0, 2]], axis=1)
        floor = (offset[:, 1] >= -.15) & (offset[:, 1] <= 2.25)
        candidates = np.flatnonzero(floor & (dist >= 4.4) & (dist <= 15.))
        if len(candidates) < 2:
            continue
        costs = index.tree(start)[0]
        choices = {}
        for k in rng.permutation(candidates).tolist():
            stops = [u for u in approaches[k] if abs(xyz[u, 1]-xyz[start, 1]) <= .35
                     and 3.3 <= costs[index.column[u]] <= min(20., 1.55*dist[k]+1)]
            if stops:
                choices[k] = min(stops, key=lambda u: costs[index.column[u]])
        if len(choices) < 2:
            continue
        for side in (True, False):
            if used[side] >= limit:
                continue
            for a, b in compatible_pairs(list(choices.items()), names, positions, side):
                ends = [choices[a], choices[b]]
                if np.linalg.norm(xyz[ends[0]] - xyz[ends[1]]) < 6.2:
                    continue
                unit = offset[[a, b]][:, [0, 2]] / dist[[a, b], None]
                lateral = unit[1] - unit[0]
                if np.linalg.norm(lateral) < 1.2:
                    continue
                if side:
                    lateral /= np.linalg.norm(lateral)
                    if np.min((xyz[ends] - xyz[start])[:, [0, 2]] @ lateral * [-1, 1]) < 1.25:
                        continue
                    heading = -right(lateral)
                else:
                    angle = rng.uniform(-math.pi, math.pi)
                    heading = np.array([math.cos(angle), math.sin(angle)])
                for key, sign in ((a, -1), (b, 1)):
                    contenders = same[key] & (np.abs(offset[:, 1]-offset[key, 1]) < 2.)
                    contenders[key] = False
                    if side:
                        contenders &= (offset[:, [0, 2]] @ lateral) * sign >= -.15
                    if np.any(contenders & (dist < dist[key]+1.)):
                        break
                else:
                    paths = [path(start, end) for end in ends]
                    if any(p is None or np.abs(xyz[p, 1] - xyz[start, 1]).max() > .45 for p in paths):
                        continue
                    pattern = str(rng.choice(SIDE if side else OBJECT))
                    texts = [pattern.format(noun=names[obj], side=word)
                             for obj, word in ((a, "left"), (b, "right"))]
                    yield dict(kind="object_side" if side else "object", start=start,
                               rotation=rotation(heading), via=[], texts=texts, ends=ends,
                               objects=[objects[k]["row"] for k in (a, b)], stops=[[v] for v in ends])
                    used[side] += 1
                    break
            if used[side] >= limit and used[not side] >= limit:
                return
        if used[False] >= limit and used[True] == 0 and not any(same.sum(1) >= 2):
            return


def build_scene(job):
    from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface

    scene, seed, cfg, objects, forks, out = job
    exit_if_paused(out)
    rng = np.random.default_rng(seed)
    idx = PointIndex(GeometryGraph.load(cfg, scene))
    mesh = Surface(cfg, f"mp3d/{scene}/{scene}.glb")
    counts = Counter()
    path = path_check(idx, mesh, counts)
    pairs = []
    for site in forks:
        labels = {site[k]: site[k+"_stops"] for k in ("left", "right")}
        for pair in site["pairs"]:
            for end in pair["ends"]:
                nodes = [pair["start"], *pair["via"], end]
                if not all(path(u, v) for u, v in zip(nodes, nodes[1:])):
                    raise ValueError("Previously checked fork no longer executable")
            pairs.append(dict(**pair, stops=[labels[v] for v in pair["ends"]]))
    pairs.extend(straight_pairs(idx, path, rng, 700))
    objs = [dict(row=int(k), **v) for k, v in objects.items()]
    pairs.extend(object_pairs(idx, objs, path, rng, 850))
    counts.update(p["kind"] for p in pairs)
    return scene, pairs, counts


def build(base, out, forks, workers):
    from multiprocessing import get_context

    cfg = json.loads((base / "data/config.json").read_text())
    split = json.loads((base / "english-original.json").read_text())
    train = sorted(split["train"])
    if not train or set(train) & set(split["unseen"]):
        raise ValueError("Training split violation")
    if forks is None:
        inventory(cfg, train, out)
        return
    objects = json.loads((out / "objects.json").read_text())
    verified = json.loads(forks.read_text())["train"]
    if sorted(objects) != train or set(verified) - set(train):
        raise ValueError("Foreign scenes in training inputs")
    tasks = [(sc, 3019+i, cfg, objects[sc], verified.get(sc, []), out)
             for i, sc in enumerate(train)]
    counts = Counter()
    data = {}
    with get_context("spawn").Pool(workers) as pool:
        for scene, rows, stats in pool.imap(build_scene, tasks):
            exit_if_paused(out)
            counts.update(stats)
            if rows:
                data[scene] = rows
            print(scene, len(rows), dict(stats), flush=True)
    print(len(data), sum(map(len, data.values())), dict(counts), flush=True)
    (out / "spatial.json").write_text(json.dumps(dict(counts=counts, train=data), allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--forks", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    build(**vars(parser.parse_args()))

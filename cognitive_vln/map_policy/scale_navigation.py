"""Training-only ScaleVLN routes on HM3DSem. Build each map before reading any episode."""

import json
import math
import re
from collections import Counter, defaultdict
from functools import cache, lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .action_alignment import action_chains
from .config import action_budget, directory, read, write
from .geometry_graph import Edge, GeometryGraph, Surface
from .instruction_quality import opening, stair_cue
from .replay import check_trace, dump, trace_route
from .targets import arc, interpolate

# These aliases only check the source text. Never add clues from it to a map.
FAMILIES = {
    "door": ("door", "door frame", "doorway", "double doors", "doors"),
    "sofa": ("sofa", "couch", "sectional", "loveseat"),
    "picture": ("picture", "painting", "artwork", "photo", "pictures", "paintings"),
    "stairs": (
        "steps",
        "step",
        "stairs",
        "stairway",
        "staircase",
        "stairwell",
        "stair",
    ),
    "television": ("tv", "television", "tv stand"),
    "counter": ("counter", "countertop", "kitchen counter", "kitchen island", "island"),
    "table": ("table", "coffee table", "dining table", "side table", "end table"),
    "chair": ("chair", "chairs", "armchair", "dining chair", "office chair"),
    "cabinet": ("cabinet", "cabinets", "kitchen cabinet", "bathroom cabinet"),
    "refrigerator": ("fridge", "refrigerator"),
    "shelf": ("shelf", "shelves", "bookshelf", "bookcase"),
    "carpet": ("rug", "carpet"),
}
NAMES = {v: k for k, vs in FAMILIES.items() for v in vs}
ROOMS = {
    "kitchen",
    "bedroom",
    "bathroom",
    "living room",
    "laundry room",
    "garage",
    "dining room",
    "office",
    "rec room",
}
LANDMARKS = (
    set(NAMES)
    | ROOMS
    | {
        "bed",
        "toilet",
        "sink",
        "oven",
        "stove",
        "microwave",
        "bathtub",
        "shower",
        "mirror",
        "plant",
        "dresser",
        "bench",
        "desk",
        "window",
        "fireplace",
        "piano",
        "pool",
        "lamp",
        "closet",
        "railing",
        "bar",
        "vanity",
        "towel",
    }
)
MENTIONS = re.compile(
    r"\b(?:"
    + "|".join(re.escape(x) for x in sorted(LANDMARKS, key=lambda k: (-len(k), k)))
    + r")\b"
)


def canonical(word):
    return NAMES.get(word, word)


def heading_ok(cue, degrees):
    return {
        "left": -160 <= degrees <= -30,
        "right": 30 <= degrees <= 160,
        "around": abs(degrees) >= 125,
        "forward": abs(degrees) <= 45,
        None: True,
    }[cue]


def physical_graph(c, raw, surface):
    # ScaleVLN is z up. The released poses use the ground as origin.
    pf = surface.pf
    rows = raw["connectivity"]
    xyz, ids, index = [], [], {}
    for r in rows:
        if not r["included"]:
            continue
        x, y, z = r["pose"][3:12:4]
        p = (x, z, -y)
        snapped = pf.snap_point(p)
        if not math.dist(p, snapped) <= 0.20:
            continue
        name = r["image_id"]
        if name in index:
            raise ValueError("Repeated viewpoint")
        index[name] = len(ids)
        ids.append("view/" + name)
        xyz.append(list(snapped))
    paths, arcs = {}, {}
    for r in rows:
        source = r["image_id"]
        if source not in index:
            continue
        if len(r["unobstructed"]) != len(rows):
            raise ValueError("Connectivity rows")
        for ok, other in zip(r["unobstructed"], rows):
            dest = other["image_id"]
            if not ok or dest not in index or source == dest:
                continue
            a, b = index[source], index[dest]
            u, v = xyz[a], xyz[b]
            length = surface.distance(u, v)
            if not 0.3 <= length <= 1.35 * math.dist(u, v) + 0.2:
                continue
            if (b, a) in paths:
                nodes = paths[b, a][::-1]
                for i, j in zip(nodes, nodes[1:]):
                    rev = arcs[j, i]
                    arcs[i, j] = Edge(rev.path[::-1], rev.length)
                paths[a, b] = nodes
                continue
            line = np.asarray(surface.request.points)
            offsets = arc(line)
            if abs(offsets[-1] - length) > 1.0e-3:
                raise ValueError("Invalid NavMesh length")
            # Subdivide long arcs into actions the existing <=3 m policy can execute.
            parts = math.ceil(length / 1.55)
            points = interpolate(line, offsets, np.linspace(0, offsets[-1], parts + 1))
            pts = [u] + [list(pf.snap_point(p)) for p in points[1:-1]] + [v]
            segments = []
            for p, q in zip(pts, pts[1:]):
                dist = surface.distance(p, q)
                if (
                    not 0.3 <= dist <= c["candidates"]["radius_m"]
                    or math.dist(p, q) < 0.3
                ):
                    break
                poly = [list(k) for k in surface.request.points]
                # A successful NavMesh query can snap to a different surface.
                # Discard the whole connection before introducing any subnodes.
                if (len(poly) < 2 or math.dist(poly[0], p) > 1e-4
                        or math.dist(poly[-1], q) > 1e-4):
                    break
                segments.append(Edge(poly, dist))
            if (
                len(segments) != parts
                or abs(sum(e.length for e in segments) - length) > 0.08
            ):
                continue
            nodes = [a]
            for j, p in enumerate(pts[1:-1]):
                nodes.append(len(ids))
                ids.append(f"link/{a}/{b}/{j}")
                xyz.append(p)
            nodes.append(b)
            for i, j, edge in zip(nodes, nodes[1:], segments):
                arcs[i, j] = edge
            paths[a, b] = nodes
    g = GeometryGraph(
        np.asarray(xyz, dtype="f"), ids, list(range(len(ids))), c["candidates"]
    )
    for (u, v), edge in arcs.items():
        g.add(u, v, edge)
    return g, index, paths


def semantic_layout(raw, graph):
    # Use official membership for objects. A geometry point is assigned only
    # when supported by a local floor patch or nearby same-level object.
    floor, objects = [], []
    counts = Counter()
    for key, (name, room) in raw["labels"].items():
        name = name.strip().lower()
        if name in ("door", "door frame"):
            counts["doors"] += 1
        if key not in raw["boxes"]:
            continue
        box = raw["boxes"][key]
        if len(box) != 6 or not np.isfinite(box).all() or min(box[3:]) < 0:
            raise ValueError("Invalid semantic bounds")
        if name == "floor":
            floor.append((room, box))
        elif name not in (
            "wall",
            "ceiling",
            "unknown",
            "unlabeled",
            "void",
            "floor mat background",
            "",
        ):
            objects.append((key, name, room, box))
            if name in ("door", "door frame"):
                counts["doors_kept"] += 1
    xyz = graph.xyz
    owner = np.full(len(xyz), -1)
    best = np.full(len(xyz), np.inf)
    for rid, box in floor:
        gap = np.abs(xyz - box[:3]) - np.array(box[3:]) / 2
        valid = (gap <= [0.18, 0.30, 0.18]).all(axis=1)
        dist = np.linalg.norm(xyz[:, [0, 2]] - np.asarray(box)[[0, 2]], axis=1)
        score = dist + 4 * np.maximum(0, gap[:, 1])
        take = valid & (score < best)
        owner[take] = rid
        best[take] = score[take]
    counts["floor_support"] = int((owner >= 0).sum())
    floor_owner = owner.copy()
    tree = cKDTree(xyz)
    near = np.full(len(xyz), np.inf)
    attached = {}
    for i, (_, name, r, box) in enumerate(objects):
        if name in ("door", "door frame") or canonical(name) == "stairs":
            continue
        for p in tree.query_ball_point(box[:3], 2.1):
            height = box[1] - xyz[p, 1]
            dist = math.hypot(xyz[p, 0] - box[0], xyz[p, 2] - box[2])
            if -0.1 <= height <= 1.9 and dist < near[p] and dist <= 1.7:
                near[p] = dist
                if floor_owner[p] < 0:
                    owner[p] = r
    for i, (_, name, r, box) in enumerate(objects):
        close = [
            (math.dist(xyz[p], box[:3]), p)
            for p in tree.query_ball_point(box[:3], 2.3)
            if owner[p] == r and -0.15 <= box[1] - xyz[p, 1] <= 2.1
        ]
        if close:
            attached[i] = min(close)[1]
    counts.update(
        geometry=len(owner),
        assigned=int((owner >= 0).sum()),
        objects=len(objects),
        anchors=len(attached),
    )
    rooms = sorted({int(i) for i in owner if i >= 0} | {o[2] for o in objects})
    votes = {k: v for k, v in raw["rooms"].items() if int(k) in rooms and v in ROOMS}
    return {
        "owners": owner.tolist(),
        "rooms": rooms,
        "votes": votes,
        "objects": objects,
        "anchors": attached,
        "stats": dict(counts),
    }


def landmark_index(graph, layout):
    evidence = defaultdict(list)
    for _, name, r, box in layout["objects"]:
        pos = box[:3]
        evidence[canonical(name)].append(pos)
        room = layout["votes"].get(str(r))
        if room:
            evidence[room].append(pos)
    for p, r in zip(graph.xyz, layout["owners"]):
        room = layout["votes"].get(str(r))
        if room:
            evidence[room].append(p)
    trees = {k: cKDTree(points) for k, points in evidence.items()}

    @cache
    def near(key, node):
        if key not in trees:
            return math.inf
        d, _ = trees[key].query(graph.xyz[node])
        return float(d)

    return near


def review(text, h, nodes, graph, near):
    clauses = [s.strip() for s in text.lower().split(".") if s.strip()]
    if (
        not clauses
        or len(clauses) != len(set(clauses))
        or len(text.split()) < 8
        or len(text.split()) > 95
    ):
        return "wording"
    p = graph.xyz[nodes]
    d = p[1] - p[0]
    delta = (math.degrees(math.atan2(d[0], -d[2]) - h) + 180) % 360 - 180
    if not heading_ok(opening(clauses[0]), delta):
        return "initial_turn"
    cue = stair_cue(text)
    if cue:
        signed = (1 if cue == "up" else -1) * p[:, 1]
        if (signed - np.minimum.accumulate(signed)).max() < 0.55:
            return "stairs"
    # Reject a second, unverified elevation event or a silent floor change.
    elif np.ptp(p[:, 1]) > 1.6 or any(stair_cue(s) for s in clauses):
        return "floor_change"
    names = [canonical(w) for w in MENTIONS.findall(clauses[-1])]
    if not names or near(names[-1], nodes[-1]) > 2.8:
        return "goal_evidence"
    words = [canonical(w) for w in MENTIONS.findall(text)]
    if len(set(words)) < 2:
        return "few_landmarks"
    if any(min(near(key, i) for i in nodes) > 3.5 for key in set(words)):
        return "missing_landmark"
    # Preserve clause order, allowing nearby descriptions to refer to one spot.
    at = 0
    for clause in clauses:
        for word in MENTIONS.findall(clause):
            while at < len(nodes) and near(canonical(word), nodes[at]) > 3.5:
                at += 1
            if at == len(nodes):
                return "order"
    return ""


class Witness:
    """Supply the existing CE labeler with an exact, already aligned demonstration."""

    def __init__(self, surface, graph, nodes, indices):
        self.surface = surface
        self.graph = graph
        self.nodes = nodes
        self.indices = indices

    def attach(self, point):
        if math.dist(point, self.graph.xyz[self.nodes[0]]) > 1.0e-4:
            raise ValueError("Wrong spawn")
        return self.nodes[0]

    def demonstration(self, e, start, budget, radius):
        from .route_alignment import AlignmentError

        choices = action_chains(self.nodes, self.graph.waypoints)
        if not choices[0] or len(self.nodes) - 1 > budget:
            raise AlignmentError("NO_EXECUTABLE_ROUTE")
        return self.nodes, self.indices, choices, ""


def source_routes(source, scene):
    """Keep a stable link to the source row across filtering and sharding."""
    with source.open() as rows:
        for i, line in enumerate(rows):
            path, h, raw_text = json.loads(line)
            if len(path) < 2 or not math.isfinite(h) or not raw_text.strip():
                raise ValueError(f"Invalid ScaleVLN row {scene}/{i}")
            yield f"scale/{scene}/{i}", path, h, " ".join(raw_text.lower().split())


def replay_routes(c, source, scene, graph, index, paths, surface, layout):
    near = landmark_index(graph, layout)
    seen = set()
    audit = Counter()
    records = []
    proof = []
    xyz = graph.xyz
    radius = c["navigation"]["success_m"]
    tree = cKDTree(xyz)

    @cache
    def hits(i):
        return frozenset(
            j
            for j in tree.query_ball_point(xyz[i], radius + 0.01)
            if surface.distance(xyz[j], xyz[i]) < radius
        )

    graph.waypoints = lru_cache(maxsize=2048)(graph.waypoints)
    budget = action_budget(c)
    for key, path, h, text in source_routes(source, scene):
        identity = tuple(path), h, text
        if identity in seen:
            audit["duplicate"] += 1
            continue
        seen.add(identity)
        original = [index.get(n) for n in path]
        parts = [paths.get((a, b)) for a, b in zip(original, original[1:])]
        if None in original or None in parts:
            audit["off_graph"] += 1
            continue
        if len(set(original)) != len(path):
            audit["repeated_view"] += 1
            continue
        nodes = [original[0]]
        indices = [0]
        for part in parts:
            nodes.extend(part[1:])
            indices.append(len(nodes) - 1)
        if len(nodes) < 3:
            audit["short"] += 1
            continue
        if len(nodes) - 1 > budget:
            audit["over_budget"] += 1
            continue
        if nodes[0] in hits(nodes[-1]):
            audit["already_at_goal"] += 1
            continue
        reason = review(text, h, nodes, graph, near)
        if reason:
            audit[reason] += 1
            continue
        loc = [xyz[nodes[0]].tolist()]
        for i, j in zip(nodes, nodes[1:]):
            loc.extend(graph.edge(i, j).path[1:])
        e = {
            "start": loc[0],
            "goal": loc[-1],
            "locations": loc,
            "rotation": [0.0, -math.sin(h / 2), 0.0, math.cos(h / 2)],
        }
        trace = trace_route(
            graph, Witness(surface, graph, nodes, indices), e, c, training=True
        )
        if trace["invalid"]:
            audit[trace["invalid"]] += 1
            continue
        goals_hit = hits(nodes[-1])
        check_trace(graph, trace, goals_hit, budget)
        records.append((key, text, trace, goals_hit))
        proof.append((key, path, h, text))
    return records, proof, dict(audit)


def process(job):
    c, root, scene = job
    src = root / scene
    raw = read(src / "map.json")
    if raw["scene"] != scene or Path(raw["mesh"]).parent.name != scene:
        raise ValueError("Wrong map")
    surface = Surface(c, str(Path(raw["mesh"]).with_suffix(".glb")))
    graph, index, paths = physical_graph(c, raw, surface)
    layout = semantic_layout(raw, graph)
    stats = layout["stats"]
    if (
        stats["assigned"] < 0.55 * len(graph.xyz)
        or stats["anchors"] < 5
        or stats.get("floor_support", 0) < 0.30 * len(graph.xyz)
    ):
        return {"scene": scene, "excluded": "low_map_support", "stats": stats}
    out = directory(c)
    dest = out / "scale" / scene
    dest.mkdir(exist_ok=True, parents=True)
    dump(out / (scene + ".graph"), graph)
    write(dest / "layout.json", layout)
    records, proof, skipped = replay_routes(
        c, src / "episodes.jsonl", scene, graph, index, paths, surface, layout
    )
    dump(dest / "traces.pkl", records)
    write(dest / "proof.json", proof)
    result = {
        "scene": scene,
        "stats": stats,
        "skipped": skipped,
        "routes": len(records),
        "states": sum(len(v[2]["samples"]) for v in records),
    }
    print(scene, len(records), result["states"], flush=True)
    return result

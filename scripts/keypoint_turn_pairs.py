"""Generate paired English instructions from validated forks in training buildings."""

import argparse
import json
import math
import random
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from keypoint_direction_cases import right, rotation, sites


# Wording for training only. The paired alternatives differ by one direction word.
APPROACH = (
    "Go straight for about four meters.",
    "Walk forward roughly 4 meters.",
    "Continue ahead for around four metres.",
)
FIRST_TURN = (
    "First take a {way} and walk about four meters.",
    "Face {way} and move forward roughly 4 meters.",
    "Turn {way} and continue ahead for around four metres.",
)
FINISH = (
    "Take a {way} and wait about four meters ahead.",
    "Turn to your {way}, walk roughly 4 meters and wait there.",
    "Go about four metres to the {way} and stop there.",
    "Make a {way} turn and stop after walking about four meters.",
)


def instruction_pairs(site, rng):
    """Pair reciprocal starts and the same turn after three different approaches."""
    s, p = site["start"], site["pivot"]
    f = np.array(site["forward"])
    a, b = site["left"], site["right"]
    if len({a, b, p, s}) != 4 or not math.isclose(float(f @ f), 1., abs_tol=1e-6):
        raise ValueError("Invalid fork")
    final = rng.choice(FINISH)
    initial = rng.choice(FIRST_TURN)
    for name, heading, prefix, ends in (
        ("direct", f, "", (a, b)),
        ("reverse", -f, "", (b, a)),
        ("straight", f, rng.choice(APPROACH), (a, b)),
        ("left", right(f), initial.format(way="left"), (a, b)),
        ("right", -right(f), initial.format(way="right"), (a, b)),
    ):
        texts = [(prefix + " " + final.format(way=side)).strip() for side in ("left", "right")]
        yield dict(kind=name, start=s if prefix else p, rotation=rotation(heading),
                   via=[p] if prefix else [], texts=texts, ends=ends)


def checked_forks(index, surface, candidates, counts):
    """Validate both executed legs and derive all acceptable stop IDs on the mesh."""
    graph = index.graph

    @lru_cache(None)
    def valid_edge(u, v):
        pts = graph.edge(u, v).path
        if (len(pts) < 2 or math.dist(pts[0], graph.xyz[u]) > 1e-4
                or math.dist(pts[-1], graph.xyz[v]) > 1e-4):
            raise ValueError("Inconsistent graph edge")
        for a, b in zip(pts, pts[1:]):
            length = math.dist(a, b)
            distance = surface.distance(a, b)
            if not math.isfinite(distance) or abs(distance - length) > .02:
                return False
            for xyz in np.linspace(a, b, max(2, math.ceil(length / .1) + 1), dtype=np.float32):
                if not surface.pf.is_navigable(xyz, .08):
                    return False
        return True

    @lru_cache(None)
    def accepted(goal):
        target = graph.xyz[goal]
        return frozenset(int(n) for n in index.rows if math.dist(graph.xyz[n], target) < 3.
                         and surface.distance(graph.xyz[n], target) < 3.)

    for site in candidates:
        counts["examined"] += 1
        s, p, a, b = (site[k] for k in ("start", "pivot", "left", "right"))
        left, right_ids = accepted(a), accepted(b)
        if (a not in left or b not in right_ids or left & right_ids
                or {s, p} & (left | right_ids)):
            counts["ambiguous"] += 1
            continue
        valid = True
        for start, end in ((s, p), (p, a), (p, b)):
            route = [start, *index.path(start, end)]
            if len(route) < 2 or len(route) > 51 or route[-1] != end:
                raise ValueError("Fork leg outside the verified movement budget")
            if not all(valid_edge(u, v) for u, v in zip(route, route[1:])):
                valid = False
                break
        if not valid:
            counts["mesh_rejected"] += 1
            continue
        counts["verified"] += 1
        yield dict(**site, left_stops=sorted(left), right_stops=sorted(right_ids))


def build(base, output):
    from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface
    from keypoint_paths import PointIndex
    from keypoint_wait import exit_if_paused

    info = json.loads((base / "english-original.json").read_text())
    config = json.loads((base / "data/config.json").read_text())
    train = sorted(info["train"])
    if not train or len(set(train)) != len(train) or set(train).intersection(info["unseen"]):
        raise ValueError("Invalid training split")
    counts = Counter()
    data = {}
    for i, scene in enumerate(train):
        exit_if_paused(output.parent)
        index = PointIndex(GeometryGraph.load(config, scene))
        surface = Surface(config, f"mp3d/{scene}/{scene}.glb")
        rng = random.Random(9317 + i)
        forks = list(checked_forks(index, surface, sites(index, 9317 + i, limit=64), counts))
        for site in forks:
            site["pairs"] = list(instruction_pairs(site, rng))
            counts["pairs"] += len(site["pairs"])
        if forks:
            data[scene] = forks
        print(scene, len(forks), dict(counts), flush=True)
    if not data:
        raise ValueError("No verified training forks")
    output.write_text(json.dumps(dict(counts=counts, train=data), allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.base, args.output)

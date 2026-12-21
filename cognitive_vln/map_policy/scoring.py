"""Post-hoc scoring in the Habitat Python environment. No agent, renderer or executor."""

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from .ce_data import episodes
from .config import read, write
from .geometry_graph import Surface


def resample(path, spacing=0.25):
    points = np.asarray(path)
    arc = np.r_[0.0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
    steps = np.r_[np.arange(0.0, arc[-1], spacing), arc[-1]]
    return np.stack([np.interp(steps, arc, axis) for axis in points.T], axis=1)


def ndtw(path, reference, radius):
    # The edge raster and CE demonstration have different sampling frequencies.
    a, b = resample(path), resample(reference)
    row = np.full(len(b) + 1, np.inf)
    row[0] = 0.0
    for distances in cdist(a, b):
        prev = row
        row = np.full_like(prev, np.inf)
        for i, d in enumerate(distances, 1):
            row[i] = d + min(prev[i], prev[i - 1], row[i - 1])
    return math.exp(-row[-1] / (radius * len(b)))


def score(surface, e, run, radius):
    path = run["path"]
    stopped = run["status"] == "STOP"
    if not path:
        return dict(
            success=False,
            spl=0.0,
            ndtw=0.0,
            sdtw=0.0,
            ne=None,
            stop_error=None,
            entered=False,
            missed=False,
            never_entered=False,
            unattached=True,
        )
    goal = e["goal"]
    shortest = surface.distance(path[0], goal)
    final = surface.distance(path[-1], goal)
    success = stopped and final < radius
    entered = success or any(
        math.dist(p, goal) < radius and surface.distance(p, goal) < radius for p in path
    )
    order = ndtw(path, e["locations"], radius)
    error = final if math.isfinite(final) else None
    return dict(
        success=success,
        spl=(
            shortest / max(shortest, run["length_m"], 1e-8)
            if success and math.isfinite(shortest)
            else 0.0
        ),
        ndtw=order,
        sdtw=order * success,
        ne=error,
        stop_error=error if stopped else None,
        entered=entered,
        missed=entered and not success,
        never_entered=not entered,
        unattached=False,
    )


def score_file(c, split, source, destination):
    groups = episodes(c, split)
    surfaces = {}
    lookup = {(s, e["id"]): e for s, eps in groups.items() for e in eps}
    rows = {}
    with source.open() as f:
        for line in f:
            r = json.loads(line)
            scene, eid = r["scene"], r["episode"]
            e = lookup.pop((scene, eid))
            if scene not in surfaces:
                surfaces[scene] = Surface(c, e["asset"])
            rows[eid] = score(surfaces[scene], e, r, c["navigation"]["success_m"])
    write(destination, rows)


if __name__ == "__main__":
    score_file(
        read(Path(sys.argv[1])), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
    )

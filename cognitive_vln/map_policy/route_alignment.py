"""Order is indexed by simulator time, including multiple visits to one location."""

import math

import numpy as np


def check_anchors(env, positions, anchors, max_error):
    cursor = 0
    hits = []
    for anchor in anchors:
        for i in range(cursor, len(positions)):
            if (
                math.dist(positions[i], anchor) <= max_error
                and env.path(positions[i], anchor)[0] <= max_error
            ):
                hits.append(i)
                cursor = i + 1
                break
        else:
            return None
    return hits


def arc(points):
    return np.r_[0.0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]


def interpolate(points, lengths, distances):
    return np.stack([np.interp(distances, lengths, axis) for axis in points.T], axis=-1)


class Route:
    def __init__(self, states):
        self.points = np.asarray([s["position"] for s in states])
        self.lengths = arc(self.points)

    def prefix(self, t, c):
        s = self.lengths[t]
        advance = min(self.lengths[-1] - s, c["lookahead_m"])
        steps = max(1, math.ceil(advance / c["sample_m"]))
        return advance, interpolate(
            self.points, self.lengths, np.linspace(s, s + advance, steps + 1)
        )


def follows(env, path, prefix, advance, c):
    """Synchronized arc samples in both directions, with wall-aware distances."""
    pts = np.asarray(path)
    lengths = arc(pts)
    if abs(lengths[-1] - advance) > c["route_corridor_m"]:
        return False
    trail = interpolate(pts, lengths, np.linspace(0, lengths[-1], len(prefix)))
    for p, q in zip(trail[1:-1], prefix[1:-1]):
        if (
            math.dist(p, q) > c["route_corridor_m"]
            or env.path(p, q)[0] > c["route_corridor_m"]
        ):
            return False
    return True

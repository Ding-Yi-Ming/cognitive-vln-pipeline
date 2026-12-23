"""All future information stays on this side of the supervision boundary."""

import math

import numpy as np
from scipy.spatial.transform import Rotation

from .route_alignment import AlignmentError

ROUTE_POINTS = 4


def route_targets(nodes, offsets):
    """Nearest aligned node at each path quartile, including the actual endpoint."""
    marks = np.linspace(0, offsets[-1], ROUTE_POINTS + 1)[1:]
    steps = [int(np.argmin(np.abs(offsets - d))) for d in marks]
    steps[-1] = len(nodes) - 1
    return [nodes[i] for i in steps], steps


def terminal_start(distances, anchor_indices, success_m):
    # Match VLN-CE's strict geodesic success inequality, including at 3 m.
    if not distances or not distances[-1] < success_m:
        raise AlignmentError("END_OUTSIDE_SUCCESS")
    first = len(distances) - 1
    while first and distances[first - 1] < success_m:
        first -= 1
    last_required = anchor_indices[-2] if len(anchor_indices) > 2 else 0
    first = max(first, last_required)
    if not first:
        raise AlignmentError("AMBIGUOUS_ALL_NEAR")
    return first


def arc(points):
    return np.r_[0.0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]


def interpolate(points, lengths, distances):
    return np.stack([np.interp(distances, lengths, axis) for axis in points.T], axis=-1)


class ReferenceRoute:
    """Ordered aligned map polylines, indexed by event even on return visits."""

    def __init__(self, graph, nodes):
        points = [graph.xyz[nodes[0]]]
        indices = [0]
        for u, v in zip(nodes, nodes[1:]):
            points.extend(graph.edge(u, v).path[1:])
            indices.append(len(points) - 1)
        self.points = np.asarray(points)
        self.lengths = arc(self.points)
        self.offsets = self.lengths[indices]

    def prefix(self, t, c):
        start = self.offsets[t]
        advance = min(self.lengths[-1] - start, c["lookahead_m"])
        steps = max(1, math.ceil(advance / c["sample_m"]))
        return advance, interpolate(
            self.points, self.lengths, np.linspace(start, start + advance, steps + 1)
        )


def follows(surface, path, prefix, advance, c):
    """V1 synchronized arc samples, checked against the actual graph execution."""
    pts = np.asarray(path)
    lengths = arc(pts)
    if abs(lengths[-1] - advance) > c["route_corridor_m"]:
        return False
    trail = interpolate(pts, lengths, np.linspace(0, lengths[-1], len(prefix)))
    for p, q in zip(trail[1:-1], prefix[1:-1]):
        if (
            math.dist(p, q) > c["route_corridor_m"]
            or surface.distance(p, q) > c["route_corridor_m"]
        ):
            return False
    return True


def label_waypoints(state, surface, route, t, stop, c):
    if stop:
        return dict(stop=True, positive=[], reason="")
    advance, prefix = route.prefix(t, c)
    goal = prefix[-1]
    pos = []
    reason = "OUTSIDE_EQUIVALENCE" if state.waypoints else "NO_WAYPOINT"
    for i, (v, waypoint) in enumerate(state.waypoints.items()):
        point = state.graph.xyz[v]
        if math.dist(goal, point) > c["equivalent_distance_m"]:
            continue
        error = surface.distance(point, goal)
        if error > c["equivalent_distance_m"]:
            continue
        if error + 1e-4 >= advance or np.dot(point - prefix[0], goal - prefix[0]) <= 0:
            if reason != "OFF_ROUTE":
                reason = "NO_PROGRESS"
            continue
        if follows(
            surface, waypoint.polyline(state.graph, state.node), prefix, advance, c
        ):
            pos.append(i)
        else:
            reason = "OFF_ROUTE"
    # A gap in geometry does not turn a continue label into a STOP or a made-up target.
    return dict(
        stop=False, positive=pos, reason="" if pos else reason, teacher=goal.tolist()
    )


def certify_movement(x, paths, choices, lookahead):
    """An expert action must also have a certified suffix from its actual landing."""
    y = x["label"]
    if y["stop"] or not choices or list(paths) != x["rows"]:
        raise ValueError("Invalid movement certificate")
    positive = [i for i in y["positive"] if x["rows"][i] in choices]
    if not positive:
        best = min(choices, key=lambda n: (abs(paths[n].length - lookahead), n))
        positive = [x["rows"].index(best)]
    destinations = {x["rows"][i]: choices[x["rows"][i]] for i in positive}
    y.update(positive=positive, destinations=destinations, reason="")


def groups(graph, state, x, next_node, threshold):
    tags = ["single"] if len(x["rows"]) == 1 else []
    if len(graph.neighbors(state.node)) >= 3:
        tags.append("branch")
    if next_node is not None:
        if state.node_visits[next_node]:
            tags.append("return")
        rel = (graph.xyz[next_node] - state.position) @ Rotation.from_quat(
            state.rotation
        ).as_matrix()
        angle = math.degrees(math.atan2(float(rel[0]), -float(rel[2])))
        tags.append("turn" if abs(angle) >= threshold else "straight")
    return tags

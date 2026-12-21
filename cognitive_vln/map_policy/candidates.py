"""Causal state shared by expert replay and ideal graph rollouts."""

import math
import time
from collections import Counter
from functools import cached_property

import numpy as np
from scipy.spatial.transform import Rotation

EVENT_DIM = 16
CANDIDATE_DIM = 12


def heading_from_last_valid_segment(path, old_heading):
    for a, b in reversed(list(zip(path, path[1:]))):
        dx, dz = b[0] - a[0], b[2] - a[2]
        if math.hypot(dx, dz) > 1e-6:
            yaw = math.atan2(-dx, -dz)
            return [0.0, math.sin(yaw / 2), 0.0, math.cos(yaw / 2)]
    return old_heading


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True).clip(min=1e-6)


class RouteState:
    def __init__(self, graph, start, rotation):
        self.graph = graph
        self.start = start
        self.initial_rotation = rotation
        self.node = start
        self.rotation = rotation
        self.distance = 0.0
        self.node_visits = Counter({start: 1})
        self.edge_visits = Counter()
        self.counts = np.zeros(graph.n_regions, dtype="f")
        self.previous = None
        self.crossings = 0
        self.counts[list(graph.rooms[start])] = 1
        self.event = (
            self.features(np.zeros(3), 0.0, 0.0, True, False, 0),
            start,
            graph.rooms[start],
        )

    @property
    def position(self):
        return self.graph.xyz[self.node]

    @cached_property
    def waypoints(self):
        return self.graph.waypoints(self.node)

    def features(self, delta, angle, length, initial, back, changes):
        rotation = Rotation.from_quat(self.rotation).as_matrix()
        return np.array(
            [
                initial,
                *delta,
                math.sin(angle),
                math.cos(angle),
                length,
                math.log1p(self.distance),
                math.log1p(self.node_visits[self.node]),
                back,
                math.log1p(self.edge_visits[self.previous, self.node]),
                changes,
                self.crossings,
                math.log1p(self.counts[list(self.graph.rooms[self.node])].sum()),
                -rotation[0, 2],
                -rotation[2, 2],
            ],
            dtype="f",
        )

    def advance(self, v):
        u = self.node
        edge = self.graph.edge(u, v)
        self.__dict__.pop("waypoints", None)
        before = Rotation.from_quat(self.rotation).as_matrix()
        delta = (self.graph.xyz[v] - self.position) @ before
        self.rotation = heading_from_last_valid_segment(edge.path, self.rotation)
        change = before.T @ Rotation.from_quat(self.rotation).as_matrix()
        angle = math.atan2(change[0, 2], change[0, 0])
        back = v == self.previous
        self.previous, self.node = u, v
        self.distance += edge.length
        self.node_visits[v] += 1
        self.edge_visits[u, v] += 1
        for room in edge.regions[1:]:
            self.counts[room] += 1
        crossed = max(0, len(edge.regions) - 1)
        self.crossings += crossed
        self.event = (
            self.features(delta, angle, edge.length, False, back, crossed),
            v,
            edge.regions,
        )
        return self.event

    def snapshot(self, t):
        start = time.perf_counter()
        graph = self.graph
        rows = list(self.waypoints)
        edges = [graph.edge(self.node, w.hops[0]) for w in self.waypoints.values()]
        r = Rotation.from_quat(self.rotation).as_matrix()
        rel = (graph.xyz[rows] - self.position) @ r
        initial = np.asarray(
            [
                next(
                    (p for p in e.path[1:] if math.dist(p, e.path[0]) > 1e-6),
                    e.path[-1],
                )
                for e in edges
            ]
        ).reshape(-1, 3)
        first = unit((initial - self.position) @ r)
        geometry = np.column_stack(
            [
                rel,
                np.linalg.norm(rel, axis=1),
                unit(rel),
                [w.length for w in self.waypoints.values()],
                first,
                [math.log1p(self.node_visits[i]) for i in rows],
            ]
        ).astype("f")
        return dict(
            t=t,
            start=self.start,
            initial_rotation=self.initial_rotation,
            node=self.node,
            position=self.position.tolist(),
            rotation=self.rotation,
            rooms=list(graph.rooms[self.node]),
            counts=self.counts.copy(),
            rows=rows,
            geometry=geometry,
            candidate_ids=[graph.ids[i] for i in rows],
            candidate_ms=1000 * (time.perf_counter() - start),
        )

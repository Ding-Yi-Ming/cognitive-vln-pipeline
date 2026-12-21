"""Directed physical edges only. Never add neural reverse or membership edges."""

import heapq
import math
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

from .config import directory


class GeometryGraph:
    def __init__(self, c, scene, env):
        self.cfg = c["candidate"]
        self.env = env
        self.links = defaultdict(list)
        with np.load(directory(c) / (scene + ".npz")) as d:
            self.xyz, self.ids, self.base = d["xyz"], d["ids"].tolist(), d["base"]
            ptr, rooms = d["ptr"], d["rooms"]
            self.rooms = [
                rooms[ptr[i] : ptr[i + 1]].tolist() for i in range(len(ptr) - 1)
            ]
            tolerance = self.cfg["surface_tolerance_m"]
            self.rows = [
                i
                for i in d["rows"].tolist()
                if env.pathfinder.is_navigable(self.xyz[i], tolerance)
            ]
            valid = set(self.rows)
            for (a, b), distance in zip(d["edge"].T.tolist(), d["length"].tolist()):
                if (
                    a in valid
                    and b in valid
                    and math.isfinite(distance)
                    and distance > 0
                ):
                    self.links[a].append((b, distance))
        self.tree = cKDTree(self.xyz[self.rows])
        self.edges = {}

    def attach(self, position):
        radius = self.cfg["attach_max_distance_m"]
        choices = []
        for j in self.tree.query_ball_point(position, radius):
            i = self.rows[j]
            length, path = self.env.path(position, self.xyz[i])
            if (
                path
                and length <= radius
                and abs(self.xyz[i, 1] - position[1]) <= radius
            ):
                choices.append((length, i, path))
        return sorted(choices)

    def paths(self, position, attachments):
        limit = self.cfg["radius_m"]
        queue = []
        best = {}
        paths = {}
        for d, i, p in attachments:
            best[i] = d
            paths[i] = p
            heapq.heappush(queue, (d, i))
        while queue:
            d, i = heapq.heappop(queue)
            if d != best[i]:
                continue
            for j, length in self.links[i]:
                if d + length > limit or d + length >= best.get(j, math.inf):
                    continue
                if (i, j) not in self.edges:
                    self.edges[i, j] = self.env.path(self.xyz[i], self.xyz[j])
                surface, points = self.edges[i, j]
                # Preserve recorded cost and actual bends. Reject a detour through a different passage.
                step = max(length, surface)
                if (
                    not points
                    or surface > length + self.cfg["surface_tolerance_m"]
                    or d + step > limit
                ):
                    continue
                if d + step < best.get(j, math.inf):
                    best[j] = d + step
                    paths[j] = paths[i] + points[1:]
                    heapq.heappush(queue, (d + step, j))
        return [
            (i, best[i], paths[i])
            for i in sorted(best)
            if best[i] >= self.cfg["min_move_m"]
            and math.dist(position, self.xyz[i]) >= self.cfg["min_move_m"]
        ]

    def region(self, attachments):
        if not attachments:
            return []
        return [r for r in self.rooms[attachments[0][1]] if self.base[r]]

    def endpoint_error(self, position):
        best = math.inf
        distances, indices = self.tree.query(position, k=len(self.rows))
        for d, j in zip(np.atleast_1d(distances), np.atleast_1d(indices)):
            if d >= best:
                break
            best = min(best, self.env.path(position, self.xyz[self.rows[j]])[0])
        return best if math.isfinite(best) else None

"""The directed physical graph. Never infer passability from message edges."""

import math
import pickle
from dataclasses import dataclass
from heapq import heappop, heappush
from pathlib import Path

import numpy as np

from .config import directory, read


@dataclass(frozen=True)
class Edge:
    path: list
    length: float
    regions: tuple


@dataclass(frozen=True)
class Waypoint:
    # Nodes in execution order, excluding the current node.
    hops: tuple
    length: float

    def polyline(self, graph, start):
        points = [graph.xyz[start]]
        for v in self.hops:
            points.extend(graph.edge(start, v).path[1:])
            start = v
        return points


class GeometryGraph:
    def __init__(self, xyz, ids, rooms, n_regions, candidates):
        self.radius = candidates["radius_m"]
        self.min_move = candidates["min_move_m"]
        self.xyz, self.ids, self.rooms = xyz, ids, rooms
        self.n_regions = n_regions
        self.links = {row: {} for row in rooms}

    def add(self, u, v, edge):
        if u == v:
            return
        if not math.isfinite(edge.length) or edge.length <= 0 or len(edge.path) < 2:
            raise ValueError("Invalid recorded passage")
        if (
            math.dist(edge.path[0], self.xyz[u]) > 1e-4
            or math.dist(edge.path[-1], self.xyz[v]) > 1e-4
        ):
            raise ValueError("Edge endpoints do not match indexed positions")
        old = self.links[u].get(v)
        if old is None or edge.length < old.length:
            self.links[u][v] = edge

    def neighbors(self, u):
        return tuple(self.links[u])

    def edge(self, u, v):
        return self.links[u][v]

    def waypoints(self, start):
        """Bounded Dijkstra on verified directed arcs. Near nodes remain traversable."""
        queue = [(0.0, start)]
        costs = {start: 0.0}
        hops = {start: ()}
        result = {}
        while queue:
            distance, u = heappop(queue)
            if distance != costs[u]:
                continue
            if (
                distance >= self.min_move
                and math.dist(self.xyz[start], self.xyz[u]) >= self.min_move
            ):
                result[u] = Waypoint(hops[u], distance)
            for v, edge in self.links[u].items():
                new = distance + edge.length
                if new <= self.radius and new < costs.get(v, math.inf):
                    costs[v] = new
                    hops[v] = (*hops[u], v)
                    heappush(queue, (new, v))
        return result

    @classmethod
    def build(cls, c, scene, unseen):
        folder = "reference_only/val_unseen" if unseen else "train"
        data = read(Path(c["data"]["map_root"]) / folder / scene / "map.json")
        geo = data["geometry"]
        with np.load(directory(c) / (scene + ".npz")) as d:
            ids = d["ids"].tolist()
            rows = d["rows"].tolist()
            idx = {ids[i]: i for i in rows}
            regions = {r: i for i, r in enumerate(d["region_ids"].tolist())}
            nodes = geo["nodes"]
            if set(nodes) != set(idx):
                raise ValueError(f"Graph and memory nodes differ for {scene}")
            rooms = {
                idx[k]: tuple(regions[r] for r in v["regions"])
                for k, v in nodes.items()
            }
            graph = cls(d["xyz"], ids, rooms, len(regions), c["candidates"])
            expected = {
                (i, j): length
                for (i, j), length in zip(d["edge"].T.tolist(), d["length"].tolist())
                if i != j
            }
        # The official exporter stores both directions explicitly, including
        # reversed paths. Never add a reverse arc to a one-way record.
        cells = {}
        for name, r in data["semantic"]["regions"].items():
            for x, z in r["cells"]:
                cells[r["floor"], x, z] = regions[name]
        for raw in geo["edges"].values():
            if raw["status"] != "geometry_verified":
                continue
            a, b = raw["from"], raw["to"]
            i, j = idx[a], idx[b]
            if i == j:
                continue
            if (i, j) not in expected or abs(expected[i, j] - raw["length_m"]) > 1.0e-4:
                raise ValueError("Invalid physical edge in indexed memory")
            crossed = []
            for n, (x, z) in enumerate(raw["cells"]):
                floor = nodes[b if n == len(raw["cells"]) - 1 else a]["floor"]
                room = cells[floor, x, z]
                if not crossed or crossed[-1] != room:
                    crossed.append(room)
            graph.add(i, j, Edge(raw["path"], raw["length_m"], tuple(crossed)))
        if {(i, j) for i in rows for j in graph.neighbors(i)} != set(expected):
            raise ValueError("Missing or extra physical edges")
        return graph

    @staticmethod
    def load(c, scene):
        with (directory(c) / f"{scene}.graph").open("rb") as f:
            return pickle.load(f)


class Surface:
    """Offline attachment, alignment and metrics only. No simulator or agent."""

    def __init__(self, c, asset):
        import habitat_sim as hs

        self.pf = hs.PathFinder()
        mesh = (Path(c["data"]["scene_root"]) / asset).with_suffix(".navmesh")
        if not self.pf.load_nav_mesh(str(mesh)):
            raise ValueError(mesh)
        self.request = hs.ShortestPath()

    def distance(self, a, b):
        q = self.request
        q.requested_start = np.asarray(a, dtype=np.float32)
        q.requested_end = np.asarray(b, dtype=np.float32)
        return float(q.geodesic_distance) if self.pf.find_path(q) else math.inf

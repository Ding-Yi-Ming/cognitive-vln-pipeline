"""Conventional routing, independent of network scores or reference annotations."""

from functools import lru_cache
from heapq import heappop, heappush


def _settled(graph, source):
    # Both labeling and execution use the same tie break and recorded edge lengths.
    queue = [(0.0, source)]
    best = {source: 0.0}
    parent = {}
    while queue:
        cost, u = heappop(queue)
        if cost != best[u]:
            continue
        yield u, parent, cost
        for v, edge in graph.links[u].items():
            new = cost + edge.length
            if new < best.get(v, float("inf")):
                best[v] = new
                parent[v] = u
                heappush(queue, (new, v))


def shortest_path(graph, source, target):
    """One early-exit Dijkstra after selection. Does not include the starting node."""
    if target == source:
        raise ValueError("A zero-length move cannot replace STOP")
    for u, parent, cost in _settled(graph, source):
        if u == target:
            path = []
            while u != source:
                path.append(u)
                u = parent[u]
            return path[::-1], cost
    raise ValueError("Unreachable keypoint")


def legal_end(graph, route, i):
    """Last j for which the executor reproduces route[i:j+1] exactly.

    Predecessors of settled vertices never change. Once a prefix differs, no
    longer path in this shortest path tree can reproduce the demonstration.
    """
    j = i
    visited = set()
    for u, parent, _ in _settled(graph, route[i]):
        visited.add(u)
        if u == route[j + 1]:
            if parent[u] != route[j]:
                break
            j += 1
            if j == len(route) - 1 or route[j + 1] in visited:
                break
    return j


def boundaries(graph, route):
    """Find ordered, shortcut-free endpoint sets for the demonstration."""
    if not route or any(v not in graph.links[u] for u, v in zip(route, route[1:])):
        raise ValueError("Demonstration left the verified directed graph")
    end = [legal_end(graph, route, i) for i in range(len(route) - 1)]
    return end


def teaching_plan(graph, route):
    """Preserve every original waypoint in order, including backtracking.

    If the shortest path to an adjacent sample uses intermediate vertices,
    insert the actual arrivals before deriving valid decision boundaries.
    """
    end = boundaries(graph, route)
    if any(i == j for i, j in enumerate(end)):
        expanded = [route[0]]
        for i, j in enumerate(end):
            if j == i:
                expanded.extend(shortest_path(graph, route[i], route[i + 1])[0])
            else:
                expanded.append(route[i + 1])
        route = tuple(expanded)
        end = boundaries(graph, route)
    cost = [0] * len(route)
    for i in reversed(range(len(end))):
        if end[i] <= i:
            raise ValueError("Non-executable reference edge")
        cost[i] = 1 + min(cost[i + 1 : end[i] + 1])
    return route, end, cost


@lru_cache(maxsize=1)
def _routes():
    """Build the companion CPU kernel once from the running worker's snapshot."""
    import ctypes
    import subprocess
    import tempfile
    from pathlib import Path

    import numpy as np

    with tempfile.TemporaryDirectory() as build:
        lib = Path(build) / "routes.so"
        subprocess.run(["g++", "-std=c++17", "-O3", "-ffp-contract=off", "-fPIC", "-shared",
                        str(Path(__file__).with_suffix(".cpp")), "-o", str(lib)], check=True)
        kernel = ctypes.CDLL(str(lib))
        run = kernel.routes
    columns = np.ctypeslib.ndpointer(np.int64, ndim=1, flags="C_CONTIGUOUS")
    costs = np.ctypeslib.ndpointer(np.float64, ndim=1, flags="C_CONTIGUOUS")
    run.argtypes = [ctypes.c_int64] * 3 + [columns, columns, costs] + [ctypes.c_void_p] * 5
    run.restype = ctypes.c_int
    run.alignment = kernel.alignment
    run.alignment.argtypes = [ctypes.c_int64, ctypes.c_int64, costs, costs]
    run.alignment.restype = ctypes.c_double
    return run


def alignment_cost(costs):
    """Rolling-row dynamic programming on the resampled path distances."""
    import numpy as np

    n, m = costs.shape
    if not n or not m:
        raise ValueError("Empty trajectory")
    row = np.full(m + 1, np.inf)
    row[0] = 0.
    return _routes().alignment(n, m, costs.ravel(), row)


class PointIndex:
    """All physical points, in node order. Only directed reachability restricts GO."""

    def __init__(self, graph):
        import numpy as np

        if not graph.links:
            raise ValueError("Missing geometry")
        self.graph = graph
        self.rows = np.asarray(sorted(graph.links), dtype=np.int64)
        self.column = {u: i for i, u in enumerate(self.rows)}
        column = self.column
        n = len(column)
        offsets = [0]
        edges, lengths = [], []
        for row in self.rows:
            for v, edge in graph.links[row].items():
                edges.append(column[v])
                lengths.append(edge.length)
            offsets.append(len(edges))
        csr = (np.asarray(offsets, dtype=np.int64), np.asarray(edges, dtype=np.int64),
               np.asarray(lengths, dtype=np.float64))
        if not np.isfinite(csr[2]).all() or (csr[2] < 0).any():
            raise ValueError("Expected finite nonnegative edge lengths")
        self._csr = csr

        @lru_cache(maxsize=256)
        def tree(node):
            start = column[node]
            distance = np.empty(n, np.float32)
            departure = np.empty(n, np.int64)
            predecessor = np.empty(n, np.int64)
            if _routes()(n, start, start+1, *csr, distance.ctypes.data, departure.ctypes.data,
                         predecessor.ctypes.data, None, None):
                raise MemoryError("Could not build a route tree")
            return distance, departure, predecessor

        self.tree = tree

    def distances(self, *, events=False):
        """Compute both all-pairs tables once per map, in disjoint blocks of rows."""
        from concurrent.futures import ThreadPoolExecutor
        import numpy as np

        n = len(self.rows)
        meters = np.empty((n, n), np.float32)
        hops = np.empty((n, n), np.uint8)
        paths = np.empty((n, n, 4), np.int16) if events else None
        run = _routes()
        block = max(512, (n + 3) // 4)

        def fill(start):
            if run(n, start, min(n, start + block), *self._csr, meters[start].ctypes.data,
                   None, None, hops[start].ctypes.data,
                   paths[start].ctypes.data if events else None):
                raise MemoryError("Could not build navigation distances")

        if n <= block:
            fill(0)
        else:
            with ThreadPoolExecutor(max_workers=4) as workers:
                list(workers.map(fill, range(0, n, block)))
        if events:
            # The non-event API still returns minimum hops, a different quantity.
            self.metric_depth = hops
        return meters, paths if events else hops

    def path(self, source, target):
        """Follow the same predecessors used to score points at this pose."""
        import math

        if target == source:
            raise ValueError("A zero-length move cannot replace STOP")
        distance, _, parent = self.tree(source)
        start, end = self.column[source], self.column[target]
        if not math.isfinite(distance[end]):
            raise ValueError("Unreachable keypoint")
        path = []
        while end != start:
            path.append(int(self.rows[end]))
            end = parent[end]
        return path[::-1]

    def routes(self, nodes):
        import numpy as np

        return tuple(np.stack(values) for values in zip(*(self.tree(u) for u in nodes)))

    def geodesic(self, nodes):
        import numpy as np

        return np.stack([self.tree(u)[0] for u in nodes])

    def accessible(self, nodes):
        import numpy as np

        return np.isfinite(self.geodesic(nodes))

"""Conventional routing, independent of network scores or reference annotations."""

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


def optimal_transitions(demo, start):
    layers = []
    active = {start}
    for remaining in range(demo.cost[start], 0, -1):
        edges = [
            (i, j, demo.route[j])
            for i in sorted(active)
            for j in range(i + 1, demo.end[i] + 1)
            if demo.cost[j] + 1 == remaining
        ]
        if not edges:
            raise ValueError("Incomplete optimal suffix")
        for i in active:
            nodes = [node for src, _, node in edges if src == i]
            if len(nodes) != len(set(nodes)):
                raise ValueError("Duplicate physical transition in one suffix state")
        layers.append(edges)
        active = {j for _, j, _ in edges}
    if active != {len(demo.route) - 1}:
        raise ValueError("Optimal suffix did not terminate")
    return layers


class PointIndex:
    """All physical points, in node order. Only directed reachability restricts GO."""

    def __init__(self, graph):
        from functools import lru_cache

        import numpy as np

        if not graph.links:
            raise ValueError("Missing geometry")
        self.rows = np.asarray(sorted(graph.links), dtype=np.int64)
        self.column = {u: i for i, u in enumerate(self.rows)}
        column = self.column
        # Dense columns are in original node order, so heap ties break exactly
        # as in _settled. Keep recorded edge lengths at their original precision.
        neighbors = [
            [(column[v], e.length) for v, e in graph.links[u].items()]
            for u in self.rows
        ]

        @lru_cache(maxsize=256)
        def tree(node):
            # One tree per current position, with the executor's exact tie break.
            # Entries use point columns, which need not be raw graph node IDs.
            start = column[node]
            n = len(column)
            distance = [float("inf")] * n
            departure = [start] * n
            predecessor = [start] * n
            distance[start] = 0.0
            queue = [(0.0, start)]
            while queue:
                cost, u = heappop(queue)
                if cost != distance[u]:
                    continue
                for v, length in neighbors[u]:
                    new = cost + length
                    if new < distance[v]:
                        distance[v] = new
                        predecessor[v] = u
                        departure[v] = v if u == start else departure[u]
                        heappush(queue, (new, v))
            return (np.asarray(distance, dtype=np.float32),
                    np.asarray(departure, dtype=np.int64),
                    np.asarray(predecessor, dtype=np.int64))

        self.tree = tree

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

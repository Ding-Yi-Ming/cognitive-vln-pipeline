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


class RegionIndex:
    """Ragged lists of *all* landing points, keyed by map region.

    Region rows use the semantic directory's order. Points lacking a region
    remain in a shared unassigned entry. Connectivity never splits a region.
    """

    def __init__(self, graph, owners):
        from functools import lru_cache

        import numpy as np
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components

        if not graph.links:
            raise ValueError("Missing geometry")
        groups = {}
        for u in sorted(graph.links):
            groups.setdefault(owners[u], []).append(u)
        self.owner = sorted(groups)
        self.sizes = np.array([len(groups[r]) for r in self.owner], dtype=np.int64)
        self.offsets = self.sizes.cumsum() - self.sizes
        self.rows = np.asarray(
            [u for r in self.owner for u in groups[r]], dtype=np.int64
        )
        self.slots = {
            u: (i, k) for i, r in enumerate(self.owner) for k, u in enumerate(groups[r])
        }
        row = {u: i for i, u in enumerate(self.rows)}
        src, dst = [], []
        for u, links in graph.links.items():
            for v in links:
                src.append(row[u])
                dst.append(row[v])
        edges = csr_matrix((np.ones(len(src)), (src, dst)), shape=(len(row), len(row)))
        count, labels = connected_components(edges, directed=True, connection="strong")
        self.component = labels.astype(np.int64)
        self.components = {u: int(labels[i]) for u, i in row.items()}
        dag = [set() for _ in range(count)]
        for u, v in zip(src, dst, strict=True):
            if labels[u] != labels[v]:
                dag[labels[u]].add(labels[v])

        @lru_cache(maxsize=32)
        def reachable(root):
            seen = np.zeros(count, dtype=bool)
            seen[root] = True
            stack = [root]
            while stack:
                for v in dag[stack.pop()]:
                    if not seen[v]:
                        seen[v] = True
                        stack.append(v)
            return seen, np.add.reduceat(seen[labels].astype(np.int64), self.offsets)

        self.reachable = reachable

    def accessible(self, nodes):
        import numpy as np

        components, sizes = zip(
            *(self.reachable(self.components[u]) for u in nodes), strict=True
        )
        return np.stack(components), np.stack(sizes)

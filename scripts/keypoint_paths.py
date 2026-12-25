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


class Blocks:
    """A partition of real landing points, built once without language or goals.

    Keep each block inside one mapped region and one strongly connected
    component. Shared boundaries and unassigned points remain selectable.
    """

    def __init__(self, graph, owners, width):
        from collections import deque
        from functools import lru_cache

        import numpy as np
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components

        if width < 1 or not graph.links:
            raise ValueError("Missing keypoint blocks")
        nodes = sorted(graph.links)
        rows = {u: i for i, u in enumerate(nodes)}
        src, dst = [], []
        for u in nodes:
            for v in graph.links[u]:
                src.append(rows[u])
                dst.append(rows[v])
        edges = csr_matrix(
            (np.ones(len(src)), (src, dst)), shape=(len(nodes), len(nodes))
        )
        count, label = connected_components(edges, directed=True, connection="strong")
        self.components = {v: int(label[i]) for v, i in rows.items()}
        dag = [set() for _ in range(count)]
        for a, b in zip(src, dst):
            if label[a] != label[b]:
                dag[label[a]].add(label[b])
        self.slots = {}
        groups = []
        for seed in nodes:
            if seed in self.slots:
                continue
            group = []
            queue = deque([seed])
            queued = {seed}
            while queue and len(group) < width:
                u = queue.popleft()
                self.slots[u] = len(groups), len(group)
                group.append(u)
                for v in sorted(graph.links[u]):
                    if (
                        v not in self.slots
                        and v not in queued
                        and self.components[v] == self.components[seed]
                        and owners[v] == owners[seed]
                    ):
                        queued.add(v)
                        queue.append(v)
            groups.append(group)
        self.rows = np.full((len(groups), width), -1, dtype=np.int64)
        for j, group in enumerate(groups):
            self.rows[j, : len(group)] = group
        self.owner = [int(owners[g[0]]) for g in groups]
        group_component = [self.components[g[0]] for g in groups]

        # Reachability is shared within components. No path or distance matrix.
        @lru_cache(maxsize=32)
        def reachable(root):
            stack, seen = [root], {root}
            while stack:
                for child in dag[stack.pop()]:
                    if child not in seen:
                        seen.add(child)
                        stack.append(child)
            return np.asarray([c in seen for c in group_component], dtype=bool)

        self.reachable = reachable

    def available(self, nodes):
        import numpy as np

        mask = np.stack([self.reachable(self.components[u]) for u in nodes])
        for i, u in enumerate(nodes):
            g, _ = self.slots[u]
            if self.rows.shape[1] == 1 or self.rows[g, 1] < 0:
                mask[i, g] = False
        return mask

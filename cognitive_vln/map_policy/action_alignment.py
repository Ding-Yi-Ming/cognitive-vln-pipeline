"""Ordered matching on the exact actions used during a rollout."""

import math
from functools import lru_cache
from heapq import heappop, heappush

from scipy.spatial import cKDTree


def action_chains(nodes, choices):
    """All legal action boundaries on an exact replay, retaining repeated visits."""
    ends = [dict() for _ in nodes]
    prefix = {0}
    for i, u in enumerate(nodes):
        if i not in prefix:
            continue
        paths = choices(u)
        for j in range(i + 1, len(nodes)):
            move = paths.get(nodes[j])
            if move and move.hops == tuple(nodes[i + 1 : j + 1]):
                ends[i][nodes[j]] = j
                prefix.add(j)
    suffix = {len(nodes) - 1}
    for i in reversed(range(len(nodes))):
        ends[i] = {v: j for v, j in ends[i].items() if j in suffix}
        if ends[i]:
            suffix.add(i)
    return ends


def ordered_actions(graph, surface, reference, start, goal, limit, budget, radius):
    """Search the product of directed actions and monotone CE sample indices.

    Bits represent feasible positions in the original demonstration. Discard
    an index only after a cheaper path has reached the same node and index.
    Every transition consumes its real polyline and its actual edge budget.
    """
    tree = cKDTree(reference)
    last = 1 << (len(reference) - 1)

    @lru_cache(None)
    def mask(point):
        bits = 0
        for j in tree.query_ball_point(point, limit):
            if surface.distance(point, reference[j]) <= limit:
                bits |= 1 << j
        return bits

    def advance(bits, point):
        allowed = mask(tuple(point))
        bits = (bits | bits << 1) & allowed
        while True:
            more = (bits << 1) & allowed & ~bits
            if not more:
                return bits
            bits |= more

    @lru_cache(None)
    def arcs(u):
        return graph.waypoints(u)

    @lru_cache(None)
    def moves(u):
        for_move = []
        for v, path in arcs(u).items():
            h = path.hops
            # Such a move is also reachable by exactly the same single-edge
            # calls, with identical budget and identical history.
            if len(h) > 1 and all(
                b in arcs(a) and arcs(a)[b].hops == (b,) for a, b in zip((u, *h), h)
            ):
                continue
            for_move.append((v, h))
        return for_move

    point = graph.xyz[start]
    if not mask(tuple(point)) & 1:
        return
    queue = [(0, start, advance(1, point), (start,))]
    seen = {}
    best = None
    while queue:
        count, u, bits, path = heappop(queue)
        bits &= ~seen.get(u, 0)
        if not bits:
            continue
        seen[u] = seen.get(u, 0) | bits
        if count and bits & last:
            gap = surface.distance(graph.xyz[u], goal)
            if gap < radius:
                # Prefer the closest real endpoint to stopping at the first
                # point inside the 1 m alignment tolerance.
                proposal = (gap, count, path)
                if best is None or proposal < best:
                    best = proposal
        if budget is not None and count >= budget:
            continue
        for v, hops in moves(u):
            if budget is not None and count + len(hops) > budget:
                continue
            active = bits
            for a, b in zip((u, *hops), hops):
                for p in graph.edge(a, b).path[1:]:
                    active = advance(active, p)
                    if not active:
                        break
                if not active:
                    break
            if active & ~seen.get(v, 0):
                heappush(queue, (count + len(hops), v, active, path + hops))
    if best:
        return list(best[2])


def anchor_visits(graph, surface, nodes, anchors):
    """Minimum-error ordered assignment, including revisits to the same room."""
    states = {0: (0.0, [0])}
    for anchor in anchors[1:-1]:
        best = (math.inf, [])
        updated = {}
        for j, n in enumerate(nodes):
            if j in states:
                best = min(best, states[j])
            error = surface.distance(graph.xyz[n], anchor)
            updated[j] = (best[0] + error * error, best[1] + [j])
        states = updated
    return min(states.values())[1] + [len(nodes) - 1]

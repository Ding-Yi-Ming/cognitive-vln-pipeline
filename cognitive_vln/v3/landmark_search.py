"""Ordered landmark search adapted from LM-Nav, Algorithm 1, Shah et al.

Upstream lm_nav/optimal_route.py at 8c6b9e0. MIT notice in
pipeline/upstream_licenses/LM-Nav.txt. Here the graph is directed, scores
come from the frozen semantic map, and blocked edges are omitted.
"""
from heapq import heapify, heappop, heappush
from math import isfinite


def propagate(nodes, edges, initial, cost, blocked=()):
    """Max-plus multi-source Dijkstra. Only reachable states enter the heap."""
    if cost < 0 or not isfinite(cost) or not all(map(isfinite, initial.values())):
        raise ValueError("expected finite rewards and nonnegative travel cost")
    scores = dict(initial)
    parents = {}
    queue = [(-score, node) for node, score in initial.items()]
    heapify(queue)
    while queue:
        neg, node = heappop(queue)
        if scores[node] != -neg:
            continue
        for key in nodes[node]["adjacent"]:
            if key in blocked:
                continue
            edge = edges[key]
            length = edge["length_m"]
            if not isfinite(length) or length < 0:
                raise ValueError("invalid map edge length")
            target = edge["to"]
            new = -neg - length * cost
            if new > scores.get(target, float("-inf")):
                scores[target] = new
                parents[target] = key
                heappush(queue, (-new, target))
    return scores, parents


def align(nodes, edges, start, rewards, cost, blocked=()):
    """Score each possible landing for the final instruction landmark.

    Keeping the last layer *before* propagation gives the same best value
    for nonnegative travel cost. It also prevents an alternative destination
    from inheriting another endpoint's terminal match after leaving it.
    """
    scores, first = propagate(nodes, edges, {start: 0.}, cost, blocked)
    tables = [first]
    for index, reward in enumerate(rewards):
        scores = {n: value + reward.get(n, 0.) for n, value in scores.items()}
        if index + 1 < len(rewards):
            scores, parents = propagate(nodes, edges, scores, cost, blocked)
            tables.append(parents)
    return scores, tables


def backtrack(edges, tables, end):
    """Recover the full walk and the node at which each cue was consumed."""
    walk, matches = [], []
    for parents in reversed(tables):
        matches.append(end)
        while end in parents:
            key = parents[end]
            walk.append(key)
            end = edges[key]["from"]
    return walk[::-1], matches[::-1]

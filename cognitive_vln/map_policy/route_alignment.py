"""Align ordered CE anchors. Validate every intervening curve on the NavMesh."""

import math
from heapq import heappop, heappush

import numpy as np
from scipy.spatial import cKDTree

from .action_alignment import action_chains, anchor_visits, ordered_actions


class AlignmentError(ValueError):
    pass


class Aligner:
    def __init__(self, graph, surface, labels):
        self.graph = graph
        self.surface = surface
        self.labels = labels
        self.rows = list(graph.links)
        self.tree = cKDTree(graph.xyz[self.rows])

    def attach(self, point):
        limit = self.labels["anchor_attachment_m"]
        options = []
        for i in self.tree.query_ball_point(point, limit):
            node = self.rows[i]
            d = self.surface.distance(point, self.graph.xyz[node])
            if d <= limit:
                options.append((d, node))
        if not options:
            raise AlignmentError("NO_ATTACHMENT")
        return min(options)[1]

    def connect(self, start, end, segment):
        # Follow this anchor interval only. Penalize deviations of the full
        # recorded edge polyline, never skip intermediate reference anchors.
        graph = self.graph
        tree = cKDTree(segment)
        limit = self.labels["corridor_m"]
        dist = {start: 0.0}
        parents = {}
        heap = [(0.0, start)]
        while heap:
            cost, u = heappop(heap)
            if cost != dist[u]:
                continue
            if u == end:
                break
            for v, edge in graph.links[u].items():
                if cost + edge.length >= dist.get(v, math.inf):
                    continue
                offsets = tree.query(edge.path)[0]
                if max(offsets) > limit:
                    continue
                new = cost + edge.length * (1 + float(np.mean(offsets**2)) / limit**2)
                if new < dist.get(v, math.inf):
                    dist[v] = new
                    parents[v] = u
                    heappush(heap, (new, v))
        if end not in dist:
            raise AlignmentError("NO_CORRIDOR_PATH")
        nodes = [end]
        while nodes[-1] != start:
            nodes.append(parents[nodes[-1]])
        nodes.reverse()
        trail = [graph.xyz[start]]
        for u, v in zip(nodes, nodes[1:]):
            trail.extend(graph.edge(u, v).path[1:])
        if not ordered_match(trail, segment, self.surface, limit):
            raise AlignmentError("OFF_ROUTE")
        return nodes

    def anchor_hits(self, e):
        loc = np.asarray(e["locations"])
        anchors = e["anchors"]
        if len(anchors) < 2 or math.dist(e["start"], anchors[0]) > 1.0e-3:
            raise AlignmentError("BAD_START")
        hits = [0]
        for anchor in anchors[1:-1]:
            limit = self.labels["anchor_alignment_m"]
            for j in range(hits[-1] + 1, len(loc) - 1):
                if (
                    math.dist(loc[j], anchor) <= limit
                    and self.surface.distance(loc[j], anchor) <= limit
                ):
                    hits.append(j)
                    break
            else:
                raise AlignmentError("ANCHOR_ORDER")
        hits.append(len(loc) - 1)
        if (
            self.surface.distance(loc[-1], anchors[-1])
            > self.labels["anchor_alignment_m"]
        ):
            raise AlignmentError("BAD_END")
        return hits

    def route(self, e, start):
        hits = self.anchor_hits(e)
        anchors, loc = e["anchors"], e["locations"]
        nodes = [start]
        indices = [0]
        for a, b, anchor in zip(hits, hits[1:], anchors[1:]):
            v = self.attach(anchor)
            # Keep the exact anchor as well as the observed demonstration.
            segment = [anchors[len(indices) - 1], *loc[a : b + 1], anchor]
            nodes.extend(self.connect(nodes[-1], v, segment)[1:])
            indices.append(len(nodes) - 1)
        return nodes, indices

    def demonstration(self, e, start, budget, radius):
        """Certify an anchor proposal or solve the entire ordered action problem."""
        graph = self.graph
        limit = self.labels["corridor_m"]
        try:
            nodes, indices = self.route(e, start)
        except AlignmentError as error:
            if str(error) not in {"NO_ATTACHMENT", "NO_CORRIDOR_PATH", "OFF_ROUTE"}:
                raise
            reason = str(error)
        else:
            choices = action_chains(nodes, graph.waypoints)
            trail = [graph.xyz[start]]
            for a, b in zip(nodes, nodes[1:]):
                trail.extend(graph.edge(a, b).path[1:])
            if (
                choices[0]
                and len(nodes) - 1 <= budget
                and self.surface.distance(graph.xyz[nodes[-1]], e["goal"]) < radius
                and ordered_match(trail, e["locations"], self.surface, limit)
            ):
                return nodes, indices, choices, ""
            reason = "INCOMPLETE_ACTION_CHAIN" if not choices[0] else "OFF_ROUTE"

        nodes = ordered_actions(
            graph, self.surface, e["locations"], start, e["goal"], limit, budget, radius
        )
        if not nodes:
            raise AlignmentError("NO_EXECUTABLE_ROUTE")
        indices = anchor_visits(graph, self.surface, nodes, e["anchors"])
        choices = action_chains(nodes, graph.waypoints)
        if not choices[0]:
            raise ValueError("Ordered alignment lost a legal boundary")
        return nodes, indices, choices, reason


def ordered_match(path, reference, surface, limit):
    """Discrete Fréchet decision test. Both curves advance monotonically."""
    reachable = {-1}
    for p in path:
        current = set()
        for j, q in enumerate(reference):
            if j not in reachable and j - 1 not in reachable and j - 1 not in current:
                continue
            if math.dist(p, q) <= limit and surface.distance(p, q) <= limit:
                current.add(j)
        if not current:
            return False
        reachable = current
    return len(reference) - 1 in reachable

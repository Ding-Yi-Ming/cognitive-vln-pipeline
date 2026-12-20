"""Resolve local name redundancy on the final walkable graph, without rebinding."""
from collections import defaultdict
from functools import lru_cache
from heapq import heappop, heappush
from math import dist, isfinite

from ..pipeline.point_landmarks import point_only
from .approach_refine import POINT_RAY

MAX_CENTER_M = 1.5
MAX_WALK_M = 1.5


def landmark_name(row, eid):
    return " ".join((row.get("name") or row.get("category") or eid).casefold().split())


def _local_walks(nodes, edges):
    """Cache only the part of each shortest-path tree within the binding radius."""
    graph = defaultdict(list)
    for edge in edges.values():
        a, b, length = edge.get("from"), edge.get("to"), edge.get("length_m")
        if a not in nodes or b not in nodes or length is None or not 0 <= length <= MAX_WALK_M:
            continue
        if nodes[a].get("floor") != nodes[b].get("floor"):
            continue
        if any(nodes[n].get("navigation_attributes", {}).get("can_traverse") is False for n in (a, b)):
            continue
        graph[a].append((b, length))

    @lru_cache(maxsize=None)
    def nearby(start):
        best = {start: 0.}
        queue = [(0., start)]
        while queue:
            cost, here = heappop(queue)
            if cost != best[here]:
                continue
            for neighbor, weight in graph[here]:
                total = cost + weight
                if total <= MAX_WALK_M and total < best.get(neighbor, float("inf")):
                    best[neighbor] = total
                    heappush(queue, (total, neighbor))
        return best

    return nearby


def nearby_duplicates(entities, evidence, nodes, edges):
    """Greedy complete linkage. The first member wins and keeps only its own targets."""
    nearby = _local_walks(nodes, edges)
    centers, approaches = {}, {}
    buckets = defaultdict(list)
    for eid, obj in entities.items():
        position = obj.get("position")
        if (obj.get("region") is None or position is None or len(position) != 3
                or not all(map(isfinite, position)) or not obj["targets"]
                or any(t["kind"] != "near_landmark" for t in obj["targets"])):
            continue
        targets = {t["node"] for t in obj["targets"]}
        floors = {nodes[n].get("floor") for n in targets}
        if len(floors) != 1 or None in floors:
            continue
        centers[eid] = position[::2]
        approaches[eid] = targets
        buckets[obj["region"], floors.pop(), landmark_name(obj, eid)].append(eid)

    def rank(eid):
        obj = entities[eid]
        targets = obj["targets"]
        return (not any(t.get("geometry_verified") for t in targets),
                point_only(obj),
                not any(t.get("physical_proximity_method") == POINT_RAY for t in targets),
                -len(set(evidence[eid].get("evidence_refs") or ())), -len(targets), eid)

    def compatible(a, b):
        if dist(centers[a], centers[b]) > MAX_CENTER_M:
            return False
        return any(y in nearby(x) and x in nearby(y)
                   for x in approaches[a] for y in approaches[b])

    removed = {}
    for group in buckets.values():
        if len(group) < 2:
            continue
        clusters = []
        for eid in sorted(group, key=rank):
            choices = [c for c in clusters if all(compatible(eid, other) for other in c)]
            if not choices:
                clusters.append([eid])
                continue
            winner = min(choices, key=lambda c: dist(centers[eid], centers[c[0]]))
            removed[eid] = winner[0]
            winner.append(eid)
    return removed

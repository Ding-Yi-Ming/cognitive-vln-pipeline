"""All future information stays on this side of the supervision boundary."""

import math

from .route_alignment import AlignmentError


def terminal_start(distances, anchor_indices, success_m):
    # Match VLN-CE's strict geodesic success inequality, including at 3 m.
    if not distances or not distances[-1] < success_m:
        raise AlignmentError("END_OUTSIDE_SUCCESS")
    first = len(distances) - 1
    while first and distances[first - 1] < success_m:
        first -= 1
    last_required = anchor_indices[-2] if len(anchor_indices) > 2 else 0
    first = max(first, last_required)
    if not first:
        raise AlignmentError("AMBIGUOUS_ALL_NEAR")
    return first


def label_next_neighbors(candidates, next_node, stop):
    if stop:
        return []
    if next_node not in candidates:
        raise AlignmentError("MISSING_REFERENCE_EDGE")
    return [candidates.index(next_node)]


def groups(graph, state, x, next_node, threshold):
    tags = ["single"] if len(x["rows"]) == 1 else []
    if len(x["rows"]) >= 3:
        tags.append("branch")
    if next_node is not None:
        u = state.node
        edge = graph.edge(u, next_node)
        if len(edge.regions) > 1:
            tags.append("cross_region")
        if state.node_visits[next_node]:
            tags.append("return")
        rel = x["geometry"][x["rows"].index(next_node)]
        angle = math.degrees(math.atan2(float(rel[0]), -float(rel[2])))
        tags.append("turn" if abs(angle) >= threshold else "straight")
    return tags

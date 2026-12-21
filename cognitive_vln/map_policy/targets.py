import math

import numpy as np

from .route_alignment import follows


def region_target(rooms, t):
    here = rooms[t]
    if not here:
        return []
    for later in rooms[t + 1 :]:
        entering = sorted(set(later) - set(here))
        if entering:
            return entering
    return here


def label_candidates(graph, cand, route, t, terminal, rooms, c, invalid):
    """Future data begins here. Neither the graph nor the candidate set is modified."""
    advance, prefix = route.prefix(t, c)
    goal = prefix[-1]
    pos = []
    reason = invalid or (cand.status if cand.status != "OK" else "")
    if not reason and not terminal:
        reason = "OUTSIDE_EQUIVALENCE"
        for i, (point, path) in enumerate(zip(cand.xyz, cand.paths)):
            if math.dist(goal, point) > c["equivalent_distance_m"]:
                continue
            error = graph.env.path(point, goal)[0]
            if error > c["equivalent_distance_m"]:
                continue
            reason = "NO_PROGRESS"
            if (
                error + 1e-4 >= advance
                or np.dot(point - prefix[0], goal - prefix[0]) <= 0
            ):
                continue
            reason = "OFF_ROUTE"
            if follows(graph.env, path, prefix, advance, c):
                pos.append(i)
        if pos:
            reason = ""
    # Surface distance to the nearest accepted point. Only used by metrics.
    errors = np.full(len(cand.node_rows), np.nan, dtype=np.float32)
    if pos:
        for j, p in enumerate(cand.xyz):
            if j in pos:
                errors[j] = 0
            else:
                best = math.inf
                for lower, i in sorted((math.dist(p, cand.xyz[i]), i) for i in pos):
                    if lower >= best:
                        break
                    best = min(best, graph.env.path(p, cand.xyz[i])[0])
                errors[j] = best
    tags = []
    if cand.branches >= 3:
        tags.append("branch")
    end = min(
        len(rooms) - 1, int(np.searchsorted(route.lengths, route.lengths[t] + advance))
    )
    if rooms[t] and any(set(r) - set(rooms[t]) for r in rooms[t + 1 : end + 1]):
        tags.append("cross_region")
    if route.lengths[-1] - route.lengths[t] <= c["lookahead_m"]:
        tags.append("final")
    return dict(
        positive=pos,
        stop=terminal,
        reason=reason,
        covered=not reason,
        teacher=goal.tolist(),
        reference_index=t,
        region_target=[] if invalid else region_target(rooms, t),
        errors=errors,
        tags=tags,
    )

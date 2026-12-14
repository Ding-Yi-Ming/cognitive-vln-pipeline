"""Build a small set of competing, executable stopping decisions.

The geometric model is the agent's graph, including any current exclusions.
No pathfinder, reference poses, episode IDs or other instructions are inputs.
The progress prior is specific to long R2R-style instructions. It is optional
here so that it can be ablated separately from the stop decoder.
"""
from math import exp, isfinite

from ..mapping.geometry import graph_distances
from .sol_context import travel_sketch


def progress_cost(meters):
    """Broad soft interval on net progress. A detour cannot buy extra progress."""
    return min(1., max(0., (6. - meters) / 4., (meters - 17.) / 8.))


def _coverage(meters):
    # Robust to discretization. Use graph distance, even for adjacent rooms.
    return min(1., max(0., (3.4 - meters) / 1.5))


def _suffix(route, planner):
    """Only shorten along the terminal 1.7 m of the actual proposal."""
    gap = 0.
    node = route["goal"]
    yield node, len(route["edges"]), gap
    for j in reversed(range(len(route["edges"]))):
        edge = planner.edges[route["edges"][j]]
        gap += edge["length_m"]
        if gap > 1.7:
            break
        node = edge["from"]
        if node != planner.start_attachment["node"] and planner.nodes[node].get(
                "navigation_attributes", {}).get("can_stop", True):
            yield node, j, gap


def select_stops(routes, scores, planner, *, progress=True, limit=3):
    """Choose a stop on the leading approach, then explain residual alternatives.

    A fused rank step near rank one is about 2/(61*62). Rescale before
    comparing with progress. Weights are relative support, not calibrated
    success probabilities. One vote per distinct proposed goal.
    """
    if not routes or limit < 1:
        return []
    goals = [r["goal"] for r in routes]
    if len(set(goals)) != len(goals):
        raise ValueError("expected distinct joint route goals")
    start = planner.start_attachment["node"]
    cache = {}

    def distances(n):
        if n not in cache:
            cache[n] = graph_distances(planner.nodes, planner.edges, n, planner.blocked)[0]
        return cache[n]

    travel = distances(start)
    if any(k not in travel or not isfinite(scores[k]) for k in goals):
        raise ValueError("unreachable or invalid route")
    best = max(scores[k] for k in goals)
    logits = {k: (scores[k] - best) * 1900. * .23 -
              (progress_cost(travel[k]) if progress else 0.) for k in goals}
    peak = max(logits.values())
    mass = {k: exp((v - peak) / .45) for k, v in logits.items()}
    initial = sum(mass.values())
    result, used = [], set()
    for _ in range(min(len(routes), limit)):
        lead = max(goals, key=mass.get)
        if mass[lead] <= 1.e-12:
            break
        route = routes[goals.index(lead)]

        def support(node):
            row = distances(node)
            return sum(mass[k] * _coverage(row.get(k, float("inf"))) for k in goals)

        def utility(option):
            node = option[0]
            # Retain the leading semantic match unless there is independent
            # support for a slightly earlier stop on the same walk.
            return support(node) * (1. + .6 * exp(-distances(node)[lead] / 1.7))

        options = [o for o in _suffix(route, planner) if o[0] not in used]
        if not options:
            mass[lead] = 0.
            continue
        stop, count, cut = max(options, key=utility)
        used.add(stop)
        result.append(dict(lead=lead, stop=stop, edge_count=count, shortened_m=cut,
                           progress_m=travel[lead], residual_support=support(stop)/initial))
        # Do not spend the next slot on another rendering of this stop.
        for k in goals:
            mass[k] *= 1. - _coverage(distances(stop).get(k, float("inf")))
        mass[lead] = 0.
    return result


def _compact(routes, planner, index, forward):
    """Factor out common edges. Mark what differs after the fork, in map terms."""
    common = 0
    for column in zip(*(r["edges"] for r in routes)):
        if len(set(column)) > 1:
            break
        common += 1
    shared = routes[0]["edges"][:common]
    origin = planner.start_attachment["node"]
    prefix = [planner.nodes[origin]["position"]] + [
        planner.nodes[planner.edges[k]["to"]]["position"] for k in shared]
    if shared:
        a, b = prefix[-2:]
        facing = [y-x for x, y in zip(a, b)]
    else:
        facing = forward
    tails, names = [], []
    for r in routes:
        keys = r["edges"][common:]
        nodes = [planner.edges[k]["to"] for k in keys]
        path = [prefix[-1]] + [planner.nodes[n]["position"] for n in nodes]
        rooms = []
        for n in nodes or [r["goal"]]:
            labels = [index.names[k] for k in planner.nodes[n]["regions"] if k in index.names]
            if labels and (not rooms or rooms[-1] != labels):
                rooms.append(labels)
        local = [index.names[k] for k in index.local.get(r["goal"], ()) if k in index.names]
        names.append(list(dict.fromkeys(local)))
        tails.append(dict(turns=travel_sketch(path, facing) or "stop", rooms=rooms,
                          remaining_m=round(sum(planner.edges[k]["length_m"] for k in keys), 2)))
    common_names = set.intersection(*map(set, names)) if len(names) > 1 else set()
    for tail, local in zip(tails, names):
        tail["distinct_nearby"] = [k for k in local if k not in common_names][:6]
    return dict(shared=travel_sketch(prefix, forward), alternatives=tails)


def contrast_stops(routes, ranked, planner, index, point, forward, local, materialize, describe):
    """Compile alternatives without modifying the original search result."""
    by_goal = {r["goal"]: r for r in routes}
    meta = ranked[1]
    stops = select_stops(routes, meta["combined"], planner)
    selected = []
    for stop in stops:
        r = by_goal[stop["lead"]]
        goal = stop["stop"]
        if goal != r["goal"]:
            edges = r["edges"][:stop["edge_count"]]
            # Rebuild the path through the retained anchors. Never use the
            # original terminal point, description or evidence past the cut.
            anchors = set(r["matched"])
            kept = [planner.edges[k]["to"] for k in edges if planner.edges[k]["to"] in anchors]
            r = dict(id=goal, goal=goal, kind="known", edges=edges, matched=kept+[goal])
            r["path"] = materialize(planner, r, point, local)
            r["description"] = describe(index, planner, r, forward)
        selected.append(r)
    compact = _compact(selected, planner, index, forward)
    info = dict(meta, mode="contrast_stops", joint_scores=meta["combined"],
                combined={s["stop"]: len(stops)-j for j, s in enumerate(stops)},
                stops=stops, contrast=compact)
    return selected, (selected[0], info)


def replay_slot(routes, ranked, slot):
    """Force a fixed one-based alternative for a separate motor rollout.

    This deliberately accepts no evaluator labels. A missing slot is recorded
    as unavailable so it cannot be mistaken for another run of the leader.
    """
    if slot not in (1, 2, 3):
        raise ValueError("contrast slot must be 1, 2 or 3")
    if slot > len(routes):
        return None
    if slot == 1:
        return ranked
    return routes[slot-1], dict(ranked[1], mode="contrast_replay", forced_slot=slot)

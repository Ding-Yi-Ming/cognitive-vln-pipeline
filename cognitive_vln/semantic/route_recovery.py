"""Keep the intended destination while trying different verified approaches."""
from math import dist

from ..mapping.geometry import graph_distances
from .map import project_on_path
from .sol_navigation import checked_path, route_choices


def quarantine(planner, choice, point):
    """Only exclude the failed directed segment for the current episode."""
    keys = []
    for key in choice["edges"]:
        edge = planner.edges[key]
        where = project_on_path(edge["path"], point, height_aware=True)
        if where is not None and key not in planner.blocked:
            # At a junction prefer the outgoing edge, not the successful approach.
            keys.append((dist(point, where[2]), dist(point, edge["path"][0]), key))
    if keys:
        gap, _, key = min(keys)
        if gap <= planner.start_snap_m:
            planner.blocked.add(key)
            return key
    return None


def alternatives(planner, goal, cue, index):
    """Other stopping points for the same mapped instance, portal side or room."""
    regions = planner.nodes[goal]["regions"]
    matched = [key for key in cue.get("ids", []) if goal in index.links.get(key, {})]
    if not matched:
        return {}
    # Restrict substitutes to the same final identity and a short geodesic neighborhood.
    nearby, _ = graph_distances(planner.nodes, planner.edges, goal, planner.blocked)
    return {n: nearby[n] for k in matched for n in index.links[k] if n in nearby and n != goal
            and nearby[n] <= 1.25 and planner.nodes[n]["regions"] == regions
            and planner.nodes[n].get("navigation_attributes", {}).get("can_stop", True)}


def recover_route(planner, live, point, goal, nearby, attempted):
    routes = route_choices(planner, live, point, [goal, *nearby])
    for end in sorted(routes, key=lambda n: (n != goal, routes[n][0] + nearby.get(n, 0.), n)):
        edges = routes[end][2]
        if (end, tuple(edges)) in attempted:
            continue
        path = checked_path(planner, point, planner.nodes[end]["position"], edges, live.local)
        return dict(id=end, kind="known", goal=end, edges=edges, path=path)
    return None

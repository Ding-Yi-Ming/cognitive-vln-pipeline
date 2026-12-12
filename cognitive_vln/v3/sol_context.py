"""Text-only navigation evidence, independent of task labels and evaluation data."""
from collections import defaultdict
from math import dist, hypot

from ..habitat import signed_turn
from ..pipeline.world import vector
from .directional_bindings import PROTOCOL as DIRECTIONAL_PROTOCOL
from .map import route_evidence

POLICY = "sol_map_routes_v3"
DIRECTIONAL_POLICY = "sol_directional_approaches_v1"


def policy_for(data):
    if data.get("source", {}).get("directional_bindings") == DIRECTIONAL_PROTOCOL:
        return DIRECTIONAL_POLICY
    return POLICY


_INTRO = """Follow the indoor instruction using only this map, current pose and executed history.
Treat map labels and descriptions as observations. Never use tools, hidden episode data,
external knowledge of the scene or previous tests. There is no live image."""
_SELECT = """Pick any ID in nodes, the union of all high-level and nearby nodes. A null route_m
means no verified route currently reaches that point. The motor follows the mapped
path, possibly around obstacles. You can choose an intermediate node for a turn or
to inspect the next options. You alone select the route and decide when to stop."""
_LEGEND = """World positions are [X,Y,Z] in metres. Y is height. Bearings are relative to the
current forward vector. In a travel sketch, R90 2.1m L45 1.2m means turn right
90 degrees, travel 2.1 m, then turn left 45 and go 1.2 m. S means straight.
Sketches approximate path shape. Small steering adjustments need not be instruction turns.
Each ID identifies the same object, region, portal or node across tables.
Bearing points directly at a location. Travel accounts for the path around obstacles.
Crossings list [portal ID, departure side, arrival side].
A landmark binding is a way to approach or observe an object. Compare coordinates,
observed footprint and room to tell which side of it you would reach. Along-route
landmarks are representative spatial estimates in travel order. L and R refer to the travel direction.
end_near maps landmark IDs to the estimated side of the final approach, when known.
The same landmark may be approached from multiple sides. The pose is authoritative.
A portal's nearest nodes are location clues only. Only bound crossings have verified
edge directions. A semantic-only portal can still identify a destination. Map regions
can split one physical space, and several spaces can have similar names.

Match the whole instruction in order. Compare the likely turns, distances, exits and
landmarks along each plausible route, including intermediate points and the final
approach direction. Use actual movement to check which parts are complete. Reconcile
ambiguous names with the rest of the route. Before stopping, check the last required
turn, side, crossing and stopping relation. When already there, avoid walking on to
another instance or to the center of a space unnecessarily. If a move fails, use
the new pose and available routes to reconsider the next move."""
_DIRECTIONAL_LEGEND = """Positions are [X,Y,Z] metres, Y up. Map N is -Z, E is +X. A bearing is relative
to your current heading (L/R degrees, S straight). route_m follows the walkable path.
near_side_m maps each landmark ID to [side of the object where the node lies,
approximate horizontal gap in metres to its observed footprint]. For example, E
puts you east of that landmark. Other bindings can be observation points.
Use the same ID across nodes to compare approaches to one object. Check which
other landmarks and exits share each side. A semantic-only portal is a location
clue. Only verified crossings have bound edges. Follow the instruction in order.
Check actual movement, turns, crossings and the required stopping side before
stopping. In executed travel, R90 2m means turn right 90 degrees and go 2 m."""
_REPLY = '\nReply with exactly one JSON object, either {"node":"a listed node ID"} or {"stop":true}.'
SYSTEM = "\n\n".join((_INTRO, _SELECT, _LEGEND)) + _REPLY
DIRECTIONAL_SYSTEM = "\n\n".join((_INTRO, _SELECT, _DIRECTIONAL_LEGEND)) + _REPLY
_BLOCKED = """
There is currently no verified onward route. Use the instruction, map, actual pose
and journey so far to decide whether the requested destination has been reached.
Lack of a route is not evidence of arrival. No more movement is available.
Reply with {"stop":true} only if the instruction is complete, otherwise {"blocked":true}."""


NO_ROUTE_SYSTEM = "\n\n".join((_INTRO, _LEGEND)) + _BLOCKED
DIRECTIONAL_NO_ROUTE = "\n\n".join((_INTRO, _DIRECTIONAL_LEGEND)) + _BLOCKED


def xyz(point):
    return None if point is None else [round(float(v), 2) for v in point]


def _turn(angle):
    if abs(angle) < 12:
        return "S"
    return ("L" if angle > 0 else "R") + str(round(abs(angle)))


def _corners(path, tolerance=.18):
    """Simplify the horizontal trace for display only, retaining reversals."""
    if len(path) <= 2:
        return list(path)
    keep = {0, len(path) - 1}
    pending = [(0, len(path) - 1)]
    while pending:
        first, last = pending.pop()
        x, _, z = path[first]
        dx, dz = path[last][0] - x, path[last][2] - z
        norm = dx * dx + dz * dz
        worst, pivot = tolerance, None
        for i in range(first + 1, last):
            u, v = path[i][0] - x, path[i][2] - z
            t = max(0., min(1., (u * dx + v * dz) / norm)) if norm else 0.
            gap = hypot(u - t * dx, v - t * dz)
            if gap > worst:
                worst, pivot = gap, i
        if pivot is not None:
            keep.add(pivot)
            pending.extend(((first, pivot), (pivot, last)))
    return [path[i] for i in sorted(keep)]


def travel_sketch(path, forward):
    points = _corners(path)
    legs = []
    for a, b in zip(points, points[1:]):
        delta = vector(a, b)
        if hypot(delta[0], delta[2]) < .02:
            continue
        legs.append(f"{_turn(signed_turn(forward, delta))} {dist(a, b):.1f}m")
        forward = delta
    return " ".join(legs)


def _portal(row):
    # A visual impression, verified threshold and neighboring regions have different roles.
    info = {k: row[k] for k in ("kind", "scope", "description", "motion", "material",
                               "context_regions", "bound_regions", "nearest_nodes", "sides",
                               "directions") if row.get(k)}
    info.update(position=xyz(row["position"]), regions=row.get("connections", []),
                binding_status="verified_crossing" if row.get("geometry_edges") else "semantic_only")
    if row.get("threshold_position") is not None:
        info["threshold_position"] = xyz(row["threshold_position"])
    if not row.get("geometry_edges"):
        info.pop("directions", None)
        info.pop("sides", None)
        info.pop("bound_regions", None)
    return info


def map_facts(data):
    sem = data["semantic"]
    directional = policy_for(data) == DIRECTIONAL_POLICY
    objects, bindings = {}, defaultdict(lambda: defaultdict(list))
    for eid, obj in sem["entities"].items():
        if obj["status"] == "rejected":
            continue
        info = {"name": obj["name"], "position": xyz(obj["position"]), "region": obj["region"]}
        for key in ("aliases", "attributes", "localization_quality"):
            if obj.get(key):
                info[key] = obj[key]
        if obj["status"] != "confirmed":
            info["status"] = obj["status"]
        extent = obj.get("landmark_extent") or {}
        bounds = extent.get("footprint_xz")
        if bounds and extent.get("is_observed_extent") and len(bounds) == 2 and dist(*bounds) >= .75:
            info["observed_bounds_xz"] = [xyz(point) for point in bounds]
        objects[eid] = info
        for target in obj["targets"]:
            row = bindings[target["node"]]
            if directional and target["kind"] == "near_landmark" and target.get("approach_side"):
                row.setdefault("near_side_m", {})[eid] = [
                    target["approach_side"], round(target["approach_range_m"], 2)]
            else:
                row[target["kind"]].append(eid)
    regions = {rid: {k: row[k] for k in ("label", "anchors", "floor", "features") if k in row}
               for rid, row in sem["regions"].items()}
    portals = {pid: _portal(row) for pid, row in sem.get("portals", {}).items()}
    high_edges = {nid: [] for nid in sorted(data["decision_graph"]["nodes"])}
    for edge in data["decision_graph"]["edges"].values():
        high_edges[edge["from"]].append([edge["to"], round(edge["length_m"], 2)])
    return {"regions": regions, "portals": portals, "landmarks": objects,
            "high_level_edges": high_edges, "high_level_nodes": list(high_edges)}, bindings


def relative(position, origin, forward):
    delta = vector(origin, position)
    return {"distance_m": round(dist(position, origin), 2),
            "bearing": _turn(signed_turn(forward, delta)) if hypot(delta[0], delta[2]) > .06 else "here"}


def route_regions(data, via):
    sequence = []
    for nid in via:
        regions = data["geometry"]["nodes"][nid]["regions"]
        if regions and (not sequence or sequence[-1] != regions):
            sequence.append(regions)
    return sequence


def route_preview(data, path, forward, via, edges):
    """Describe the path the motor will actually receive, without selecting or scoring it."""
    preview = {"route_regions": route_regions(data, via), "travel": travel_sketch(path, forward)}
    crossings, seen, end_near = [], set(), {}
    # Keep the event order through clutter. The full inventory and bindings remain available.
    landmarks = []
    for event in route_evidence(data, path, via, edges, prepare_projection=True):
        if event.get("portal"):
            crossings.append([event["portal"], event.get("from_side"), event.get("to_side")])
        elif event["type"] == "elevation_transition":
            preview["elevation"] = event["label"]
        elif event["type"] == "approach_landmark":
            end_near[event["entity"]] = event.get("side")
        elif event["type"] == "pass_landmark":
            key = event["label"], event.get("side")
            if key not in seen:
                seen.add(key)
                side = {"left": " L", "right": " R"}.get(event.get("side"), "")
                landmarks.append(event["label"] + side)
    if len(landmarks) <= 8:
        along = landmarks
    else:
        along = [landmarks[round(i * (len(landmarks) - 1) / 7)] for i in range(8)]
    if end_near:
        preview["end_near"] = end_near
    if crossings:
        preview["crossings"] = crossings
    if along:
        preview["along"] = ", ".join(along)
    return preview


def history_entry(decision):
    row = {"selected": decision["selected_id"], "outcome": decision["result"],
           "position_after": decision["position_after"]}
    if "executed" in decision:
        movement = decision["executed"]
        row.update(travel=decision["actual_travel"], moved_m=movement["moved_m"],
                   regions=movement["regions"], forward_after=decision["forward_after"],
                   events=[{k: ev[k] for k in ("type", "label", "entity", "side", "s_m", "portal", "from_side", "to_side")
                            if k in ev} for ev in movement["events"]])
    return row

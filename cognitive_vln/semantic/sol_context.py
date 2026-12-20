"""Map and movement evidence for Sol navigation, independent of task labels and evaluation data."""
from collections import defaultdict
from math import dist, hypot, isfinite
from textwrap import shorten

from ..habitat import signed_turn
from ..pipeline.point_landmarks import point_only
from ..pipeline.world import vector
from .approach_refine import is_point_approach
from .directional_bindings import PROTOCOL as DIRECTIONAL_PROTOCOL
from .map import project_on_path, route_evidence
from .portal_discovery import SEMANTIC_ANCHOR_M
from .portal_review import portal_label, route_portal_events

POLICY = "sol_map_routes_v4"
DIRECTIONAL_POLICY = "sol_directional_approaches_v3"


def policy_for(data):
    if data.get("source", {}).get("directional_bindings") == DIRECTIONAL_PROTOCOL:
        return DIRECTIONAL_POLICY
    return POLICY


_INTRO = """Follow the indoor instruction using only this map, current pose and executed history.
Treat map labels and descriptions as observations. Never use tools, hidden episode data,
external knowledge of the scene or previous tests. There is no live image."""
_RGB_INTRO = """Follow the indoor instruction using only this map, current pose, executed history
and the single current forward-facing RGB image. The image shows the view along the
current forward vector. Treat map labels, descriptions and the image as observations.
Never use tools, hidden episode data, external knowledge of the scene or previous tests."""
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
_DIRECTIONAL_LEGEND = """Positions are [X,Y,Z] metres, Y up. N is -Z, E is +X. Bearing points directly
to the endpoint relative to your heading. For a detour follow the travel sketch
(S straight, R90 2m turn right 90 degrees and walk 2 m). route_m and route_regions
refer to the graph. The motor can smooth the path. Crossings give planned verified
[portal, from side, to side]. A semantic-only opening is a location clue.

Each landmark cue is a mapping observation. Different IDs can describe parts of
one object. near_side_m gives [world side, horizontal gap in metres] to the observed
footprint. patch_side_m describes only a partial observation. Its edges cannot
establish the ends of the whole object. Other bindings can be observation points.

Use executed_history for progress. side_trace follows your actual positions around
observed bounds in order (inside means inside the XZ box). near_openings records
proximity only. Check the region entered and where you face separately.
Match turns to the specified places in order. Initial alignment and obstacle
steering can produce several turn events in one leg. Before moving on, compare
stopping here with continuing, especially just beyond an opening or beside an
object. Check the final relation and the whole route even when a label matches."""
_EVIDENCE = """Observed size is [X span, height, Z span] in metres. observed_bounds_xz
gives [[west,north],[east,south]] for the measured part only. To walk around
an object check the ends and change of side against the actual path.
near_point_estimate marks a nearby navigation node. The space between the node
and the estimated object position may be blocked.
observe_landmark names a historical viewpoint. Neither proves visibility or
arrival. Compare door descriptions and connected rooms. nearest_openings,
route_near_openings and near_openings give distance in metres only. A route
can pass close to a door without crossing it. Verify which side you reached."""
_REPLY = '\nReply with exactly one JSON object, either {"node":"a listed node ID"} or {"stop":true}.'
SYSTEM = "\n\n".join((_INTRO, _SELECT, _LEGEND, _EVIDENCE)) + _REPLY
DIRECTIONAL_SYSTEM = "\n\n".join((_INTRO, _SELECT, _DIRECTIONAL_LEGEND, _EVIDENCE)) + _REPLY
_BLOCKED = """
There is currently no verified onward route. Use the instruction, map, actual pose
and journey so far to decide whether the requested destination has been reached.
Lack of a route is not evidence of arrival. No more movement is available.
Reply with {"stop":true} only if the instruction is complete, otherwise {"blocked":true}."""


NO_ROUTE_SYSTEM = "\n\n".join((_INTRO, _LEGEND, _EVIDENCE)) + _BLOCKED
DIRECTIONAL_NO_ROUTE = "\n\n".join((_INTRO, _DIRECTIONAL_LEGEND, _EVIDENCE)) + _BLOCKED


def with_current_rgb(system):
    """Keep the same action contract and map legend for both observation modes."""
    if not system.startswith(_INTRO):
        raise ValueError("Unrecognized Sol navigation prompt")
    return _RGB_INTRO + system[len(_INTRO):]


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


def _portal(row, regions):
    # A visual impression, verified threshold and neighboring regions have different roles.
    info = {k: row[k] for k in ("kind", "scope", "description", "motion", "material",
                               "context_regions", "bound_regions", "nearest_nodes", "sides",
                               "directions") if row.get(k)}
    info.update(position=xyz(row["position"]), regions=row.get("connections", []),
                binding_status="verified_crossing" if row.get("geometry_edges") else "semantic_only")
    label = portal_label(row)
    linked = info.get("bound_regions") if row.get("geometry_edges") else None
    rooms = [regions[r]["label"] for r in (linked or info["regions"]) if r in regions]
    if rooms:
        info["room_labels"] = rooms
        if label in {"entrance", "door", "doorway"}:
            if len(rooms) == 2:
                label += " between " + " and ".join(rooms)
            elif len(rooms) == 1:
                label += " in " + rooms[0]
    info["description"] = label
    if row.get("threshold_position") is not None:
        info["threshold_position"] = xyz(row["threshold_position"])
    if not row.get("geometry_edges"):
        info.pop("directions", None)
        info.pop("sides", None)
        info.pop("bound_regions", None)
    return info


def _review_details(obj):
    """Only carry a short observation from a retained, reviewed photograph."""
    review = obj.get("vlm_annotation") or {}
    if obj.get("status") != "confirmed" or review.get("status") != "confirmed":
        return {}
    details = {"partial": True} if review.get("object_type") == "partial_object" else {}
    cues = review.get("visual_cues") or {}
    excluded = set(review.get("suspect_refs") or ()) | set(review.get("remove_refs") or ())
    for ref in review.get("evidence_refs") or ():
        if ref in excluded or (obj.get("review_evidence") is not None and ref not in obj["review_evidence"]):
            continue
        cue = cues.get(ref)
        if isinstance(cue, str) and cue.strip():
            details["cue"] = shorten(cue, width=112, placeholder="…")
            break
    return details


def _observed_dimensions(obj):
    """Use only measured extents, never infer a footprint from point landmarks."""
    extent = obj.get("landmark_extent") or {}
    if point_only(obj) or not extent.get("is_observed_extent"):
        return {}
    bounds = extent.get("footprint_xz")
    if not bounds or len(bounds) != 2 or any(len(p) != 2 for p in bounds):
        return {}
    lo, hi = bounds
    if not all(isfinite(a) and isfinite(b) and a <= b for a, b in zip(lo, hi)):
        return {}
    size = extent.get("size_xyz_m")
    measured = size and len(size) == 3 and all(isfinite(v) and v >= 0 for v in size)
    if dist(lo, hi) < .75 and not (measured and size[1] >= .75):
        return {}
    info = {"observed_bounds_xz": [xyz(lo), xyz(hi)]}
    if measured:
        info["observed_size_xyz_m"] = xyz(size)
    else:
        info["observed_size_xz_m"] = xyz([b-a for a, b in zip(lo, hi)])
    return info


def map_facts(data):
    sem = data["semantic"]
    directional = policy_for(data) == DIRECTIONAL_POLICY
    objects, bindings = {}, defaultdict(lambda: defaultdict(list))
    for eid, obj in sem["entities"].items():
        if obj.get("status") == "rejected":
            continue
        info = {"name": obj["name"], "position": xyz(obj["position"]), "region": obj["region"]}
        if directional:
            info.update(_review_details(obj))
        for key in ("aliases", "attributes", "localization_quality"):
            if obj.get(key):
                info[key] = obj[key]
        if obj.get("status") not in {None,"confirmed","mapped"}:
            info["status"] = obj["status"]
        info.update(_observed_dimensions(obj))
        objects[eid] = info
        if point_only(obj):
            info["requires_visual_confirmation"] = True
            # Keep the point and the archived viewpoint separate on older
            # maps too. A region assigned from a point can be across a wall.
            checked = [t for t in obj["targets"] if is_point_approach(t)]
            if checked:
                for target in checked:
                    bindings[target["node"]]["near_point_estimate"].append(eid)
            else:
                info["region"] = None
                views = sorted({v["node"] for v in obj.get("views", [])})
                info["viewpoint_regions"] = sorted({r for n in views
                    for r in data["geometry"]["nodes"].get(n, {}).get("regions", [])})
                for node in views:
                    bindings[node]["observe_landmark"].append(eid)
            continue
        for target in obj["targets"]:
            row = bindings[target["node"]]
            if directional and target["kind"] == "near_landmark" and target.get("approach_side"):
                key = "patch_side_m" if info.get("partial") else "near_side_m"
                row.setdefault(key, {})[eid] = [
                    target["approach_side"], round(target["approach_range_m"], 2)]
            else:
                row[target["kind"]].append(eid)
    regions = {rid: {k: row[k] for k in ("label", "anchors", "floor", "features") if k in row}
               for rid, row in sem["regions"].items()}
    portals = {pid: _portal(row, regions) for pid, row in sem.get("portals", {}).items()}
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


def _opening_range(rooms, transitions):
    # Use the existing semantic anchor radius only for a matching room pair.
    # A transition alone does not identify which door was used.
    if len(rooms) == 2 and frozenset(rooms) in transitions:
        return SEMANTIC_ANCHOR_M
    return .5


def _room_pairs(sequence):
    return {frozenset((a, b)) for a, b in zip(sequence, sequence[1:]) if a and b and a != b}


def directional_preview(data, path, forward, via, edges):
    """Keep graph context separate from the movements on the smoothed path."""
    preview = {}
    regions = route_regions(data, via)
    if len(regions) > 1:
        preview["route_regions"] = regions
    sketch = travel_sketch(path, forward)
    if sketch:
        preview["travel"] = sketch
    if edges:
        def project(point, **kwargs):
            return project_on_path(path, point, **kwargs)

        events = sorted(route_portal_events(data, edges, project), key=lambda ev: ev["s_m"])
        if events:
            preview["crossings"] = [[ev["portal"], ev.get("from_side"), ev.get("to_side")] for ev in events]
    # A semantic opening may have no selectable station on either side.
    # Report only proximity to the actual smoothed path, never a crossing.
    transitions = _room_pairs([r[0] if len(r) == 1 else None for r in regions])
    close = []
    for pid, portal in data["semantic"].get("portals", {}).items():
        if portal.get("geometry_edges"):
            continue
        point = portal["position"]
        near = project_on_path(path, point, height_aware=True)
        if near and near[1] > .5:
            gap = dist(near[2], point)
            if gap <= _opening_range(portal.get("connections", []), transitions):
                close.append((near[1], pid, round(gap, 2)))
    if close:
        preview["route_near_openings"] = {pid: gap for _, pid, gap in sorted(close)}
    return preview


def movement_details(facts, movement, positions):
    """Describe completed motion only, including cases where execution stopped early."""
    static, bindings = facts
    supported = {event["entity"] for event in movement["events"] if "entity" in event}
    for node in movement.get("nodes", ()):
        supported.update(bindings.get(node, {}).get("near_side_m", {}))
    traces = {}
    for eid in sorted(supported):
        obj = static["landmarks"].get(eid, {})
        bounds = obj.get("observed_bounds_xz")
        if not bounds or obj.get("partial") or obj.get("status") or obj.get("position") is None:
            continue
        (west, north), (east, south) = bounds
        sides = []
        for x, y, z in positions:
            gap = hypot(max(west - x, 0., x - east), max(north - z, 0., z - south))
            if gap > 1.5 or abs(obj["position"][1] - y) > 2.:
                continue
            side = ("N" if z < north else "S" if z > south else "") + (
                "W" if x < west else "E" if x > east else "")
            side = side or "inside"
            if not sides or side != sides[-1]:
                sides.append(side)
        if sides:
            traces[eid] = " ".join(sides)
    details = {}
    if traces:
        details["side_trace"] = traces
    near = {}
    transitions = _room_pairs(movement.get("regions", []))
    for pid, portal in static["portals"].items():
        point = portal.get("threshold_position", portal["position"])
        gap = min(dist(point, p) for p in positions)
        limit = (_opening_range(portal["regions"], transitions)
                 if portal["binding_status"] == "semantic_only" else .5)
        if gap <= limit:
            near[pid] = round(gap, 2)
    if near:
        details["near_openings"] = near
    return details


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


def history_entry(decision, portals=None):
    row = {"selected": decision["selected_id"], "outcome": decision["result"],
           "position_after": decision["position_after"]}
    if "executed" in decision:
        movement = decision["executed"]
        for key in ("side_trace", "near_openings"):
            if key in movement:
                row[key] = movement[key]
        if portals and movement.get("near_openings"):
            row["opening_descriptions"] = {pid: portals[pid]["description"]
                                           for pid in movement["near_openings"] if pid in portals}
        row.update(travel=decision["actual_travel"], moved_m=movement["moved_m"],
                   regions=movement["regions"], forward_after=decision["forward_after"],
                   events=[{k: ev[k] for k in ("type", "label", "entity", "side", "s_m", "portal", "from_side", "to_side",
                                                "requires_visual_confirmation")
                            if k in ev} for ev in movement["events"]])
    return row

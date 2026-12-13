"""Score instruction relations on *planned* walks. No observations of task completion."""
from math import dist, hypot
import re

import numpy as np

from ..habitat import signed_turn
from .instruction_progress import alignment, parse, route_features
from .instruction_roles import focus_index, normalize, opening_request
from .route_elevation import choose_by_height
from .sol_context import _corners


def opening_evidence(request, openings, context, path, portals):
    """Count distinct, typed openings along the path, relative to the approach.

    At a turn into a doorway the final segment usually points straight at it.
    In that case use the incoming corridor direction. An ordinal alone does
    not verify a crossing, or give evidence past the end for 'last'.
    """
    if not request or request["number"] == -1:
        return {}, 0.
    eligible = []
    trace = _corners(path, tolerance=.35)
    for o in openings:
        key = o["id"]
        entry = context.get(key)
        if not entry or (request["rooms"] and not set(request["rooms"]).intersection(entry["rooms"])):
            continue
        side = o["side"]
        if side == "ahead" and o["gap"] <= 1.3 and len(trace) >= 3:
            p = portals[key]
            xyz = p.get("threshold_position") or p["position"]
            a, b = trace[-3:-1]
            delta = np.subtract(xyz, b)
            if .18 < hypot(delta[0], delta[2]) < 2.:
                angle = signed_turn(np.subtract(b, a), delta)
                if 35 <= abs(angle) <= 145:
                    side = "left" if angle > 0 else "right"
        eligible.append((o, side))
    if not eligible:
        return {}, 0.
    goal, side = min(eligible, key=lambda x: x[0]["gap"])
    if goal["gap"] > 1.3:
        return {}, 0.
    matching = [o["id"] for o, s in eligible if not request["side"] or s == request["side"]]
    info = dict(sequence=matching, goal=goal["id"], side=side)
    if goal["id"] not in matching:
        return info, 0. if side == "ahead" else -.32
    if request["number"] is None:
        return info, .32
    info["observed_order"] = matching.index(goal["id"]) + 1
    return info, .55 if info["observed_order"] == request["number"] else -.2


def transitions(walk, cues, regions):
    """Ordered room changes, including repeated room labels. Ignore ambiguous boundaries."""
    events, cursor = [], 1
    for cue in cues:
        motion = cue["motion"]
        if motion not in {"exit", "enter", "from"}:
            continue
        targets = set(cue["ids"]).intersection(regions)
        if not targets:
            continue
        for i in range(cursor, len(walk)):
            a, b = walk[i-1], walk[i]
            if not a or not b or a & b:
                continue
            before, after = bool(a & targets), bool(b & targets)
            if (before, after) == ((False, True) if motion == "enter" else (True, False)):
                events.append(dict(at=i, motion=motion, rooms=sorted((b if after else a) & targets)))
                cursor = i  # one boundary can be both an exit and an entry
                break
    return events


def end_of_flight(cue, node, index, planner):
    where = cue.get("end_of_flight")
    if not where:
        return 0.
    values = []
    for rid in sorted(set(node["regions"]).intersection(cue["ids"])):
        heights = [planner.nodes[n]["position"][1] for n in index.links.get(rid, {})]
        if heights and max(heights)-min(heights) > .15:
            low, high = min(heights), max(heights)
            progress = (node["position"][1]-low)/(high-low)
            values.append(progress if where == "top" else 1-progress)
    return .4*max(values, default=0.)


def opposite_side(focus, index, planner, start, goal):
    """Only use a measured object approach. No inferred footprint or wall projection."""
    for key in focus["ids"]:
        ctx = index.context.get(key)
        if not ctx or goal not in ctx["approaches"]:
            continue
        center = index.semantic["entities"][key]["position"]
        a = np.subtract(planner.nodes[start]["position"], center)[[0, 2]]
        b = np.subtract(planner.nodes[goal]["position"], center)[[0, 2]]
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom > .05:
            return -.45 * float(np.dot(a, b)) / denom
    return 0.


def score_walk(plan, route, cues, index, planner, forward):
    feats = route_features(planner, route, forward)
    parts = {}
    steps = [planner.edges[e]["from"] for e in route["edges"]] + [route["goal"]]
    walk = [set(planner.nodes[n]["regions"]) for n in steps]
    events = transitions(walk, cues, planner.regions)
    feats["transitions"] = events
    if events:
        parts["room_changes"] = min(.6, .29*len(events))
    if plan["turns"]:
        parts["turn_order"] = .44*alignment(plan["turns"], feats["turns"])
    focus = cues[focus_index(cues)]
    goal = route["goal"]
    node = planner.nodes[goal]
    ids = set(focus["ids"])
    if walk[-1] & ids and focus["motion"] not in {"exit", "from", "pass"}:
        parts["room"] = .2
    if focus.get("end_of_flight"):
        parts["flight"] = end_of_flight(focus, node, index, planner)
    if plan["other_side"]:
        parts["opposite"] = opposite_side(focus, index, planner, steps[0], goal)
    # Score path extent within the named region. A loop that returns to the
    # same position receives no credit, even if the walk itself is long.
    for cue in cues:
        if cue["motion"] != "across":
            continue
        rooms = set(cue["ids"]).intersection(planner.regions)
        for rid in sorted(rooms):
            hits = [n for n, rs in zip(steps, walk) if rid in rs]
            if hits:
                position = planner.nodes[hits[0]]["position"]
                extent = max((dist(position, planner.nodes[n]["position"])
                              for n in index.links[rid]), default=0.)
                if extent > 1.:
                    ratio = dist(position, planner.nodes[hits[-1]]["position"]) / extent
                    parts["across"] = max(parts.get("across", 0.), .95*ratio)
    # Passing requires movement beyond the aligned landmark. Remaining on
    # its approach or brushing a wall near it does not establish passage.
    passed = []
    cursor = 0
    for cue, at in zip(cues, route["matched"]):
        cursor = steps.index(at, cursor)
        if cue["motion"] != "pass":
            continue
        keys = [k for k in cue["ids"] if at in index.links.get(k, {})]
        if (keys and cursor < len(steps)-1
                and all(goal not in index.links[k] for k in keys)
                and dist(planner.nodes[at]["position"], node["position"]) > .5):
            passed.append(at)
    if passed:
        feats["passed"] = passed
        parts["pass"] = min(.36, .18*len(passed))
    portals = index.semantic.get("portals", {})
    opened = {o["id"] for o in feats["openings"] if o["crossed"]}
    # Check the exact aligned door. A different crossing elsewhere on the
    # route cannot satisfy "through this door".
    for cue, at in zip(cues, route["matched"]):
        if cue["motion"] == "through" and opened.intersection(cue["ids"], index.local.get(at, ())):
            parts["through"] = .42
    if ids.intersection(portals):
        nearby = [o for o in feats["openings"] if o["id"] in ids]
        if nearby:
            near = min(nearby, key=lambda o: o["gap"])
            parts["threshold"] = .25*max(0., 1.-near["gap"]/1.3)
            if focus["motion"] == "before" and near["crossed"]:
                parts["before"] = -.55
            sides = index.context.get(near["id"], {}).get("sides", {})
            preferred = set(focus.get("preferred_regions", []))
            if focus["motion"] == "enter" and sides.get(goal) in preferred:
                parts["inside"] = .36
    if plan["ordinal_request"]:
        feats["ordinal"], parts["ordinal"] = opening_evidence(
            plan["ordinal_request"], feats["openings"], index.context, route["path"], portals)
    if plan["requires_travel"] and plan["traverse"] and len(cues) > 1 and not plan["returns"]:
        if len(set(route["matched"])) == 1 and dist(route["path"][0], route["path"][-1]) < 1.:
            parts["stationary"] = -.55
    return dict(**feats, adjustments=parts)


def spatial_plan(instruction, cues, index):
    text = normalize(instruction, index.semantic)
    plan = parse(text)
    plan["ordinal_request"] = opening_request(text, index.semantic)
    if not re.search(r"\b(stop|wait|stand|stay|finish|halt)\b", text):
        plan["terminal"] = ""
    plan["other_side"] = bool(re.search(r"\b(?:other|opposite|far) side of\b", text))
    plan["destination"] = cues[focus_index(cues)]["phrase"]
    return plan


def choose_spatial_route(instruction, routes, cues, index, planner, forward):
    plan = spatial_plan(instruction, cues, index)
    _, meta = choose_by_height(instruction, routes)
    scores, evidence = {}, {}
    for route in routes:
        key = route["id"]
        evidence[key] = score_walk(plan, route, cues, index, planner, forward)
        scores[key] = meta["combined"][key] + sum(evidence[key]["adjustments"].values())
    meta.update(mode="spatial_routes", plan=plan, reranked=scores, evidence=evidence)
    return max(routes, key=lambda r: scores[r["id"]]), meta

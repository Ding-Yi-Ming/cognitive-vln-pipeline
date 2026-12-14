"""Ordered motion and opening evidence shared by the light and RGB policies.

The planned sequence is only a hypothesis. Progress receipts always come from
executed actions. No evaluator, reference route, scene identifier or target pose.
"""
from math import dist, hypot
import re

import numpy as np

from ..habitat import signed_turn
from .map import project_on_path
from .ordered_retrieval import words
from .route_elevation import choose_by_height
from .sol_context import _corners

ORDINAL = {"first": 1, "second": 2, "third": 3, "fourth": 4, "last": -1}
TURN = re.compile(r"\b(?:turn(?:ing)?|take|make|veer|bear|go|head|walk|hang)"
                  r"(?: a| an| hard| sharp| slight| immediate| the)* (left|right|around)\b")
DOOR = re.compile(r"\b(first|second|third|fourth|last) (?:open |closed )?"
                  r"(?:doorway|door|entrance|entry(?: way)?|opening)(?: on (?:the |your )?(left|right))?\b")
MOTION = re.compile(r"\b(?:exit|leave|walk|enter|continue|cross|move|climb|descend|proceed|pass|go|head)\b")


def parse(instruction):
    text = " ".join(words(instruction))
    order = DOOR.search(text)
    clauses = re.split(r"\b(?:stop|wait|stand|stay|finish|halt)\b", text)
    travel = bool(MOTION.search(clauses[0])) and not re.search(
        r"\b(?:do not|don t|never) (?:walk|go|move|leave|exit|cross)\b", clauses[0])
    return dict(turns=TURN.findall(text), requires_travel=travel,
                ordinal=ORDINAL[order[1]] if order else None, side=order[2] if order else None,
                terminal=clauses[-1].strip(),
                traverse=bool(re.search(r"\b(?:across|through|past|leave|exit|other side)\b", text)),
                returns=bool(re.search(r"\b(?:back|return|around|retrace)\b", text)))


def turns(path, forward):
    trace = _corners(path, tolerance=.35)
    result = []
    for a, b in zip(trace, trace[1:]):
        heading = np.subtract(b, a)
        if hypot(heading[0], heading[2]) < .28:
            continue
        angle = signed_turn(forward, heading)
        if abs(angle) > 145:
            result.append("around")
        elif abs(angle) >= 40:
            result.append("left" if angle > 0 else "right")
        forward = heading
    return result


def alignment(expected, actual):
    """Order-preserving alignment. Unmentioned turns are allowed on detours."""
    if not expected:
        return 0.
    scores = [0.] * (len(actual) + 1)
    for want in expected:
        nxt = [0.]
        for i, got in enumerate(actual):
            nxt.append(max(scores[i+1], nxt[-1], scores[i] + int(want == got)))
        scores = nxt
    return scores[-1] / len(expected)


def opening_sequence(path, portals, traversed):
    """Project each opening once, in travel order. A nearby opening is not a crossing."""
    nearby = []
    for key, portal in portals.items():
        p = portal.get("threshold_position", portal["position"])
        where = project_on_path(path, p, height_aware=True)
        if not where or abs(where[2][1] - p[1]) > .25 or where[0] > 1.3:
            continue
        offset, arc, hit, a, b = where
        angle = signed_turn(np.subtract(b, a), np.subtract(p, hit))
        side = "ahead" if offset < .18 or abs(angle) < 35 or abs(angle) > 145 else (
            "left" if angle > 0 else "right")
        crossed = bool(traversed.intersection(portal["geometry_edges"])) and offset <= .30
        nearby.append(dict(id=key, along=round(arc, 2), side=side, crossed=crossed,
                           gap=round(dist(path[-1], p), 2)))
    return sorted(nearby, key=lambda x: (x["along"], x["id"]))


def route_features(planner, route, forward):
    path = route["path"]
    openings = opening_sequence(path, planner.data["semantic"]["portals"], set(route["edges"]))
    return dict(turns=turns(path, forward), openings=openings)


def ordinal_score(plan, openings):
    if not plan["ordinal"]:
        return 0.
    # "last" needs evidence beyond the endpoint. Never infer it by list length.
    if plan["ordinal"] < 0:
        return 0.
    visible = [o for o in openings if not plan["side"] or o["side"] == plan["side"]]
    if not visible:
        return 0.
    nearest = min(visible, key=lambda o: o["gap"])
    if nearest["gap"] > 1.3:
        return 0.
    return .4 if visible.index(nearest) + 1 == plan["ordinal"] else -.2


def score(plan, feats, route, cues, index, planner):
    """Bounded soft preferences in graph reward units. No route is unlocked."""
    values = {}
    if plan["turns"]:
        values["turns"] = .48 * alignment(plan["turns"], feats["turns"])
    if plan["ordinal"]:
        values["ordinal"] = ordinal_score(plan, feats["openings"])
    edges = [planner.edges[e] for e in route["edges"]]
    if not plan["returns"]:
        # Reject no paths. An explicit return can legitimately revisit the same edge.
        reversals = sum(a["from"] == b["to"] for a, b in zip(edges, edges[1:]))
        values["reversals"] = -.16 * min(3, reversals)
    if plan["traverse"] and len(cues) > 1 and len(set(route["matched"])) == 1:
        values["no_transition"] = -.65
    endpoint = route["goal"]
    regions = planner.nodes[endpoint]["regions"]
    if cues:
        final = set(cues[-1]["ids"])
        rooms = final.intersection(planner.regions)
        earlier = set(cues[0]["ids"]).intersection(planner.regions)
        if rooms:
            values["terminal_room"] = .25 if rooms.intersection(regions) else 0.
            if plan["traverse"] and earlier == rooms and edges:
                start = planner.nodes[edges[0]["from"]]["regions"]
                if start == regions and len(rooms) > 1 and not plan["returns"]:
                    values["same_origin"] = -.40
        for eid in final.intersection(index.local.get(endpoint, [])):
            if eid in planner.entities:
                values["terminal_binding"] = .18
                break
    if re.search(r"\b(?:door|doorway|entrance|threshold|opening|entryway)\b", plan["terminal"]):
        gap = min((x["gap"] for x in feats["openings"]), default=2.)
        values["terminal_opening"] = .38 * max(0., 1. - gap / 1.5)
    return values


def choose_route(instruction, routes, cues, index, planner, forward):
    plan = parse(instruction)
    _, meta = choose_by_height(instruction, routes)
    shortlist = sorted(routes, key=lambda r: -meta["combined"][r["id"]])[:5]
    details, scores = {}, {}
    for r in shortlist:
        feats = route_features(planner, r, forward)
        parts = score(plan, feats, r, cues, index, planner)
        key = r["id"]
        scores[key] = meta["combined"][key] + sum(parts.values())
        details[key] = dict(**feats, adjustments=parts)
    meta.update(mode="ordered_motion", plan=plan, evidence=details, reranked=scores)
    return max(shortlist, key=lambda r: scores[r["id"]]), meta


def add_progress(payload, options, planner, forward, history):
    """Attach compact, separate observed and hypothetical evidence to the RGB input."""
    plan = parse(payload["instruction"])
    walked = sum(m["moved_m"] for m in history["movements"])
    events = [e for m in history["movements"] for e in m.get("events", [])]
    payload["progress"] = dict(requested=plan, walked_m=round(walked, 2),
                               observed_turns=[e["label"] for e in events if e["type"] == "turn"],
                               crossed=[e["portal"] for e in events if e.get("portal") and e["type"] == "cross_portal"])
    for item, option in zip(payload["candidates"], options):
        if option["kind"] != "known":
            continue
        f = route_features(planner, option, forward)
        item["planned_turns"] = f["turns"]
        if f["openings"]:
            item["planned_openings"] = [
                [o["side"], o["along"], "cross" if o["crossed"] else "near",
                 planner.data["semantic"]["portals"][o["id"]].get("description", "opening")]
                for o in f["openings"][:3]]
    return plan["requires_travel"] and walked < .1

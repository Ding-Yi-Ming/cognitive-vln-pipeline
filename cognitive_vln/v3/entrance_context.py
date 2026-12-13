"""Localise a room request to the last approach, using frozen map facts only."""
from collections import Counter
from math import dist, hypot

import numpy as np

from ..habitat import signed_turn
from .instruction_roles import focus_index, normalize, opening_request
from .ordered_retrieval import words


def destination_context(instruction, cues, index):
    """Resolve the destination room separately from rooms the walk leaves."""
    sem = index.semantic
    focus = focus_index(cues)
    head = cues[focus]
    door = bool(set(head["ids"]).intersection(sem.get("portals", {})))
    regions = set(sem["regions"])
    target = set(head.get("preferred_regions", ())) & regions
    mentioned = []
    for i, cue in enumerate(cues):
        rooms = set(cue["ids"]) & regions
        if rooms and cue["role"] != "orientation":
            mentioned.append((i, rooms))
    anchor = focus
    if mentioned:
        i, rooms = mentioned[-1]
        c = cues[i]
        if c["motion"] in {"exit", "from", "pass", "across"}:
            target -= rooms
        elif i >= focus or c["motion"] == "enter" or rooms & target:
            # Don't carry a room across an intervening departure.
            if not any(q["motion"] in {"exit", "from", "through"} for q in cues[i+1:focus]):
                target, anchor = rooms, i
    if not target and not door:
        return None
    origin = next((rs for i, rs in reversed(mentioned) if i < anchor and rs.isdisjoint(target)
                   and cues[i]["motion"] in {"from", "exit", "through", "enter"}), set())
    text = normalize(instruction, sem)
    tokens = words(text)
    descriptors = {}
    for rid in sorted(target):
        entry = index.context.get(rid, {})
        terms = set(words(index.documents.get(rid, "")))
        for oid in entry.get("neighbors", ()):
            terms.update(words(index.names[oid]))
        descriptors[rid] = terms - set(words(index.names[rid]))
    # Only distinctive features of sibling rooms can break a repeated-name tie.
    freq = Counter(t for features in descriptors.values() for t in features)
    suffix = set(tokens[max(0, cues[anchor]["index"]-1):])
    matches = {r: sorted(t for t in features & suffix if len(t) > 2 and freq[t] == 1)
               for r, features in descriptors.items()} if len(target) > 1 else {}
    return dict(rooms=sorted(target), origin=sorted(origin), door=door, features=matches,
                entering=cues[anchor]["motion"] == "enter" or head["motion"] == "enter",
                before=head["motion"] == "before", ordinal=opening_request(text, sem))


def _side(positions, incoming, inside, at):
    """Direction from the corridor into a room, relative to incoming travel."""
    if at <= 0:
        return None
    end = positions[at]
    for point in reversed(positions[:at]):
        tangent = np.subtract(end, point)
        if hypot(tangent[0], tangent[2]) < .5:
            continue
        normal = np.subtract(inside, incoming)
        if hypot(normal[0], normal[2]) < .25:
            return None
        angle = signed_turn(tangent, normal)
        return ("left" if angle > 0 else "right") if 35 <= abs(angle) <= 145 else "ahead"
    return None


def _approach(request, nodes, openings, index, planner):
    """Look along the last approach only. Never infer traversal from a room label."""
    wanted = set(request["rooms"])
    positions = [planner.nodes[n]["position"] for n in nodes]
    walk = [set(planner.nodes[n]["regions"]) for n in nodes]
    events = []
    for opening in openings:
        pid = opening["id"]
        entry = index.context.get(pid)
        if not entry:
            continue
        portal = index.semantic["portals"][pid]
        pos = portal.get("threshold_position") or portal["position"]
        # A portal may have several nearby room labels. Direction needs
        # two distinct, local approach stations, not just related regions.
        sides = [(n, r) for n, r in entry["sides"].items() if n in planner.nodes
                 and r in entry["rooms"] and r in planner.nodes[n]["regions"]
                 and dist(planner.nodes[n]["position"], pos) <= 1.3]
        if len(sides) != 2 or sides[0][1] == sides[1][1]:
            continue
        orientations = []
        for (a, src), (b, dst) in (sides, sides[::-1]):
            if wanted and (dst not in wanted or src in wanted):
                continue
            # Pick the last visit on the source side near this threshold.
            visits = [j for j, rooms in enumerate(walk) if src in rooms and dst not in rooms
                      and dist(positions[j], pos) <= 1.3]
            if not visits:
                continue
            j = visits[-1]
            side = _side(positions, planner.nodes[a]["position"], planner.nodes[b]["position"], j)
            crossed = (opening["crossed"] and entry["kind"] == "verified_crossing"
                       and j+1 < len(walk) and dst in walk[j+1] and src not in walk[j+1]
                       and any(planner.edges[k]["from"] == nodes[j] and planner.edges[k]["to"] == nodes[j+1]
                               for k in portal.get("geometry_edges", ()) if k in planner.edges))
            orientations.append(dict(portal=pid, at=j, source=src, destination=dst, side=side,
                                     crossed=bool(crossed), gap=opening["gap"], along=opening["along"]))
        # For an untyped opening, a landing on the far side must never
        # become a second encounter in the reverse direction.
        if orientations:
            events.append(min(orientations, key=lambda e: (not e["crossed"], e["at"], e["source"])))
    return sorted(events, key=lambda x: (x["at"], x["along"], x["portal"]))


def entrance_evidence(request, nodes, openings, index, planner):
    events = _approach(request, nodes, openings, index, planner)
    goal = nodes[-1]
    rooms = set(planner.nodes[goal]["regions"])
    target = set(request["rooms"])
    parts = {}
    # Only credit the last actual entry into the endpoint's room, or
    # a requested stop at the threshold with a matching local binding.
    local = set(index.local.get(goal, ()))
    eligible = [e for e in events if (e["crossed"] and e["destination"] in rooms) or
                (request["door"] and e["gap"] <= 1.3 and e["portal"] in local
                 and (e["source"] in rooms or e["destination"] in rooms))]
    last = eligible[-1] if eligible else None
    reached = rooms & target
    if last:
        if last["crossed"] and request["before"]:
            parts["before"] = -.4
        if last["source"] in request["origin"]:
            parts["adjacent_origin"] = .25
        if request["door"] and last["destination"] in target:
            parts["typed_threshold"] = .32
        if request["entering"] and last["crossed"] and last["destination"] in target:
            parts["entered"] = .25
        if request["door"] and last["destination"] in target:
            reached.add(last["destination"])
    if request["entering"] and target and rooms and not request["door"]:
        parts["destination_room"] = .35 if reached else -.35
    features = {r: request["features"][r] for r in sorted(reached) if request["features"].get(r)}
    if features:
        parts["distinctive"] = min(.6, .3*max(map(len, features.values())))
    order = request["ordinal"]
    sequence = []
    if (last and order and order["number"] != -1 and
            (not order["rooms"] or last["destination"] in order["rooms"])):
        # Don't count doors encountered in another corridor, or a second
        # encounter with the same door on a loop. Unknown sides abstain.
        src = last["source"]
        beginning = last["at"]
        while beginning and src in planner.nodes[nodes[beginning-1]]["regions"]:
            beginning -= 1
        for e in events:
            if e["at"] < beginning or e["source"] != src:
                continue
            if order["rooms"] and e["destination"] not in order["rooms"]:
                continue
            if (not order["side"] or e["side"] == order["side"]) and e["portal"] not in sequence:
                sequence.append(e["portal"])
            if e is last:
                break
        if last["portal"] in sequence:
            parts["local_order"] = .4 if order["number"] in (None, len(sequence)) else -.2
        elif order["side"] and last["side"] in {"left", "right"}:
            parts["local_order"] = -.25
    return dict(approach=last, sequence=sequence, distinctive=features, adjustments=parts)

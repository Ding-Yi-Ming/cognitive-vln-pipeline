"""Compare two proposed walks using the same instruction and frozen map facts.

Keep ordered search on ties. Neither proposal sees targets, demonstrations or
episode identity. A semantic neighbor is never promoted to a physical link.
"""
from math import dist

from ..mapping.stair_graph import MIN_STAIR_FLIGHT_RISE_M
from .instruction_roles import focus_index
from .ordered_retrieval import words
from .route_elevation import elevation_intent, height_penalty


def _across(cues, route, index, planner):
    """Net displacement within a requested area, not accumulated walk length."""
    walk = [planner.edges[k]["from"] for k in route["edges"]] + [route["goal"]]
    spans = []
    for cue in cues:
        if cue["motion"] == "across":
            for rid in sorted(set(cue["ids"]).intersection(planner.regions)):
                hits = [planner.nodes[n]["position"] for n in walk if n in index.links.get(rid, {})]
                if hits:
                    spans.append(dist(hits[0], hits[-1]))
    return max(spans, default=0.)


def support(cues, route, index, planner, directions):
    """Use the identical terminal head and qualifiers to audit either route."""
    focus = cues[focus_index(cues)]
    node = route["goal"]
    bound = [k for k in focus["ids"] if node in index.links.get(k, {})]
    rooms = set(focus.get("preferred_regions", []))
    phrase = set(words(focus["phrase"]))
    hits = [sorted(phrase.intersection(words(index.documents[k]))) for k in bound]
    qualifiers = [q["phrase"] for q in cues if q["role"] == "qualifier"
                  and any(node in index.links.get(k, {}) for k in q["ids"])]
    path = route["path"]
    # If the instruction never asks to change levels, distinguish a single
    # flight from small floor-height variation. Never choose a floor by ID.
    delta = abs(path[-1][1] - path[0][1])
    vertical = height_penalty(path, directions) if directions else float(delta >= MIN_STAIR_FLIGHT_RISE_M)
    return dict(goal=node, bindings=bound, matched_words=max(hits, key=len, default=[]),
                owner=any(rooms.intersection(index.context[k]["rooms"]) for k in bound),
                qualifiers=qualifiers, vertical_cost=vertical, across_m=_across(cues, route, index, planner))


def prefer_spatial(base, rich, cell_m):
    """Require an independently checkable improvement. Incomparable evidence ties."""
    if base["goal"] == rich["goal"]:
        return False, "same_endpoint"
    if not rich["bindings"]:
        return False, "no_direct_landing"
    if rich["vertical_cost"] > base["vertical_cost"]:
        return False, "worse_height"
    if base["owner"] and not rich["owner"]:
        return False, "lost_owner"
    if not set(base["qualifiers"]) <= set(rich["qualifiers"]):
        return False, "lost_qualifier"
    if not base["bindings"]:
        return True, "direct_landing"
    if rich["owner"] and not base["owner"]:
        return True, "confirmed_room"
    if set(rich["qualifiers"]) > set(base["qualifiers"]):
        return True, "co_located_qualifier"
    if rich["vertical_cost"] < base["vertical_cost"]:
        return True, "height"
    if set(base["matched_words"]) < set(rich["matched_words"]):
        return True, "landmark_description"
    if rich["across_m"] > base["across_m"] + 2*cell_m:
        return True, "area_traversal"
    return False, "insufficient_change"


def arbitrate(instruction, base, rich, cues, index, planner):
    directions = elevation_intent(instruction)
    facts = {k: support(cues, r, index, planner, directions)
             for k, r in (("ordered", base), ("spatial", rich))}
    cell_m = max(f.cell for f in planner.floors)
    take, reason = prefer_spatial(facts["ordered"], facts["spatial"], cell_m)
    return dict(selected="spatial" if take else "ordered", reason=reason, **facts)

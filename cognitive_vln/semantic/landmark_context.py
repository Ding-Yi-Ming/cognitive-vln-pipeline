"""Read-only room/object and entrance context for the lightweight search."""
from collections import Counter, defaultdict

from ..mapping.semantic import ALIASES
from .ordered_retrieval import words


def build_context(facts, bindings, links, local, documents):
    """Only inherit context along existing bindings. Never create an approach."""
    rooms = facts["regions"]
    objects = facts["landmarks"]
    residents = defaultdict(list)
    for key, obj in objects.items():
        if links.get(key) and obj.get("region") in rooms:
            residents[obj["region"]].append(key)
    result = {}
    for key in sorted(links):
        if not links[key]:
            continue
        sides, approaches, neighbors = {}, {}, Counter()
        if key in rooms:
            kind, owners = "region", [key]
            neighbors.update(residents[key])
        elif key in objects:
            kind, owners = "object", [objects[key].get("region")]
            for node in links[key]:
                for name in ("near_side_m", "patch_side_m"):
                    side = bindings[node].get(name, {}).get(key)
                    if side:
                        approaches[node] = side
                neighbors.update(k for k in local[node] if k != key and k in objects
                                 and owners[0] and objects[k].get("region") == owners[0])
        else:
            portal = facts["portals"][key]
            kind = portal["binding_status"]
            owners = portal.get("bound_regions") or portal["regions"]
            sides = {s["node"]: s["region"] for s in portal.get("nearest_nodes", [])
                     if s.get("region") in rooms and s["node"] in links[key]}
        owners = sorted({r for r in owners if r in rooms})
        related = sorted(neighbors, key=lambda x: (-neighbors[x], x))
        names = list(dict.fromkeys(objects[k]["name"] for k in related))[:5]
        parts = [documents[key]]
        if owners and kind != "region":
            parts.append("room context " + ", ".join(rooms[r]["label"] for r in owners))
        if names:
            parts.append(("contains " if kind == "region" else "near ") + ", ".join(names))
        result[key] = dict(kind=kind, rooms=owners, sides=sides, approaches=approaches,
                           neighbors=related, text=". ".join(parts))
    return result


def qualify(cues, index, tokens):
    """Associate adjacent modifiers with their head, without crossing a motion clause."""
    for i, cue in enumerate(cues):
        ids = set(cue["ids"])
        rooms = ids.intersection(index.semantic["regions"])
        objects = ids.intersection(index.semantic["entities"])
        if objects and rooms:
            # Prefer a room for a standalone name ("closet"), the actual
            # object for a compound ("bathroom sink").
            head = " ".join(tokens[cue["index"]:cue["end"]])
            categories = {index.semantic["regions"][r]["category"] for r in rooms}
            if any(head == c or head in ALIASES.get(c, ()) for c in categories):
                cue["ids"] = sorted(rooms)
                continue
            cue["ids"] = sorted(objects)
        preferred = set(cue.get("preferred_regions", []))
        if objects:
            preferred.update(rooms)
        if objects or ids.intersection(index.semantic.get("portals", {})):
            for j in (i-1, i+1):
                if not 0 <= j < len(cues):
                    continue
                other = cues[j]
                first, second = (other, cue) if j < i else (cue, other)
                gap = set(tokens[first["end"]:second["index"]])
                if not gap and j < i and objects:
                    preferred.update(set(other["ids"]).intersection(index.semantic["regions"]))
                if gap.intersection({"leave", "exit", "pass", "past", "turn", "go", "walk", "then", "enter"}):
                    continue
                if gap.intersection({"by", "near", "in", "inside", "with", "into", "to",
                                     "through", "beside", "next", "at", "of"}):
                    preferred.update(set(other["ids"]).intersection(index.semantic["regions"]))
        if preferred:
            cue["preferred_regions"] = sorted(preferred)


def contextual_bonus(cue, entry, similarity, richer):
    """Use context for disambiguation only after the original head matched."""
    bonus = .35 * max(0., richer - max(0., similarity))
    preferred = set(cue.get("preferred_regions", []))
    if preferred.intersection(entry["rooms"]):
        bonus += .55
    # A modifier absent from the object name can be supported by its room.
    if entry["kind"] == "object" and len(words(cue["phrase"])) > 1:
        modifiers = set(words(cue["phrase"])[:-1]) - {"room", "area"}
        if modifiers and modifiers <= set(words(entry["text"])):
            bonus += .14
    return bonus

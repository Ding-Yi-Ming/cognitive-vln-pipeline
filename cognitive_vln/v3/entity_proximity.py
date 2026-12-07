"""Refine trusted primary bindings without changing semantic eligibility.

Only existing observation-supported approaches may replace the primary.
Unconfirmed evidence remains unchanged for historical scoped retrieval.
"""
from collections import Counter, defaultdict
from math import hypot, isfinite

from ..v2.geometry import graph_distances
from .evidence_trust import object_trust
from .approach_refine import NEAR_M, verified_near_target

PROTOCOL = "nearest_verified_primary_only_v3"
APPROACH_KINDS = {"near_landmark", "observe_landmark", "candidate_landmark"}
BINDING_FIELDS = ("targets", "anchor", "coarse_anchor", "decision_anchor",
                  "navigation_anchor", "threshold", "connections")
TRUSTED = {"verified", "reliable"}


def restore_entity_approaches(entities):
    """Recover raw approach evidence before mapping/review, including old overlays."""
    for obj in entities.values():
        if "deferred_navigation_binding" in obj:
            saved = obj.pop("deferred_navigation_binding")
            for key in BINDING_FIELDS:
                if key in saved:
                    obj[key] = saved[key]
                else:
                    obj.pop(key, None)
        if "approach_evidence" in obj:
            other = [t for t in obj.get("targets", []) if t.get("kind") not in APPROACH_KINDS]
            obj["targets"] = [*obj.pop("approach_evidence"), *other]
            obj["anchor"] = obj.pop("observation_anchor", None)
            obj.pop("navigation_anchor", None)
        if any(t.get("proximity_link") for t in obj.get("targets", [])):
            obj["targets"] = [t for t in obj["targets"] if not t.get("proximity_link")]


def _center_distance(obj, node):
    a, b = obj.get("position"), node.get("position")
    if a is None or b is None:
        return float("inf")
    return hypot(a[0]-b[0], a[2]-b[2])


def _prefer_closer_primary(obj, nodes, edges, high):
    """Choose only a closer, same-room and already observation-supported landing."""
    old = obj.get("anchor")
    if old not in nodes or not obj.get("region"):
        return None
    old_gap = _center_distance(obj, nodes[old])
    if not isfinite(old_gap):
        return None
    choices = []
    for i, t in enumerate(obj.get("targets", [])):
        n = t.get("node")
        if n not in nodes or n == old:
            continue
        row = nodes[n]
        attrs = row.get("navigation_attributes", {})
        gap = t.get("approach_range_m")
        if (t.get("kind") != "near_landmark" or t.get("approach_quality") != "near"
                or t.get("status") not in {"observation_supported_landing", "verified_landing_near_observed_object"}
                or not t.get("evidence_ref")
                or t.get("visibility_method") not in {"registered_observation", "rgbd_sightline", "rgbd_multiview_sightline"}
                or not isinstance(gap, (int, float)) or not 0 <= gap <= NEAR_M
                or row.get("floor") != nodes[old].get("floor")
                or obj["region"] not in row.get("regions", [])
                or not attrs.get("can_stop", True) or not attrs.get("can_traverse", True)):
            continue
        distance = _center_distance(obj, row)
        if distance < old_gap - 1e-6:
            choices.append((distance, n, i))
    if not choices:
        return None
    reachable, _ = graph_distances(nodes, edges, old)
    choices = [c for c in choices if c[1] in reachable]
    if not choices:
        return None
    distance, primary, index = min(choices)
    # Select one primary binding without discarding genuine approach evidence.
    # Copy target rows so an episode cannot modify the source frozen map.
    targets = obj["targets"]
    obj["targets"] = [{**targets[index], "approach_role": "primary"}] + [
        ({**t, "approach_role": "alternative"} if t.get("kind") in APPROACH_KINDS else t)
        for i, t in enumerate(targets) if i != index]
    obj["anchor"] = primary
    obj["approach_state"] = "near"
    obj.pop("approach_refinement_reason", None)
    # A physical station need not be a high-level node. Existing graph proxies
    # remain travel waypoints, not physical object arrival locations.
    obj["decision_anchor"] = primary if primary in high and obj.get("navigation_role") == "global_landmark" else None
    costs, _ = graph_distances(nodes, edges, primary)
    proxies = [(costs[n], n) for n in high if n in costs]
    obj["coarse_anchor"] = min(proxies)[1] if proxies else None
    return {"old_node": old, "new_node": primary,
            "before_m": round(old_gap, 3), "after_m": round(distance, 3)}


def prefer_closer_verified_bindings(nodes, edges, entities, high):
    """Copy-on-write primary refinement; never filter or promote semantic labels.

    Every original approach, including unconfirmed observation clues, keeps
    its evidence and trust state. Historical retrieval decides which clues
    are relevant to the current instruction. Only trusted objects may receive
    a closer primary. Physical geometry and the existing high graph are fixed.
    """
    legacy = {eid for eid, obj in entities.items() if "approach_evidence" in obj}
    pending = {eid for eid, obj in entities.items() if "deferred_navigation_binding" in obj}
    restore_entity_approaches(entities)
    active = {eid for eid, obj in entities.items() if object_trust(obj) in TRUSTED}
    # Keep a deliberately shared primary intact: its common, independently
    # verified arrival is more useful than a marginally closer alternative.
    # Invalidated attachments are just ordinary independent objects again.
    shared = set()
    for eid, obj in entities.items():
        link = obj.get("navigation_attachment")
        if not link:
            continue
        parent_id, station = link.get("parent_entity"), link.get("node")
        parent = entities.get(parent_id, {})
        row = nodes.get(station, {})
        attrs = row.get("navigation_attributes", {})
        if (eid in active and parent_id in active and station in nodes
                and obj.get("anchor") == parent.get("anchor") == station
                and obj.get("region") and obj["region"] == parent.get("region")
                and obj["region"] in row.get("regions", [])
                and obj.get("category") == link.get("detail_category")
                and parent.get("category") == link.get("parent_category")
                and attrs.get("can_stop", True) and attrs.get("can_traverse", True)
                and all(any(t.get("node") == station and verified_near_target(t)
                            for t in entity.get("targets", [])) for entity in (obj, parent))):
            shared.update((eid, parent_id))
        else:
            obj.pop("navigation_attachment", None)
    audit = {"protocol": PROTOCOL, "entities_by_trust": dict(Counter(map(object_trust, entities.values()))),
             "trusted_entities": len(active), "trusted_with_bindings": 0,
             "retained_approach_records": 0, "retained_near_records": 0,
             "restored_legacy_entities": len(legacy), "restored_deferred_entities": len(pending),
             "added": 0, "rebound": 0, "primary_changes": []}
    recover = legacy | pending
    associated, approaches, portals = defaultdict(set), defaultdict(set), defaultdict(set)
    for eid, obj in entities.items():
        targets = obj.get("targets", [])
        if eid in legacy:
            primary = [t for t in targets if t.get("node") in nodes and t.get("approach_role") != "alternative"]
            near = [t["node"] for t in primary if t.get("approach_quality") in {None, "near"}]
            obj["decision_anchor"] = next((n for n in near if n in high), None) if obj.get("navigation_role") == "global_landmark" else None
            choices = []
            for n in near or [t["node"] for t in primary]:
                distances, _ = graph_distances(nodes, edges, n)
                choices.extend((distances[h], h, n) for h in high if h in distances)
            obj["coarse_anchor"] = obj["decision_anchor"] or (min(choices)[1] if choices else None)
        if eid in active:
            if eid not in shared and (change := _prefer_closer_primary(obj, nodes, edges, high)):
                audit["rebound"] += 1
                audit["primary_changes"].append({"entity": eid, **change})
                targets = obj["targets"]
            audit["trusted_with_bindings"] += bool(targets)
        audit["retained_approach_records"] += len(targets)
        audit["retained_near_records"] += sum(t.get("kind") == "near_landmark" for t in targets)
        if eid not in recover:
            continue
        for t in targets:
            n = t.get("node")
            if n not in nodes:
                continue
            associated[n].add(eid)
            if t.get("approach_quality") in {None, "near"} and t.get("kind") != "observe_landmark":
                approaches[n].add(eid)
        for v in obj.get("views", []):
            if v.get("node") in nodes:
                associated[v["node"]].add(eid)
        if obj.get("threshold") in nodes:
            portals[obj["threshold"]].add(eid)

    # Ordinary frozen maps keep their node metadata verbatim. Only maps saved
    # by a retired overlay need their original evidence reverse index restored.
    if not recover:
        return audit
    for n, row in nodes.items():
        attrs = row.get("navigation_attributes", {})
        semantic = row.get("semantic_attributes", {})
        old_ids = set(row.get("entities", []))
        old_approaches = set(attrs.get("approach_entities", []))
        old_portals = set(attrs.get("portal_entities", []))
        old_observed = set(row.get("observation_entities", []))
        ids = (old_ids - recover) | associated[n]
        near = (old_approaches - recover) | approaches[n]
        door_ids = (old_portals - recover) | portals[n]
        obs = old_observed - legacy
        if (ids, near, door_ids, obs) == (old_ids, old_approaches, old_portals, old_observed):
            continue
        roles = list(row.get("roles", []))
        for role, before, after in (("landmark", old_ids, ids),
                                    ("semantic_goal", old_approaches, near)):
            if before and not after:
                roles = [r for r in roles if r != role]
            elif after and role not in roles:
                roles.append(role)
        nodes[n] = {**row, "entities": sorted(ids), "roles": roles,
                    **({"observation_entities": sorted(obs)} if "observation_entities" in row else {}),
                    "semantic_attributes": {**semantic, "entities": sorted(ids),
                        **({"observation_entities": sorted(obs)} if "observation_entities" in semantic else {}),
                        "roles": [r for r in roles if r in {"landmark", "semantic_goal", "portal"}]},
                    "navigation_attributes": {**attrs, "approach_entities": sorted(near),
                                               "portal_entities": sorted(door_ids)}}
    return audit

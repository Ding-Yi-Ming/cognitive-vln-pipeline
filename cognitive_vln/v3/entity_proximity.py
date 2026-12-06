"""Keep evidence-grounded object navigation bindings; defer uncertain detections.

Prefer the closest already verified approach as the primary station. Never
invent a landing from geometric proximity alone.
"""
from collections import Counter, defaultdict
from math import hypot, isfinite

from ..v2.geometry import graph_distances
from .evidence_trust import object_trust
from .approach_refine import NEAR_M

PROTOCOL = "trusted_nearest_verified_primary_v2"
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


def retain_trusted_bindings(nodes, edges, entities, high):
    """Copy-on-write overlay; refine the primary of trusted original landings.

    Pending labels stay in the map for later review (with their raw views and
    archived approach evidence), but cannot advertise a navigation target.
    Existing physical/high-level nodes, edges and verified approach records
    are never added or pruned. Only the preferred primary may change. Legacy
    canonicalized maps can recover the archived approaches; their lost coarse proxy is derived from the existing
    high graph, not from a new geometric association.
    """
    legacy = {eid for eid, obj in entities.items() if "approach_evidence" in obj}
    pending = {eid for eid, obj in entities.items() if "deferred_navigation_binding" in obj}
    restore_entity_approaches(entities)
    active = {eid for eid, obj in entities.items() if object_trust(obj) in TRUSTED}
    audit = {"protocol": PROTOCOL, "entities_by_trust": dict(Counter(map(object_trust, entities.values()))),
             "trusted_entities": len(active), "deferred_entities": 0,
             "deferred_approach_records": 0, "trusted_with_bindings": 0,
             "retained_approach_records": 0, "retained_near_records": 0,
             "restored_legacy_entities": len(active & legacy), "added": 0, "rebound": 0,
             "primary_changes": []}
    associated, approaches, portals = defaultdict(set), defaultdict(set), defaultdict(set)

    for eid, obj in entities.items():
        if eid not in active:
            raw = {key: obj[key] for key in BINDING_FIELDS if key in obj}
            obj["deferred_navigation_binding"] = raw
            audit["deferred_entities"] += object_trust(obj) != "rejected"
            audit["deferred_approach_records"] += len(obj.get("targets", []))
            obj.update(targets=[], anchor=None, coarse_anchor=None,
                       decision_anchor=None, navigation_anchor=None, threshold=None, connections=[])
            continue
        targets = obj.get("targets", [])
        if eid in legacy:
            # The old canonical pass overwrote coarse/decision anchors. Use
            # the original primary approach and the unchanged decision graph.
            primary = [t for t in targets if t.get("node") in nodes and t.get("approach_role") != "alternative"]
            near = [t["node"] for t in primary if t.get("approach_quality") in {None, "near"}]
            obj["decision_anchor"] = next((n for n in near if n in high), None) if obj.get("navigation_role") == "global_landmark" else None
            choices = []
            for n in near or [t["node"] for t in primary]:
                distances, _ = graph_distances(nodes, edges, n)
                choices.extend((distances[h], h, n) for h in high if h in distances)
            obj["coarse_anchor"] = obj["decision_anchor"] or (min(choices)[1] if choices else None)
        if change := _prefer_closer_primary(obj, nodes, edges, high):
            audit["rebound"] += 1
            audit["primary_changes"].append({"entity": eid, **change})
            targets = obj["targets"]
        audit["trusted_with_bindings"] += bool(targets)
        audit["retained_approach_records"] += len(targets)
        for t in targets:
            n = t.get("node")
            if n not in nodes:
                continue
            associated[n].add(eid)
            if t.get("approach_quality") in {None, "near"} and t.get("kind") != "observe_landmark":
                approaches[n].add(eid)
            audit["retained_near_records"] += t.get("kind") == "near_landmark"
        for v in obj.get("views", []):
            if v.get("node") in nodes:
                associated[v["node"]].add(eid)
        if obj.get("threshold") in nodes:
            portals[obj["threshold"]].add(eid)

    # Preserve the historical reverse index for trusted objects. Only recover
    # entries removed by the retired overlay, or by earlier pending status.
    recover = (legacy | pending) & active
    for n, row in nodes.items():
        attrs = row.get("navigation_attributes", {})
        semantic = row.get("semantic_attributes", {})
        old_ids = set(row.get("entities", []))
        old_approaches = set(attrs.get("approach_entities", []))
        old_portals = set(attrs.get("portal_entities", []))
        old_observed = set(row.get("observation_entities", []))
        ids = (old_ids & active - recover) | (associated[n] & recover)
        near = (old_approaches & active - recover) | (approaches[n] & recover)
        door_ids = (old_portals & active - recover) | (portals[n] & recover)
        obs = old_observed & active - recover
        if (ids, near, door_ids, obs) == (old_ids, old_approaches, old_portals, old_observed):
            continue
        roles = list(row.get("roles", []))
        # No geometry roles or structural portals are removed. Object roles
        # with no remaining supporting entity must not advertise a landmark.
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

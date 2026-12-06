"""Keep evidence-grounded object navigation bindings; defer uncertain detections.

No nearest-node repair is performed here. The original mapping approach
refinement owns the landing geometry and visibility evidence.
"""
from collections import Counter, defaultdict

from ..v2.geometry import graph_distances
from .evidence_trust import object_trust

PROTOCOL = "trusted_archived_approaches_v1"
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


def retain_trusted_bindings(nodes, edges, entities, high):
    """Copy-on-write semantic overlay; retain original trusted landings verbatim.

    Pending labels stay in the map for later review (with their raw views and
    archived approach evidence), but cannot advertise a navigation target.
    Existing physical/high-level nodes, edges and trusted old bindings are
    never replaced or pruned. Legacy canonicalized maps can recover the
    archived approaches; their lost coarse proxy is derived from the existing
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
             "restored_legacy_entities": len(active & legacy), "added": 0, "rebound": 0}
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

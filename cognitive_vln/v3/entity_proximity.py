"""One canonical navigation station per localized object, many objects per station.

Historical observations remain independent evidence, not alternative destinations.
Only reuse existing connected, stoppable same-room/floor stations.
"""
from collections import defaultdict
from math import hypot, isfinite

from ..v2.geometry import graph_distances

PROXIMITY_RADIUS_M = 3.0
PREFERRED_RADIUS_M = 1.1
PROTOCOL = "single_entity_navigation_binding_v2"
APPROACH_KINDS = {"near_landmark", "observe_landmark", "candidate_landmark"}


def restore_entity_approaches(entities):
    """Before rebuilding the map, recover original evidence for visual refinement."""
    for obj in entities.values():
        if "approach_evidence" in obj:
            other = [t for t in obj.get("targets", []) if t.get("kind") not in APPROACH_KINDS]
            obj["targets"] = [*obj.pop("approach_evidence"), *other]
            obj["anchor"] = obj.pop("observation_anchor", None)
            obj.pop("navigation_anchor", None)
        else:
            obj["targets"] = [t for t in obj.get("targets", []) if not t.get("proximity_link")]


def complete_entity_proximity(nodes, edges, entities, regions, high):
    """Bind each localized entity to at most one safe navigation station.

    Prefer a verified near landing; otherwise use the closest
    connected, stoppable station in the object's region. No point is created,
    no unverified association becomes a STOP fact. The original approach
    evidence and view records are retained for observation and map rebuilding.
    Copy-on-write: an episode overlay cannot mutate the archived map.
    """
    by_region = defaultdict(list)
    for node, row in nodes.items():
        attrs = row.get("navigation_attributes", {})
        if (not attrs.get("can_stop", True) or not attrs.get("can_traverse", True)
                or not any(e in edges and edges[e].get("from") == node and
                           edges[e].get("to") in nodes for e in row.get("adjacent", []))):
            continue
        for rid in row.get("regions", []):
            if rid in regions and row.get("floor") == regions[rid].get("floor"):
                by_region[rid].append(node)

    coarse_cache = {}
    def coarse(node, rid):
        key = (node, rid)
        if key not in coarse_cache:
            # The proxy must be a high-level waypoint from which the actual
            # station is reachable, not an observation in another room.
            choices = [n for n in by_region[rid] if n in high]
            if node in choices:
                coarse_cache[key] = node
            else:
                distances, _ = graph_distances(nodes, edges, node)
                reachable = [n for n in choices if n in distances]
                coarse_cache[key] = min(reachable, key=lambda n: (distances[n], n)) if reachable else None
        return coarse_cache[key]

    audit = {"protocol": PROTOCOL, "radius_m": PROXIMITY_RADIUS_M,
             "localized": 0, "covered_before": 0, "covered_after": 0,
             "added": 0, "rebound": 0, "multi_before": 0,
             "uncovered": [], "skipped": []}
    valid = {r: set(ns) for r, ns in by_region.items()}
    bound, observed, managed = defaultdict(set), defaultdict(set), set()
    verified_approaches = defaultdict(set)
    for eid, obj in sorted(entities.items()):
        pos, rid = obj.get("position"), obj.get("region")
        if obj.get("status") == "rejected":
            continue
        if (pos is None or len(pos) != 3 or not all(isfinite(float(x)) for x in pos)
                or rid not in regions or regions[rid].get("floor") is None):
            audit["skipped"].append(eid)
            continue
        managed.add(eid)
        audit["localized"] += 1
        choices = valid.get(rid, set())
        def gap(n):
            p = nodes[n]["position"]
            return hypot(p[0]-pos[0], p[2]-pos[2])
        targets = obj.get("targets", [])
        old = [t for t in targets if t.get("kind") in APPROACH_KINDS]
        other = [t for t in targets if t.get("kind") not in APPROACH_KINDS]
        evidence = [t for t in obj.get("approach_evidence", old) if not t.get("proximity_link")]
        obj["approach_evidence"] = evidence
        if "observation_anchor" not in obj:
            obj["observation_anchor"] = obj.get("anchor")
        for n in {t.get("node") for t in evidence} | {v.get("node") for v in obj.get("views", [])}:
            if n in nodes:
                observed[n].add(eid)
        for t in other:
            if t.get("node") in nodes:
                bound[t["node"]].add(eid)
                if t.get("approach_quality") in {None, "near"}:
                    verified_approaches[t["node"]].add(eid)

        good = [t for t in old if t.get("node") in choices and gap(t["node"]) <= PROXIMITY_RADIUS_M + 1e-8]
        audit["covered_before"] += bool(good)
        audit["multi_before"] += len({t["node"] for t in old}) > 1
        eligible = {n for n in choices if gap(n) <= PROXIMITY_RADIUS_M + 1e-8}
        if not eligible:
            issue = {"entity": eid, "reason": "no_station_within_radius" if choices else "no_same_region_station"}
            if choices:
                issue["nearest_m"] = round(min(map(gap, choices)), 6)
            audit["uncovered"].append(issue)
            obj.update(targets=other, navigation_anchor=None, anchor=None, decision_anchor=None, coarse_anchor=None)
            continue

        # Use only intrinsic evidence and geometry: a verified near
        # landing is preferable to a purely geometric guess. Otherwise use
        # the closest safe station, independent of previous navigation runs.
        close = [t for t in evidence if t.get("node") in eligible and
                 t.get("kind") == "near_landmark" and t.get("approach_quality") in {None, "near"} and
                 gap(t["node"]) <= PREFERRED_RADIUS_M + 1e-8]
        if close:
            target = min(close, key=lambda t: (gap(t["node"]), t["node"]))
            node = target["node"]
        else:
            node = min(eligible, key=lambda n: (gap(n), n))
            existing = [t for t in evidence if t.get("node") == node]
            target = min(existing, key=lambda t: (t.get("kind") == "candidate_landmark",
                        t.get("kind") != "near_landmark")) if existing else None
        proxy = coarse(node, rid)
        if target is None:
            target = {"node": node, "kind": "candidate_landmark",
                      "status": "geometry_proximity_only", "visibility_method": "unverified",
                      "approach_quality": "candidate_near" if gap(node) <= PREFERRED_RADIUS_M else "candidate_fallback",
                      "approach_range_m": round(gap(node), 6), "requires_visual_confirmation": True,
                      "proximity_link": True, "coarse_proxy": proxy}
            audit["added"] += not any(t.get("node") == node and t.get("proximity_link") for t in old)
        target = {**target, "approach_role": "primary"}
        audit["rebound"] += obj.get("anchor") != node
        obj.update(targets=[target, *other], navigation_anchor=node, anchor=node,
                   coarse_anchor=proxy,
                   decision_anchor=node if obj.get("decision_anchor") == node else None)
        bound[node].add(eid)
        if target.get("kind") == "near_landmark" and target.get("approach_quality") in {None, "near"}:
            verified_approaches[node].add(eid)
        audit["covered_after"] += 1

    # The reverse binding is a list, not a slot: multiple entities may use
    # exactly the same station. Observation relations are explicitly separate.
    for node, row in nodes.items():
        ids = sorted((set(row.get("entities", [])) - managed) | bound[node])
        obs = sorted((set(row.get("observation_entities", [])) - managed) | observed[node])
        attrs = row.get("navigation_attributes", {})
        approaches = sorted((set(attrs.get("approach_entities", [])) - managed) | verified_approaches[node])
        roles = list(row.get("roles", []))
        if (set(row.get("entities", [])) | set(row.get("observation_entities", [])) |
                set(attrs.get("approach_entities", [])) | bound[node]) & managed:
            roles = [r for r in roles if r not in {"landmark", "semantic_goal"}]
            if ids:
                roles.append("landmark")
            if approaches:
                roles.append("semantic_goal")
        nodes[node] = {**row, "entities": ids, "observation_entities": obs, "roles": roles,
                       "semantic_attributes": {**row.get("semantic_attributes", {}), "entities": ids,
                                               "observation_entities": obs,
                                               "roles": [r for r in roles if r in {"landmark", "semantic_goal", "portal"}]},
                       "navigation_attributes": {**attrs, "approach_entities": approaches}}
    audit["bound_stations"] = sum(bool(ids & managed) for ids in bound.values())
    audit["shared_stations"] = sum(len(ids & managed) > 1 for ids in bound.values())
    return audit

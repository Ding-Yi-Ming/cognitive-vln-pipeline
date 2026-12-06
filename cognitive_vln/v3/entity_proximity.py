"""Complete sparse object-to-node associations without changing the geometry.

A metric-near station is not a verified observation, approach, or STOP fact.
Only reuse connected, stoppable stations on the object's own floor and region.
Existing supported targets, geometry, and decision anchors remain intact.
"""
from collections import defaultdict
from math import hypot, isfinite

from ..v2.geometry import graph_distances

PROXIMITY_RADIUS_M = 3.0
PROTOCOL = "same_region_entity_proximity_v1"


def complete_entity_proximity(nodes, edges, entities, regions, high):
    """Add at most one unverified proximity target per coverage gap.

    Copies each changed target list and node's semantic list so a shallow
    per-episode planner overlay cannot mutate the archived map. Returns a
    coverage audit; missing localization/regions/connected stations are logged,
    never repaired by fabricating positions or cross-wall associations.
    """
    by_region = defaultdict(list)
    for node, row in nodes.items():
        attrs = row.get("navigation_attributes", {})
        if not attrs.get("can_stop", True) or not any(
                e in edges and edges[e].get("to") in nodes for e in row.get("adjacent", [])):
            continue
        for rid in row.get("regions", []):
            if rid in regions and row.get("floor") == regions[rid].get("floor"):
                by_region[rid].append(node)

    # Compute a checked graph-reachable coarse proxy only once per new station.
    coarse_cache = {}
    def coarse(node, rid):
        key = (node, rid)
        if key not in coarse_cache:
            distances, _ = graph_distances(nodes, edges, node)
            choices = [n for n in by_region[rid] if n in high and n in distances]
            coarse_cache[key] = min(choices, key=lambda n: (distances[n], n)) if choices else node
        return coarse_cache[key]

    audit = {"protocol": PROTOCOL, "radius_m": PROXIMITY_RADIUS_M,
             "localized": 0, "covered_before": 0, "covered_after": 0,
             "added": 0, "uncovered": [], "skipped": []}
    valid = {r: set(ns) for r, ns in by_region.items()}
    for eid, obj in sorted(entities.items()):
        pos, rid = obj.get("position"), obj.get("region")
        if obj.get("status") == "rejected":
            continue
        if (pos is None or len(pos) != 3 or not all(isfinite(float(x)) for x in pos)
                or rid not in regions):
            audit["skipped"].append(eid)
            continue
        audit["localized"] += 1
        choices = valid.get(rid, set())
        def gap(n):
            p = nodes[n]["position"]
            return hypot(p[0]-pos[0], p[2]-pos[2])
        targets = obj.get("targets", [])
        # A structural threshold/other relation is not an object approach.
        good = [t for t in targets if t.get("node") in choices and
                t.get("kind") in {"near_landmark", "observe_landmark", "candidate_landmark"} and
                gap(t["node"]) <= PROXIMITY_RADIUS_M + 1e-8]
        if good:
            audit["covered_before"] += 1
            audit["covered_after"] += 1
            continue
        if not choices:
            audit["uncovered"].append({"entity": eid, "reason": "no_same_region_station"})
            continue
        node = min(choices, key=lambda n: (gap(n), n))
        if gap(node) > PROXIMITY_RADIUS_M + 1e-8:
            audit["uncovered"].append({"entity": eid, "reason": "no_station_within_radius",
                                       "nearest_m": round(gap(node), 6)})
            continue
        target = {"node": node, "kind": "candidate_landmark",
                  "status": "geometry_proximity_only", "visibility_method": "unverified",
                  "approach_quality": "candidate_fallback", "approach_role": "alternative",
                  "approach_range_m": round(gap(node), 6), "requires_visual_confirmation": True,
                  "proximity_link": True, "coarse_proxy": coarse(node, rid)}
        obj["targets"] = [*targets, target]
        row = nodes[node]
        # Do not mark as a semantic_goal / approach_entities or elevate to high.
        ids = sorted(set(row.get("entities", [])) | {eid})
        nodes[node] = {**row, "entities": ids,
                       "semantic_attributes": {**row.get("semantic_attributes", {}), "entities": ids}}
        audit["added"] += 1
        audit["covered_after"] += 1
    return audit

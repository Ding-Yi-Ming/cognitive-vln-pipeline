"""Recover different sides of a single landmark on the existing navigation graph."""
import argparse
from collections import defaultdict
from math import atan2, degrees, dist, hypot, isfinite
from pathlib import Path

import numpy as np

from ..io import read_json, write_json
from ..pipeline.point_landmarks import point_only
from ..mapping.coverage import assert_connected_graph
from ..mapping.geometry import Floor
from ..mapping.original_photos import is_original
from ..mapping.semantic import refresh_dimensions
from .annotation import approach_fact
from .approach_refine import (NEAR_M, POINT_RAY, approach_range, bind_point,
                              directional_approaches, verified_near_target)
from .evidence_trust import object_trust
from .large_physical_approaches import PHYSICAL_STATUS

PROTOCOL = "observed_directional_approaches_v1"


def _observation(obs):
    values = obs.get("values", {})
    p = values.get("center_xyz")
    if (obs.get("frame") and not values.get("possible_reflection")
            and not values.get("possible_reflection_hint") and p is not None
            and len(p) == 3 and all(isfinite(x) for x in p)):
        return {"frame": obs["frame"], "point": p}


def inherited_views(reviewed, within):
    """Retain view references separately from geometry. Distance filters prove no identity."""
    result = defaultdict(list)
    for donor, link in within.get("filtered", {}).items():
        if link.get("reason") != "same_source_surface_coverage":
            continue
        ref = link["reference"]
        row, survivor = reviewed.get(donor), reviewed.get(ref)
        if not row or not survivor or row.get("category") != survivor.get("category"):
            continue
        if any(r.get("gpt_object_review") != "confirmed" or point_only(r) for r in (row, survivor)):
            continue
        for obs in row.get("attributes", []):
            if measurement := _observation(obs):
                result[ref].append({**measurement, "donor": donor})
    return dict(result)


def side(point, center):
    """World axes, independent of camera heading or any inferred object orientation."""
    dx, dz = point[0] - center[0], point[2] - center[2]
    if hypot(dx, dz) < .1:
        return None
    index = int((degrees(atan2(dx, -dz)) + 22.5) % 360 // 45)
    return ("N", "NE", "E", "SE", "S", "SW", "W", "NW")[index]


def _measurements(obj, inherited, bounds):
    low, high = bounds

    def usable(p):
        return (p is not None and len(p) == 3 and all(isfinite(x) for x in p)
                and approach_range(p, (low, high)) <= .10)

    own = []
    for obs in obj.get("detections", []):
        m = _observation(obs)
        if m and usable(m["point"]):
            own.append(m)
    # Proximity-only removals, unsupported donor surfaces and conflicts with
    # the retained observations cannot independently create a new landing.
    seen = {m["frame"] for m in own}
    for m in inherited:
        if (m["frame"] not in seen and usable(m["point"])
                and any(dist(m["point"], r["point"]) <= .10 for r in own if "donor" not in r)):
            own.append(m)
            seen.add(m["frame"])
    return own


def _near(t):
    gap = t.get("approach_range_m")
    return (verified_near_target(t) or
            (t.get("status") == PHYSICAL_STATUS and t.get("approach_quality") == "near"
             and isinstance(gap, (int, float)) and 0 <= gap <= NEAR_M))


def _eligible(node, room, floor, blocked):
    attrs = node.get("navigation_attributes", {})
    if (node["floor"] != floor.id or room not in node["regions"] or not node["adjacent"]
            or node.get("generated_for_approach") or not attrs.get("can_stop", True)
            or not attrs.get("can_traverse", True)):
        return False
    cell = floor.index(node["position"])
    return floor.contains(cell) and not blocked[cell]


def _alternatives(obj, nodes, floor, blocked, observer, measurements, bounds, high):
    targets = obj["targets"]
    used = {t["node"] for t in targets}
    near = [t for t in targets if _near(t)]
    center = obj["position"]
    sectors = {side(nodes[t["node"]]["position"], center) for t in near}
    candidates = []
    for nid, node in nodes.items():
        if nid in used or not _eligible(node, obj["region"], floor, blocked):
            continue
        point = node["position"]
        gap = approach_range(point, bounds)
        if .01 < gap <= NEAR_M and side(point, center):
            candidates.append((nid not in high, gap, nid))
    for _, gap, nid in sorted(candidates):
        sector = side(nodes[nid]["position"], center)
        if sector in sectors:
            continue
        # Keep primary/previously verified alternatives even if a new point is closer.
        probe = {"node": nid}
        if any(len(directional_approaches(nodes, center, [t, probe])) == 1 for t in near):
            continue
        point = nodes[nid]["position"]
        for m in sorted(measurements, key=lambda x: dist(point, x["point"])):
            ref, surface = m["frame"], m["point"]
            if abs(surface[1] - point[1]) > 2. or ":" not in ref:
                continue
            frame, view = ref.split(":", 1)
            views = observer.frames.get(frame, {}).get("views", {})
            if view not in views or (is_original(views[view]) and views[view].get("matched_simulator_view") not in views):
                continue
            evidence = observer.multi_view_sightline(ref, point, surface)
            if not evidence:
                continue
            t = approach_fact(nodes, center, nid, approach_role="alternative",
                approach_quality="near", approach_range_m=round(gap, 3),
                status="observation_supported_landing", evidence_ref=ref,
                observation_offset_m=round(dist(observer.pose(ref), point), 3),
                visibility_method="rgbd_sightline" if len(evidence) == 1 else "rgbd_multiview_sightline",
                visibility_evidence_refs=evidence, measured_surface_xyz=surface,
                directional_source=m.get("donor", "retained"))
            near.append(t)
            sectors.add(sector)
            yield t
            break


def _refresh_points(data, floors):
    """Upgrade frozen point targets and both directions of the node index."""
    nodes = data["geometry"]["nodes"]
    changes = {}
    for eid, obj in data["semantic"]["entities"].items():
        if not point_only(obj) or obj.get("status") == "rejected":
            continue
        previous = obj.get("anchor")
        bind_point(obj, nodes, floors, data["frames"])
        linked = {v["node"] for v in obj.get("views", [])} | {obj["anchor"]}
        for nid, node in nodes.items():
            ids = node.get("entities", [])
            if (eid in ids) != (nid in linked):
                node["entities"] = sorted(set(ids) | {eid} if nid in linked else set(ids) - {eid})
        changes[eid] = {"before": previous, "after": obj["anchor"], "state": obj["approach_state"]}
    audit = data.get("semantic_observation_audit", {}).get("approach_refinement")
    if audit is not None:
        missing = sorted(eid for eid, row in changes.items() if row["after"] is None)
        audit.update(point_approach_entities=sum(r["state"] == "point_approach" for r in changes.values()),
                     point_observation_only=sum(r["state"] == "observation_only" for r in changes.values()),
                     point_without_approach=len(missing), point_without_approach_ids=missing)
    return changes


def enrich(data, inherited=None):
    """Refresh point bindings and add alternatives for measured objects."""
    from .map import Observations, rebuild_route_graph
    existing = data["source"].get("directional_bindings") == PROTOCOL
    previous = data.get("semantic_observation_audit", {}).get("directional_bindings", {})
    if existing and previous.get("point_protocol") == POINT_RAY:
        return previous
    nodes, edges = data["geometry"]["nodes"], data["geometry"]["edges"]
    floors = {r["id"]: Floor.load(r) for r in data["floor_maps"]}
    blocked = {fid: f.blocked for fid, f in floors.items()}
    observer = Observations(data["frames"], Path(data["capture_root"]), nodes, list(floors.values()))
    entities = data["semantic"]["entities"]
    graph = data["decision_graph"]
    high = set(graph["nodes"])
    base = set(graph.get("base_nodes", high - set(graph.get("object_nodes", []))))
    anchors, added, represented = set(), {}, {}
    points = _refresh_points(data, floors)
    # A frozen directional map already has its measured alternatives.
    for eid, obj in (() if existing else entities.items()):
        room = data["semantic"]["regions"].get(obj.get("region"))
        extent = obj.get("landmark_extent") or {}
        if (not room or obj.get("decision_anchor") not in high or point_only(obj)
                or not extent.get("is_observed_extent") or not obj.get("position")
                or object_trust(obj) not in {"verified", "reliable"}):
            continue
        f = floors[room["floor"]]
        bounds = np.asarray(extent.get("footprint_xz"), dtype=float)
        if (bounds.shape != (2, 2) or not np.isfinite(bounds).all()
                or np.any(bounds[0] > bounds[1]) or not any(_near(t) for t in obj["targets"])):
            continue
        measurements = _measurements(obj, (inherited or {}).get(eid, []), bounds)
        if not measurements:
            continue
        extra = list(_alternatives(obj, nodes, f, blocked[f.id], observer, measurements, bounds, high))
        if extra:
            obj["targets"].extend(extra)
            added[eid] = [t["node"] for t in extra]
            for t in extra:
                node = nodes[t["node"]]
                node["entities"] = sorted(set(node.get("entities", [])) | {eid})
        candidates = [t for t in obj["targets"] if _near(t)
                      and side(nodes[t["node"]]["position"], obj["position"])]
        primary = next((t for t in candidates if t["node"] == obj["decision_anchor"]), None)
        distinct = directional_approaches(nodes, obj["position"], candidates, preferred=primary)
        by_side = {}
        for t in sorted(distinct, key=lambda t: (t is not primary, t["node"] not in high,
                                                 t["approach_range_m"], t["node"])):
            by_side.setdefault(side(nodes[t["node"]]["position"], obj["position"]), t)
        if len(by_side) < 2:
            continue
        represented[eid] = [t["node"] for t in by_side.values()]
        for sector, t in by_side.items():
            t["approach_side"] = sector
        # Keep all validated local approaches. Only promote a station when no
        # existing high-level approach covers the same half of the object.
        visible = [t["node"] for t in by_side.values() if t["node"] in high]

        def offset(nid):
            return np.subtract(nodes[nid]["position"], obj["position"])[[0, 2]]

        for t in by_side.values():
            nid = t["node"]
            if (nid not in high and _eligible(nodes[nid], obj["region"], f, blocked[f.id])
                    and all(np.dot(offset(nid), offset(other)) <= 0 for other in visible)):
                anchors.add(nid)
                visible.append(nid)
    refresh_dimensions(nodes, edges, entities)
    rebuild_route_graph(data, retained_base_anchors=base, additional_object_anchors=(high - base) | anchors)
    assert_connected_graph(nodes, edges, data["decision_graph"])
    new_high = set(data["decision_graph"]["nodes"])
    audit = {"protocol": PROTOCOL, "additional_bindings": sum(map(len, added.values())),
             "added": added, "distinct_sides": represented, "multisided_objects": len(represented),
             "high_before": len(high), "high_after": len(new_high), "promoted": sorted(new_high - high),
             "inherited_views": sum(map(len, (inherited or {}).values())),
             "inherited_proofs": sum(t.get("directional_source") not in (None, "retained")
                                     for obj in entities.values() for t in obj["targets"])}
    if existing:
        audit = {**previous, "high_after": len(new_high),
                 "promoted": sorted(set(previous.get("promoted", [])) | (new_high - high))}
    audit.update(point_protocol=POINT_RAY, point_bindings=points)
    data["source"]["directional_bindings"] = PROTOCOL
    data.setdefault("semantic_observation_audit", {})["directional_bindings"] = audit
    return audit


def main(argv=None):
    from .evaluate import validate_frozen_map
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reviewed", type=Path, help="Reviewed objects before within-source filtering")
    parser.add_argument("--within", type=Path, help="Matching within_source_post_review_dedup_audit.json")
    parser.add_argument("--views", type=Path, help="Archived directional-views.json from the instance review")
    args = parser.parse_args(argv)
    if bool(args.reviewed) != bool(args.within) or (args.views and args.reviewed):
        parser.error("Supply --reviewed and --within together, or --views")
    if (args.output / "map.json").exists():
        parser.error("Choose a fresh output directory")
    from ..run_identity import require_current_revision
    data = read_json(args.map)
    require_current_revision(data["source"])
    validate_frozen_map(data, "map_only")
    views = read_json(args.views) if args.views else {}
    if args.reviewed:
        views = inherited_views(read_json(args.reviewed), read_json(args.within))
    audit = enrich(data, views)
    validate_frozen_map(data, "map_only")
    write_json(args.output / "directional-bindings.json", audit)
    write_json(args.output / "map.json", data)
    print({k: v for k, v in audit.items() if k not in {"added", "distinct_sides", "point_bindings"}})

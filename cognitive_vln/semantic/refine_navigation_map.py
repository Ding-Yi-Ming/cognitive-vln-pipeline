"""Refine a frozen semantic partition using reviewed thresholds and measured free space."""
import argparse
from collections import defaultdict
from heapq import heappop, heappush
from math import dist
from pathlib import Path

import numpy as np

from ..io import read_json, write_json
from ..mapping.geometry import Floor
from .annotation import audit_region_connectivity, bind_automatic_relations, region_components
from .map import Observations, project_on_path, rebuild_route_graph
from .object_regions import bind_object_regions
from .portal_review import bind_structural_portals
from .region_refine import connected

PROTOCOL = "measured_portal_partition_v1"


def watershed(free, cell):
    """HOV-SG distance_transform on a projected sensor mask (upstream_licenses/HOV-SG.txt).

    Use the measured outside/occupancy mask instead of slicing a full point cloud.
    Labels are soft costs only. No dilation or hole filling creates navigable cells.
    """
    import cv2
    image = np.pad(free.astype(np.uint8) * 255, 10)
    depth = cv2.distanceTransform(image, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    normalized = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    blurred = cv2.GaussianBlur(normalized, (11, 1), 10)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cores = [c for c in contours if cv2.contourArea(c) > (.5 / cell) ** 2]
    markers = np.zeros(image.shape, np.int32)
    for i in range(len(cores)):
        cv2.drawContours(markers, cores, i, i + 1, -1)
    cv2.circle(markers, (3, 3), 1, len(cores) + 1, -1)
    cv2.watershed(cv2.cvtColor(255 - image, cv2.COLOR_GRAY2BGR), markers)
    markers[(markers > len(cores)) | (image == 0)] = 0
    return markers[10:-10, 10:-10]


def grow(floor, cells, seeds, basins):
    """Multi-source geodesic competition, respecting the original verified links."""
    queue, owners, costs = [], {}, {}
    for rid, starts in seeds.items():
        for p in sorted(starts):
            if p not in cells or p in owners:
                return {}
            owners[p], costs[p] = rid, 0.
            heappush(queue, (0., rid, p))
    while queue:
        score, rid, p = heappop(queue)
        if (score, rid) != (costs[p], owners[p]):
            continue
        for q, length in floor.neighbors(p):
            if q not in cells:
                continue
            neck = .10 / max(.10, float(floor.clearance[q]))
            ridge = basins[p] != basins[q] and basins[q] != 0
            value = score + length * (1. + neck + 2. * ridge)
            if (value, rid) < (costs.get(q, float("inf")), owners.get(q, "")):
                owners[q], costs[q] = rid, value
                heappush(queue, (value, rid, q))
    return owners


def threshold_pair(portal, nodes, edges, fixed):
    """Find a short reciprocal path straddling an observed opening along the seed axis."""
    a, b = portal["connections"]
    p = np.asarray(portal["position"])
    def center(r):
        return np.asarray(min((nodes[n]["position"] for n in fixed[r]), key=lambda x: dist(x, p)))
    axis = (center(b) - center(a))[[0, 2]]
    size = np.linalg.norm(axis)
    if size < .1:
        return None
    axis /= size
    sides = {}
    for n, row in nodes.items():
        if (row["floor"] != portal["floor"] or row.get("generated_for_approach")
                or row["regions"][0] not in (a, b) or dist(p, row["position"]) > 1.5):
            continue
        sides[n] = float((np.asarray(row["position"]) - p)[[0, 2]] @ axis)
    choices = []
    for u, left in sides.items():
        if left >= -.03 or u in fixed[b]:
            continue
        for eid in nodes[u]["adjacent"]:
            edge = edges[eid]
            v = edge["to"]
            if (sides.get(v, 0.) <= .03 or v in fixed[a]
                    or edges.get(v + ">" + u, {}).get("status") != "geometry_verified"
                    or edge.get("status") != "geometry_verified"):
                continue
            if (sides[v] - left) < .55 * edge["length_m"]:
                continue
            proj = project_on_path(edge["path"], p, height_aware=True)
            if proj and dist(proj[2], p) <= .30:
                choices.append((dist(proj[2], p), edge["length_m"], u, v))
    return min(choices)[2:] if choices else None


def refine_pair(floor, basins, pair, gates, regions, nodes, edges, fixed, refs):
    seeds = {r: {tuple(nodes[n]["cell"]) for n in fixed[r]} for r in pair}
    pins = []
    for gate in gates:
        selected = threshold_pair(gate, nodes, edges, fixed)
        if selected:
            for rid, n in zip(gate["connections"], selected):
                seeds[rid].add(tuple(nodes[n]["cell"]))
            pins.append(selected)
    if not pins:
        return "no_straddling_path"
    cells = {tuple(p) for r in pair for p in regions[r]["cells"]}
    owners = grow(floor, cells, seeds, basins)
    if len(owners) != len(cells):
        return "seed_conflict_or_unreachable"
    members = [n for r in pair for n in regions[r]["nodes"]]
    updates = {}
    for rid in pair:
        zone = {p for p, k in owners.items() if k == rid}
        ns = sorted(n for n in members if owners[tuple(nodes[n]["cell"])] == rid)
        if (len(ns) < 2 or not connected(floor, zone)
                or len(region_components(nodes, edges, ns)) != 1):
            return "would_fragment_region"
        low = tuple(min(p[k] for p in zone) for k in (0, 1))
        high = tuple(max(p[k] for p in zone) for k in (0, 1))
        updates[rid] = dict(nodes=ns, cells=[list(c) for c in sorted(zone)],
                            evidence_refs=sorted(ref for n in ns for ref in refs[n]),
                            observed_bounds_xz=[floor.xyz(low)[::2], floor.xyz(high)[::2]],
                            area_m2=round(len(zone) * floor.cell**2, 3), boundary_status=PROTOCOL)
    for rid, fields in updates.items():
        regions[rid].update(fields)
        for n in fields["nodes"]:
            nodes[n]["regions"] = [rid]
    return "proposed"


def refine(data, review_config=None, review_dir=None):
    from .evaluate import validate_frozen_map
    validate_frozen_map(data, "map_only")
    sem, graph = data["semantic"], data["geometry"]
    nodes, edges = graph["nodes"], graph["edges"]
    regions = sem["regions"]
    floors = {f.id: f for f in map(Floor.load, data["floor_maps"])}
    observer = Observations(data["frames"], data["capture_root"], nodes, list(floors.values()))
    refs, fixed, cache = defaultdict(list), {}, {}
    frozen = {n: row["regions"][0] for n, row in nodes.items()}
    old_obj = {e: row.get("region") for e, row in sem["entities"].items()}
    def bound():
        return {pid for pid, row in sem["portals"].items() if row.get("geometry_edges")}
    original = bound()
    audit = dict(before=len(original), changes=[], protocol=PROTOCOL)
    for rid, row in regions.items():
        fixed[rid] = set(row["anchors"])
        labels = set(row.get("label_evidence", []))
        for ref in sorted(set(row["evidence_refs"]) | labels):
            frame = ref.split(":", 1)[0]
            if frame not in cache:
                cache[frame] = observer.floor_anchor(frame, .95, allow_cell_path=True)
            n = cache[frame]
            if n not in row["nodes"]:
                # A region without reproducible observation stations stays frozen.
                fixed[rid] = None
                break
            refs[n].append(ref)
            if ref in labels:
                fixed[rid].add(n)
    pairs = defaultdict(list)
    for pid, portal in sem["portals"].items():
        rr = sorted(portal["connections"])
        if (len(rr) == 2 and pid not in original and all(fixed[r] for r in rr)
                and all(regions[r]["floor"] == portal["floor"] for r in rr)
                and not any(regions[r].get("parent_region") for r in rr)):
            pairs[tuple(rr)].append(pid)
    basins = {}
    for pair, gate_ids in sorted(pairs.items()):
        gates = [sem["portals"][pid] for pid in gate_ids]
        fid = regions[pair[0]]["floor"]
        if fid not in basins:
            basins[fid] = watershed(floors[fid].nav, floors[fid].cell)
        before = bound()
        saved = {r: dict(regions[r]) for r in pair}
        status = refine_pair(floors[fid], basins[fid], pair, gates, regions, nodes, edges, fixed, refs)
        if status == "proposed":
            bind_structural_portals(data)
            if before < bound() and set(gate_ids).intersection(bound() - before):
                status = "accepted"
            else:
                for r, old in saved.items():
                    regions[r] = old
                    for n in old["nodes"]:
                        nodes[n]["regions"] = [r]
                bind_structural_portals(data)
                status = "no_monotone_gain"
        audit["changes"].append(dict(pair=pair, result=status, added=sorted(bound()-before)))
    # Reuse reviewed approach sides. Rebuilding detection or point targets here would
    # erase separately verified directional alternatives on a frozen map.
    bind_object_regions(data, list(floors.values()))
    if review_config is not None:
        from .targeted_object_review import ensure_final_core_regions
        earlier = data["source"].get("final_core_region_review")
        report = ensure_final_core_regions(data, Path(data["capture_root"]), review_config,
                                           review_dir, earlier=earlier)
        audit["ownership_review"] = {k: report.get(k) for k in
                                     ("status", "requests", "resolved_count", "pending_ids", "errors")}
        if report.get("status") == "unavailable":
            raise RuntimeError("Core region review unavailable: " + str(report["errors"]))
    audit["pending_core"] = data["semantic_observation_audit"]["object_region_binding"].get("pending_core_ids", [])
    for r in regions.values():
        r.update(entities=[], portals=[])
    for eid, obj in sem["entities"].items():
        if obj.get("region") in regions:
            regions[obj["region"]]["entities"].append(eid)
    visual = {k: v for k, v in sem["relations"].items() if v.get("status") == "gpt_visual_relation"}
    sem["relations"] = bind_automatic_relations(nodes, edges, sem["entities"], regions)
    sem["relations"].update(visual)
    data["source"]["navigation_partition"] = PROTOCOL
    anchors = bind_structural_portals(data)
    high = data["decision_graph"]
    base = set(high.get("base_nodes", high["nodes"]))
    rebuild_route_graph(data, retained_base_anchors=base, portal_anchors=anchors,
                        additional_object_anchors=set(high["nodes"])-base)
    data["region_connectivity_audit"] = audit_region_connectivity(data)
    validate_frozen_map(data, "map_only")
    if not original <= bound() or set(old_obj) != set(sem["entities"]):
        raise ValueError("lost confirmed crossing or instance")
    audit.update(after=len(bound()), added=sorted(bound()-original),
                 moved_nodes={n: [r, nodes[n]["regions"][0]] for n, r in frozen.items() if nodes[n]["regions"] != [r]},
                 moved_objects={e: [r, sem["entities"][e].get("region")] for e, r in old_obj.items()
                                if sem["entities"][e].get("region") != r})
    data["navigation_partition_audit"] = audit
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review-config", type=Path,
                        help="Run the existing GPT ownership review only for unresolved core objects")
    args = parser.parse_args()
    dest = args.output / "map.json"
    if dest.exists():
        parser.error("choose a fresh output directory")
    data = read_json(args.map)
    config = read_json(args.review_config) if args.review_config else None
    audit = refine(data, config, args.output / "ownership")
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "partition.json", audit)
    write_json(dest, data)
    print(audit["before"], audit["after"], len(audit["moved_nodes"]), len(audit["moved_objects"]))


if __name__ == "__main__":
    main()

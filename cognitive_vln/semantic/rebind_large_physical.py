"""A/B test large-object physical bindings on a frozen map, without remapping."""
import argparse
from collections import defaultdict
from pathlib import Path

from ..io import read_json, write_json
from ..mapping.geometry import Floor
from ..pipeline.point_landmarks import point_only
from .evidence_trust import object_trust
from .approach_refine import NEAR_M
from .large_physical_approaches import bed_panel_surfaces, physical_landings, PHYSICAL_STATUS


def complete_frozen_bindings(data):
    """Add only new physical alternatives and their reverse node associations.

    Preserve the frozen geometry, edge routes/events, region ownership, original
    bindings and high-level graph. No image, detector, teacher or GT required.
    """
    nodes = data["geometry"]["nodes"]
    entities = data["semantic"]["entities"]
    regions = data["semantic"]["regions"]
    floors = {f["id"]: Floor.load(f) for f in data["floor_maps"]}
    cells, reachable = {}, defaultdict(set)
    blocked = {fid: f.blocked for fid, f in floors.items()}
    for rid, row in regions.items():
        f = floors[row["floor"]]
        for p in row.get("cells", []):
            c = tuple(p)
            if f.contains(c) and not blocked[f.id][c]:
                key = (f.id, c)
                cells[key] = rid if key not in cells else None
    # Same verified within-leaf reachability test as refine_object_approaches.
    for fid, f in floors.items():
        if f.links is None:
            continue
        queue = []
        for row in nodes.values():
            if row["floor"] != fid or row.get("generated_for_approach"):
                continue
            c = f.index(row["position"])
            rid = cells.get((fid, c))
            if rid is not None and row.get("regions") == [rid] and c not in reachable[fid]:
                queue.append(c)
                reachable[fid].add(c)
        while queue:
            c = queue.pop()
            rid = cells[fid, c]
            for other, _ in f.neighbors(c):
                if other not in reachable[fid] and cells.get((fid, other)) == rid:
                    reachable[fid].add(other)
                    queue.append(other)
    added, affected = 0, {}
    panels = bed_panel_surfaces(entities)
    for eid, obj in entities.items():
        rid = obj.get("region")
        if (object_trust(obj) not in {"verified", "reliable"} or point_only(obj)
                or obj.get("position") is None or rid not in regions):
            continue
        f = floors[regions[rid]["floor"]]
        extra = physical_landings(obj, nodes, f, rid, reachable[f.id], near_m=NEAR_M, panels=panels.get(eid))
        if not extra:
            continue
        obj.setdefault("targets", []).extend(extra)
        added += len(extra)
        affected[eid] = [t["node"] for t in extra]
        for t in extra:
            node = nodes[t["node"]]
            node["entities"] = sorted(set(node.get("entities", [])) | {eid})
            roles = node.setdefault("roles", [])
            for role in ("landmark", "semantic_goal"):
                if role not in roles:
                    roles.append(role)
            semantic = node.setdefault("semantic_attributes", {})
            semantic["entities"] = sorted(set(semantic.get("entities", [])) | {eid})
            semantic_roles = semantic.setdefault("roles", [])
            for role in ("landmark", "semantic_goal"):
                if role not in semantic_roles:
                    semantic_roles.append(role)
            attrs = node.setdefault("navigation_attributes", {})
            attrs["approach_entities"] = sorted(set(attrs.get("approach_entities", [])) | {eid})
    audit = {"protocol": "frozen_large_physical_binding_overlay_v1",
             "near_threshold_m": NEAR_M, "added": added,
             "affected_entities": len(affected), "added_by_entity": affected,
             "total_physical_bindings": sum(t.get("status") == PHYSICAL_STATUS
                    for obj in entities.values() for t in obj.get("targets", [])),
             "geometry_nodes": len(nodes), "high_level_nodes": len(data["decision_graph"]["nodes"])}
    data.setdefault("semantic_observation_audit", {})["frozen_large_physical_binding_overlay"] = audit
    return audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if args.map.resolve() == args.output.resolve():
        p.error("Use a new output file to keep the baseline map intact")
    data = read_json(args.map)
    audit = complete_frozen_bindings(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, data)
    print({k: v for k, v in audit.items() if k != "added_by_entity"}, flush=True)


if __name__ == "__main__":
    main()

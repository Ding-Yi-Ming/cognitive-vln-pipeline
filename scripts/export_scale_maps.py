"""Export disjoint HM3DSem and provisional ScaleVLN maps, without reading routes."""

import argparse
import math
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from keypoint_scale_graphs import areas
from scale_map_mesh import annotated_scene, scan_walls, semantic_index
from scale_map_sources import read, save
from scipy.spatial import cKDTree

from cognitive_vln.map_policy.geometry_graph import Edge, GeometryGraph, Surface
from cognitive_vln.semantic.compact_map import _directional_winners
from cognitive_vln.semantic.official_training_map import (
    LANDING_LAYER_M,
    GroundSurface,
    background_surface,
    raster_navmesh,
    surface_targets,
    wall_clear_contacts,
)

TAR = "hm3d-train-semantic-annots-v0.2.tar"
PROTOCOL = "scalevln-training-surface-1"


def physical(geo, cfg):
    graph = GeometryGraph(
        np.array(geo["xyz"], dtype="f"), geo["ids"], range(len(geo["ids"])), cfg["candidates"]
    )
    for a, b, length, path in geo["edges"]:
        graph.add(a, b, Edge(path, length))
    return graph


def topology(geo, graph):
    nodes, edges, decisions = {}, {}, {}
    for i, (nid, p) in enumerate(zip(geo["ids"], geo["xyz"])):
        nodes[nid] = {
            "position": p,
            "roles": ["transit"],
            "floor": None,
            "island": geo["component"][i],
            "regions": [],
            "entities": [],
            "adjacent": [],
        }
    for i, (a, b, length, path) in enumerate(geo["edges"]):
        key = str(i)
        arc = {"from": graph.ids[a], "to": graph.ids[b], "length_m": length}
        edges[key] = dict(arc, path=path, status="geometry_verified")
        nodes[graph.ids[a]]["adjacent"].append(key)
        decisions[key] = dict(arc, geometry_edges=[key], events=[])
    return {"nodes": nodes, "edges": edges}, {
        "nodes": graph.ids,
        "base_nodes": graph.ids,
        "object_nodes": [],
        "edges": decisions,
    }


def regions(geometry, graph, floors, votes):
    # Do not infer a named room from the instruction or from detector co-occurrence.
    # Use only local annotated floor surface, otherwise anonymous connected areas.
    owner = [
        "area/" + str(r) if r >= 0 else "isolated/" + str(i)
        for i, r in enumerate(areas(graph)["owners"])
    ]
    if floors:
        samples = np.concatenate([p for r, p in floors])
        rooms = np.concatenate([np.full(len(p), r) for r, p in floors])
        dist, idx = cKDTree(samples).query(graph.xyz)
        for i in np.flatnonzero(dist <= 0.32):
            owner[i] = "room/" + str(rooms[idx[i]])
    result = {}
    for key, rid in zip(graph.ids, owner):
        geometry["nodes"][key]["regions"].append(rid)
        label = votes.get(rid[5:]) if rid.startswith("room/") else None
        row = result.setdefault(rid, {"label": label or "area", "nodes": [], "entities": None})
        row["nodes"].append(key)
    relations = {}
    for i, adj in graph.links.items():
        for j in adj:
            a, b = sorted((owner[i], owner[j]))
            if a != b:
                relations[a + "::" + b] = {
                    "subject": a,
                    "object": b,
                    "type": "connected_passage",
                    "status": "verified_geometry",
                }
    return {
        "regions": result,
        "region_groups": {},
        "relations": relations,
        "portals": {},
        "entities": {},
    }


def manual_items(raw, surfaces):
    objects, floors = {}, []
    removed = Counter()
    for i, (name, rid) in raw["labels"].items():
        name = name.strip().lower()
        background = background_surface(name, "")
        if i not in surfaces:
            removed["no_unique_surface"] += 1
        elif background or name in {
            "",
            "unknown",
            "unlabeled",
            "void",
            "unlabelled",
            "floor mat background",
        }:
            removed[background or "unlabelled"] += 1
            if background == "floor" and name == "floor":
                floors.append((rid, surfaces[i]))
        else:
            box = raw["boxes"][i]
            objects[i] = (
                {
                    "name": name,
                    "position": box[:3],
                    "source_room": rid,
                    "landmark_extent": {"size_xyz_m": box[3:]},
                },
                surfaces[i],
            )
    floor_points = {}
    for rid, xyz in floors:
        floor_points.setdefault(rid, []).append(xyz)
    trees = {}
    for rid, parts in floor_points.items():
        xyz = np.concatenate(parts)
        trees[rid] = cKDTree(xyz[:, ::2]), xyz[:, 1]
    for obj, xyz in objects.values():
        rid = obj["source_room"]
        if rid in trees:
            tree, y = trees[rid]
            dist, ix = tree.query(obj["position"][::2], k=min(12, len(y)))
            near = np.atleast_1d(ix)[np.atleast_1d(dist) <= 1.1]
            if len(near) and np.ptp(y[near]) <= LANDING_LAYER_M:
                level = float(np.median(y[near]))
                if level <= xyz[:, 1].min() + LANDING_LAYER_M:
                    obj["reference_y"] = level
    return objects, floors, removed


def observer_level(row, cameras):
    # Ground is independent of the potential approach nodes. Never substitute
    # an unrelated storey if a wall blocks the observation's own level.
    values = np.array([cameras[key]["ground"][1] for key in row["evidence"]])
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Missing observing level")
    if np.ptp(values) > 2 * LANDING_LAYER_M:
        return None
    return float(np.median(values))


class ObservedGround:
    def __init__(self, y):
        self.level = y
        self.lowest = -math.inf

    def support(self, xyz, surface, walls):
        if self.level is None or self.level > xyz[:, 1].min() + LANDING_LAYER_M:
            return None
        return (
            self.level,
            self.level - LANDING_LAYER_M,
            min(self.level, float(xyz[:, 1].min())) + LANDING_LAYER_M,
        )


def auto_items(raw):
    if raw["hard_targets"] or raw["status"] != "provisional":
        raise ValueError("Unverified annotation provenance")
    objects = {}
    cameras = {c["id"]: c for c in raw["cameras"]}
    for i, row in enumerate(raw["objects"]):
        if (
            not 0 <= row["reliability"] <= 1
            or not row["sites"]
            or {cameras[k]["site"] for k in row["evidence"]} != set(row["sites"])
        ):
            raise ValueError("Unable to trace a candidate to its observations")
        # Only the chosen measured depth hit is a known point on this hypothesis.
        # The 5%-95% quantile box is not a solid surface.
        pos = row["position"]
        if not np.isfinite(pos).all():
            raise ValueError("Invalid detector position")
        item = {
            "name": row["category"],
            "position": pos,
            "confidence": row["reliability"],
            "reference_y": observer_level(row, cameras),
            "evidence_refs": row["evidence"],
            "sites": row["sites"],
            "localization_quality": "approximate",
        }
        objects[str(i)] = item, np.array([pos])
    return objects


def bind(geometry, items, ground, walls, kind):
    nodes = geometry["nodes"]
    entities, proof, missing = {}, {}, {}
    # The graph positions already passed snapping, and every retained node must
    # have an executable outgoing edge. Island IDs are not storey IDs.
    candidates = [name for name, x in nodes.items() if x["adjacent"]]
    for key, (obj, xyz) in items.items():
        eid = "object/" + key
        stats = {}
        support = ObservedGround(obj["reference_y"]) if "reference_y" in obj else ground
        targets = surface_targets(
            {"center": obj["position"]},
            xyz,
            candidates,
            nodes,
            walls=walls,
            ground=support,
            safe_node=lambda r: bool(r["adjacent"]),
            stats=stats,
        )
        if not targets:
            reason = (
                "no_support"
                if "support_range" not in stats
                else "no_floor_node"
                if not stats["same_floor"]
                else "wall"
            )
            missing[eid] = dict(obj, reason=reason)
            continue
        # An automatic observation never receives the official MP3D status.
        for t in targets:
            t["status"] = "hm3d_surface" if kind == "manual" else "provisional_scan"
        entities[eid] = dict(obj, targets=targets, anchor=targets[0]["node"])
        proof[eid] = {
            "support_y": stats["support_y"],
            "support_range": stats["support_range"],
            "contacts": [r["contact_xyz"] for r in stats["landings"]],
        }
    # Use the same primary/directional deduplication as the MP3D conversion.
    # A common support test already separated storeys. Keep graph components
    # apart when reducing near-identical directions.
    view = {k: {"position": x["position"], "floor": x["island"]} for k, x in nodes.items()}
    keep = _directional_winners(entities, entities, view, preserve=entities)
    for eid, obj in entities.items():
        inds = [i for i in range(len(obj["targets"])) if (eid, i) in keep]
        obj["targets"] = [obj["targets"][i] for i in inds]
        proof[eid]["contacts"] = [proof[eid]["contacts"][i] for i in inds]
        obj["anchor"] = obj["targets"][0]["node"]
        obj["region"] = nodes[obj["anchor"]]["regions"][0]
        for j, t in enumerate(obj["targets"]):
            t["approach_role"] = "primary" if j == 0 else "alternative"
            nodes[t["node"]]["entities"].append(eid)
    return entities, proof, missing


def verify(geometry, entities, proof, walls):
    nodes = geometry["nodes"]
    expected, points, contacts = set(), [], []
    counts = Counter()
    for eid, obj in entities.items():
        p = proof[eid]
        lo, hi = p["support_range"]
        if not lo <= p["support_y"] <= hi or obj["anchor"] != obj["targets"][0]["node"]:
            raise ValueError("Unsupported primary")
        counts["multi"] += len(obj["targets"]) > 1
        counts["far"] += obj["targets"][0]["approach_quality"] == "nearest"
        counts["over_3m"] += obj["targets"][0]["approach_range_m"] > 3
        if len(obj["targets"]) != len(p["contacts"]):
            raise ValueError("Missing evidence for a binding")
        for t, q in zip(obj["targets"], p["contacts"]):
            node = t["node"]
            x = nodes[node]["position"]
            if (
                not nodes[node]["adjacent"]
                or not lo - 1.0e-8 <= x[1] <= hi + 1.0e-8
                or round(math.dist(x[::2], q[::2]), 3) != t["approach_range_m"]
                or (eid, node) in expected
            ):
                raise ValueError("Invalid binding")
            points.append(x)
            contacts.append(q[::2])
            expected.add((eid, node))
    if not wall_clear_contacts(points, np.asarray(contacts), walls).all():
        raise ValueError("Wall crossing")
    if expected != {(eid, n) for n, row in nodes.items() for eid in row["entities"]}:
        raise ValueError("Lost reverse relation")
    counts.update(bound=len(entities), bindings=len(expected))
    return counts


def ground_for(mesh, c):
    pf = Surface(c, Path(mesh)).pf
    grid = raster_navmesh(pf, -1, 0.1)
    return GroundSurface.from_samples(list(grid.values()))


def build(job):
    out, k, spec, cache, c = job
    if (out / "user-paused.json").exists():
        raise RuntimeError("Paused")
    kind = spec["kind"]
    folder = out / "maps" / kind / k
    elapsed = time.monotonic()
    geo, raw = read(folder / "geometry.json"), read(Path(spec["source"]))
    if (
        geo["scene"] != k
        or raw["scene"] != k
        or geo["split"] != "train"
        or geo["stats"]["kind"] != kind
    ):
        raise ValueError("Unexpected scene")
    graph = physical(geo, c)
    geometry, decision = topology(geo, graph)
    ground = ground_for(spec["mesh"], c) if kind == "manual" else None
    source = {
        "scene": k,
        "dataset_split": "train",
        "protocol": PROTOCOL,
        "object_label_source": kind,
        "pseudo_labels": kind == "auto",
        "inventory_known": False,
        "wall_truth": kind == "manual",
        "annotations_from_instructions": False,
    }
    if kind == "manual":
        surfaces, walls = annotated_scene(cache / TAR, read(out / "semantic-offsets.json"), k, raw)
        items, floors, removed = manual_items(raw, surfaces)
        source.update(removed=removed, room_votes=raw["rooms"])
    else:
        path = cache / "train" / k / (k[6:] + ".basis.glb")
        if path.stat().st_size != raw["bytes"] or raw["source"]["file"] != str(
            path.relative_to(cache)
        ):
            raise ValueError("Scan changed")
        walls = scan_walls(path)
        items, floors = auto_items(raw), []
        source.update(room_votes={}, revision=raw["source"]["sha"], hard_targets=False)
    semantic = regions(geometry, graph, floors, source["room_votes"])
    entities, proof, missing = bind(geometry, items, ground, walls, kind)
    counts = verify(geometry, entities, proof, walls)
    counts.update(
        objects=len(items),
        unbound=len(missing),
        walls=len(walls.faces),
        doors=sum(row["name"] in {"door", "door frame", "doorway"} for row in entities.values()),
        reliable=sum(row.get("confidence", 0) >= 0.8 for row in entities.values()),
        room_nodes=sum(
            len(row["nodes"]) for row in semantic["regions"].values() if row["label"] != "area"
        ),
    )
    counts.update(x["reason"] for x in missing.values())
    decision["object_nodes"] = [k for k, r in geometry["nodes"].items() if r["entities"]]
    semantic["entities"] = entities
    result = {
        "schema_version": 7,
        "source": source,
        "geometry": geometry,
        "decision_graph": decision,
        "semantic": semantic,
        "context_landmarks": {},
        "settings": {"geometry_mode": "scalevln_navmesh"},
    }
    save(folder / "map.json", result)
    save(
        folder / "binding-audit.json",
        {"scene": k, "source": kind, "counts": counts, "proof": proof, "unbound": missing},
    )
    return k, {"counts": counts, "seconds": round(time.monotonic() - elapsed, 2)}


def run(out, kind, workers, only):
    items = read(out / "buildings.json")
    cache = Path((out / "cache").read_text().strip())
    cfg = read(out.parent / "scale-full/config.json")
    chosen = [k for k, r in items.items() if r["kind"] == kind and (not only or k in only)]
    if not chosen or (only and set(chosen) != set(only)):
        raise ValueError("Unknown training scene")
    if kind == "manual":
        scenes = [k for k, r in items.items() if r["kind"] == "manual"]
        save(out / "semantic-offsets.json", semantic_index(cache / TAR, scenes))
    report = {}
    with ProcessPoolExecutor(workers) as pool:
        jobs = {k: pool.submit(build, (out, k, items[k], cache, cfg)) for k in chosen}
        for k, task in jobs.items():
            try:
                key, row = task.result()
                report[key] = row
                if len(report) % 10 == 0 or only:
                    print(len(report), key, row, flush=True)
            except (OSError, KeyError, ValueError, RuntimeError) as exc:
                raise RuntimeError(f"Failed to export {k}") from exc
    save(out / (kind + ("-sample" if only else "") + "-build.json"), report)
    if len(report) != len(chosen):
        raise ValueError(f"Missing {set(chosen) - set(report)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("kind", choices=["manual", "auto"])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--only", nargs="+")
    args = p.parse_args()
    run(args.out, args.kind, args.workers, args.only)

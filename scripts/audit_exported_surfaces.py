"""Reload the published maps and check physical paths against the original NavMesh.

Run with Habitat's Python after conversion. This audit never reads navigation
instructions, targets or demonstrations, and cannot modify the map files.
"""

import argparse
import math
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from cognitive_vln.map_policy.config import read, write
from cognitive_vln.mapping.reference_audit import open_pathfinder


def check_graph(geometry, owners, radius, check_motion, detached, can_reach):
    nodes, edges = geometry["nodes"], geometry["edges"]
    groups, links = defaultdict(set), defaultdict(set)
    outgoing = defaultdict(set)
    stats = Counter(nodes=len(nodes), directed_edges=len(edges), buildings=1)
    native = {name: owners[node["floor"]] for name, node in nodes.items()}
    if not detached.keys() <= nodes.keys() or set(detached.values()) & set(owners):
        raise ValueError("Invalid disconnected component labels")
    for name in nodes:
        groups[detached.get(name, native[name])].add(name)
    if not nodes or not set(owners) <= groups.keys():
        raise ValueError("Missing surface component")
    # A label alone never authorizes an exemption from connectivity.
    for u, group in detached.items():
        for v in nodes:
            if native[u] == native[v] and detached.get(v) != group:
                if can_reach(u, v) or can_reach(v, u):
                    raise ValueError(f"Detached reachable nodes {u}, {v}")
                stats["unreachable_queries"] += 2
    for key, row in edges.items():
        a, b = row["from"], row["to"]
        island = owners[nodes[a]["floor"]]
        if (
            a == b
            or key != f"{a}>{b}"
            or island != owners[nodes[b]["floor"]]
            or detached.get(a) != detached.get(b)
        ):
            raise ValueError(f"Invalid endpoints or cross-island link {key}")
        reverse = edges.get(f"{b}>{a}")
        path = row["path"]
        if (
            row["status"] != "geometry_verified"
            or len(path) < 2
            or reverse is None
            or path != reverse["path"][::-1]
            or path[0] != nodes[a]["position"]
            or path[-1] != nodes[b]["position"]
        ):
            raise ValueError(f"Missing verified reciprocal path {key}")
        length = sum(map(math.dist, path, path[1:]))
        if not 0 < length or not math.isclose(length, row["length_m"], abs_tol=1e-5):
            raise ValueError(f"Invalid polyline length {key}")
        outgoing[a].add(key)
        if row["length_m"] <= radius:
            links[a].add(b)
        else:
            stats["over_radius"] += 1
        surface = row.get("surface_path") == "navmesh"
        if surface:
            stats["directed_surface_edges"] += 1
        check_motion(key, island, path, surface)
    for name, node in nodes.items():
        if sorted(node["adjacent"]) != sorted(outgoing[name]):
            raise ValueError(f"Adjacency does not match exported edges at {name}")
    # Count only paths whose individual physical arcs fit the policy search radius.
    for island, group in groups.items():
        todo, reached = [min(group)], set()
        while todo:
            node = todo.pop()
            if node not in reached:
                reached.add(node)
                todo.extend(links[node] - reached)
        if reached != group:
            raise ValueError(f"Island {island} disconnected at {radius} m")
    stats["islands"] = len(set(owners))
    stats["components"] = len(groups)
    return stats


def audit_building(job):
    folder, root, split, radius = job
    scene = folder.name
    data = read(folder / "map.json")
    audit = read(folder / "conversion-audit.json")
    asset = f"mp3d/{scene}/{scene}.glb"
    if data["source"]["scene"] != asset or data["source"]["dataset_split"] != split:
        raise ValueError(f"Scene/split mismatch in {folder}")
    pf = open_pathfinder((root / asset).with_suffix(".navmesh"))
    owners = audit["island_by_floor"]
    if set(owners) != set(range(pf.num_islands)) or audit["split"] != split:
        raise ValueError(f"Incomplete native island index in {folder}")
    from habitat_sim import ShortestPath

    query = ShortestPath()
    cell = data["settings"]["cell_m"]

    def verify(key, island, path, surface):
        points = np.asarray(path, dtype="f")
        if surface:
            query.requested_start, query.requested_end = points[0], points[-1]
            if not pf.find_path(query) or not 0 < query.geodesic_distance <= radius:
                raise ValueError(f"{scene}/{key} failed native path check")
            for p in points:
                if not math.dist(pf.snap_point(p, island), p) <= cell:
                    raise ValueError(f"{scene}/{key} leaves native island {island}")
            return
        # Re-execute the actual serialized raster steps in BOTH directions.
        for start, end in zip(points, points[1:]):
            delta = np.asarray(pf.try_step_no_sliding(start, end)) - end
            if not (math.hypot(delta[0], delta[2]) <= 0.012 and abs(delta[1]) <= 0.035):
                raise ValueError(f"{scene}/{key} failed local step check")

    xyz = {
        k: np.asarray(node["position"], dtype="f")
        for k, node in data["geometry"]["nodes"].items()
    }

    def can_reach(u, v):
        query.requested_start = xyz[u]
        query.requested_end = xyz[v]
        return pf.find_path(query)

    try:
        counts = check_graph(
            data["geometry"],
            owners,
            radius,
            verify,
            audit["detached_components"],
            can_reach,
        )
    except ValueError as exc:
        raise ValueError(f"Failed exported map {scene}: {exc}") from exc
    if counts["directed_surface_edges"] != 2 * audit["surface_links"]:
        raise ValueError(f"Missing surface links in {scene}")
    return scene, dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("maps", type=Path)
    parser.add_argument("scene_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--radius", type=float, required=True)
    args = parser.parse_args()
    results, seen = {}, set()
    with ProcessPoolExecutor(args.workers) as pool:
        for split, count in (("train", 61), ("val_unseen", 11), ("test", 18)):
            root = args.maps if split == "train" else args.maps / "reference_only"
            folder = root / split
            manifest = read(folder / "manifest.json")
            names = set(manifest["scenes"])
            if (
                manifest["split"] != split
                or len(names) != count
                or seen & names
                or names != {p.parent.name for p in folder.glob("*/map.json")}
            ):
                raise ValueError(f"Unexpected or overlapping inventory in {split}")
            seen.update(names)
            jobs = [
                (folder / name, args.scene_root, split, args.radius)
                for name in sorted(names)
            ]
            rows = dict(pool.map(audit_building, jobs))
            counts = Counter()
            for row in rows.values():
                counts.update(row)
            print(split, dict(counts), flush=True)
            results[split] = dict(counts=dict(counts), scenes=rows)
    write(args.output, results)


if __name__ == "__main__":
    main()

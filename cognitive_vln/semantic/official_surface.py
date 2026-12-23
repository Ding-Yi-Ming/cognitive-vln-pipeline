"""Offline MP3D surface coverage. Never connect two different NavMesh islands."""

from collections import defaultdict
from math import dist

import numpy as np
from scipy.spatial import cKDTree

from ..mapping.coverage import assert_connected_graph
from .annotation import audit_region_connectivity


def local_path(pf, query, island, start, end, cell, limit):
    """Use Detour's polyline, including its turns, across a gap in the raster."""
    query.requested_start = np.asarray(start, dtype=np.float32)
    query.requested_end = np.asarray(end, dtype=np.float32)
    if not pf.find_path(query) or not 0 < query.geodesic_distance <= limit:
        return
    points = query.points
    if len(points) < 2 or dist(points[0], start) > 1e-4 or dist(points[-1], end) > 1e-4:
        return
    path = [start]
    for a, b in zip(points, points[1:]):
        count = max(1, int(np.ceil(dist(a, b) / cell)))
        for p in np.linspace(a, b, count + 1)[1:]:
            q = np.asarray(pf.snap_point(p.astype("f"), island), dtype=float)
            if not np.isfinite(q).all() or dist(q, p) > cell:
                return
            if dist(path[-1], q) > 1e-6:
                path.append(q.tolist())
    if len(path) < 2 or dist(path[-1], end) > 1e-4:
        return
    path[-1] = end
    length = sum(map(dist, path, path[1:]))
    if length <= limit:
        return path, length


def add_surface_link(nodes, edges, u, v, curve):
    points, length = curve
    for a, b, path in ((u, v, points), (v, u, points[::-1])):
        key = f"{a}>{b}"
        nodes[a]["adjacent"].append(key)
        # Raster clearance is unknown in the gap. Never claim extra
        # free space or use this arc as an object approach.
        edges[key] = dict(
            path=path,
            cells=[nodes[a]["cell"], nodes[b]["cell"]],
            length_m=length,
            clearance_m=0.0,
            width_estimate_m=0.0,
            status="geometry_verified",
            surface_path="navmesh",
            **{"from": a, "to": b},
        )


def bridge_components(pf, nodes, edges, island_by_floor, cell):
    """Join only separated pieces of one island, within one action's range."""
    by_island = defaultdict(list)
    for name, row in nodes.items():
        by_island[island_by_floor[row["floor"]]].append(name)
    count, limit = 0, 3.0
    for island, names in by_island.items():
        owner = {}
        parts = []
        for name in names:
            if name in owner:
                continue
            pending = [name]
            part = []
            while pending:
                u = pending.pop()
                if u not in owner:
                    owner[u] = len(parts)
                    part.append(u)
                    pending.extend(edges[key]["to"] for key in nodes[u]["adjacent"])
            parts.append(part)
        if len(parts) < 2:
            continue
        from habitat_sim import ShortestPath

        query = ShortestPath()
        xyz = [nodes[u]["position"] for u in names]
        tree = cKDTree(xyz)
        best = {}
        # Search from all but the largest component. Keep a minimum spanning
        # forest by verified length, without densifying the connected graph.
        largest = max(range(len(parts)), key=lambda i: len(parts[i]))
        for i, part in enumerate(parts):
            if i == largest:
                continue
            for u in part:
                a = nodes[u]["position"]
                for k in tree.query_ball_point(a, limit):
                    v, b = names[k], xyz[k]
                    j = owner[v]
                    if i == j or (j != largest and j < i):
                        continue
                    curve = local_path(pf, query, island, a, b, cell, limit)
                    if curve is None:
                        continue
                    reverse = local_path(pf, query, island, b, a, cell, limit)
                    if reverse is None or abs(curve[1] - reverse[1]) > cell:
                        continue
                    candidate = (curve[1], u, v, curve)
                    if (i, j) not in best or candidate[:3] < best[i, j][:3]:
                        best[i, j] = candidate
        for _, u, v, curve in sorted(best.values()):
            i, j = owner[u], owner[v]
            if i == j:
                continue
            add_surface_link(nodes, edges, u, v, curve)
            count += 1
            if len(parts[i]) > len(parts[j]):
                i, j = j, i
            for n in parts[i]:
                owner[n] = j
            parts[j].extend(parts[i])
            parts[i].clear()
    return count


def link_gaps(pf, nodes, edges, island_by_floor, cell):
    """Repair local raster detours only where the native surface verifies a path."""
    from heapq import heappop, heappush

    query = None
    limit = 2.0
    names = list(nodes)
    xyz = [nodes[n]["position"] for n in names]
    tree = cKDTree(xyz)
    count = 0
    for i, u in enumerate(names):
        # Preserve the original adjacency in well-covered space. A cheap
        # Euclidean neighbour search alone would introduce wall crossings.
        costs = {u: 0.0}
        queue = [(0.0, u)]
        while queue:
            cost, a = heappop(queue)
            if cost != costs[a]:
                continue
            for key in nodes[a]["adjacent"]:
                arc = edges[key]
                b = arc["to"]
                value = cost + arc["length_m"]
                if value < costs.get(b, limit + 1.0):
                    costs[b] = value
                    heappush(queue, (value, b))
        island = island_by_floor[nodes[u]["floor"]]
        for j in sorted(tree.query_ball_point(xyz[i], limit)):
            v = names[j]
            if i >= j or island != island_by_floor[nodes[v]["floor"]]:
                continue
            if (
                f"{u}>{v}" in edges
                or costs.get(v, np.inf) <= dist(xyz[i], xyz[j]) + 1.0
            ):
                continue
            if query is None:
                import habitat_sim as hs

                query = hs.ShortestPath()
            curve = local_path(pf, query, island, xyz[i], xyz[j], cell, limit)
            if curve is None or costs.get(v, np.inf) <= curve[1] + 1.0:
                continue
            reverse = local_path(pf, query, island, xyz[j], xyz[i], cell, limit)
            if reverse is None or abs(curve[1] - reverse[1]) > cell:
                continue
            add_surface_link(nodes, edges, u, v, curve)
            count += 1
    return count


def audit_islands(data, island_by_floor):
    """Check both physical and decision connectivity within each real island."""
    geo, high, sem = data["geometry"], data["decision_graph"], data["semantic"]
    by_node = {n: island_by_floor[r["floor"]] for n, r in geo["nodes"].items()}
    by_room = {k: island_by_floor[r["floor"]] for k, r in sem["regions"].items()}
    groups = defaultdict(dict)
    for name, row in geo["nodes"].items():
        groups[by_node[name]][name] = row

    def partition(rows, lookup, left, right):
        result = defaultdict(dict)
        for key, row in rows.items():
            ident = lookup[row[left]]
            if ident != lookup[row[right]]:
                raise ValueError(f"Cross-island connection {key}")
            result[ident][key] = row
        return result

    physical = partition(geo["edges"], by_node, "from", "to")
    decisions = partition(high["edges"], by_node, "from", "to")
    relations = partition(sem["relations"], by_room, "subject", "object")
    results = {}
    for ident, nodes in groups.items():
        graph = dict(
            nodes=[n for n in high["nodes"] if n in nodes], edges=decisions[ident]
        )
        assert_connected_graph(nodes, physical[ident], graph)
        regions = {k: v for k, v in sem["regions"].items() if by_room[k] == ident}
        results[ident] = audit_region_connectivity(
            dict(
                source=data["source"],
                geometry=dict(nodes=nodes, edges=physical[ident]),
                decision_graph=graph,
                semantic=dict(regions=regions, relations=relations[ident]),
            )
        )
    if not groups or set(groups) != set(island_by_floor):
        raise ValueError("Missing island in navigation graph")
    return dict(
        connected=len(groups) == 1,
        islands=results,
        represented_regions=sum(r["represented_regions"] for r in results.values()),
    )

"""Offline reference-mesh validation, never an online policy or task-answer input.

The reference domain is the physical island of a *mapping* start. Sensor coverage
is measured separately from an explicitly oracle-assisted geometry ablation.
A disconnected island is not a wall; its coordinates stay out of the active graph.
"""
from math import dist
import numpy as np
from scipy.ndimage import distance_transform_edt

from .geometry import Floor, component_sets, graph_distances


def open_pathfinder(path):
    import habitat_sim
    pf = habitat_sim.PathFinder()
    if not pf.load_nav_mesh(str(path)):
        raise ValueError(f"unable to load official navmesh {path}")
    return pf


def point(pf, xyz, island, max_y_delta=.5):
    p = np.asarray(xyz, dtype=np.float32)
    if not pf.is_navigable(p, max_y_delta):
        return None
    snapped = np.asarray(pf.snap_point(p), dtype=float)
    if not np.isfinite(snapped).all() or int(pf.get_island(snapped)) != island:
        return None
    if np.linalg.norm(snapped[[0, 2]] - p[[0, 2]]) > .01001 or abs(snapped[1] - p[1]) > max_y_delta:
        return None
    return snapped.tolist()


def verified_floor(floor, pf, start, *, mode, radius=.1, required_coverage=1.0):
    """Sample the exact official domain on the sensor grid; no second erosion.

    In observed_verified, only measured free cells supported by the official
    island may become navigable. In oracle_reference, the complete official
    island is the geometry, separately labeled. Neither silently bridges gaps.
    """
    if mode not in {"observed_verified", "oracle_reference"}:
        raise ValueError("invalid reference geometry mode")
    if not 0 < required_coverage <= 1:
        raise ValueError("required coverage must be in (0,1]")
    if not pf.is_navigable(np.asarray(start, dtype=np.float32)):
        raise ValueError("mapping start is outside official navmesh")
    island = int(pf.get_island(np.asarray(start, dtype=np.float32)))
    lo, hi = (np.asarray(p) for p in pf.get_bounds())
    origin = np.minimum(floor.origin, np.floor(lo[[0, 2]] / floor.cell).astype(int))
    end = np.maximum(floor.origin + floor.nav.shape, np.ceil(hi[[0, 2]] / floor.cell).astype(int))
    shape = tuple(end - origin)
    source = tuple(slice(i, i+n) for i, n in zip(floor.origin-origin, floor.nav.shape))
    old_free = np.zeros(shape, dtype=bool); old_free[source] = floor.free
    old_occ = np.zeros(shape, dtype=bool); old_occ[source] = floor.occupied
    old_nav = np.zeros(shape, dtype=bool); old_nav[source] = floor.nav
    ref = np.zeros(shape, dtype=bool)
    other = np.zeros(shape, dtype=bool)
    height = np.full(shape, floor.y, dtype=float)
    offsets=np.zeros((*shape,2),dtype=float)
    for x,z in np.ndindex(shape):
        xc,zc = (np.asarray([x,z])+origin+.5)*floor.cell
        p = np.asarray([xc,floor.y,zc], dtype=np.float32)
        if not pf.is_navigable(p,.5):
            continue
        snapped = np.asarray(pf.snap_point(p))
        if not np.isfinite(snapped).all():
            continue
        if int(pf.get_island(snapped)) != island:
            other[x,z] = True
            continue
        q = point(pf,p,island)
        if q is not None:
            ref[x,z] = True; height[x,z] = q[1]
            offsets[x,z]=[q[0]-xc,q[2]-zc]
    if not ref.any():
        raise ValueError("mapping island has no navigable cells at this floor height")
    # free is raw sensor-supported floor, not a twice-eroded center mask.
    observed = old_free & ref
    missing = ref & ~observed
    nav = ref.copy() if mode == "oracle_reference" else observed.copy()
    # Preserve measurement provenance; oracle-filled cells are explicitly identified.
    free = old_free | nav
    occupied = old_occ & ~nav
    clear = np.maximum(0., distance_transform_edt(nav)*floor.cell-floor.cell*.5)
    # Navmesh has already incorporated the official cylinder radius.
    clear[nav] += radius
    # Verify each grid adjacency against the physical mesh. Center validity
    # alone does not imply that the line segment avoids a thin wall.
    links = set()
    result = Floor(floor.id,floor.y,floor.cell,origin.tolist(),free,occupied,clear,nav,
                   heights=height, links=links, offsets=offsets)
    for x,z in np.argwhere(nav):
        a = (int(x),int(z))
        for dx,dz in ((1,0),(0,1),(1,1),(1,-1)):
            b = (a[0]+dx,a[1]+dz)
            if not result.contains(b):
                continue
            pa,pb = (np.asarray(result.xyz(i),dtype=np.float32) for i in (a,b))
            # Both directions, no sliding; no artificial bridge.
            end_ab = np.asarray(pf.try_step_no_sliding(pa,pb))
            end_ba = np.asarray(pf.try_step_no_sliding(pb,pa))
            if (np.isfinite(end_ab).all() and np.isfinite(end_ba).all()
                    and dist(end_ab,pb)<=.003 and dist(end_ba,pa)<=.003):
                links.add(tuple(sorted((a,b))))
    parts = component_sets(result)
    audit = {
        "geometry_mode":mode, "official_island":island, "reference_cells":int(ref.sum()),
        "excluded_other_island_cells":int(other.sum()), "observed_reference_cells":int(observed.sum()),
        "missing_observation_cells":int(missing.sum()),
        "coverage":float(observed.sum()/ref.sum()), "required_coverage":required_coverage,
        "legacy_false_positive_cells":int((old_nav & ~ref).sum()),
        "legacy_reference_excluded_by_clearance":int((old_free & ref & ~old_nav).sum()),
        "legacy_reference_unknown":int((ref & ~old_free & ~old_occ).sum()),
        "legacy_reference_occupied":int((ref & old_occ).sum()),
        "nav_cells":int(nav.sum()), "components":len(parts),
        "component_sizes":sorted((len(p) for p in parts),reverse=True),
        "reference_only_cells":np.argwhere(missing).tolist(),
        "excluded_other_island":np.argwhere(other).tolist(),
        "origin_xz_cell":origin.tolist(), "cell_m":floor.cell, "height_m":floor.y,
    }
    audit["ready"] = (len(parts)==1 and bool(nav.any()) and
                      (mode=="oracle_reference" or audit["coverage"] >= required_coverage))
    result.reference = {"mode":mode,"island":island,
                        "unobserved_reference":audit["reference_only_cells"],
                        "excluded_other_island":audit["excluded_other_island"]}
    return result,audit


def assert_connected_graph(nodes, edges, high=None):
    """Check actual graph reachability, not only node degrees or 2D proximity."""
    if not nodes:
        raise ValueError("empty active navigation graph")
    if len(graph_distances(nodes,edges,next(iter(nodes)))[0]) != len(nodes):
        raise ValueError("active navigation graph is disconnected")
    if any(f'{e["to"]}>{e["from"]}' not in edges for e in edges.values()):
        raise ValueError("geometry graph is not bidirectionally connected")
    if len(nodes)>1 and any(not n["adjacent"] for n in nodes.values()):
        raise ValueError("isolated node in active navigation graph")
    if high is not None:
        hs = set(high["nodes"])
        if not hs or not hs <= nodes.keys():
            raise ValueError("empty or invalid decision graph")
        for e in high["edges"].values():
            chain=e["geometry_edges"]
            if (not chain or any(k not in edges for k in chain)
                    or edges[chain[0]]["from"]!=e["from"] or edges[chain[-1]]["to"]!=e["to"]
                    or any(edges[a]["to"]!=edges[b]["from"] for a,b in zip(chain,chain[1:]))):
                raise ValueError("decision edge has an invalid physical route")
        for reverse in (False,True):
            adj={n:[] for n in hs}
            for e in high["edges"].values():
                a,b=e["from"],e["to"]
                if a not in hs or b not in hs:
                    raise ValueError("decision edge endpoint not in decision graph")
                adj[b if reverse else a].append(a if reverse else b)
            seen={next(iter(hs))}; todo=list(seen)
            while todo:
                for q in adj[todo.pop()]:
                    if q not in seen:
                        seen.add(q);todo.append(q)
            if seen!=hs:
                raise ValueError("decision graph is not strongly connected")

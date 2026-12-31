"""Offline Matterport3D ground-truth maps for static-map training and isolated reference splits.

The autonomous mapping/evaluation entry points must never consume these maps.
Official format: https://github.com/niessner/Matterport/blob/master/data_organization.md
Navigation API: https://aihabitat.org/docs/habitat-sim/habitat_sim.nav.PathFinder.html
"""
import argparse
import os
import subprocess
from scipy.spatial import ConvexHull, cKDTree
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from math import dist
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from ..io import write_json
from ..pipeline.cli import annotation
from ..mapping.geometry import Floor, geometry, LAYER_HEIGHT_M
from .official_surface import audit_islands, bridge_components, link_gaps, resolve_fragments, separate_cells
from ..mapping.reference_audit import open_pathfinder
from ..mapping.object_vocabulary import known_object_category, normalize_label, object_category, OFFICIAL_OBJECTS
from ..mapping.landmark_tiers import is_core_review_category
from ..mapping.semantic import refresh_dimensions, LANDMARK_HIERARCHY_PROTOCOL, CORE_LANDMARK_POLICY
from .map import rebuild_route_graph, summarize
from .portal_review import crossing_candidates, _binding
from .annotation import approach_fact, bind_automatic_relations
from ..pipeline.surface_voxels import GRAPH_FIELD, GRAPH_VOXEL_M, encode_surface
from .approach_refine import NEAR_M, POINT_PREFERRED_M, align_primary
from .official_walls import WallIndex, instance_surfaces
from .compact_map import APPROACH_DIRECTION_DEG, compact_navigation_map
from .large_physical_approaches import matching_surface_parts, physical_landings, safe_landing
from .navigation_protocol import NAVIGATION_POLICIES, NAVIGATION_PROTOCOL, OFFICIAL_PROTOCOL as PROTOCOL
from .online_semantic_transfer import _attribute
from .verified_instance_labeling import _category as physical_category

SEMANTIC_POLICY = "mp3d_measured_surface_landings_v7"
ROOMS = dict(zip("abcdefghijklmnoprstuvwxyz", (
    "bathroom", "bedroom", "closet", "dining room", "entryway", "family room",
    "garage", "hallway", "library", "laundry room", "kitchen", "living room",
    "meeting room", "lounge", "office", "porch", "recreation room", "stairs",
    "toilet", "utility room", "theater room", "gym", "outdoor area", "balcony",
    "room")))
ROOMS.update(B="bar", C="classroom", D="dining booth", S="spa", Z="area")
ROOMS["-"] = "area"


def habitat_xyz(p):
    """Official MP3D Z-up world -> Habitat Y-up, minus Z forward."""
    x, y, z = map(float, p)
    return np.array([x, z, -y])


def bounds(lo, hi):
    p, q = habitat_xyz(lo), habitat_xyz(hi)
    return np.minimum(p, q), np.maximum(p, q)


def read_house(path):
    """Read the documented ASCII records; distinguish portals from panoramas."""
    rooms, objects, categories, portals, surfaces, vertices, levels = {}, {}, {}, {}, {}, defaultdict(list), {}
    house = None
    invalid_objects = {}
    with Path(path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            t = line.split()
            if not t:
                continue
            try:
                k = t[0]
                if k == "H":
                    house = t[1]
                elif k == "L":
                    levels[int(t[1])] = {"label": t[3], "position": habitat_xyz(t[4:7]).tolist(),
                                         "bounds_xyz": [x.tolist() for x in bounds(t[7:10], t[10:13])]}
                elif k == "R":
                    lo, hi = bounds(t[9:12], t[12:15])
                    rooms[int(t[1])] = dict(level=int(t[2]), label=t[5],
                        position=habitat_xyz(t[6:9]), lo=lo, hi=hi, height=float(t[15]), polygons=[])
                elif k == "C":
                    categories[int(t[1])] = (t[3].replace("#", " ").replace("_", " "),
                                              t[5].replace("#", " ").replace("_", " "))
                elif k == "O":
                    center = habitat_xyz(t[4:7])
                    a, b = habitat_xyz(t[7:10]), habitat_xyz(t[10:13])
                    radii = np.asarray(t[13:16], dtype=float)
                    if not np.isfinite(np.r_[center, a, b, radii]).all() or np.any(radii < 0):
                        invalid_objects[int(t[1])] = "nonfinite or negative OBB"
                        continue
                    if np.linalg.norm(a) < 1e-8 or np.linalg.norm(np.cross(a, b)) < 1e-8:
                        invalid_objects[int(t[1])] = "degenerate object OBB axes"
                        continue
                    a /= np.linalg.norm(a)
                    b -= a * np.dot(a, b)
                    b /= np.linalg.norm(b)
                    axes = np.stack([a, b, np.cross(a, b)])
                    corners = center + (np.asarray(list(product((-1, 1), repeat=3))) * radii) @ axes
                    objects[int(t[1])] = dict(region=int(t[2]), category=int(t[3]), center=center,
                        axes=axes, radii=radii, lo=corners.min(axis=0), hi=corners.max(axis=0))
                elif k == "S":
                    surfaces[int(t[1])] = (int(t[2]), habitat_xyz(t[8:11]))
                elif k == "V":
                    vertices[int(t[2])].append(habitat_xyz(t[4:7]))
                elif k == "P" and len(t) == 15:
                    # The portal record has 15 tokens; panorama records have 13.
                    lo, hi = bounds(t[5:8], t[8:11])
                    portals[int(t[1])] = dict(regions=(int(t[2]), int(t[3])), label=t[4], lo=lo, hi=hi)
            except (ValueError, IndexError) as exc:
                raise ValueError(f"{path}:{line_no}: malformed {t[0]} record: {exc}") from exc
    if not house or not rooms or not objects or not categories:
        raise ValueError(f"incomplete MP3D house annotations: {path}")
    # Habitat's MP3D archive can use "H - -" for an unnamed house.
    # Only infer its identity from a matching <scan>/<scan>.house pair.
    if house == "-" and Path(path).parent.name == Path(path).stem:
        house = Path(path).stem
    for sid, (rid, normal) in surfaces.items():
        pts = np.asarray(vertices[sid])
        if rid in rooms and len(pts) >= 3 and abs(normal[1]) >= .5:
            # Use the annotated horizontal polygon and its actual elevation.
            rooms[rid]["polygons"].append((float(np.median(pts[:, 1])), pts[:, [0, 2]]))
    return dict(name=house, rooms=rooms, objects=objects, categories=categories,
                wall_mesh=Path(path).with_name(Path(path).stem + "_semantic.ply"),
                portals=portals, levels=levels, invalid_objects=invalid_objects)


def inside_polygon(point, polygon):
    """Even-odd test, including boundary points."""
    x, z = point
    inside = False
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        delta = b - a
        if abs(delta[0] * (z-a[1]) - delta[1] * (x-a[0])) < 1e-8 and np.dot(point-a, point-b) <= 1e-8:
            return True
        if (a[1] > z) != (b[1] > z) and x < (b[0]-a[0]) * (z-a[1]) / (b[1]-a[1]) + a[0]:
            inside = not inside
    return inside


def room_at(p, rooms):
    """Prefer floor polygon ownership; fall back only inside annotated bounds."""
    candidates = []
    for rid, room in rooms.items():
        lo, hi = room["lo"], room["hi"]
        if room["label"] == "Z" or np.any(p[[0, 2]] < lo[[0, 2]]-.05) or np.any(p[[0, 2]] > hi[[0, 2]]+.05):
            continue
        if not lo[1]-.25 <= p[1] <= hi[1]+.15:
            continue
        near_polygons = [(y, poly) for y, poly in room["polygons"] if abs(y-p[1]) <= .45]
        polygon_gap = min((abs(y-p[1]) for y, poly in near_polygons
                           if inside_polygon(p[[0, 2]], poly)), default=float("inf"))
        if near_polygons and not np.isfinite(polygon_gap):
            continue
        floor_gap = abs(p[1]-lo[1])
        candidates.append((not np.isfinite(polygon_gap), floor_gap if not np.isfinite(polygon_gap)
                           else polygon_gap, float(np.prod(np.maximum(hi[[0, 2]]-lo[[0, 2]], .01))), rid))
    return min(candidates)[-1] if candidates else None


def raster_navmesh(pf, island, cell):
    """Rasterize Detour triangles in XZ, keeping actual triangle Y per height layer."""
    vertices = np.asarray(pf.build_navmesh_vertices(island), dtype=float).reshape(-1, 3)
    indices = np.asarray(pf.build_navmesh_vertex_indices(island), dtype=int).reshape(-1, 3)
    samples = {}
    for triangle in vertices[indices]:
        a, b, c = triangle
        u, v = b-a, c-a
        det = u[0]*v[2]-u[2]*v[0]
        if abs(det) < 1e-10:
            continue
        lo = np.ceil(triangle[:, [0, 2]].min(0)/cell-.5-1e-7).astype(int)
        hi = np.floor(triangle[:, [0, 2]].max(0)/cell-.5+1e-7).astype(int)
        for ix in range(lo[0], hi[0]+1):
            for iz in range(lo[1], hi[1]+1):
                x, z = (np.asarray([ix, iz])+.5)*cell
                dx, dz = x-a[0], z-a[2]
                s, t = (dx*v[2]-dz*v[0])/det, (u[0]*dz-u[2]*dx)/det
                if min(s, t, 1-s-t) < -1e-7:
                    continue
                y = float(a[1]+s*u[1]+t*v[1])
                layer = int(np.floor(y/LAYER_HEIGHT_M+.5))
                key = (layer, ix, iz)
                p = np.array([x, y, z])
                if key in samples and abs(samples[key][1]-y) > .12:
                    raise ValueError("two distinct surfaces collide in one height cell")
                samples[key] = p
    if not samples:
        raise ValueError("no navigable triangle cell centers")
    # Detour snap validates the raster and records actual navigable surface height.
    accepted = {}
    for key, p in samples.items():
        q = np.asarray(pf.snap_point(p.astype(np.float32), island), dtype=float)
        if np.isfinite(q).all() and np.linalg.norm((q-p)[[0, 2]]) <= .015 and abs(q[1]-p[1]) <= .10:
            accepted[key] = q
    return accepted


def _step_to(pf, start, end):
    """Return the actual landing only within the surface graph's step tolerances."""
    reached = np.asarray(pf.try_step_no_sliding(start.astype(np.float32), end.astype(np.float32)))
    if (np.isfinite(reached).all() and np.linalg.norm((reached-end)[[0, 2]]) <= .012
            and abs(reached[1]-end[1]) <= .035):
        return reached
    return None


def verified_cell_links(pf, points):
    """Both directions must reach the actual adjacent cell without sliding."""
    links = defaultdict(set)
    for a, p in points.items():
        layer, x, z = a
        for d in (-1, 0, 1):
            for dx, dz in ((0, 0), (1, 0), (0, 1), (1, 1), (1, -1)):
                b = (layer+d, x+dx, z+dz)
                if b == a or b not in points or (dx == dz == 0):
                    continue
                q = points[b]
                if abs(q[1]-p[1]) > .22:
                    continue
                if _step_to(pf, p, q) is not None and _step_to(pf, q, p) is not None:
                    links[a].add(b)
                    links[b].add(a)
    return links


def connected_parts(points, links):
    remaining = set(points)
    parts = []
    while remaining:
        a = min(remaining)
        remaining.remove(a)
        part, todo = {a}, [a]
        while todo:
            for b in links[todo.pop()]:
                if b in remaining:
                    remaining.remove(b)
                    part.add(b)
                    todo.append(b)
        parts.append(part)
    return sorted(parts, key=lambda p: (-len(p), min(p)))


def make_floors(points, links, active, cell, offset=0):
    """Reuse native Floor with explicit links, actual heights and cross-layer pairs."""
    bands = sorted({k[0] for k in active})
    ids = {band: i + offset for i, band in enumerate(bands)}
    floors = []
    for band in bands:
        keys = sorted(k for k in active if k[0] == band)
        xz = np.asarray([k[1:] for k in keys], dtype=int)
        origin = xz.min(0)-1
        shape = tuple(xz.max(0)-origin+2)
        nav = np.zeros(shape, dtype=bool)
        heights = np.zeros(shape, dtype=float)
        offsets = np.zeros((*shape, 2))
        local = set()
        cross = set()
        # Floor stores verified links directly in JSON. Keep native integer indices.
        indices = {k: tuple(c) for k, c in zip(keys, (xz - origin).tolist())}
        for k in keys:
            a = indices[k]
            nav[a] = True
            heights[a] = points[k][1]
            offsets[a] = points[k][[0, 2]]-(np.asarray(k[1:])+.5)*cell
            for q in links[k] & active:
                if q[0] == band:
                    local.add(tuple(sorted((a, indices[q]))))
                else:
                    cross.add((k[1:], ids[q[0]], q[1:]))
        # NavMesh already contains the configured agent-radius erosion. Do not erode twice.
        clearance = np.maximum(0., distance_transform_edt(nav)*cell-cell*.5)
        f = Floor(ids[band], float(np.median(heights[nav])), cell, origin, nav.copy(),
                  np.zeros(shape, dtype=bool), clearance, nav, heights=heights, links=local, offsets=offsets)
        f.cross_links = cross
        floors.append(f)
    return floors


def build_regions(floors, nodes, house, extra):
    """One native region per official room and geometric height layer."""
    regions, owners = {}, {}
    for f in floors:
        detached = separate_cells(f, nodes, extra)
        for cell in np.argwhere(f.nav):
            c = tuple(map(int, cell))
            room_id = room_at(np.asarray(f.xyz(c)), house["rooms"])
            rid = f"mp3d_r{room_id}_f{f.id}" if room_id is not None else f"unlabelled_f{f.id}"
            if c in detached:
                rid += f"_component{detached[c]}"
            room = house["rooms"].get(room_id)
            label = ROOMS.get(room["label"], "area") if room else "area"
            row = regions.setdefault(rid, dict(category=label, label=label, features=[], floor=f.id,
                official_room_id=room_id, official_level_id=room["level"] if room else None,
                nodes=[], anchors=[], cells=[], entities=[], portals=[], parent_region=None,
                status="confirmed" if room else "geometry_only", source=PROTOCOL, evidence_refs=[]))
            row["cells"].append(list(c))
            owners[(f.id, c)] = rid
        for rid, row in regions.items():
            if row["floor"] == f.id:
                row["area_m2"] = round(len(row["cells"])*f.cell**2, 4)
                xy = np.asarray(row["cells"])
                # Raster cell edges, not navigation-node density or building dimensions.
                lo = (xy.min(0)+f.origin)*f.cell
                hi = (xy.max(0)+f.origin+1)*f.cell
                row["observed_bounds_xz"] = [lo.tolist(), hi.tolist()]
                row["raster_centroid"] = [float(v) for v in
                    ((xy.mean(0)+f.origin+.5)*f.cell)]
    for n, node in nodes.items():
        rid = owners[(node["floor"], tuple(node["cell"]))]
        node.update(regions=[rid], entities=[], roles=["transit"], evidence_refs=[])
        regions[rid]["nodes"].append(n)
    for row in regions.values():
        row["anchors"] = sorted(row["nodes"], key=lambda n: (-nodes[n]["clearance_m"], n))[:1]
    return regions


def projected_obb(obj):
    """Convex footprint of all eight transformed corners, including tilted boxes."""
    corners = obj["center"] + (np.asarray(list(product((-1, 1), repeat=3))) * obj["radii"]) @ obj["axes"]
    plane = corners[:, [0, 2]]
    if np.linalg.matrix_rank(plane-plane[0]) < 2:
        # Zero-thickness annotations can project to a segment or a single point.
        axis = int(np.argmax(np.ptp(plane, axis=0)))
        return plane[[plane[:,axis].argmin(),plane[:,axis].argmax()]], None
    hull = ConvexHull(plane)
    return plane[hull.vertices], hull.equations


def object_floor(obj, room, positions=()):
    """Use the room's ground for hanging objects unless the assignment is impossible."""
    if (not room or room.get("label") == "s" or
            ("hi" in room and (obj["lo"][1] > room["hi"][1] or obj["hi"][1] < room["lo"][1]-.45))):
        # A stairwell may have a single base polygon, or own an object several
        # storeys above it. Estimate the local ground from nearby tread heights.
        x, _, z = obj["center"]
        bottom = obj["lo"][1]
        supports = [((px-x)**2 + (pz-z)**2, -py) for px, py, pz in positions
                    if -.45 <= bottom-py <= POINT_PREFERRED_M]
        return float(-min(supports)[1]) if supports else None
    heights = room["polygons"]
    if not heights:
        return float(room["lo"][1])
    if len(heights) == 1:
        return heights[0][0]
    under = [y for y, poly in heights if inside_polygon(obj["center"][::2], poly)]
    choices = under or [y for y, _ in heights]
    below = [y for y in choices if y <= obj["center"][1] + .1]
    return max(below) if below else min(choices)


def object_targets(obj, candidates, nodes, floors, *, floor_y, walls, stats=None, blocked=None):
    """Find the nearest safe seed for room ownership and point-only fallback."""
    if blocked is None:
        blocked = {f.id: f.blocked for f in floors}
    stats = stats if stats is not None else {}
    stats.update(candidates=len(candidates), floor_y=floor_y, same_floor=0,
                 safe=0, local=0, wall_rejections=[], landings=[])
    if floor_y is None:
        return []
    safe = []
    for n in dict.fromkeys(candidates):
        row = nodes[n]
        floor = floors[row["floor"]]
        if abs(row["position"][1] - floor_y) > .45:
            continue
        stats["same_floor"] += 1
        if safe_landing(row, floor, blocked[floor.id]):
            safe.append(n)
    stats["safe"] = len(safe)
    if not safe:
        return []
    # Minimize horizontal distance to the actual oriented footprint, then
    # centre distance for ties. A tabletop need not be a walkable surface.
    vertices, planes = projected_obb(obj)
    segments = np.roll(vertices, -1, axis=0) - vertices
    squared = np.maximum((segments ** 2).sum(1), 1e-20)
    xz = np.asarray([nodes[n]["position"][::2] for n in safe])
    delta = xz[:, None, :] - vertices
    fraction = np.clip((delta * segments).sum(2) / squared, 0, 1)
    contacts = vertices + fraction[..., None] * segments
    best = ((xz[:, None, :] - contacts) ** 2).sum(2).argmin(1)
    closest = contacts[np.arange(len(safe)), best]
    if planes is not None:
        inside = (xz @ planes[:, :2].T + planes[:, 2] <= 1e-8).all(1)
        closest[inside] = xz[inside]
    gaps = np.linalg.norm(closest - xz, axis=1)
    center = np.linalg.norm(xz - obj["center"][::2], axis=1)
    stats["local"] = int((gaps <= POINT_PREFERRED_M).sum())
    for i in sorted(range(len(safe)), key=lambda i: (gaps[i], center[i], safe[i])):
        n = safe[i]
        if walls.crosses(nodes[n]["position"], closest[i]):
            stats["wall_rejections"].append(n)
            continue
        landing = dict(node=n, gap_m=float(gaps[i]), contact_xz=closest[i].tolist(),
                       method="nearest_footprint")
        stats.update(landing)
        stats["seed"] = n
        stats["landings"].append(landing)
        return [approach_fact(
            nodes, obj["center"], n, status="official_footprint_landing",
            approach_quality="near" if gaps[i] <= NEAR_M else "nearest",
            approach_role="primary", approach_range_m=round(float(gaps[i]), 3))]
    return []


def exposed_surface_seed(obj, xyz, stage, nodes, regions, floors, walls):
    """Try the room-facing side of a wall fixture when its box is occluded.

    Only use actual mesh vertices. A window's OBB may share the wall plane,
    while the sill and frame protrude on the room side.
    """
    xz = xyz[:, ::2].astype(float)
    tree = cKDTree(xz)
    center = np.asarray(obj["position"])[::2]
    names = [n for n, row in nodes.items() if abs(row["position"][1] - stage["floor_y"]) <= .45]
    if not names:
        return
    points = np.asarray([nodes[n]["position"][::2] for n in names])
    gaps, nearest = tree.query(points)
    best = None
    for i in np.argsort(gaps, kind="stable"):
        if gaps[i] > POINT_PREFERRED_M or (best and gaps[i] > best[0]):
            break
        n = names[i]
        row = nodes[n]
        floor = floors[row["floor"]]
        if not safe_landing(row, floor, floor.blocked):
            continue
        # Test the closest observed point and the frontmost point along
        # the approach. Do not truncate the segment in front of the wall.
        front = int(np.argmax(xz @ (points[i] - center)))
        for k in dict.fromkeys((nearest[i], front)):
            contact = xz[k]
            gap = dist(points[i], contact)
            if (gap <= POINT_PREFERRED_M and (not best or gap < best[0])
                    and not walls.crosses(row["position"], contact)):
                best = (gap, n, contact.tolist())
    if best is None:
        return
    gap, n, contact = best
    old, rid = obj["region"], nodes[n]["regions"][0]
    if old != rid:
        if old is not None:
            regions[old]["entities"].remove(stage["instance"])
        regions[rid]["entities"].append(stage["instance"])
    proof = dict(node=n, gap_m=gap, contact_xz=contact, method="exposed_mesh_vertex")
    stage.update(proof, seed=n, landings=[proof], landing_room=regions[rid]["official_room_id"])
    if n in stage["wall_rejections"]:
        stage["wall_rejections"].remove(n)
    obj.update(region=rid, anchor=n, targets=[approach_fact(
        nodes, obj["position"], n, status="official_mesh_landing", approach_role="primary",
        approach_quality="near" if gap <= NEAR_M else "nearest", approach_range_m=round(gap, 3))])


def bind_measured_surfaces(house, entities, stages, nodes, regions, floors, walls):
    """Use the mapping agent's surface checks on real MP3D instance geometry.

    The official NavMesh has no view observations. The seed chooses a leaf
    region and is the sole fallback when no surface approach can be proven.
    """
    path = house["wall_mesh"]
    active = {obj["official_object_id"]: eid for eid, obj in entities.items()
              if obj["anchor"] or stages[eid]["safe"]}
    if not active or not path.is_file():
        return
    measured = {}
    for label, xyz in instance_surfaces(path, active):
        eid = active[label]
        obj = entities[eid]
        stages[eid]["surface_vertices"] = len(xyz)
        if not obj["anchor"] or stages[eid].get("gap_m", 0) > POINT_PREFERRED_M:
            exposed_surface_seed(obj, xyz, stages[eid], nodes, regions, floors, walls)
            if not obj["anchor"]:
                continue
        # Adapt the scan to the existing surface-voxel reader. These records
        # stay local and supply no camera, visibility or view-count evidence.
        surface = encode_surface(xyz, GRAPH_VOXEL_M)
        measured[eid] = dict(position=obj["position"], region=obj["region"],
                             category=obj["category"], status=obj["status"], targets=[],
                             detections=[dict(values={GRAPH_FIELD: surface})])
    parts = matching_surface_parts(measured)
    # Every candidate here is an original node. As in the agent's reachability
    # flood, an existing node in its own verified region cell is itself a seed.
    reachable = defaultdict(set)
    for row in nodes.values():
        reachable[row["floor"]].add(tuple(row["cell"]))
    for eid, scan in measured.items():
        obj, stage = entities[eid], stages[eid]
        rid = obj["region"]
        floor = floors[regions[rid]["floor"]]
        bounds = np.asarray(obj["bounds_xyz"])[:, ::2]
        candidates = {}
        for name in regions[rid]["nodes"]:
            row = nodes[name]
            x, y, z = row["position"]
            if (abs(y - stage["floor_y"]) <= .45 and name not in stage["wall_rejections"]
                    and bounds[0, 0] - NEAR_M - GRAPH_VOXEL_M <= x <= bounds[1, 0] + NEAR_M + GRAPH_VOXEL_M
                    and bounds[0, 1] - NEAR_M - GRAPH_VOXEL_M <= z <= bounds[1, 1] + NEAR_M + GRAPH_VOXEL_M):
                candidates[name] = row
        valid, proofs = [], []
        for t in physical_landings(scan, candidates, floor, rid, reachable[floor.id],
                                   near_m=NEAR_M, parts=parts.get(eid), walls=walls):
            n = t["node"]
            p, contact = nodes[n]["position"], t["measured_surface_xyz"]
            valid.append(t)
            proofs.append(dict(node=n, gap_m=dist(p[::2], contact[::2]), contact_xz=contact[::2],
                               method=t["physical_proximity_method"],
                               surface_component=t.get("surface_component")))
        stage["surface_candidates"] = len(valid)
        if valid:
            obj["targets"] = valid
            align_primary(obj, nodes)
            stage["landings"] = proofs


def background_surface(raw, coarse):
    """Return the structural surface kind, keeping distinct fixtures and floor coverings."""
    name, group = normalize_label(raw), normalize_label(coarse)
    # Check nouns, not substrings. MP3D also files rugs and mats under floor.
    head = name.replace("\\", "/").split("/", 1)[0].strip()
    # In "wall behind door" the door locates the annotated wall.
    noun = head.partition(" behind ")[0].rsplit(" ", 1)[-1]
    if noun in {"rug", "carpet", "mat", "matt", "doormat", "runner", "lamp", "light",
                "fan", "clock", "painting", "art", "window", "door", "mirror"}:
        return None
    if group in {"wall", "ceiling"}:
        return group
    if group == "floor":
        return "floor"
    if group in {"misc", "shower", "objects", ""}:
        if noun in {"wall", "walls", "ceiling", "floor", "roof"}:
            return {"walls": "wall", "roof": "ceiling"}.get(noun, noun)
        if head in {"wall detail", "wall top", "wall indent", "ceiling molding",
                    "ceiling under staircase", "ceiling lower", "ceiling dome", "floor trim"}:
            return head.split()[0]
    return None


def landmark_facts(raw, coarse):
    """Apply final-map noun rules, independently of the detector prompt list."""
    name, group = normalize_label(raw), normalize_label(coarse)
    if background_surface(raw, coarse):
        return None
    if group in {"void", "unlabeled", "window", "door",
                 "column", "beam", "railing"} or name in {"remove", "delete", "void", "unknown"}:
        return None
    if group == "stairs" and name != "ladder":
        return None
    # MP3D category 12 is a physical light, not an appearance adjective.
    if name in {"light", "lights"} and group == "lighting":
        return "light fixture", [name], {}
    category = physical_category(name)
    if not category:
        return None
    # A detector prompt can cover several fixtures. Preserve the annotated
    # fixture when the prompt would change its function.
    if name in {"toilet paper dispenser", "toilet paper holder", "shower curtain rod"}:
        category = name
    # Keep known fine classes such as rug and TV stand. For novel nouns require
    # a matching MP3D object family, never infer an object just from "misc".
    if not known_object_category(name) and category not in OFFICIAL_OBJECTS:
        if group not in {"chair", "table", "cabinet", "sofa", "bed", "cushion",
                         "stool", "sink", "towel", "mirror", "counter", "plant",
                         "bathtub", "fireplace", "curtain", "shower"}:
            return None
        if not (name == group or name.endswith(" " + group)):
            return None
    attrs = {}
    words = name.split()
    while len(words) > 1 and known_object_category(" ".join(words[1:])) == category:
        fact = _attribute(words.pop(0))
        if fact and fact[0] in {"color", "material", "shape"}:
            attrs.setdefault(*fact)
    return category, [name] if name != category else [], attrs


def named_annotation(raw, coarse):
    name = normalize_label(raw)
    if name in {"", "-", "unknown", "remove", "delete", "void", "unlabeled",
                "object", "objects", "misc"} or normalize_label(coarse) == "void":
        return None
    return name


def build_entities(house, regions, nodes, floors):
    walls = WallIndex.from_house(house)
    entities, excluded, stages = {}, Counter(), {}
    blocked = {f.id: f.blocked for f in floors}
    by_room = defaultdict(list)
    for rid, row in regions.items():
        by_room[row["official_room_id"]].append(rid)
    names = list(nodes)
    index = cKDTree(np.asarray([nodes[n]["position"][::2] for n in names]).reshape(-1, 2))
    for i, obj in sorted(house["objects"].items()):
        raw, coarse = house["categories"].get(obj["category"], ("", ""))
        name = named_annotation(raw, coarse)
        if not name or background_surface(raw, coarse):
            excluded[raw or "<unlabelled>"] += 1
            continue
        # A door or a window is a spatial landmark. This association never
        # proves a passage, which still requires a measured crossing.
        category, aliases, attributes = landmark_facts(raw, coarse) or (name, [], {})
        room = house["rooms"].get(obj["region"])
        room_ids = by_room.get(obj["region"], [])
        # An annotation's room is not a barrier. The bounding circle contains
        # the full projected box expanded by the preferred search distance.
        extent = (obj["hi"] - obj["lo"])[::2] * .5
        radius = np.linalg.norm(extent) + POINT_PREFERRED_M
        candidates = [names[j] for j in index.query_ball_point(obj["center"][::2], radius + 1e-6)]
        eid = f"s{i:05d}"
        stages[eid] = dict(instance=eid, annotated_room=obj["region"],
                           same_room=sum(nodes[n]["regions"][0] in room_ids for n in candidates))
        floor_y = object_floor(obj, room, (nodes[n]["position"] for n in candidates))
        targets = object_targets(obj, candidates, nodes, floors, floor_y=floor_y,
                                 walls=walls, stats=stages[eid], blocked=blocked)
        if ((not targets or stages[eid].get("gap_m", 0) > POINT_PREFERRED_M)
                and floor_y is not None and len(candidates) < len(names)):
            # The first search is an accelerator. Never lower wall or floor
            # requirements when expanding it, even for the very last point.
            stages[eid]["expanded"] = True
            stages[eid]["same_room"] = sum(nodes[n]["regions"][0] in room_ids for n in names)
            targets = object_targets(obj, names, nodes, floors, floor_y=floor_y,
                                     walls=walls, stats=stages[eid], blocked=blocked)
        anchor = next((t["node"] for t in targets if t["approach_role"] == "primary"), None)
        rid = nodes[anchor]["regions"][0] if anchor else min(room_ids,
            key=lambda rid: min((abs(nodes[n]["position"][1]-obj["lo"][1])
                                  for n in regions[rid]["nodes"]), default=float("inf")), default=None)
        if anchor:
            stages[eid]["landing_room"] = regions[rid]["official_room_id"]
        row = dict(name=category, category=category, aliases=aliases, region=rid, position=obj["center"].tolist(),
            anchor=anchor, views=[], targets=targets, evidence_refs=[], threshold=None, connections=[],
            source=PROTOCOL, status="confirmed", confidence=None, attributes=attributes,
            official_object_id=i, official_room_id=obj["region"], official_raw_category=raw,
            official_mpcat40=coarse, bounds_xyz=[obj["lo"].tolist(), obj["hi"].tolist()],
            extent={"bounds_xyz":[obj["lo"].tolist(), obj["hi"].tolist()],
                    "size_xyz_m":(obj["hi"]-obj["lo"]).tolist(), "source":"official_obb"},
            official_obb={"axes":obj["axes"].tolist(), "radii":obj["radii"].tolist()},
            navigation_role="global_landmark" if is_core_review_category(category) and targets else "local_object")
        entities[eid] = row
        if rid is not None:
            regions[rid]["entities"].append(eid)
    bind_measured_surfaces(house, entities, stages, nodes, regions, floors, walls)
    for eid, row in entities.items():
        for t in row["targets"]:
            nodes[t["node"]]["entities"].append(eid)
    return entities, dict(excluded), stages


def refresh_features(regions, entities):
    for region in regions.values():
        counts = Counter(entities[e]["category"] for e in region["entities"])
        region["features"] = sorted(counts, key=lambda c: (not is_core_review_category(c), -counts[c], c))[:3]


def context_landmarks(house, regions, nodes, physical, exported, pruning, *, surfaces=None):
    """Keep localized annotations independently of safe landing selection.

    The official instance ID is the identity. A target winning node/name
    competition does not invalidate a different annotated object. Neither
    a door nor a staircase here establishes a physical passage.
    """
    by_room = defaultdict(list)
    for rid, region in regions.items():
        if region["official_room_id"] is not None:
            by_room[region["official_room_id"]].extend((n, rid) for n in region["nodes"])
    result = {}
    for number, obj in sorted(house["objects"].items()):
        eid = f"s{number:05d}"
        if eid in exported or eid in pruning["reflections"]:
            continue
        raw, coarse = house["categories"].get(obj["category"], ("", ""))
        name = named_annotation(raw, coarse)
        if not name:
            continue
        kind = background_surface(raw, coarse)
        if kind:
            if surfaces is not None:
                surfaces[eid] = kind
            continue
        known = physical.get(eid)
        category, aliases, attributes = ((known["category"], known["aliases"], known["attributes"])
                                         if known else (name, [], {}))
        if raw != category and raw not in aliases:
            aliases = [*aliases, raw]
        # Only the actual annotated room can own this record. Different layers
        # of a room may belong to disjoint islands, so use full 3D proximity.
        owner = min(((dist(nodes[n]["position"], obj["center"]), rid)
                     for n, rid in by_room[obj["region"]]), default=(None, None))[1]
        lo, hi = obj["lo"], obj["hi"]
        result[eid] = dict(name=category, category=category, aliases=aliases,
            position=obj["center"].tolist(), region=owner, attributes=attributes,
            landmark_extent=dict(bounds_xyz=[lo.tolist(), hi.tolist()], size_xyz_m=(hi-lo).tolist()))
    return result


def door_intersection(obj, path, boundary):
    """A measured path must cross the plane of a door-sized, upright annotation."""
    axes, radii = obj["axes"], obj["radii"]
    vertical = int(np.abs(axes[:, 1]).argmax())
    if abs(axes[vertical, 1]) < .9 or radii[vertical] < .70:
        return None
    normal, along = sorted((i for i in range(3) if i != vertical), key=lambda i: radii[i])
    if radii[along] < .22 or radii[normal] >= radii[along]:
        return None
    center = obj["center"]
    axis = axes[normal, ::2]
    if dist(center[::2], boundary[::2]) > radii[along] + .5:
        return None
    points = np.asarray(path)
    signed = (points[:, ::2] - center[::2]) @ axis
    if signed[0] * signed[-1] >= 0:
        return None
    for i, (a, b) in enumerate(zip(signed, signed[1:])):
        if a * b > 0 or abs(a - b) < 1e-6:
            continue
        point = points[i] + (points[i+1] - points[i]) * (a / (a-b))
        offset = abs(float((point[::2] - center[::2]) @ axes[along, ::2]))
        if (offset <= radii[along] + .05 and obj["lo"][1] <= point[1] + .30
                and obj["hi"][1] >= point[1] + 1.35 and dist(point, boundary) <= .40):
            return point.tolist()
    return None


def annotated_doorways(data, house, crossings):
    """Attach door evidence to existing region crossings without creating edges."""
    sem, geo = data["semantic"], data["geometry"]
    options = []
    for key, crossing in crossings.items():
        rooms = {sem["regions"][rid]["official_room_id"] for rid in crossing["candidates"]}
        for i, obj in house["objects"].items():
            raw, group = house["categories"].get(obj["category"], ("", ""))
            if group != "door" or obj["region"] not in rooms:
                continue
            if normalize_label(raw) not in {"door", "doors", "door frame", "doorframe", "doorway",
                                            "double door", "sliding door", "glass door", "archway"}:
                continue
            hits = {}
            for edge, boundary in crossing["edges"].items():
                point = door_intersection(obj, geo["edges"][edge]["path"], boundary)
                if point is not None:
                    hits[edge] = point
            for edge, point in hits.items():
                error = dist(point[::2], obj["center"][::2])
                options.append((error, i, edge, key, hits, raw))
    used = set()
    for _, i, edge, key, hits, raw in sorted(options, key=lambda row: row[:4]):
        c = crossings[key]
        point = hits[edge]
        if i in used or any(p["floor"] == c["floor"] and dist(point, p["position"]) <= .60
                            for p in sem["portals"].values()):
            continue
        binding = _binding(point, edge, hits, geo)
        if not binding:
            continue
        arc = geo["edges"][edge]
        if f'{arc["to"]}>{arc["from"]}' not in binding["geometry_edges"]:
            continue
        ident = f"mp3d_doorway_{i}"
        used.add(i)
        sem["portals"][ident] = dict(kind="doorway", description=raw, floor=c["floor"],
            position=point, threshold_position=point, connections=c["candidates"], scope="between_regions",
            binding_status="verified_crossing", material="unknown", motion="unknown", **binding)
        for rid in c["candidates"]:
            sem["regions"][rid]["portals"].append(ident)
    return used


def add_portals(data, house):
    """Bind official portal annotations only to real region-crossing graph edges."""
    sem, geo = data["semantic"], data["geometry"]
    crossings = crossing_candidates(data, include_interior=False)
    unmatched = []
    for pid, p in sorted(house["portals"].items()):
        pair = set(p["regions"])
        candidates = []
        for c in crossings.values():
            actual = {sem["regions"][rid]["official_room_id"] for rid in c["candidates"]}
            if actual != pair:
                continue
            for eid, point in c["edges"].items():
                q = np.asarray(point)
                delta = np.maximum(np.maximum(p["lo"]-q, q-p["hi"]), 0)
                gap = float(np.linalg.norm(delta))
                if gap <= .65:
                    candidates.append((gap, eid, point, c))
        if not candidates:
            unmatched.append(pid)
            continue
        _, eid, point, c = min(candidates, key=lambda q:(q[0], q[1]))
        binding = _binding(point, eid, c["edges"], geo)
        if not binding:
            unmatched.append(pid)
            continue
        ident = f"mp3d_portal_{pid}"
        row = dict(kind="portal", floor=c["floor"], position=point, threshold_position=point,
            connections=c["candidates"], description="entrance", evidence_refs=[], scope="between_regions",
            source=PROTOCOL, official_portal_id=pid, binding_status="verified_crossing",
            position_source="official_portal_and_navmesh", motion="unknown", material="unknown", **binding)
        sem["portals"][ident] = row
        for rid in row["connections"]:
            sem["regions"][rid]["portals"].append(ident)
    doors = annotated_doorways(data, house, crossings)
    anchors = {n for portal in sem["portals"].values() for n in portal["anchors"]}
    return sorted(anchors), unmatched, sorted(doors)


def surface_graph(pf, cell):
    floors, island_by_floor, counts = [], [], {}
    for island in sorted(range(pf.num_islands), key=lambda i: (-pf.island_area(i), i)):
        points = raster_navmesh(pf, island, cell)
        links = verified_cell_links(pf, points)
        parts = connected_parts(points, links)
        layers = make_floors(points, links, set(points), cell, len(floors))
        island_by_floor.extend([island] * len(layers))
        floors.extend(layers)
        counts[island] = dict(area_m2=float(pf.island_area(island)), cells=len(points),
                              raster_components=len(parts))
    if not floors:
        raise ValueError("no verified NavMesh cells")
    nodes, edges = geometry(floors)
    gaps = link_gaps(pf, nodes, edges, island_by_floor, cell)
    # Detour can report the same island for a sliver on which neither a
    # neighbour step nor a surface path exists. Keep the observed raster,
    # but never let start attachment select a vertex with no physical motion.
    for name, node in list(nodes.items()):
        if not node["adjacent"]:
            counts[island_by_floor[node["floor"]]].setdefault("isolated", []).append(node["position"])
            del nodes[name]
    gaps += bridge_components(pf, nodes, edges, island_by_floor, cell)
    return floors, nodes, edges, island_by_floor, counts, gaps


def native_geometry(house, pf, cell):
    """Build the walkable surface independently of objects, instructions and goals."""
    floors, nodes, edges, island_by_floor, islands, gaps = surface_graph(pf, cell)
    new_links, extra = resolve_fragments(pf, floors, nodes, edges, island_by_floor, cell)
    gaps += new_links
    for edge in edges.values():
        edge["evidence"] = ("official_navmesh_shortest_path" if "surface_path" in edge
                            else "official_navmesh_bidirectional_step")
    regions = build_regions(floors, nodes, house, extra)
    refresh_dimensions(nodes, edges, {})
    return floors, nodes, edges, island_by_floor, islands, gaps, extra, regions


def convert(house, pf, scene, *, cell=.1, radius=.1, episodes=(), split="train"):
    _check_request(cell, radius, episodes, split)
    native = native_geometry(house, pf, cell)
    return populate_map(house, pf, scene, native, cell, radius, episodes, split)


def _check_request(cell, radius, episodes, split):
    if split not in {"train","val_unseen","test"} or (split != "train" and episodes):
        raise ValueError("invalid official split or held-out endpoints")
    if not .04 <= cell <= .25 or not 0 < radius <= .5:
        raise ValueError("invalid cell or robot radius")


def populate_map(house, pf, scene, native, cell, radius, episodes, split):
    _check_request(cell, radius, episodes, split)
    floors, nodes, edges, island_by_floor, islands, gaps, extra, regions = native
    entities, excluded, stages = build_entities(house, regions, nodes, floors)
    relations = bind_automatic_relations(nodes, edges, entities, regions)
    data = dict(schema_version=7, source=dict(scene=scene, uses_reference_geometry=True,
        official_training_only=split=="train", official_reference_only=split!="train",
        training_map_protocol=PROTOCOL, dataset_split=split,
        training_semantic_policy=SEMANTIC_POLICY,
        object_label_source="official_mp3d", whole_map_review_mode="official_annotations",
        landmark_hierarchy_protocol=LANDMARK_HIERARCHY_PROTOCOL, core_landmark_policy=CORE_LANDMARK_POLICY,
        region_partition_protocol="official_mp3d_room_polygons", mapping_start_xyz=next(iter(nodes.values()))["position"]),
        capture_root=None, floor_maps=[f.dictionary() for f in floors],
        geometry=dict(nodes=nodes, edges=edges, elevation_connectors=[]), decision_graph={},
        semantic=dict(regions=regions, entities=entities, relations=relations, portals={}, region_groups={}),
        frames={}, settings=dict(cell_m=cell, robot_clearance_m=radius, regular_spacing_m=.85,
                                 narrow_spacing_m=.55, geometry_mode="official_navmesh"),
        semantic_observation_audit=dict(semantic_complete=False, visual_visibility_verified=False),
        exploration_audit={}, hazard_observations=[], geometry_repair_audit=[])
    anchors, unmatched, door_ids = add_portals(data, house)
    refresh_dimensions(nodes, edges, entities)
    rebuild_route_graph(data, portal_anchors=anchors)
    audit_islands(data, island_by_floor, extra)
    missing = []
    for row in episodes:
        for field, p in [("start", row["start_position"]), ("goal", row["goals"][0]["position"])]:
            if min(dist(p, node["position"]) for node in nodes.values()) > .94:
                missing.append({"episode_id":str(row["episode_id"]), "endpoint":field})
    audit = dict(protocol=PROTOCOL, split=split, islands=islands, official_islands=pf.num_islands,
        island_by_floor=island_by_floor, detached_components=extra,
        raster_cells=sum(int(f.nav.sum()) for f in floors),
        surface_links=gaps, official_rooms=len(house["rooms"]),
        official_objects=len(house["objects"])+len(house.get("invalid_objects",{})),
        invalid_official_objects=house.get("invalid_objects",{}), excluded_categories=excluded, entities_without_approach=sum(not o["targets"] for o in entities.values()),
        entities_without_region=sum(o["region"] is None for o in entities.values()),
        official_portals=len(house["portals"]), unmatched_portal_ids=unmatched,
        door_objects_at_verified_crossings=door_ids,
        training_episodes=len(episodes), endpoints_without_near_graph_node=missing,
        visual_visibility_verified=False, **summarize(data))
    # The official OBB extent is a geometric approximation, not an observed mask.
    # Normalize it to the same exported field used by captured navigation maps.
    for obj in entities.values():
        extent = obj["extent"]
        lo, hi = extent["bounds_xyz"]
        obj["landmark_extent"] = {"bounds_xyz": [lo, hi], "size_xyz_m": extent["size_xyz_m"],
                                  "footprint_xz": [[lo[0], lo[2]], [hi[0], hi[2]]]}
    audit["official_levels"] = {str(k): v for k, v in house["levels"].items()}
    audit["training_semantic_policy"] = SEMANTIC_POLICY
    audit["retained_outside_detector_vocabulary"] = dict(Counter(
        o["official_raw_category"] for o in entities.values()
        if object_category(o["official_raw_category"]) not in OFFICIAL_OBJECTS))
    audit["entities_with_explicit_attributes"] = sum(bool(o["attributes"]) for o in entities.values())
    audit["navigation_map_protocol"] = NAVIGATION_PROTOCOL
    # Build and audit the complete native graph first; only then drop provenance.
    # In particular, never mark official OBB proximity as RGB-D verified visibility.
    pruning = {}
    compact = compact_navigation_map(data, pruning_audit=pruning)
    final = compact["semantic"]
    surfaces = {}
    context = context_landmarks(house, regions, nodes, entities, final["entities"], pruning,
                                surfaces=surfaces)
    audit["geometry_only_surfaces"] = surfaces
    audit["geometry_only_counts"] = dict(Counter(surfaces.values()))
    compact["context_landmarks"] = context
    audit["context_landmarks"] = len(context)
    audit["context_without_region"] = sum(r["region"] is None for r in context.values())
    audit["context_categories"] = dict(Counter(r["category"] for r in context.values()))
    refresh_features(final["regions"], final["entities"])
    for rid, row in final["regions"].items():
        original = regions[rid]
        lo, hi = original["observed_bounds_xz"]
        cx, cz = original["raster_centroid"]
        cells = np.asarray(original["cells"])
        cy = float(floors[row["floor"]].heights[tuple(cells.T)].mean())
        row["position"] = [cx, cy, cz]
        row["landmark_extent"] = dict(bounds_xyz=[[lo[0], None, lo[1]], [hi[0], None, hi[1]]],
                                      size_xyz_m=[hi[0]-lo[0], None, hi[1]-lo[1]])
        if row["category"] == "area":
            row["category"] = None  # A geometric partition has no annotated room class.
    compact["source"]["region_geometry"] = "navmesh_raster_centroid_and_xz_bounds"
    audit["approach_method"] = "measured_surface_same_layer_no_wall_directional"
    audit["direction_separation_deg"] = APPROACH_DIRECTION_DEG
    audit["near_landing_range_m"] = NEAR_M
    audit["navigation_region_policy"] = compact["source"]["navigation_region_policy"]
    audit["approach_candidates"] = sum(len(o["targets"]) for o in entities.values())
    audit["exported_approaches"] = sum(len(o["targets"]) for o in final["entities"].values())
    audit["navigation_pruning_policy"] = compact["source"]["navigation_pruning_policy"]
    audit["approach_stages"] = stages
    audit["pruning"] = pruning
    for eid, counts in stages.items():
        obj = final["entities"].get(eid)
        counts["exported"] = len(obj["targets"]) if obj else 0
        if counts.get("seed") is not None:
            by_node = {p["node"]: p for p in counts["landings"]}
            counts["before_selection"] = len(by_node)
            counts["landings"] = [by_node[t["node"]] for t in obj["targets"]] if obj else []
            if counts["exported"] != pruning["direction_wins"].get(eid, 0):
                raise ValueError(f"Lost directional landing for {eid}")
            if not obj:
                raise ValueError(f"Lost final binding for {eid}")
            counts.update(counts["landings"][0])
            if obj["anchor"] != counts["node"]:
                raise ValueError(f"Lost primary landing for {eid}")
            counts["result"] = "kept"
        else:
            counts["result"] = next((reason for stage, reason in (
                ("candidates", "no_local_node"), ("same_floor", "no_floor_node"),
                ("safe", "unsafe_node")) if not counts[stage]), "wall_separated")
    audit["approach_outcomes"] = dict(Counter(c["result"] for c in stages.values()))
    audit["wall_rejections"] = sum(len(c["wall_rejections"]) for c in stages.values())
    audit["preferred_landing_range_m"] = POINT_PREFERRED_M
    audit["max_landing_range_m"] = max((p["gap_m"] for c in stages.values() for p in c["landings"]), default=0.)
    audit["beyond_preferred_radius"] = sum(c.get("gap_m", 0) > POINT_PREFERRED_M for c in stages.values())
    audit["beyond_near_radius"] = sum(c.get("gap_m", 0) > NEAR_M for c in stages.values())
    audit["exported_entities_without_region"] = sum(o["region"] is None for o in final["entities"].values())
    audit["exported_entities"] = len(compact["semantic"]["entities"])
    audit["unbound_entities_removed"] = len(entities) - audit["exported_entities"]
    for key in ("capture_root", "exploration_audit", "hazard_observations", "geometry_repair_audit"):
        compact.pop(key, None)
    for table in (compact["geometry"]["edges"], compact["decision_graph"]["edges"]):
        for edge in table.values():
            edge.pop("evidence", None)
    for portal in compact["semantic"]["portals"].values():
        portal.pop("official_portal_id", None)
        portal.pop("position_source", None)
    if any(compact["source"].get(k) != v for k, v in NAVIGATION_POLICIES.items()):
        raise ValueError("official conversion did not produce a compact navigation map")
    audit["region_connectivity"] = audit_islands(compact, island_by_floor, extra)
    return compact, audit


def training_scenes(train_annotation):
    path = Path(train_annotation)
    if path.name != "train.json.gz" or path.parent.name != "train":
        raise ValueError("only the official R2R-CE train/train.json.gz split is accepted")
    return annotation_scenes(path)


def annotation_scenes(path):
    grouped = defaultdict(list)
    for row in annotation(path)["episodes"]:
        scene = row["scene_id"].removeprefix("data/scene_datasets/")
        parts = Path(scene).parts
        if len(parts) != 3 or parts[0] != "mp3d" or parts[2] != parts[1]+".glb":
            raise ValueError(f"unexpected MP3D scene path {scene}")
        grouped[scene].append(row)
    if not grouped:
        raise ValueError("empty scene annotation")
    return grouped


def sample_by_area(areas, count, seed):
    """Draw one building per equal-rank bin of the largest NavMesh island."""
    if not 1 <= count <= len(areas) or any(not np.isfinite(a) or a <= 0 for a in areas.values()):
        raise ValueError("invalid scene count or NavMesh area")
    ordered = sorted(areas, key=lambda s: (areas[s], s))
    rng = random.Random(seed)
    n = len(ordered)
    return [rng.choice(ordered[i*n//count:(i+1)*n//count]) for i in range(count)]


def full_splits(root, train, val_path):
    """The official 90-building release partitions into 61/11/18 scenes."""
    if val_path.name != "val_unseen.json.gz" or val_path.parent.name != "val_unseen":
        raise ValueError("expected val_unseen/val_unseen.json.gz")
    val = set(annotation_scenes(val_path))
    available = {f"mp3d/{p.stem}/{p.stem}.glb" for p in (root/"mp3d").glob("*/*.house")
                 if p.parent.name == p.stem}
    test = available - set(train) - val
    if (len(train)!=61 or len(val)!=11 or len(test)!=18 or set(train)&val
            or not (set(train)|val)<=available):
        raise ValueError("expected disjoint official MP3D 61/11/18 and exactly 90 scene directories")
    return {"train":sorted(train), "val_unseen":sorted(val), "test":sorted(test)}


def revision():
    explicit = os.environ.get("STATIC_MAP_REVISION")
    if explicit:
        return explicit
    return subprocess.check_output(["git","rev-parse","HEAD"], cwd=Path(__file__).parent, text=True).strip()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene-root", required=True, type=Path)
    p.add_argument("--train-annotation", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    selection = p.add_mutually_exclusive_group()
    selection.add_argument("--val-unseen-annotation", type=Path, help="Convert the complete official release including isolated validation and test references")
    selection.add_argument("--scene", action="append", help="Training scene ID; repeatable; default all")
    selection.add_argument("--sample-scenes", type=int, help="Stratified random sample by navigable area")
    p.add_argument("--seed", type=int, default=173)
    p.add_argument("--cell-m", type=float, default=.1)
    p.add_argument("--robot-radius-m", type=float, default=.1)
    p.add_argument("--workers", type=int, default=1, help="Independent scene processes per split")
    a = p.parse_args(argv)
    if a.workers < 1:
        p.error("--workers must be positive")
    grouped = training_scenes(a.train_annotation)
    available = {Path(scene).stem for scene in grouped}
    if a.scene and not set(a.scene) <= available:
        p.error(f"scene is not in training split: {sorted(set(a.scene)-available)}")
    selected = sorted(scene for scene in grouped if not a.scene or Path(scene).stem in a.scene)
    if a.output.exists() and any(a.output.iterdir()):
        p.error("choose a fresh output directory; existing maps are immutable")
    # Preflight every selected scene before starting expensive conversion.
    splits = full_splits(a.scene_root, grouped, a.val_unseen_annotation) if a.val_unseen_annotation else {"train": selected}
    for scene in (s for scenes in splits.values() for s in scenes):
        base = a.scene_root/scene
        for path in (base.with_suffix(".house"), base.with_suffix(".navmesh")):
            if not path.is_file():
                raise FileNotFoundError(path)
    sampling = None
    if a.sample_scenes is not None:
        areas = {}
        for scene in selected:
            pf = open_pathfinder((a.scene_root/scene).with_suffix(".navmesh"))
            areas[scene] = max(float(pf.island_area(i)) for i in range(pf.num_islands))
        selected = sample_by_area(areas, a.sample_scenes, a.seed)
        splits["train"] = selected
        sampling = dict(method="largest_island_area_rank_bins", seed=a.seed,
                        areas_m2={Path(k).stem: v for k,v in areas.items()},
                        selected=[Path(k).stem for k in selected])
    rev = revision()
    for split, scenes in splits.items():
        output = a.output
        if a.val_unseen_annotation:
            output = output/"train" if split=="train" else output/"reference_only"/split
        write_split(a, split, scenes, grouped, output, sampling, rev)


def write_scene(job):
    scene, scene_root, output, split, cell, radius, episodes = job
    base = scene_root/scene
    house = read_house(base.with_suffix(".house"))
    if house["name"] != base.stem:
        raise ValueError(f"house identity mismatch: {house['name']} != {base.stem}")
    pf = open_pathfinder(base.with_suffix(".navmesh"))
    try:
        data, audit = convert(house, pf, scene, cell=cell, radius=radius, episodes=episodes, split=split)
    except Exception as exc:
        raise RuntimeError(f"Official map conversion failed for {scene}: {exc}") from exc
    root = output/base.stem
    write_json(root/"map.json", data)
    write_json(root/"conversion-audit.json", audit)
    print(f"{base.stem}: {len(data['geometry']['nodes'])} nodes, {len(data['semantic']['entities'])} objects", flush=True)
    return base.stem


def write_split(a, split, selected, grouped, output, sampling, rev):
    output.mkdir(parents=True, exist_ok=True)
    source = {"train":a.train_annotation, "val_unseen":a.val_unseen_annotation}.get(split)
    manifest = dict(protocol=PROTOCOL, **NAVIGATION_POLICIES,
                    revision=rev, split=split, annotation=str(source.resolve()) if source else None,
                    selection="official_release_complement" if split=="test" else "annotation",
                    cell_m=a.cell_m, robot_radius_m=a.robot_radius_m, scenes={})
    if sampling:
        manifest["sampling"] = sampling
        write_json(output/"sampling.json", sampling)
        print("Selected by NavMesh area:", sampling["selected"], flush=True)
    jobs = [(scene, a.scene_root, output, split, a.cell_m, a.robot_radius_m,
             grouped[scene] if split == "train" else ()) for scene in selected]
    if a.workers == 1:
        names = list(map(write_scene, jobs))
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            names = list(pool.map(write_scene, jobs))
    # The parent publishes one complete manifest in input order after all workers succeed.
    for name in names:
        manifest["scenes"][name] = {"map":f"{name}/map.json", "audit":f"{name}/conversion-audit.json"}
    write_json(output/"manifest.json", manifest)


if __name__ == "__main__":
    main()

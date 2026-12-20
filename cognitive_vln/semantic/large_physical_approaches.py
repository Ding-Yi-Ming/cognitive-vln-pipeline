"""Complete object approaches from measured surfaces and frozen floor geometry."""
from collections import defaultdict
from math import ceil

import numpy as np
from scipy.spatial import cKDTree

from ..mapping.object_vocabulary import known_object_category, normalize_label
from ..pipeline.point_landmarks import point_only
from ..pipeline.surface_voxels import (FIELD, VOXEL_M, GRAPH_FIELD, GRAPH_VOXEL_M,
                                      decode_surface, voxel_centers)
from .annotation import approach_fact
from .evidence_trust import object_trust

PHYSICAL_STATUS = "geometry_verified_surface_landing"
PHYSICAL_METHOD = "measured_surface_clear_floor_ray"
CONTACT_M = .20
STRIP_M = .10


def _surface_points(obj):
    """Use only real non-reflected mask voxels, never a filled bounding box."""
    observations = [d.get("values", {}) for d in obj.get("detections", [])
                    if not d.get("values", {}).get("possible_reflection")]
    for field, resolution in ((GRAPH_FIELD, GRAPH_VOXEL_M), (FIELD, VOXEL_M)):
        cells = set().union(*(decode_surface(v.get(field) or "") for v in observations))
        if cells:
            return voxel_centers(cells, resolution)
    return None


def measured_surface(obj):
    """Use the measured core even when the object is smaller than a node spacing."""
    points = _surface_points(obj)
    if points is None or len(points) < 3:
        return None
    xz = points[:, [0, 2]]
    lo, hi = np.quantile(xz, [.05, .95], axis=0)
    return points[np.all((xz >= lo) & (xz <= hi), axis=1)]


def matching_surface_parts(entities):
    """Allow a measured exterior part to serve as an endpoint for one owner.

    The vocabulary only proposes pairs. Require broad 3-D contact across
    the long axis and never chain matches or merge the two observations.
    """
    owners, parts, result = defaultdict(list), {}, {}
    for eid, obj in entities.items():
        label = normalize_label(obj.get("category"))
        canonical = known_object_category(label, strip_modifiers=False)
        if (not canonical or not obj.get("region") or point_only(obj)
                or object_trust(obj) not in {"verified", "reliable"}):
            continue
        key = obj["region"], canonical
        if label == canonical:
            owners[key].append(eid)
        else:
            parts[eid] = key

    trees = {}
    for pid, key in parts.items():
        if key not in owners:
            continue
        part = measured_surface(entities[pid])
        if part is None or len(part) < 3:
            continue
        # Work in the part's horizontal principal axes, including rotated furniture.
        xz = part[:, [0, 2]]
        _, axes = np.linalg.eigh(np.cov(xz.T))
        normal, along = (xz @ axes).T
        width = np.ptp(along)
        if width < 3 * STRIP_M or np.ptp(normal) > min(CONTACT_M, width / 3):
            continue
        strips = np.floor((along - along.min()) / STRIP_M).astype(int)
        matches = {}
        for eid in owners[key]:
            if eid not in trees:
                body = _surface_points(entities[eid])
                trees[eid] = cKDTree(body) if body is not None else None
            tree = trees[eid]
            if tree is None:
                continue
            # Reject interior details and isolated contacts at one corner.
            low, high = np.quantile(tree.data[:, [0, 2]] @ axes[:, 0], [.05, .95])
            if low < np.median(normal) < high:
                continue
            gaps, _ = tree.query(part, distance_upper_bound=CONTACT_M + 1e-8)
            contact = np.unique(strips[np.isfinite(gaps)])
            if len(contact) >= .5 * (strips.max() + 1):
                matches[eid] = part[np.isin(strips, contact)]
        if len(matches) == 1:
            eid, support = next(iter(matches.items()))
            result.setdefault(eid, {})[pid] = support
    return result


def physical_candidates(entities, nodes, regions, floors, reachable, *, near_m):
    """Complete every trusted measured instance on existing reachable nodes."""
    from .approach_refine import verified_near_target

    parts = matching_surface_parts(entities)
    for eid, obj in entities.items():
        if (object_trust(obj) not in {"verified", "reliable"} or point_only(obj)
                or obj.get("position") is None):
            continue
        rid = obj.get("region")
        if rid not in regions:
            # Geometry can straddle an unlabelled cell. Only use an unambiguous
            # room from already verified near nodes, never from camera poses.
            rooms = {room for t in obj.get("targets", [])
                     if verified_near_target(t)
                     for room in nodes.get(t["node"], {}).get("regions", []) if room in regions}
            if len(rooms) != 1:
                continue
            rid, = rooms
        floor = floors[regions[rid]["floor"]]
        extra = physical_landings(obj, nodes, floor, rid, reachable[floor.id],
                                  near_m=near_m, parts=parts.get(eid))
        if extra:
            yield eid, obj, extra


def surface_ray_cells(floor, point, surface):
    gap = float(np.linalg.norm(np.asarray(point)[[0, 2]]-surface[[0, 2]]))
    for sample in np.linspace(point, surface, max(2, ceil(gap/(.4*floor.cell))+1)):
        yield floor.index(sample)


def clear_surface_ray(floor, point, surface, blocked):
    """Check the free horizontal segment, allowing only its object endpoint cell.

    No camera station, visibility claim, new graph node, or invented free space.
    """
    endpoint = floor.index(surface)
    if not all(0 <= c < size for c, size in zip(endpoint, floor.free.shape)):
        return False
    for cell in surface_ray_cells(floor, point, surface):
        if cell == endpoint:
            continue
        if not floor.contains(cell, floor.free) or blocked[cell]:
            return False
    return True


def safe_landing(row, floor, blocked):
    attrs = row.get("navigation_attributes", {})
    if (row.get("generated_for_approach") or row.get("floor") != floor.id
            or not row.get("adjacent") or not attrs.get("can_stop", True)
            or not attrs.get("can_traverse", True)):
        return False
    cell = floor.index(row["position"])
    return floor.contains(cell) and not blocked[cell]


def ordered_contacts(gaps, surface_cells, near_m):
    """Try the closest point in each distinct horizontal cell, nearest first."""
    candidates = np.flatnonzero(gaps <= near_m + 1e-8)
    tested = set()
    for i in candidates[np.argsort(gaps[candidates], kind="stable")]:
        cell = tuple(surface_cells[i])
        if cell not in tested:
            tested.add(cell)
            yield i


def physical_landings(obj, nodes, floor, region, reachable, *, near_m, parts=None):
    """All distinct existing same-region, safe nodes with a clear measured surface ray.

    Keep the candidate pool intact until same-name conflicts are resolved.
    A matched exterior part can be a ray endpoint, never a traversable cell.
    """
    points = measured_surface(obj)
    if points is None or not len(points):
        return []
    if floor.links is None:
        return []
    body_count = len(points)
    part_ids = []
    if parts:
        points = np.concatenate([points, *parts.values()])
        part_ids = [pid for pid, part in parts.items() for _ in range(len(part))]
    blocked = floor.blocked
    existing = {t["node"] for t in obj.get("targets", [])}
    result = []
    xz = points[:, [0, 2]]
    surface_cells = np.floor(xz/floor.cell).astype(int)-floor.origin
    for node, row in sorted(nodes.items()):
        # A station generated for a particular observation must be independently
        # verified for a second object before sharing it.
        if node in existing or region not in row.get("regions", []) or not safe_landing(row, floor, blocked):
            continue
        point = np.asarray(row["position"], dtype=float)
        if floor.index(point) not in reachable:
            continue
        gaps = np.linalg.norm(xz-point[[0, 2]], axis=1)
        if parts and gaps[:body_count].min() > near_m + 1e-8:
            continue
        for i in ordered_contacts(gaps, surface_cells, near_m):
            surface = points[i]
            if not clear_surface_ray(floor, point, surface, blocked):
                continue
            result.append(approach_fact(nodes, obj["position"], node,
                status=PHYSICAL_STATUS, approach_role="alternative", approach_quality="near",
                approach_range_m=round(float(gaps[i]), 3),
                physical_proximity_method=PHYSICAL_METHOD,
                **({"surface_component": part_ids[i-body_count]} if i >= body_count else {}),
                measured_surface_xyz=surface.tolist()))
            break
    return result

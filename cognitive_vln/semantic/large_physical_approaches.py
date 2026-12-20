"""Complete large-landmark landings from measured surfaces and frozen floor geometry."""
from math import ceil

import numpy as np
from scipy.spatial import cKDTree

from ..pipeline.point_landmarks import point_only
from ..pipeline.surface_voxels import (FIELD, VOXEL_M, GRAPH_FIELD, GRAPH_VOXEL_M,
                                      decode_surface, voxel_centers)
from .annotation import approach_fact
from .evidence_trust import object_trust

LARGE_EXTENT_M = .75
PHYSICAL_STATUS = "geometry_verified_surface_landing"
PHYSICAL_METHOD = "measured_surface_clear_floor_ray"
PANEL_CONTACT_M = .20
PANEL_STRIP_M = .10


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
    points = _surface_points(obj)
    if points is None:
        return None
    xz = points[:, [0, 2]]
    lo, hi = np.quantile(xz, [.05, .95], axis=0)
    if float(np.max(hi-lo)) <= LARGE_EXTENT_M:
        return None
    return points[np.all((xz >= lo) & (xz <= hi), axis=1)]


def bed_panel_surfaces(entities):
    """Use a separately measured board only when its contact identifies one bed.

    Test contact on raw 3-D samples, since trimming both objects at their
    quantiles can remove the boundary between them. Keep both identities.
    """
    beds, panels, result = {}, {}, {}
    for eid, obj in entities.items():
        name = obj.get("category")
        if (name not in {"bed", "headboard", "footboard"} or not obj.get("region")
                or point_only(obj) or object_trust(obj) not in {"verified", "reliable"}):
            continue
        if name == "bed":
            points = _surface_points(obj)
            if points is not None:
                beds[eid] = cKDTree(points)
        else:
            points = measured_surface(obj)
            if points is not None and len(points):
                panels[eid] = points
    for pid, panel in panels.items():
        axis = (0, 2)[np.argmax(np.ptp(panel[:, [0, 2]], axis=0))]
        strips = np.floor(panel[:, axis] / PANEL_STRIP_M).astype(int)
        matches = {}
        for eid, tree in beds.items():
            if entities[eid]["region"] != entities[pid]["region"]:
                continue
            gaps, _ = tree.query(panel, distance_upper_bound=PANEL_CONTACT_M + 1e-8)
            contact = np.unique(strips[np.isfinite(gaps)])
            if len(contact) >= .5 * (np.ptp(strips) + 1):
                matches[eid] = panel[np.isin(strips, contact)]
        if len(matches) == 1:
            eid, support = next(iter(matches.items()))
            result.setdefault(eid, {})[pid] = support
    return result


def clear_surface_ray(floor, point, surface, blocked):
    """Check the free horizontal segment, allowing only its object endpoint cell.

    No camera station, visibility claim, new graph node, or invented free space.
    """
    gap = float(np.linalg.norm(np.asarray(point)[[0, 2]]-surface[[0, 2]]))
    samples = np.linspace(point, surface, max(2, ceil(gap/(.4*floor.cell))+1))
    endpoint = floor.index(surface)
    if not all(0 <= c < size for c, size in zip(endpoint, floor.free.shape)):
        return False
    for sample in samples:
        cell = floor.index(sample)
        if cell == endpoint:
            continue
        if not floor.contains(cell, floor.free) or blocked[cell]:
            return False
    return True


def physical_landings(obj, nodes, floor, region, reachable, *, near_m, panels=None):
    """All distinct existing same-region, safe nodes with a clear measured surface ray.

    Keep the candidate pool intact until same-name conflicts are resolved.
    A matched board can be a ray endpoint, never a traversable cell.
    """
    points = measured_surface(obj)
    if points is None or not len(points):
        return []
    if floor.links is None:
        return []
    body_count = len(points)
    panel_ids = []
    if panels:
        points = np.concatenate([points, *panels.values()])
        panel_ids = [pid for pid, part in panels.items() for _ in range(len(part))]
    blocked = floor.blocked
    existing = {t["node"] for t in obj.get("targets", [])}
    result = []
    xz = points[:, [0, 2]]
    surface_cells = np.floor(xz/floor.cell).astype(int)-floor.origin
    for node, row in sorted(nodes.items()):
        if node in existing or row.get("floor") != floor.id or region not in row.get("regions", []):
            continue
        attrs = row.get("navigation_attributes", {})
        if not row.get("adjacent") or not attrs.get("can_stop", True) or not attrs.get("can_traverse", True):
            continue
        point = np.asarray(row["position"], dtype=float)
        cell = floor.index(point)
        if cell not in reachable or not floor.contains(cell) or blocked[cell]:
            continue
        gaps = np.linalg.norm(xz-point[[0, 2]], axis=1)
        if panels and gaps[:body_count].min() > near_m + 1e-8:
            continue
        candidates = np.flatnonzero((gaps <= near_m+1e-8) & (np.abs(points[:, 1]-point[1]) <= 2.))
        tested = set()
        for i in candidates[np.argsort(gaps[candidates], kind="stable")]:
            surface_cell = tuple(surface_cells[i])
            if surface_cell in tested:
                continue
            tested.add(surface_cell)
            surface = points[i]
            if not clear_surface_ray(floor, point, surface, blocked):
                continue
            result.append(approach_fact(nodes, obj["position"], node,
                status=PHYSICAL_STATUS, approach_role="alternative", approach_quality="near",
                approach_range_m=round(float(gaps[i]), 3),
                physical_proximity_method=PHYSICAL_METHOD,
                **({"surface_component": panel_ids[i-body_count]} if i >= body_count else {}),
                measured_surface_xyz=surface.tolist()))
            break
    return result

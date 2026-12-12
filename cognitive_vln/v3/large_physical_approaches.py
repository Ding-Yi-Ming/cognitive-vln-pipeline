"""Complete large-landmark landings from measured surfaces and frozen floor geometry."""
from math import ceil

import numpy as np

from ..pipeline.surface_voxels import (FIELD, VOXEL_M, GRAPH_FIELD, GRAPH_VOXEL_M,
                                      decode_surface, voxel_centers)
from .annotation import approach_fact

LARGE_EXTENT_M = .75
PHYSICAL_STATUS = "geometry_verified_surface_landing"
PHYSICAL_METHOD = "measured_surface_clear_floor_ray"


def measured_surface(obj):
    """Use only real non-reflected mask voxels, never a filled bounding box."""
    observations = [d.get("values", {}) for d in obj.get("detections", [])
                    if not d.get("values", {}).get("possible_reflection")]
    for field, resolution in ((GRAPH_FIELD, GRAPH_VOXEL_M), (FIELD, VOXEL_M)):
        cells = set().union(*(decode_surface(v.get(field) or "") for v in observations))
        if cells:
            points = voxel_centers(cells, resolution)
            lo, hi = np.quantile(points[:, [0, 2]], [.05, .95], axis=0)
            if float(np.max(hi-lo)) <= LARGE_EXTENT_M:
                return None
            xz = points[:, [0, 2]]
            return points[np.all((xz >= lo) & (xz <= hi), axis=1)]
    return None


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


def physical_landings(obj, nodes, floor, region, reachable, *, near_m):
    """All distinct existing same-region, safe nodes with a clear measured surface ray.

    The caller preserves legacy primary/coarse choices and uses these as local
    alternatives. No angular suppression, camera-pose cutoff or count budget.
    """
    points = measured_surface(obj)
    if points is None or not len(points):
        return []
    if floor.links is None:
        return []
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
                measured_surface_xyz=surface.tolist()))
            break
    return result

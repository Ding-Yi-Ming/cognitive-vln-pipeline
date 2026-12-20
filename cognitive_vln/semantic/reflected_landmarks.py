"""Remove measured instances supported by a bounded reflector at export time."""
from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree

from ..io import relpath
from ..pipeline.instance_view_geometry import visible_projection
from ..pipeline.material_risk import reflection_surface_types
from ..pipeline.point_landmarks import point_only
from ..pipeline.surface_voxels import GRAPH_VOXEL_M, voxel_centers
from ..pipeline.world import REFLECTION_COVERAGE, _polygon_mask
from .identity_containment import contained
from .landmark_geometry import measured_cells

# Distances use the 25 mm measurement lattice, not the navigation raster.
SURFACE_TOLERANCE_M = 2 * GRAPH_VOXEL_M
MIN_PLANE_CELLS = 48


def _reflector(row):
    category = row.get("category") or row.get("name")
    if reflection_surface_types({"category": category}):
        return True
    # Do not transfer a discarded class's material to its corrected label.
    for obs in row.get("detections", ()):
        v = obs["values"]
        if v.get("possible_reflection") or v.get("proposal_hint", category) != category:
            continue
        if reflection_surface_types(v):
            return True
    return False


def _fit_plane(points):
    if len(points) < MIN_PLANE_CELLS:
        return None
    center = points.mean(axis=0)
    offset = points - center
    _, axes = np.linalg.eigh(offset.T @ offset)
    normal = axes[:, 0]
    residual = np.abs(offset @ normal)
    inliers = residual <= SURFACE_TOLERANCE_M
    if inliers.mean() < REFLECTION_COVERAGE:
        return None
    # Reject narrow lines and volumetric objects, even when almost all of
    # a small object would fit within the metric tolerance.
    spread = np.ptp(np.quantile(offset @ axes, [.05, .95], axis=0), axis=0)
    if spread[1] < max(4 * GRAPH_VOXEL_M, 3 * spread[0]):
        return None
    return center, normal, cKDTree(points[inliers])


def reflected_landmarks(entities, evidence, frames, capture_root):
    """One planar host must account for the target, without pooling unrelated planes."""
    hosts = {eid for eid, row in evidence.items()
             if row.get("status") != "rejected" and not point_only(row)
             and row.get("detections") and _reflector(row)}
    if not hosts:
        return {}

    @lru_cache(maxsize=8)
    def depth(name):
        from ..mapping.build import load_depth
        path = relpath(capture_root, name)
        return load_depth(path).squeeze() if path.is_file() else None

    def supports(host, points, near, required):
        # A partial point cloud can stop short of the actual screen boundary.
        # Require the original mask AND depth in that view for its missing part.
        if near.sum() >= required or not capture_root:
            return near
        for obs in evidence[host]["detections"]:
            v = obs["values"]
            if v.get("possible_reflection") or not v.get("polygon"):
                continue
            frame, _, view = obs.get("frame", "").partition(":")
            panel = frames.get(frame, {}).get("views", {}).get(view, {})
            if not panel.get("camera") or not panel.get("depth"):
                continue
            image = depth(panel["depth"])
            if image is None:
                continue
            idx, pixels = visible_projection(points, panel["camera"], image, voxel_m=GRAPH_VOXEL_M)
            if not len(idx):
                continue
            mask = _polygon_mask(v["polygon"], *image.shape)
            near[idx] |= mask[pixels[:, 1], pixels[:, 0]]
            if near.sum() >= required:
                break
        return near

    def measured(eid):
        cells = measured_cells({"attributes": evidence[eid].get("detections", ())})
        return voxel_centers(cells, GRAPH_VOXEL_M)

    planes = {}
    for host in sorted(hosts):
        plane = _fit_plane(measured(host))
        if plane is not None:
            planes[host] = plane
    if not planes:
        return {}
    rejected = {}
    for eid, obj in entities.items():
        if eid in hosts or point_only(obj) or any(t["kind"] != "near_landmark" for t in obj["targets"]):
            continue
        points = measured(eid)
        if not len(points):
            continue
        required = REFLECTION_COVERAGE * len(points)
        for host, (center, normal, tree) in planes.items():
            # A second label for the whole surface is an identity conflict.
            # Only remove a smaller pattern embedded in the reflective face.
            if len(points) >= tree.n:
                continue
            gap = np.abs((points - center) @ normal)
            close = points[gap <= SURFACE_TOLERANCE_M]
            if len(close) < required:
                continue
            near = tree.query(close)[0] <= SURFACE_TOLERANCE_M
            supported = supports(host, close, near, required)
            coverage = float(supported.sum() / len(points))
            if not contained(int(supported.sum()), len(points), fraction=REFLECTION_COVERAGE):
                continue
            reverse = cKDTree(close).query(tree.data)[0] <= SURFACE_TOLERANCE_M
            if contained(int(reverse.sum()), tree.n):
                continue
            rejected[eid] = dict(host=host, coverage=coverage, median_gap_m=float(np.median(gap)))
            break
    return rejected

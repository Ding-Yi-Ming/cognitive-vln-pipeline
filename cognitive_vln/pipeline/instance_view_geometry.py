"""Adapted MIT-licensed upstream view geometry (see upstream_licenses/).

OpenMask3D 3bc3fc52693b25668d0e91d55a2ea714544a4749:
openmask3d/mask_features_computation/features_extractor.py,
PointProjector.get_visible_points_view (projection + depth agreement).
OVI-MAP f8f7bcd0ca8228f6b8b4064f2e29dcee3a502424:
scripts/view_selection.py, update_view_cov_map (spherical surface coverage).

The original dense view × mask × image tensor is inappropriate for our offline
map. Stream one depth frame at a time; preserve exact measured points. Habitat
uses -Z forward/+Y up, unlike OpenMask3D's +Z forward camera convention.
"""
import numpy as np


def world_to_camera(points, camera):
    """Inverse of cognitive_vln.habitat.camera_points."""
    local = np.asarray(points, dtype=float) - np.asarray(camera["position"], dtype=float)
    axis = -np.asarray(camera["rotation_xyzw"][:3], dtype=float)
    w = float(camera["rotation_xyzw"][3])
    return local + 2 * np.cross(axis, np.cross(axis, local) + w * local)


def visible_projection(points, camera, depth, *, voxel_m, sigma_constant=0., sigma_quadratic=0.):
    """OpenMask3D depth-agreement test, adapted to measured metric depth.

    Return indices and (u,v) pixels. Reject behind-camera, invalid depth and
    occluded points. Tolerance accounts for voxel-center quantization, pixel
    footprint and the optional calibrated depth-noise model, not range cutoffs.
    """
    h, width = depth.shape
    local = world_to_camera(points, camera)
    z = -local[:, 2]
    valid = np.isfinite(local).all(axis=1) & (z > 0)
    indices = np.flatnonzero(valid)
    if not len(indices):
        return indices, np.empty((0, 2), dtype=int)
    zz = z[indices]
    # STEP 1: get the projected points (from PointProjector).
    u = np.rint(camera["fx"] * local[indices, 0] / zz + camera["cx"]).astype(int)
    v = np.rint(camera["cy"] - camera["fy"] * local[indices, 1] / zz).astype(int)
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < h)
    indices, u, v, zz = indices[inside], u[inside], v[inside], zz[inside]
    # STEP 2: occlusions computation (OpenMask3D's absolute depth difference).
    measured = depth[v, u]
    tolerance = (np.sqrt(3.) * voxel_m / 2 +
                 zz / min(camera["fx"], camera["fy"]) +
                 3 * (sigma_constant + sigma_quadratic * zz * zz))
    visible = np.isfinite(measured) & (measured > 0) & (np.abs(measured - zz) <= tolerance)
    return indices[visible], np.column_stack((u[visible], v[visible]))


def spherical_bins(inst_points, bbox_c, sph_grid_size):
    """OVI-MAP update_view_cov_map: surface rays -> unique spherical bins.

    Guard zero-length rays and clip pole/azimuth upper endpoints, which the
    upstream online implementation assumes never occur.
    """
    obj_rays = np.asarray(inst_points, dtype=float) - np.asarray(bbox_c, dtype=float)
    norms = np.linalg.norm(obj_rays, axis=-1, keepdims=True)
    valid = (norms[:, 0] > 1e-9) & np.isfinite(obj_rays).all(axis=1)
    if not valid.any():
        return frozenset()
    obj_rays = obj_rays[valid] / norms[valid]
    theta = np.arccos(np.clip(obj_rays[:, 2], -1.0, 1.0))
    theta = np.floor(theta / np.pi * sph_grid_size[0]).astype(np.int32)
    phi = np.arctan2(obj_rays[:, 1], obj_rays[:, 0])
    phi = np.floor((phi + np.pi) / (2 * np.pi) * sph_grid_size[1]).astype(np.int32)
    theta = np.clip(theta, 0, sph_grid_size[0] - 1)
    phi = np.clip(phi, 0, sph_grid_size[1] - 1)
    sph_coords = np.unique(np.stack((theta, phi), axis=1), axis=0)
    return frozenset(map(int, sph_coords[:, 0] * sph_grid_size[1] + sph_coords[:, 1]))


def novel_surface(bins, previous, overlap_threshold=.85):
    """OVI-MAP coverage gate: skip when >85% of this view is redundant."""
    if not bins:
        return False
    return len(bins & previous) / len(bins) <= overlap_threshold

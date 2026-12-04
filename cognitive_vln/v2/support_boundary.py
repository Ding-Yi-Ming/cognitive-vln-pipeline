"""Observed interruptions of the local support surface, not inferred walls.

A no-return ray has no obstacle endpoint. Only steep downward rays through
the expected ground plane near a measured floor are useful for a conservative
traversability limit. Two distinct sensor origins must corroborate the same
cell; real floor or a reachable tread always takes precedence. This is
replayed from metric observations, not RGB darkness, frontier retry counts,
or reference navigation data.
"""
import numpy as np
from scipy.ndimage import binary_erosion

from ..habitat import camera_points


MAX_GROUND_PROBE_M = 2.5
MIN_VIEW_SEPARATION_M = .15
GROUND_HEIGHT_AGREEMENT_M = .10


class MissingGroundEvidence:
    def __init__(self, cell, max_depth):
        self.cell = cell
        self.max_depth = max_depth
        self.first = {}
        self.confirmed = {}

    def _record(self, projected, origin, ground_y):
        if not len(projected):
            return
        # Require a patch of measured/missing rays, not an isolated bad pixel.
        planar = np.linalg.norm(projected[:, [0, 2]] - origin[[0, 2]], axis=1)
        points = projected[(planar >= .15) & (planar <= MAX_GROUND_PROBE_M)
                           & (np.linalg.norm(projected - origin, axis=1) < self.max_depth)]
        if not len(points):
            return
        keys, counts = np.unique(np.floor(points[:, [0, 2]] / self.cell).astype(int),
                                 axis=0, return_counts=True)
        for key in map(tuple, keys[counts >= 2]):
            # The same fixed-pose image (including repeated turns/frames) cannot
            # accumulate confidence. Vertical camera baselines count too.
            if key in self.confirmed:
                continue
            old = self.first.get(key)
            if old is None:
                self.first[key] = (origin.copy(), float(ground_y))
                continue
            old_origin, old_y = old
            if abs(old_y - ground_y) > GROUND_HEIGHT_AGREEMENT_M:
                # Different tread/height hypothesis: do not combine votes.
                # Keep the latest witness to allow a later consistent pair.
                self.first[key] = (origin.copy(), float(ground_y))
                continue
            if np.linalg.norm(origin - old_origin) >= MIN_VIEW_SEPARATION_M:
                self.confirmed[key] = (old_y + float(ground_y)) * .5

    def observe_depth(self, depth, camera, foot):
        """Intersect coherent zero-depth patches with the robot's local ground."""
        if not all(k in camera for k in ("position","rotation_xyzw","fx","fy","cx","cy")):
            return
        depth = np.asarray(depth).squeeze()
        # NaN, clipping at max range, and black but valid depth are NOT evidence
        # that support is missing. Habitat reports actual no-hit depth as zero.
        missing = np.isfinite(depth) & (depth == 0)
        if not missing.any():
            return
        v, u = np.nonzero(binary_erosion(missing, structure=np.ones((3,3),bool)))
        if not len(u):
            return
        origin = np.asarray(camera["position"], dtype=float)
        y = float(foot[1])
        if origin[1] <= y + .05:
            return
        rays = camera_points(u, v, np.ones(len(u)), camera) - origin
        down = rays[:,1] < -.25 * np.linalg.norm(rays, axis=1)
        if not down.any():
            return
        rays = rays[down]
        t = (y - origin[1]) / rays[:,1]
        valid = (t > .10) & (t < self.max_depth)
        self._record(origin + rays[valid]*t[valid,None], origin, y)

    def observe_lower(self, points, origin, foot, max_step):
        """A real lower return can traverse the expected support plane."""
        y = float(foot[1])
        if origin[1] <= y + .05:
            return
        lower = points[points[:,1] < y - max_step - .05]
        if not len(lower):
            return
        rays = lower - origin
        down = rays[:,1] < -.25 * np.linalg.norm(rays, axis=1)
        rays = rays[down]
        t = (y - origin[1]) / rays[:,1]
        self._record(origin + rays*t[:,None], origin, y)

    def boundary_mask(self, offset, ground, walk, occupied, hazards, heights, distances, elevation):
        """A narrow boundary strip on the outside of locally measured support.

        Do not extrapolate a wall through unknown space or overwrite a valid
        floor, observed traversable stair/tread, or actual walked trajectory.
        """
        result = np.zeros_like(walk)
        if distances is None or not self.confirmed:
            return result
        for key, y in self.confirmed.items():
            i = tuple(np.asarray(key) - offset)
            if not (0 <= i[0] < result.shape[0] and 0 <= i[1] < result.shape[1]):
                continue
            if ground[i] or walk[i] or occupied[i] or hazards[i]:
                continue
            # Only the measured support limit is a navigation boundary.
            # The remainder of the missing patch is unobserved, not occupied.
            if distances[i]*self.cell > .30 + 1e-8 or abs(heights[i]-y) > .15:
                continue
            x,z=(np.asarray(key)+.5)*self.cell
            if elevation.supports([x,y,z],y):
                continue
            result[i] = True
        return result

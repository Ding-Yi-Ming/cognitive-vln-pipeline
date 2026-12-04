"""Observed interruptions of the local support surface, not inferred walls.

A no-return ray has no obstacle endpoint. Only steep downward rays through
the expected ground plane near a measured floor are useful for a conservative
traversability limit. Two distinct sensor origins must corroborate the same
cell for interior no-return evidence. A visible contour between a measured
ground return and a coherent missing-depth patch provides direct evidence
in one observation, projected onto the missing side of the ground edge.
Real floor or a reachable tread always takes precedence. This is
replayed from metric observations, not RGB darkness, frontier retry counts,
or reference navigation data.
"""
from collections import defaultdict

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt

from ..habitat import camera_points


MAX_GROUND_PROBE_M = 2.5
# A measured edge is a stronger range anchor than an unbounded no-hit ray.
MAX_CONTOUR_RANGE_M = 5.
CONTOUR_WIDTH_M = .30
MIN_VIEW_SEPARATION_M = .15
GROUND_HEIGHT_AGREEMENT_M = .10


class MissingGroundEvidence:
    def __init__(self, cell, max_depth):
        self.cell = cell
        self.max_depth = max_depth
        self.first = {}
        self.confirmed = {}
        self.contour = defaultdict(set)
        self.ground_anchors = defaultdict(set)

    def _observe_contour(self, depth, camera, foot, missing, core):
        """Project the visible ground/no-return interface, not a guessed wall.

        The nearest *actual* finite return must be ground at the local foot
        height. Intersect adjacent missing rays at that measured height; keep
        only a short metric strip next to the actual ground sample. This
        follows the image contour at sensor resolution even on the first view.
        Missing sky, texture-only darkness, clipping, and occlusion by a wall
        cannot provide that positive ground anchor.
        """
        origin = np.asarray(camera["position"], dtype=float)
        if origin[1] <= float(foot[1]) + .05:
            return
        valid = np.isfinite(depth) & (depth > .10) & (depth < self.max_depth)
        if not valid.any():
            return
        coherent = missing & binary_dilation(core, structure=np.ones((3,3),bool), iterations=2)
        v, u = np.nonzero(coherent)
        if not len(u):
            return
        # The closest real endpoint in image space locates the visible edge.
        # A non-ground endpoint must not be silently skipped to a farther
        # ground pixel (that would project through an occluding object).
        nearest = distance_transform_edt(~valid, return_distances=False, return_indices=True)
        pv, pu = nearest[:, v, u]
        anchor = camera_points(pu, pv, depth[pv, pu], camera)
        ground = np.abs(anchor[:,1] - float(foot[1])) <= .105
        if not ground.any():
            return
        anchor, u, v = anchor[ground], u[ground], v[ground]
        rays = camera_points(u, v, np.ones(len(u)), camera) - origin
        down = rays[:,1] < -.12*np.linalg.norm(rays,axis=1)
        if not down.any():
            return
        rays, anchor, u, v = rays[down], anchor[down], u[down], v[down]
        t = (anchor[:,1] - origin[1])/rays[:,1]
        projected = origin + rays*t[:,None]
        separation = np.linalg.norm(projected[:,[0,2]]-anchor[:,[0,2]],axis=1)
        distance = np.linalg.norm(projected-origin,axis=1)
        # Never extend a line across an unobserved opening. Each accepted
        # cell itself has no-return pixels and a nearby measured ground edge.
        keep = (t>.10)&(distance<min(self.max_depth,MAX_CONTOUR_RANGE_M))&(separation<=CONTOUR_WIDTH_M)
        if not keep.any():
            return
        projected, anchor, u, v = projected[keep], anchor[keep], u[keep], v[keep]
        # Keep the measured side explicitly: it may have fallen between the
        # ordinary subsampled RGB-D integration rays. A valid floor return
        # always overrides a no-return projection in that same height/cell.
        anchor_keys = np.unique(np.column_stack((np.floor(anchor[:,[0,2]]/self.cell),
                                                 np.rint(anchor[:,1]/.05))).astype(int),axis=0)
        for x,z,h in anchor_keys:
            self.ground_anchors[(x,z)].add(float(h)*.05)
        # Each pair of adjacent coherent missing pixels traces a short,
        # measured contour segment. Requiring two samples INSIDE the same
        # grid cell leaves holes at shallow angles and distant contours.
        # Rasterize only local segments with compatible real ground anchors,
        # never connect unrelated rays across an unseen portal.
        indices = np.full(depth.shape, -1, dtype=np.int32)
        indices[v,u] = np.arange(len(u))
        samples = [projected]
        for dv,du in ((0,1),(1,0),(1,1),(1,-1)):
            vv,uu=v+dv,u+du
            inside=(vv>=0)&(vv<depth.shape[0])&(uu>=0)&(uu<depth.shape[1])
            i=np.flatnonzero(inside)
            j=indices[vv[i],uu[i]]
            found=j>=0
            i,j=i[found],j[found]
            if not len(i):
                continue
            gap=np.linalg.norm(projected[i]-projected[j],axis=1)
            ground_gap=np.linalg.norm(anchor[i]-anchor[j],axis=1)
            good=(gap<=min(.20,2*self.cell))&(ground_gap<=min(.25,2.5*self.cell))&(
                np.abs(anchor[i,1]-anchor[j,1])<=.075)
            i,j=i[good],j[good]
            # Two actual neighbouring rays support each end as well as the
            # interval; isolated pixels alone do not qualify.
            samples.extend([projected[i],projected[j],
                            (projected[i]+projected[j])*.5,(projected[i]+projected[j])*.5])
        sample_points=np.concatenate(samples)
        keys=np.column_stack((np.floor(sample_points[:,[0,2]]/self.cell),
                              np.rint(sample_points[:,1]/.05))).astype(int)
        keys,counts=np.unique(keys,axis=0,return_counts=True)
        for x,z,h in keys[counts>=2]:
            self.contour[(x,z)].add(float(h)*.05)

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
        core = binary_erosion(missing, structure=np.ones((3,3),bool))
        if not core.any():
            return
        self._observe_contour(depth,camera,foot,missing,core)
        v, u = np.nonzero(core)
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
        if distances is None or not (self.confirmed or self.contour):
            return result
        for key in self.confirmed.keys() | self.contour.keys():
            i = tuple(np.asarray(key) - offset)
            if not (0 <= i[0] < result.shape[0] and 0 <= i[1] < result.shape[1]):
                continue
            if ground[i] or walk[i] or occupied[i] or hazards[i]:
                continue
            # Only the measured support limit is a navigation boundary.
            # The remainder of the missing patch is unobserved, not occupied.
            if distances[i]*self.cell > CONTOUR_WIDTH_M + 1e-8:
                continue
            candidates = set(self.contour.get(key, ()))
            if key in self.confirmed:
                candidates.add(self.confirmed[key])
            candidates = [y for y in candidates if abs(heights[i]-y)<=.15
                          and not any(abs(y-h)<=.10 for h in self.ground_anchors.get(key,()))]
            if not candidates:
                continue
            y = min(candidates,key=lambda h:abs(heights[i]-h))
            x,z=(np.asarray(key)+.5)*self.cell
            if elevation.supports([x,y,z],y):
                continue
            result[i] = True
        return result


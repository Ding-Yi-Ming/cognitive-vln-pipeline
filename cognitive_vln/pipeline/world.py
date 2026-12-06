"""Persistent route knowledge. Geometry can only enter through sensor and motion evidence."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from math import dist, floor, isfinite
from pathlib import Path

import numpy as np
from scipy.ndimage import label as connected_components
from PIL import Image, ImageDraw

from ..habitat import camera_points, direction, signed_turn
from ..io import file_digest, read_json, relpath, write_json
from ..sam31_detector import UNLABELED
from .object_fusion import LARGE_OBJECTS, evidence_policy, geometry_match, summarize_observations, supported, landmark_hint_conflict
from .surface_voxels import GRAPH_FIELD, GRAPH_VOXEL_M, FIELD as SURFACE_FIELD, VOXEL_CATEGORIES, encode_surface, observed_voxels, strong_surface_match


def rgb_mask_area(polygon, rgb_size):
    """Rasterize the normalized SAM contour on its acquired RGB pixel grid.

    Return the foreground pixel count and fraction, not a bounding-box area
    or a measurement on the lower-resolution depth grid.
    """
    width, height = rgb_size
    pts = np.asarray(polygon, dtype=float)
    if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] != 2 or not np.isfinite(pts).all():
        return 0, 0.
    pts = (np.clip(pts, 0., 1.) * [width - 1, height - 1]).astype(int)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    image = Image.new("1", tuple((hi-lo+1).tolist()))
    ImageDraw.Draw(image).polygon([tuple(p) for p in pts-lo], fill=1)
    count = int(np.count_nonzero(np.asarray(image)))
    return count, count / (width * height)


VERSION = 1
RELATIONS = {"located_in", "alias_of", "connects"}
EVENTS = {"enter_region", "exit_region", "cross_portal", "pass_landmark", "approach_landmark",
          "turn", "reach_junction", "ascend", "descend"}
COORDINATES = {"units": "m", "world": "Habitat right-handed, x right, y up, z back",
               "robot_forward": "-z at yaw 0", "yaw": "degrees, positive left about +y",
               "grid_origin_world_xyz": [0, 0, 0]}


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def facts(refs, source, confidence=1., status="observed"):
    return {"evidence_refs": sorted(set(refs)), "source": source, "confidence": confidence,
            "status": status, "timestamp": timestamp()}


def vector(a, b):
    return np.asarray(b) - a


def length(points):
    return sum(dist(a, b) for a, b in zip(points, points[1:]))


def projection(point, points):
    """Closest projection in x/z, with y included in segment selection."""
    best = None
    arc = 0.
    for a, b in zip(points, points[1:]):
        delta = vector(a, b)
        span = dist(a, b)
        horizontal = delta[[0, 2]]
        square = np.dot(horizontal, horizontal)
        if square > 1e-8:
            fraction = float(np.clip(np.dot(vector(a, point)[[0, 2]], horizontal) / square, 0, 1))
            offset = vector(np.asarray(a) + fraction * delta, point)
            row = (float(np.linalg.norm(offset[[0, 2]])), arc + fraction * span,
                   direction(signed_turn(delta, offset)) if np.linalg.norm(offset[[0, 2]]) > .08 else None,
                   abs(float(offset[1])))
            if best is None or (row[0] + row[3]) < (best[0] + best[3]):
                best = row
        arc += span
    return best


def clearance(a, b, radius):
    start = np.asarray(a)
    delta = vector(a, b)
    side = np.array([-delta[2], 0, delta[0]], dtype=float)
    norm = np.linalg.norm(side)
    if norm:
        side *= radius / norm
    points = start + np.linspace(0., 1., max(2, int(dist(a, b) / .09) + 1))[:, None] * delta
    return np.concatenate((points, points - side, points + side))


class Grid:
    def __init__(self, cell_m=.20, floor_m=.70, radius_m=.10):
        self.cell_m, self.floor_m, self.radius_m = cell_m, floor_m, radius_m
        self.cells = {}
        self.traversed = set()

    def keys(self, points):
        xyz = np.asarray(points, dtype=float).copy()
        xyz[..., [0, 2]] /= self.cell_m
        xyz[..., 1] = xyz[..., 1] / self.floor_m + .5
        return np.floor(xyz).astype(int)

    def key(self, point):
        return tuple(self.keys(point))

    def integrate(self, free, occupied):
        for point in free - occupied:
            self.cells[point] = max(-5, self.cells.get(point, 0) - 1)
        for point in occupied:
            self.cells[point] = min(5, self.cells.get(point, 0) + 2)

    def observe(self, depth, camera, foot, max_range):
        depth = np.asarray(depth).squeeze()
        height, width = depth.shape
        # Separate rays at shin, torso and shoulder heights, using real pinhole rays.
        rows = np.unique(np.linspace(height * .43, height * .91, 7).astype(int))
        cols = np.linspace(2, width - 3, 39).astype(int)
        v, u = [axis.ravel() for axis in np.meshgrid(rows, cols, indexing="ij")]
        raw = depth[v, u]
        valid = np.isfinite(raw) & (raw > .04)
        if not valid.any():
            return set(), set()
        values = np.minimum(raw[valid], max_range)
        stop = camera_points(u[valid], v[valid], values, camera)
        origin = np.asarray(camera["position"])
        delta = stop - origin
        obstacle = (raw[valid] < max_range) & (stop[:, 1] - foot[1] > .15) & (stop[:, 1] - foot[1] < 1.52)
        obstacles = stop[obstacle].copy()
        obstacles[:, 1] = foot[1]
        occupied = set(map(tuple, self.keys(obstacles)))
        distances = np.linalg.norm(delta[:, [0, 2]], axis=1)
        ranges = np.arange(self.cell_m * .5, max_range * 1.5, self.cell_m * .65)
        fractions = ranges[None, :] / np.maximum(distances[:, None], .001)
        select = ranges[None, :] < distances[:, None] - self.cell_m * .55
        rays = origin + delta[:, None] * fractions[..., None]
        select &= (rays[..., 1] > foot[1] + .2) & (rays[..., 1] < foot[1] + 1.45)
        samples = rays[select]
        samples[:, 1] = foot[1]
        free = set(map(tuple, self.keys(samples)))
        free.add(self.key(foot))
        occupied.discard(self.key(foot))
        self.integrate(free, occupied)
        return free - occupied, occupied

    def traverse(self, a, b):
        self.traversed.update(map(tuple, self.keys(clearance(a, b, self.radius_m))))
        footprint = [(0., 0.), (self.radius_m, 0.), (-self.radius_m, 0.),
                     (0., self.radius_m), (0., -self.radius_m)]
        self.traversed.update(self.key([b[0] + x, b[1], b[2] + z]) for x, z in footprint)

    def state(self, point):
        key = self.key(point)
        if key in self.traversed:
            return "free"
        value = self.cells.get(key, 0)
        return "occupied" if value > 0 else "free" if value < 0 else "unknown"

    def as_dict(self):
        return {"schema_version": VERSION, "coordinates": COORDINATES, "resolution_m": self.cell_m,
                "floor_bin_m": self.floor_m, "robot_radius_m": self.radius_m,
                "observed_free_cell_area_m2": self.area(),
                "observed_cells": [[int(x), int(y), int(z), v] for (x, y, z), v in sorted(self.cells.items())],
                "traversed_cells": [[int(v) for v in p] for p in sorted(self.traversed)],
                "unknown": "absent cell or tied observations, without traversal evidence"}

    def area(self):
        return round(len(self.traversed | {p for p, val in self.cells.items() if val < 0}) * self.cell_m**2, 4)

    @classmethod
    def load(cls, data):
        if data["schema_version"] != VERSION or data["coordinates"] != COORDINATES:
            raise ValueError("invalid occupancy schema or coordinate frame")
        sizes = [data[key] for key in ("resolution_m", "floor_bin_m", "robot_radius_m")]
        if any(not isfinite(value) or value <= 0 for value in sizes):
            raise ValueError("invalid occupancy dimensions")
        grid = cls(*sizes)
        for x, level, z, value in data["observed_cells"]:
            key = (x, level, z)
            if key in grid.cells or any(type(v) is not int for v in (*key, value)) or not -5 <= value <= 5:
                raise ValueError("invalid occupancy cell")
            grid.cells[key] = value
        for point in data["traversed_cells"]:
            if len(point) != 3 or any(type(v) is not int for v in point):
                raise ValueError("invalid traversed cell")
            grid.traversed.add(tuple(point))
        return grid


def _continuous_partial_surface(depth, v, u, support, far, mask_pixels):
    """A coherent near surface continues across the 3 m boundary.

    Do not rescue isolated near occluders, holes, or small noisy depth patches.
    """
    if support.sum() < max(25, .10*mask_pixels) or not far.any():
        return False
    near_map = np.zeros(depth.shape, dtype=bool)
    far_map = np.zeros(depth.shape, dtype=bool)
    near_map[v[support], u[support]] = True
    far_map[v[far], u[far]] = True
    groups, n = connected_components(near_map)
    if not n:
        return False
    counts = np.bincount(groups.ravel())[1:]
    largest = groups == (int(np.argmax(counts))+1)
    if largest.sum() < .80*support.sum():
        return False
    # Adjacent pixels on the same continuous surface have similar metric Z.
    contacts = 0
    for axis in (0, 1):
        a, b = [slice(None)]*2, [slice(None)]*2
        a[axis], b[axis] = slice(None, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        with np.errstate(invalid="ignore"):
            similar = np.abs(depth[a]-depth[b]) <= .20
        contacts += int(np.count_nonzero(similar & (
            (largest[a]&far_map[b]) | (far_map[a]&largest[b]))))
    return contacts >= 3


class World:
    def __init__(self, scene, settings, sensor, identity=None):
        self.scene, self.identity = scene, identity
        self.object_policy = evidence_policy(settings)
        self.sam31_range_counts = Counter()
        self.object_depth_limit = sensor.get("depth_max_m", 10.)
        self.grid = Grid(settings["cell_m"], settings["floor_bin_m"], sensor["radius_m"])
        self.observations, self.nodes, self.edges, self.entities = {}, {}, {}, {}
        self.relations, self.hypotheses = [], []
        self.node_buckets = defaultdict(list)
        self.outgoing = defaultdict(list)

    def observe(self, frame, pose, camera, rgb, depth, *, usable=True, missing_depth_background=0.):
        self.observations[frame] = {"position": pose["position"], "rotation_xyzw": pose["rotation_xyzw"],
                                    "camera": camera, "rgb": rgb, "depth": depth, "timestamp": timestamp(),
                                    "usable": usable, "missing_depth_background": missing_depth_background}

    def nearest(self, point, within=.37):
        kx, ky, kz = self.grid.key(point)
        reach = int(np.ceil(within / self.grid.cell_m))
        near = [ident for dx in range(-reach, reach + 1) for dy in (-1, 0, 1)
                for dz in range(-reach, reach + 1) for ident in self.node_buckets.get((kx + dx, ky + dy, kz + dz), ())
                if abs(self.nodes[ident]["position"][1] - point[1]) < .26
                and dist(point, self.nodes[ident]["position"]) <= within
                and all(self.grid.state(p) == "free"
                        for p in clearance(point, self.nodes[ident]["position"], self.grid.radius_m))]
        return min(near, key=lambda ident: (dist(point, self.nodes[ident]["position"]), ident)) if near else None

    def node(self, point, frame, kind="waypoint"):
        matched = self.nearest(point, .22)
        if matched:
            row = self.nodes[matched]
            if frame not in row["evidence_refs"]:
                row["evidence_refs"].append(frame)
            row["visits"] += 1
            if kind == "portal":
                row["kind"] = kind
            return matched
        ident = f"n{len(self.nodes):05}"
        self.nodes[ident] = {"kind": kind, "position": list(point), "visits": 1,
                             **facts([frame], "executed_pose")}
        self.node_buckets[self.grid.key(point)].append(ident)
        return ident

    def connect(self, start, end, path, frames):
        if start == end or length(path) < .18:
            return
        points = [self.nodes[start]["position"], *path[1:-1], self.nodes[end]["position"]]
        points = [p for i, p in enumerate(points) if not i or dist(points[i-1], p) > .015]
        if len(points) < 2:
            return
        ident = f"{start}>{end}"
        if ident in self.edges:
            row = self.edges[ident]
            row["evidence_refs"] = sorted(set(row["evidence_refs"]) | set(frames))
            row["traversals"] += 1
            return
        self.edges[ident] = {"from": start, "to": end, "length_m": length(points), "polyline": points,
                             "start_tangent_xyz": vector(*points[:2]).tolist(),
                             "end_tangent_xyz": vector(*points[-2:]).tolist(),
                             "traversals": 1, **facts(frames, "executed_motion")}
        self.outgoing[start].append(ident)
        if self.nodes[start]["kind"] == "waypoint" and len(self.outgoing[start]) >= 3:
            self.nodes[start]["kind"] = "junction"

    def entity(self, category, kind, frame, position, source, confidence, attributes=None, anchor=None):
        category = category.strip().lower()
        detector_source = source in {"sam31_rgbd", "yoloe_rgbd"}
        modern = detector_source
        candidates = []
        # The offline graph starts from individual mask nodes, not an
        # irreversible greedy pre-clustering of visible-surface centers.
        raw_mask = source == "sam31_rgbd" and kind == "landmark"
        for ident, row in (() if raw_mask else self.entities.items()):
            if (row["kind"], row["source"]) != (kind, source):
                continue
            if not modern and row["category"] != category:
                continue
            if detector_source and frame in row["views"]: continue
            if position is not None and row["position"] is not None:
                gap=dist(position,row["position"])
                if modern:
                    if gap > .50:  # existing hard limit; check before per-observation work
                        continue
                    current = attributes or {}
                    if any(landmark_hint_conflict(current, o["values"]) for o in row["attributes"]):
                        continue
                    for observed in row["attributes"]:
                        previous = observed["values"]
                        other = previous.get("center_xyz")
                        if other is None:
                            other = row["position"]
                        same_label = previous.get("category", row["category"]) == category
                        if category == UNLABELED:
                            # Agreeing Qwen inventory and SAM text observations may
                            # corroborate a small object, but only with strong
                            # *bilateral* measured overlap; never a proximity-only
                            # merge. Large furniture and automatic masks retain
                            # the conservative measured-surface requirement.
                            hint = current.get("discovery_category")
                            if (hint and hint == previous.get("discovery_category")
                                    and hint not in LARGE_OBJECTS
                                    and current.get("proposal_source") == previous.get("proposal_source") == "text"
                                    and not any(v.get("possible_reflection") or v.get("possible_reflection_hint")
                                                for v in (current, previous))
                                    and supported(current, self.object_policy)
                                    and supported(previous, self.object_policy)
                                    and dist(position, other) <= .10):
                                boxes = [np.asarray(v["bounds_xyz"]) for v in (current, previous)]
                                if all(np.linalg.norm(b[1]-b[0]) <= .60 for b in boxes):
                                    rank = geometry_match(position, boxes[0], other, boxes[1], same_label=True)
                                    if rank is not None and rank[0] == 0:
                                        candidates.append((rank, ident))
                                        continue
                            if not strong_surface_match(observed_voxels(current), observed_voxels(previous)):
                                continue
                            same_label = False
                        if source == "sam31_rgbd" and (category in LARGE_OBJECTS or
                                row["category"] in LARGE_OBJECTS or previous.get("category") in LARGE_OBJECTS):
                            # Never irreversibly associate large furniture by a
                            # bounding box or a competing category. Keep fragments
                            # until actual surface support or later group review.
                            if not same_label or not strong_surface_match(
                                    observed_voxels(current), observed_voxels(previous)):
                                continue
                        if not same_label and not (supported(current, self.object_policy) and
                                                   supported(previous, self.object_policy)):
                            continue
                        rank = geometry_match(position, current.get("bounds_xyz"), other,
                                              previous.get("bounds_xyz"), same_label=same_label)
                        if rank is not None:
                            candidates.append((rank, ident))
                elif gap<.50:
                    candidates.append((gap,ident))
            elif kind == "room" and anchor and any(
                    dist(self.nodes[node]["position"], self.nodes[anchor]["position"]) <= 2.0
                    for node in row["anchors"]):
                candidates.append((0., ident))
            elif not detector_source and position is None and anchor and anchor in row["anchors"]:
                candidates.append((0., ident))
        ident = min(candidates)[1] if candidates else f"s{len(self.entities):05}"
        if ident not in self.entities:
            self.entities[ident] = {"category": category, "kind": kind, "position": position, "anchors": [],
                                    "attributes": [], "views": [],
                                    **facts([frame], source, confidence,
                                            "inferred" if source in {"teacher", "depth_constriction"} else "observed")}
        row = self.entities[ident]
        if frame not in row["evidence_refs"]:
            row["evidence_refs"].append(frame)
        if anchor and anchor not in row["anchors"]:
            row["anchors"].append(anchor)
        if frame not in row["views"]:
            row["views"].append(frame)
        values = dict(attributes or {})
        if modern:
            values.update(category=category, confidence=confidence)
        observation = {"values": values, "frame": frame}
        if observation not in row["attributes"]:
            row["attributes"].append(observation)
        row["confidence"] = max(row["confidence"], confidence)
        if detector_source and position is not None:
            centers=[a["values"]["center_xyz"] for a in row["attributes"] if a["values"].get("center_xyz") is not None]
            if centers:
                row["position"]=np.median(np.asarray(centers),axis=0).tolist()
            row["instance_observations"]=len(set(row["views"]))
        if modern:
            row["category"], row["confidence"], row["detector_evidence"] = summarize_observations(
                row["attributes"], self.object_policy)
        return ident

    def sam31_range_report(self):
        """Counts describe detections, not unique physical instances."""
        limit = self.object_policy["sam31_max_range_m"]
        min_area = self.object_policy["min_mask_area_fraction"]
        return {"protocol": "sam31_mask_area_depth_v3" if limit is None or min_area else "sam31_near_range_v2",
                "max_range_m": limit, "distance_limit_applied": limit is not None,
                "min_mask_area_fraction": min_area,
                "min_depth_fraction": self.object_policy["min_depth_fraction"],
                "min_depth_pixels": self.object_policy["min_depth_pixels"],
                "counts": dict(self.sam31_range_counts)}

    def detect(self, response, frame, depth, camera, anchor, *, source="sam31_rgbd",
               near_range_only=True, depth_support=None, rgb_size=None):
        """Fuse masks using mapping-only area, depth and optional legacy range gates.

        Live instruction grounding may retain visual-only hints (not map entities).
        Do not crop the RGB or truncate geometric/range sensing. Re-evaluate each
        raw detector mask against its own depth image, even on a cache hit.
        """
        depth = np.asarray(depth).squeeze()
        h, w = depth.shape
        filter_range = source == "sam31_rgbd" and near_range_only
        limit = self.object_policy["sam31_max_range_m"]
        area_threshold = self.object_policy["min_mask_area_fraction"] if filter_range else 0.
        if area_threshold and (rgb_size is None or len(rgb_size) != 2 or
                any(type(n) is not int or n <= 0 for n in rgb_size)):
            raise ValueError("SAM area filtering requires the actual RGB image size")
        report = {"accepted_categories": [], "rejected": []}

        def reject(item, reason, **details):
            self.sam31_range_counts[reason] += 1
            report["rejected"].append({"category": item["category"], "reason": reason,
                **({"experiment_mask_id": item["experiment_mask_id"]} if "experiment_mask_id" in item else {}), **details})

        candidates = []
        for item in response["detections"]:
            polygon = item["polygon"]
            if len(polygon) < 3:
                if filter_range:
                    reject(item, "invalid_mask")
                continue
            area_info = {}
            if area_threshold:
                area_pixels, fraction = rgb_mask_area(polygon, rgb_size)
                area_info = {"mask_rgb_pixels": area_pixels, "mask_rgb_area_fraction": fraction,
                             "rgb_width": rgb_size[0], "rgb_height": rgb_size[1]}
                if fraction < area_threshold:
                    reject(item, "mask_area_below_threshold", **area_info)
                    continue
            candidates.append((item, area_info))

        # Mask-level containment is only a review trigger, not automatic rejection.
        mirrors, mirror_hints = [], []
        if filter_range:
            for row, _ in candidates:
                if (row["category"].lower() != "mirror" and not (
                        row.get("proposal_source") == "text" and row.get("proposal_hint") == "mirror")) or len(row.get("polygon", [])) < 3:
                    continue
                mask = Image.new("1", (w, h))
                ImageDraw.Draw(mask).polygon([(u*(w-1), v*(h-1)) for u,v in row["polygon"]], fill=1)
                (mirrors if row["category"].lower() == "mirror" else mirror_hints).append(np.asarray(mask, dtype=bool))
        for item, area_info in candidates:
            polygon = item["polygon"]
            mask = Image.new("1", (w, h))
            ImageDraw.Draw(mask).polygon([(u * (w - 1), v * (h - 1)) for u, v in polygon], fill=1)
            v, u = np.where(mask)
            values = depth[v, u]
            valid = np.isfinite(values) & (values > .15) & (
                values < (self.object_depth_limit if filter_range else 6.))
            center = None
            bounds = None
            surface = None
            graph_surface = None
            median_range = None
            median_near_range = None
            range_details = {}
            partial_rescue = False
            if filter_range and depth_support is not None:
                valid, range_details, problem = depth_support(depth, v, u, valid, camera, self.object_policy)
                median_range = range_details.get("median_range_m")
                if problem:
                    reject(item, problem, **range_details)
                    continue
            elif filter_range and limit is None:
                # Remove only the artificial radial cutoff. Keep sensor bounds,
                # the existing depth outlier rule and minimum metric support.
                if not valid.any():
                    reject(item, "no_valid_depth", mask_pixels=len(u), valid_depth_pixels=0)
                    continue
                measured = int(valid.sum())
                ranges = values[valid] * np.sqrt(
                    1. + ((u[valid] - camera["cx"]) / camera["fx"])**2
                    + ((v[valid] - camera["cy"]) / camera["fy"])**2)
                median_range = float(np.median(ranges))
                range_details = {"distance_limit_applied": False,
                                 "median_range_m": median_range, "median_mask_range_m": median_range,
                                 "mask_pixels": len(u), "valid_depth_pixels": measured}
                median = float(np.median(values[valid]))
                valid &= np.abs(values - median) < max(.25, .17 * median)
                if (valid.sum() < self.object_policy["min_depth_pixels"] or
                        valid.sum() / max(1, len(u)) < self.object_policy["min_depth_fraction"]):
                    reject(item, "insufficient_depth_support",
                           depth_supported_pixels=int(valid.sum()),
                           depth_supported_fraction=float(valid.sum() / max(1, len(u))),
                           **range_details)
                    continue
            elif filter_range:
                if not valid.any():
                    reject(item, "no_valid_depth", mask_pixels=len(u), valid_depth_pixels=0)
                    continue
                # Habitat depth is optical-axis Z, not camera-to-point distance.
                # Evaluate the calibrated 3-D ray length for every valid mask pixel.
                # A large object may cross the 3 m boundary: keep its near surface
                # instead of rejecting the whole mask because its overall median is far.
                measured = int(valid.sum())
                valid_indices = np.flatnonzero(valid)
                ranges = values[valid] * np.sqrt(
                    1. + ((u[valid] - camera["cx"]) / camera["fx"])**2
                    + ((v[valid] - camera["cy"]) / camera["fy"])**2)
                near = ranges <= limit
                near_count = int(near.sum())
                far_count = measured - near_count
                median_range = float(np.median(ranges))
                near_fraction = near_count / max(1, len(u))
                range_details = {
                    "median_range_m": median_range,
                    "median_mask_range_m": median_range,
                    "median_near_range_m": float(np.median(ranges[near])) if near_count else None,
                    "near_range_pixels": near_count,
                    "far_range_pixels": far_count,
                    "near_range_fraction": near_fraction,
                    "mask_pixels": len(u),
                    "valid_depth_pixels": measured,
                }
                if near_count == 0:
                    reject(item, "out_of_range", **range_details)
                    continue

                # Keep only in-range pixels for 3-D localization. The far part of
                # the same segmented object remains visible to SAM but cannot pull
                # the entity center or bounds outside the trusted mapping range.
                far = np.zeros_like(valid)
                far[valid_indices] = ~near
                valid[valid_indices] = near
                median_near_range = float(np.median(ranges[near]))
                median = float(np.median(values[valid]))
                valid &= np.abs(values - median) < max(.25, .17 * median)
                if (valid.sum() < self.object_policy["min_depth_pixels"]
                        or valid.sum() / max(1, len(u)) < self.object_policy["min_depth_fraction"]):
                    partial_rescue = (item["category"].lower() in LARGE_OBJECTS | {UNLABELED}
                                      and valid.sum() >= self.object_policy["min_depth_pixels"]
                                      and _continuous_partial_surface(depth, v, u, valid, far, len(u)))
                    if not partial_rescue:
                        reject(item, "insufficient_near_depth_support",
                               depth_supported_pixels=int(valid.sum()),
                               depth_supported_fraction=float(valid.sum() / max(1, len(u))),
                               **range_details)
                        continue
            if valid.sum() >= 3:
                # For legacy/unrestricted calls retain the original depth logic.
                if not filter_range:
                    median = np.median(values[valid])
                    valid &= np.abs(values - median) < max(.25, .17 * median)
                if valid.sum() >= 3:
                    support = camera_points(u[valid], v[valid], values[valid], camera)
                    center = np.median(support, axis=0).tolist()
                    bounds = np.quantile(support, [.05,.95], axis=0).tolist()
                    if source == "sam31_rgbd" and item["category"].lower() in VOXEL_CATEGORIES | {UNLABELED}:
                        surface = encode_surface(support)
                    if (source == "sam31_rgbd"
                            and item["category"].lower() not in {"door", "doorway"}):
                        graph_surface = encode_surface(support, GRAPH_VOXEL_M)
                        if not surface:
                            surface = encode_surface(support)
            # Fail closed for mapping: no unlocalized entities from SAM masks.
            if filter_range and center is None:
                reject(item, "insufficient_depth_support" if limit is None else "insufficient_near_depth_support",
                       mask_pixels=len(u), depth_supported_pixels=int(valid.sum()), median_range_m=median_range)
                continue
            cat = item["category"].lower()
            kind = "portal" if cat in {"door", "doorway"} else "landmark"
            self.entity(cat, kind, frame, center, source, item["confidence"],
                        attributes={"polygon":polygon,"depth_supported_pixels":int(valid.sum()),"mask_pixels":len(u),
                                    **area_info,
                                    "confidence":item["confidence"],"center_xyz":center,"bounds_xyz":bounds,
                                    "from_detection_cap":bool(item.get("from_detection_cap")),
                                    **{k:item[k] for k in ("landmark_proposal","discovery_category","discovery_instance","experiment_mask_id") if k in item},
                                    **({"proposal_source":item["proposal_source"]} if item.get("proposal_source") else {}),
                                    # Separate from category/alternative_categories: these are
                                    # hints for later semantic review, not fusion votes.
                                    **({"proposal_hint":item["proposal_hint"],
                                        "proposal_alternatives":item.get("proposal_alternatives", [])}
                                       if item.get("proposal_source") == "text" and item.get("proposal_hint") else {}),
                                    **({SURFACE_FIELD: surface} if surface else {}),
                                    **({GRAPH_FIELD: graph_surface} if graph_surface else {}),
                                    **({"depth_quality":range_details,"median_range_m":median_range,
                                         "median_mask_range_m":range_details.get("median_mask_range_m")}
                                        if filter_range and depth_support is not None else {}),
                                    **({"median_range_m":median_range,
                                        "median_mask_range_m":range_details.get("median_mask_range_m"),
                                        "distance_limit_applied":False}
                                       if filter_range and depth_support is None and limit is None else {}),
                                    **({"median_range_m":median_range,
                                        "median_near_range_m":median_near_range,
                                        "near_range_pixels":range_details.get("near_range_pixels", 0),
                                        "far_range_pixels":range_details.get("far_range_pixels", 0),
                                        "near_range_fraction":range_details.get("near_range_fraction", 0.),
                                        "partial_range_rescue":partial_rescue,
                                        "median_mask_range_m":range_details.get("median_mask_range_m")}
                                       if filter_range and depth_support is None and limit is not None else {}),
                                    **({"camera_xyz":camera["position"],
                                        "raw_category":item.get("raw_category",cat),
                                        "alternative_categories":item.get("alternative_categories", []),
                                        "possible_reflection":bool(cat != "mirror" and len(u) and
                                            any(m[v,u].mean() >= .80 for m in mirrors)),
                                        # Unverified SAM hints schedule visual review, not geometry exclusion.
                                        "possible_reflection_hint":bool(item.get("proposal_hint") != "mirror" and len(u) and
                                            any(m[v,u].mean() >= .80 for m in mirror_hints))})},anchor=anchor)
            report["accepted_categories"].append(cat)
            if filter_range:
                self.sam31_range_counts["accepted"] += 1
                if partial_rescue:
                    self.sam31_range_counts["accepted_partial_range_rescue"] += 1
                if item.get("from_detection_cap"):
                    self.sam31_range_counts["accepted_from_detection_cap"] += 1
                if range_details.get("far_range_pixels", 0) > 0:
                    self.sam31_range_counts["accepted_partial_range"] += 1
        return report

    def mark_constriction(self, a, center, b, frame):
        incoming, outgoing = vector(a, center), vector(center, b)
        if abs(signed_turn(incoming, outgoing)) > 35 or abs(a[1] - b[1]) > .17:
            return
        axis = incoming + outgoing
        normal = np.array([-axis[2], 0., axis[0]])
        norm = np.linalg.norm(normal)
        if norm < .2:
            return
        normal /= norm

        def side_width(point, side):
            for offset in np.arange(.24, 1.15, .12):
                status = self.grid.state(np.asarray(point) + side * offset * normal)
                if status != "free":
                    return (float(offset), status)
            return (1.15, "free")

        left, right = (side_width(center, side) for side in (-1, 1))
        if (left[1] != "occupied" or right[1] != "occupied" or left[0] + right[0] > 1.20
                or any(sum(side_width(point, side)[0] for side in (-1, 1)) < left[0] + right[0] + .36
                       for point in (a, b))):
            return
        node = self.nearest(center, .26)
        if node:
            self.entity("narrow passage", "portal", frame, list(center), "depth_constriction", .65, anchor=node)
            if self.nodes[node]["kind"] == "waypoint":
                self.nodes[node]["kind"] = "portal"
                self.nodes[node]["kind_evidence"] = "depth_constriction"

    def edge_events(self, edge, include_teacher=True):
        path = edge["polyline"]
        edge_len = edge["length_m"]
        events = []

        def add(kind, arc, refs, *, entity=None, side=None, angle=None, labels=None, confidence=1.,
                source="executed_motion", status="observed", ref_heading=None, entity_kind=None):
            tangent = edge["start_tangent_xyz"] if ref_heading is None else ref_heading
            events.append({"type": kind, "s_m": arc, "entity_id": entity, "side": side, "angle_deg": angle,
                           "labels": labels or [], "reference_tangent_xyz": tangent, "entity_kind": entity_kind,
                           **facts(refs, source, confidence, status)})

        arc = 0.
        for a, b, c in zip(path, path[1:], path[2:]):
            arc += dist(a, b)
            incoming, outgoing = vector(a, b), vector(b, c)
            angle = signed_turn(incoming, outgoing)
            if abs(angle) >= 30:
                add("turn", arc, edge["evidence_refs"], side=direction(angle), angle=angle,
                    ref_heading=incoming.tolist())
        change = path[-1][1] - path[0][1]
        if abs(change) >= .28:
            add("ascend" if change > 0 else "descend", edge_len, edge["evidence_refs"])
        if self.nodes[edge["to"]]["kind"] == "junction":
            add("reach_junction", edge_len, edge["evidence_refs"])
        for ident, item in self.entities.items():
            if not include_teacher and item["source"] == "teacher":
                continue
            labels = [item["category"]]
            for attribute in item["attributes"]:
                if include_teacher or attribute.get("source") != "teacher":
                    labels.extend(attribute["values"].get(key) for key in ("alias", "category")
                                  if attribute["values"].get(key))
            spec = {"entity": ident, "entity_kind": item["kind"], "labels": list(dict.fromkeys(labels)),
                    "confidence": item["confidence"],
                    "source": item["source"], "status": item["status"]}
            refs = item["evidence_refs"] + edge["evidence_refs"]
            if item["kind"] == "room":
                before, after = (edge[key] in item["anchors"] for key in ("from", "to"))
                if before != after:
                    if item["source"] != "verified_threshold":
                        spec["status"] = "inferred"
                    add("enter_region" if after else "exit_region", edge_len if after else 0., refs, **spec)
            if item["position"] is None:
                continue
            match = projection(item["position"], path)
            if match is None:
                continue
            offset, along, side, elevation = match
            if elevation > 2.0 or offset > 1.7:
                continue
            if item["kind"] == "portal" and offset <= .37 and .12 < along <= edge_len:
                if item["source"] != "verified_threshold":
                    spec["status"] = "inferred"  # Seeing a door surface does not verify an open threshold.
                add("cross_portal", along, refs, side=side, **spec)
            elif .08 < along < edge_len - .08:
                add("pass_landmark", along, refs, side=side, **spec)
            elif along >= edge_len - .08:
                add("approach_landmark", edge_len, refs, side=side, **spec)
        return sorted(events, key=lambda event: (event["s_m"], event["type"], event["entity_id"] or ""))

    def save(self, root, budget, provenance):
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        occupancy = root / "occupancy.json"
        write_json(occupancy, self.grid.as_dict())
        edges = {ident: dict(row, events=self.edge_events(row)) for ident, row in self.edges.items()}
        data = {"schema_version": VERSION, "coordinates": COORDINATES, "scene": self.scene,
                "scene_identity": self.identity, "teacher_tasks": budget, "provenance": provenance,
                "occupancy": {"path": occupancy.name, "sha256": file_digest(occupancy)},
                "observation_root": "..", "observations": self.observations, "nodes": self.nodes, "edges": edges,
                "entities": self.entities, "relations": self.relations, "hypotheses": self.hypotheses,
                "coverage": {"observed_free_area_m2": self.grid.area(), "directed_edges": len(edges),
                             "reverse_verified_edges": sum(f"{e['to']}>{e['from']}" in edges for e in edges.values()),
                             "visited_nodes": len(self.nodes), "observations": len(self.observations)}}
        validate(data)
        write_json(root / "map.json", data)

    @classmethod
    def load(cls, path):
        path = Path(path)
        data = read_json(path)
        validate(data)
        occupancy = relpath(path.parent, data["occupancy"]["path"])
        if file_digest(occupancy) != data["occupancy"]["sha256"]:
            raise ValueError("occupancy fingerprint mismatch")
        world = cls(data["scene"], {"cell_m": .2, "floor_bin_m": .7}, {"radius_m": .1}, data["scene_identity"])
        world.grid = Grid.load(read_json(occupancy))
        for key in ("observations", "nodes", "edges", "entities", "relations", "hypotheses"):
            setattr(world, key, data[key])
        for ident, row in world.nodes.items():
            world.node_buckets[world.grid.key(row["position"])].append(ident)
        for ident, row in world.edges.items():
            world.outgoing[row["from"]].append(ident)
        return world


def validate(data):
    if data["schema_version"] != VERSION or data["coordinates"] != COORDINATES:
        raise ValueError("invalid map schema version or coordinate frame")
    observations, nodes, entities = (data[k] for k in ("observations", "nodes", "entities"))

    def position(value):
        return isinstance(value, list) and len(value) == 3 and all(isfinite(v) for v in value)

    def evidence(row):
        if (not row["evidence_refs"] or not set(row["evidence_refs"]) <= observations.keys()
                or not 0 <= row["confidence"] <= 1 or not row["timestamp"] or not row["source"]
                or row["status"] not in {"observed", "inferred", "unknown", "hypothesized", "blocked"}):
            raise ValueError("invalid evidence, confidence, provenance or status")

    for row in observations.values():
        if not position(row["position"]) or len(row["rotation_xyzw"]) != 4 or not all(
                isfinite(v) for v in row["rotation_xyzw"]):
            raise ValueError("invalid observation pose")
    for node in nodes.values():
        evidence(node)
        if node["kind"] not in {"waypoint", "portal", "junction", "goal_viewpoint", "frontier"} or not position(node["position"]):
            raise ValueError("invalid navigation node")
    for item in entities.values():
        evidence(item)
        if (item["kind"] not in {"room", "portal", "landmark"} or not item["category"]
                or not set(item["anchors"]) <= nodes.keys()
                or not set(item["views"]) <= observations.keys()
                or (item["position"] is not None and not position(item["position"]))):
            raise ValueError("invalid semantic entity")
    for row in data["relations"] + data["hypotheses"]:
        evidence(row)
        if any(ref not in entities and ref not in nodes for ref in row["entities"]):
            raise ValueError("invalid hypothesis reference")
    for ident, edge in data["edges"].items():
        evidence(edge)
        a, b = edge["from"], edge["to"]
        points = edge["polyline"]
        if (ident != f"{a}>{b}" or a == b or a not in nodes or b not in nodes or len(points) < 2
                or not all(map(position, points)) or edge["length_m"] <= 0
                or abs(edge["length_m"] - length(points)) > 1e-5
                or dist(points[0], nodes[a]["position"]) > .02 or dist(points[-1], nodes[b]["position"]) > .02
                or not position(edge["start_tangent_xyz"]) or not position(edge["end_tangent_xyz"])):
            raise ValueError("invalid directed geometry")
        previous = -1.
        for event in edge["events"]:
            evidence(event)
            if (event["type"] not in EVENTS or not max(previous, 0.) <= event["s_m"] <= edge["length_m"]
                    or event["entity_id"] is not None and event["entity_id"] not in entities
                    or event["side"] not in {None, "left", "right", "straight", "back"}
                    or not position(event["reference_tangent_xyz"])):
                raise ValueError("invalid event range, order or entity")
            previous = event["s_m"]


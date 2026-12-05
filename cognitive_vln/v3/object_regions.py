"""Bind objects to semantic floor cells by their own metric position.

Room ownership is independent of camera stations, visible navigation landings,
object class and navigability of the object's footprint. No geometry is changed.
"""
from collections import Counter

import numpy as np
from scipy.spatial import cKDTree


PROTOCOL = "object_position_region_cells_v1"
MAX_NEARBY_M = 1.2
BOUNDARY_MARGIN_M = .15
MAX_OBJECT_HEIGHT_M = 3.0
FLOOR_TOLERANCE_M = .20
FLOOR_AMBIGUITY_M = .30


class ObjectRegionIndex:
    """Index existing GPT-labelled leaf cells; never extend their boundaries."""

    def __init__(self, regions, floors):
        by_floor = {f.id: f for f in floors}
        self.entries = []
        for rid, region in sorted(regions.items()):
            floor = by_floor.get(region.get("floor"))
            if floor is None:
                continue
            cells = sorted({tuple(c) for c in region.get("cells", [])
                            if floor.contains(tuple(c))})
            if not cells:
                continue
            indices = np.asarray(cells, dtype=int)
            # Use the physical grid cells, not the potentially sparse graph nodes.
            xy = (indices + floor.origin + .5) * floor.cell
            heights = (np.asarray(floor.heights[tuple(indices.T)], dtype=float)
                       if floor.heights is not None else np.full(len(cells), floor.y))
            heights = np.where(np.isfinite(heights), heights, floor.y)
            self.entries.append((rid, floor, cells, {c: i for i, c in enumerate(cells)},
                                 xy, heights, cKDTree(xy)))

    def locate(self, position):
        p = np.asarray(position, dtype=float)
        if p.shape != (3,) or not np.isfinite(p).all():
            return None, {"method": "no_position", "candidates": []}
        xz = p[[0, 2]]
        candidates = []
        for rid, floor, cells, lookup, xy, heights, tree in self.entries:
            # Same XZ on different storeys must not be confused. The object's
            # centre can be above the ground (e.g. a television or ceiling lamp).
            direct = lookup.get(floor.index(p))
            nearby = np.asarray(tree.query_ball_point(xz, MAX_NEARBY_M), dtype=int)
            valid = nearby[(heights[nearby] <= p[1] + FLOOR_TOLERANCE_M)
                           & (p[1] - heights[nearby] <= MAX_OBJECT_HEIGHT_M)]
            if not len(valid):
                continue
            hit = direct is not None and direct in valid
            best = direct if hit else min(valid, key=lambda i: (
                float(np.linalg.norm(xy[i] - xz)), abs(p[1] - heights[i]), int(i)))
            candidates.append({"region": rid, "floor": floor.id,
                "cell": list(cells[best]), "distance_m": 0.0 if hit else float(np.linalg.norm(xy[best] - xz)),
                "ground_y_m": float(heights[best]), "height_gap_m": abs(float(p[1] - heights[best])),
                "direct": bool(hit)})
        if not candidates:
            return None, {"method": "no_region_support", "candidates": []}
        # Prefer the closest height-compatible underlying layer. Within one
        # layer, exact cell ownership wins over a nearby cell, regardless of
        # the height of the furniture or the viewer's location.
        floor_gaps = {}
        for c in candidates:
            f = c["floor"]
            floor_gaps[f] = min(floor_gaps.get(f, float("inf")), c["height_gap_m"])
        best_gap = min(floor_gaps.values())
        plausible = [c for c in candidates if floor_gaps[c["floor"]] <= best_gap + FLOOR_AMBIGUITY_M]
        direct = [c for c in plausible if c["direct"]]
        ranked = sorted(direct or plausible, key=lambda c: (c["distance_m"], c["height_gap_m"], c["region"]))
        best = ranked[0]
        ambiguous = len(ranked) > 1 and ranked[1]["distance_m"] - best["distance_m"] < BOUNDARY_MARGIN_M
        method = "ambiguous" if ambiguous else "position_cell" if best["direct"] else "nearby_region_cell"
        # Store only compact evidence, never a new inferred region polygon.
        audit = {"method": method, "candidates": [
            {**c, "distance_m": round(c["distance_m"], 3), "height_gap_m": round(c["height_gap_m"], 3)}
            for c in ranked[:3]]}
        return (None if ambiguous else best["region"]), audit

    def bind(self, entity):
        entity["region"], entity["region_binding"] = self.locate(entity.get("position"))
        return entity["region"]


def bind_object_regions(data, floors):
    """Recompute ownership after any region partition or object replay."""
    index = ObjectRegionIndex(data["semantic"]["regions"], floors)
    counts = Counter()
    for obj in data["semantic"]["entities"].values():
        if obj.get("status") == "rejected":
            continue
        index.bind(obj)
        counts[obj["region_binding"]["method"]] += 1
    data["source"]["object_region_binding_protocol"] = PROTOCOL
    data.setdefault("semantic_observation_audit", {})["object_region_binding"] = {
        "counts": dict(sorted(counts.items())), "max_nearby_m": MAX_NEARBY_M,
        "boundary_margin_m": BOUNDARY_MARGIN_M,
        "max_object_height_m": MAX_OBJECT_HEIGHT_M,
        "floor_tolerance_m": FLOOR_TOLERANCE_M,
        "floor_ambiguity_m": FLOOR_AMBIGUITY_M,
    }

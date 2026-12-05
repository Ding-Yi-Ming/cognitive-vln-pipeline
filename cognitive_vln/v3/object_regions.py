"""Bind objects to semantic floor cells by their own metric position.

Room ownership is independent of camera stations, visible navigation landings,
object class and navigability of the object's footprint. No geometry is changed.
"""
from collections import Counter, defaultdict

import numpy as np
from scipy.spatial import cKDTree

from .region_footprints import build_region_footprints, PROTOCOL as FOOTPRINT_PROTOCOL


PROTOCOL = "object_position_region_cells_v3"
MAX_NEARBY_M = 1.2
BOUNDARY_MARGIN_M = .15
MAX_OBJECT_HEIGHT_M = 3.0
FLOOR_TOLERANCE_M = .20
FLOOR_AMBIGUITY_M = .30


class ObjectRegionIndex:
    """Index GPT-labelled navigation cells and independent physical footprints."""

    def __init__(self, regions, floors):
        by_floor = {f.id: f for f in floors}
        self.entries = []
        self.physical = {}
        self.floor_claimed = defaultdict(set)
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
            if region.get("physical_footprint_protocol")==FOOTPRINT_PROTOCOL:
                self.physical[rid]=({tuple(c) for c in region.get("physical_cells",[])},
                                    {tuple(c) for c in region.get("physical_boundary_cells",[])})
                owned,boundary=self.physical[rid]
                self.floor_claimed[floor.id].update(owned|boundary)

    def locate(self, position):
        p = np.asarray(position, dtype=float)
        if p.shape != (3,) or not np.isfinite(p).all():
            return None, {"method": "no_position", "candidates": []}
        xz = p[[0, 2]]
        candidates = []
        for rid, floor, cells, lookup, xy, heights, tree in self.entries:
            # Same XZ on different storeys must not be confused. The object's
            # centre can be above the ground (e.g. a television or ceiling lamp).
            cell=tuple(int(v) for v in floor.index(p))
            # An unobserved, hazardous or disconnected cell does not become
            # a room merely by being near traversable cells across a wall.
            if floor.id in self.floor_claimed and cell not in self.floor_claimed[floor.id]:
                continue
            direct = lookup.get(cell)
            owned,boundary=self.physical.get(rid,((),()))
            physical_type=("boundary" if cell in boundary else "interior"
                           if cell in owned and direct is None else None)
            # A measured point in a known physical room footprint may be far
            # from traversable cells. Ground height still selects its storey.
            nearby = (np.arange(len(cells),dtype=int) if physical_type else
                      np.asarray(tree.query_ball_point(xz, MAX_NEARBY_M + floor.cell / 2**.5), dtype=int))
            valid = nearby[(heights[nearby] <= p[1] + FLOOR_TOLERANCE_M)
                           & (p[1] - heights[nearby] <= MAX_OBJECT_HEIGHT_M)]
            if not len(valid):
                continue
            hit = direct is not None and direct in valid
            def distance(i):
                return float(np.linalg.norm(np.maximum(np.abs(xy[i] - xz) - floor.cell/2, 0.)))
            best = direct if hit else min(valid, key=lambda i: (
                distance(i), abs(p[1] - heights[i]), int(i)))
            if not physical_type and distance(best) > MAX_NEARBY_M:
                continue
            candidate={"region": rid, "floor": floor.id,
                "cell": list(cell) if physical_type else [int(v) for v in cells[best]],
                "distance_m": 0.0 if hit or physical_type else distance(best),
                "ground_y_m": float(heights[best]), "height_gap_m": abs(float(p[1] - heights[best])),
                "direct": bool(hit or physical_type)}
            if physical_type:
                candidate.update(physical_support=physical_type, navigation_distance_m=round(distance(best),3),
                                 navigation_cell=[int(v) for v in cells[best]])
            candidates.append(candidate)
        if not candidates:
            return None, {"method": "no_region_support", "candidates": []}
        # Prefer the closest height-compatible underlying layer. Within one
        # layer a direct hit ranks first, but a competing footprint within
        # the boundary margin also requires visual verification.
        floor_gaps = {}
        for c in candidates:
            f = c["floor"]
            floor_gaps[f] = min(floor_gaps.get(f, float("inf")), c["height_gap_m"])
        best_gap = min(floor_gaps.values())
        plausible = [c for c in candidates if floor_gaps[c["floor"]] <= best_gap + FLOOR_AMBIGUITY_M]
        ranked = sorted(plausible, key=lambda c: (c["distance_m"], not c["direct"], c["height_gap_m"], c["region"]))
        best = ranked[0]
        close = [c for c in ranked if c["distance_m"] - best["distance_m"] <= BOUNDARY_MARGIN_M + 1e-9]
        ambiguous = len(close) > 1
        method = ("ambiguous" if ambiguous else "physical_region_cell" if best.get("physical_support")
                  else "position_cell" if best["direct"] else "nearby_region_cell")
        # Preserve every genuinely competing region, not just the first three.
        def compact(c):
            return {**c, "distance_m": round(c["distance_m"], 3), "height_gap_m": round(c["height_gap_m"], 3)}
        audit = {"method": method, "candidates": [compact(c) for c in ranked[:max(3,len(close))]]}
        if ambiguous:
            audit["review_candidates"] = [compact(c) for c in close]
        return (None if ambiguous else best["region"]), audit

    def bind(self, entity):
        region, audit = self.locate(entity.get("position"))
        entity["region"], entity["region_binding"] = region, audit
        # Preserve GPT's decision only for exactly the same spatial evidence and
        # candidate cells. A later partition or moved instance invalidates it.
        review = entity.get("region_binding_review", {})
        choices = region_review_choices(entity)
        if (choices and review.get("signature") == region_review_signature(entity)
                and review.get("region_id") in {c["region"] for c in choices}
                and review.get("evidence_refs") and
                set(review["evidence_refs"]) <= set(entity.get("evidence_refs", []))):
            entity["region"] = review["region_id"]
            audit["method"] = "gpt_boundary_review"
            audit["selected_region"] = entity["region"]
        elif review:
            entity.pop("region_binding_review", None)
        return entity["region"]


def region_review_choices(entity):
    binding = entity.get("region_binding") or {}
    return binding.get("review_candidates", []) if binding.get("method") == "ambiguous" else []


def region_review_signature(entity):
    """Compact identity of the measured point and competing physical cells."""
    return {"position": list(entity["position"]) if entity.get("position") is not None else None,
            "candidates": [{"region":c["region"], "floor":c["floor"], "cell":list(c["cell"])}
                           for c in region_review_choices(entity)]}


def record_region_review(entity, update):
    """A visual verdict may choose only an existing spatial candidate."""
    if "region_id" not in update or update["region_id"] is None:
        return
    choices = region_review_choices(entity)
    refs = update.get("evidence_refs", [])
    if (update["region_id"] not in {c["region"] for c in choices}
            or not refs or not set(refs) <= set(entity.get("evidence_refs", []))):
        raise ValueError("unsupported GPT object region binding")
    entity["region_binding_review"] = {"region_id":update["region_id"],
                                      "signature":region_review_signature(entity),
                                      "evidence_refs":list(refs)}


def bind_object_regions(data, floors, *, require_bound=False):
    """Recompute ownership after any region partition or object replay."""
    regions=data["semantic"]["regions"]
    physical_audit=build_region_footprints(regions,floors,data["semantic"].get("region_groups"))
    index = ObjectRegionIndex(regions, floors)
    data["source"]["region_physical_footprint_protocol"]=FOOTPRINT_PROTOCOL
    data.setdefault("semantic_observation_audit",{})["region_physical_footprints"]=physical_audit
    counts = Counter()
    entities = data["semantic"]["entities"]
    previous = data.setdefault("semantic_observation_audit", {}).get("object_region_binding", {})
    excluded = dict(previous.get("excluded_entities", {}))
    for eid, obj in list(entities.items()):
        if obj.get("status") == "rejected":
            continue
        index.bind(obj)
        method = obj["region_binding"]["method"]
        counts[method] += 1
        if require_bound and obj["region"] is None:
            # Preserve unresolved evidence in the audit, but never expose it as
            # a navigable map object with an invented room assignment.
            excluded[eid] = {"category":obj.get("category"), "position":obj.get("position"),
                             "reason":method, "evidence_refs":obj.get("evidence_refs", []),
                             "candidates":obj["region_binding"].get("candidates", [])}
            del entities[eid]
        else:
            excluded.pop(eid, None)
    data["source"]["object_region_binding_protocol"] = PROTOCOL
    data["semantic_observation_audit"]["object_region_binding"] = {
        "counts": dict(sorted(counts.items())), "max_nearby_m": MAX_NEARBY_M,
        "boundary_margin_m": BOUNDARY_MARGIN_M,
        "max_object_height_m": MAX_OBJECT_HEIGHT_M,
        "floor_tolerance_m": FLOOR_TOLERANCE_M,
        "floor_ambiguity_m": FLOOR_AMBIGUITY_M,
        "require_bound":require_bound,
        "excluded_count":len(excluded), "excluded_entities":excluded,
        "unbound_retained":sum(obj.get("region") is None and obj.get("status")!="rejected"
                               for obj in entities.values()),
    }

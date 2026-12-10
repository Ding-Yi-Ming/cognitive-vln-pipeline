"""Bind objects to semantic floor cells by their own metric position.

Room ownership is independent of camera stations, visible navigation landings,
object class and navigability of the object's footprint. No geometry is changed.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json

from ..mapping.landmark_tiers import is_core_review_category

import numpy as np
from scipy.spatial import cKDTree

from .region_footprints import build_region_footprints, observed_surface_sides, PROTOCOL as FOOTPRINT_PROTOCOL


PROTOCOL = "object_position_region_cells_v5"
FALLBACK_PROTOCOL = "gpt_residual_object_region_v2"
MAX_NEARBY_M = 1.2
BOUNDARY_MARGIN_M = .15
MAX_OBJECT_HEIGHT_M = 3.0
FLOOR_TOLERANCE_M = .20
FLOOR_AMBIGUITY_M = .30
PRIORITY_POLICY = "core_required_secondary_geometry_only_v1"


def priority_region_policy(data):
    return data.get("source", {}).get("object_label_source") == "sam31_fixed"


def core_region_required(row):
    return (row.get("status") != "rejected" and row.get("localization_mode") != "semantic_point_only_v1"
            and is_core_review_category(row.get("category")))


class ObjectRegionIndex:
    """Index GPT-labelled navigation cells and independent physical footprints."""

    def __init__(self, regions, floors):
        by_floor = {f.id: f for f in floors}
        self.entries = []
        self.physical = {}
        self.floor_claimed = defaultdict(set)
        self.partition_signatures = {}
        floor_signatures = {}
        for floor in floors:
            digest=sha256(json.dumps([floor.id,floor.y,floor.cell,list(map(int,floor.origin)),
                                      list(floor.nav.shape)]).encode())
            for mask in (floor.nav,floor.free,floor.occupied,floor.hazard,
                         floor.suspected_hazard,floor.support_boundary,floor.heights):
                if mask is not None:
                    digest.update(mask.tobytes())
            floor_signatures[floor.id]=digest.hexdigest()
        for rid, region in sorted(regions.items()):
            floor = by_floor.get(region.get("floor"))
            if floor is None:
                continue
            cells = sorted({tuple(map(int,c)) for c in region.get("cells", [])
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
            if region.get("physical_footprint_protocol") in {FOOTPRINT_PROTOCOL, "gpt_region_physical_footprints_v1", "gpt_region_physical_footprints_v2"}:
                self.physical[rid]=({tuple(map(int,c)) for c in region.get("physical_cells",[])},
                                    {tuple(map(int,c)) for c in region.get("physical_boundary_cells",[])})
                owned,boundary=self.physical[rid]
                self.floor_claimed[floor.id].update(owned|boundary)
            owned,boundary=self.physical.get(rid,(set(),set()))
            # Local candidates already encode the occupied cell and current
            # contenders. Avoid invalidating a valid individual verdict just
            # because a different object changes a distant physical seam.
            self.partition_signatures[rid]=sha256(json.dumps(
                [floor_signatures[floor.id],rid,cells],
                sort_keys=True).encode()).hexdigest()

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
            if rid in self.physical and cell not in owned and cell not in boundary:
                continue  # never challenge an exclusive, finalized footprint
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
        # layer the only competing claims are genuine unresolved footprint
        # cells. Legacy maps lacking footprints retain proximity fallback.
        floor_gaps = {}
        for c in candidates:
            f = c["floor"]
            floor_gaps[f] = min(floor_gaps.get(f, float("inf")), c["height_gap_m"])
        best_gap = min(floor_gaps.values())
        plausible = [c for c in candidates if floor_gaps[c["floor"]] <= best_gap + FLOOR_AMBIGUITY_M]
        ranked = sorted(plausible, key=lambda c: (c["distance_m"], not c["direct"], c["height_gap_m"], c["region"]))
        best = ranked[0]
        direct = [c for c in ranked if c["direct"]]
        close = direct or [c for c in ranked if c["distance_m"] - best["distance_m"] <= BOUNDARY_MARGIN_M + 1e-9]
        best = close[0]
        # Unresolved seam cells are never silently bound, even when height
        # filtering leaves only one of the room candidates.
        ambiguous = len(close) > 1 or best.get("physical_support")=="boundary"
        method = ("ambiguous" if ambiguous else "physical_region_cell" if best.get("physical_support")
                  else "position_cell" if best["direct"] else "nearby_region_cell")
        # Preserve every genuinely competing region, not just the first three.
        def compact(c):
            return {**c, "distance_m": round(c["distance_m"], 3), "height_gap_m": round(c["height_gap_m"], 3)}
        audit = {"method": method, "candidates": [compact(c) for c in ranked[:max(3,len(close))]]}
        if ambiguous:
            audit["review_candidates"] = [compact(c) for c in close]
            audit["fallback_signature"] = sha256(json.dumps(
                [p.tolist(),audit["review_candidates"],
                 [self.partition_signatures[c["region"]] for c in close]],
                sort_keys=True).encode()).hexdigest()
        return (None if ambiguous else best["region"]), audit

    def unsupported_review_candidates(self, position):
        """Review-only alternatives when XYZ has no exclusive physical owner.

        Nearby room cells are not ownership evidence. Include height-compatible
        alternatives even outside the physical footprint so GPT can inspect
        the actual views rather than silently dropping the landmark.
        """
        p = np.asarray(position, dtype=float)
        if p.shape != (3,) or not np.isfinite(p).all():
            return []
        choices, height_mismatched = [], []
        for rid, floor, cells, lookup, xy, heights, tree in self.entries:
            valid = np.flatnonzero((heights <= p[1] + FLOOR_TOLERANCE_M)
                                   & (p[1] - heights <= MAX_OBJECT_HEIGHT_M))
            compatible = bool(len(valid))
            if not compatible:
                # A high chandelier or an inconsistent centre still needs
                # review. Never treat height-mismatched alternatives as direct hits.
                gaps = np.abs(heights-p[1])
                valid = np.flatnonzero(gaps <= gaps.min()+FLOOR_AMBIGUITY_M)
            distances = np.linalg.norm(np.maximum(np.abs(xy[valid] - p[[0, 2]]) - floor.cell/2, 0.), axis=1)
            i = int(np.argmin(distances))
            best = int(valid[i])
            (choices if compatible else height_mismatched).append({"region":rid,"floor":floor.id,"cell":list(cells[best]),
                            "distance_m":round(float(distances[i]),3),
                            "ground_y_m":float(heights[best]),
                            "height_gap_m":round(abs(float(p[1]-heights[best])),3),
                            "direct":False,"review_only":True,"height_compatible":compatible})
        return sorted(choices or height_mismatched,key=lambda c:(c["distance_m"],c["height_gap_m"],c["region"]))

    def bind(self, entity, *, priority_policy=False):
        region, audit = self.locate(entity.get("position"))
        if priority_policy and core_region_required(entity) and audit["method"] == "no_region_support":
            choices = self.unsupported_review_candidates(entity.get("position"))
            if choices:
                audit["review_candidates"] = choices
                audit["fallback_signature"] = sha256(json.dumps(
                    [entity["position"],choices,
                     [self.partition_signatures[c["region"]] for c in choices]],
                    sort_keys=True).encode()).hexdigest()
        entity["region"], entity["region_binding"] = region, audit
        # The exclusive grid owner always wins. Only the new residual fallback
        # can resolve an otherwise ambiguous individual object; its verdict is
        # invalidated if the point, candidate cells, or partition changes.
        entity.pop("region_binding_review", None)
        fallback=entity.get("object_region_fallback")
        if (region is None and fallback and _valid_fallback(entity,fallback)):
            entity["region"]=fallback["region_id"]
            audit.update(method="gpt_object_region_fallback",selected_region=entity["region"])
        elif fallback:
            entity.pop("object_region_fallback",None)
        return entity["region"]


def region_fallback_choices(entity):
    binding=entity.get("region_binding") or {}
    if entity.get("region") is not None or binding.get("method") not in {"ambiguous","no_region_support"}:
        return []
    return binding.get("review_candidates",[])


def _valid_fallback(entity, record):
    binding=entity.get("region_binding") or {}
    if not isinstance(record,dict):
        return False
    refs=record.get("evidence_refs",[])
    return (record.get("protocol")==FALLBACK_PROTOCOL and
            bool(binding.get("fallback_signature")) and
            record.get("signature")==binding["fallback_signature"] and
            isinstance(record.get("region_id"),str) and
            record["region_id"] in {c["region"] for c in region_fallback_choices(entity)} and
            isinstance(refs,list) and bool(refs) and
            all(isinstance(ref,str) and ref in entity.get("evidence_refs",[]) for ref in refs))


def record_region_fallback(entity, update):
    """Accept only a visual choice for this exact still-unresolved entity."""
    record={"protocol":FALLBACK_PROTOCOL,"region_id":update.get("region_id"),
            "evidence_refs":update.get("evidence_refs",[]),
            "signature":(entity.get("region_binding") or {}).get("fallback_signature")}
    if not _valid_fallback(entity,record):
        raise ValueError("unsupported residual object region verdict")
    entity["object_region_fallback"]=record
    entity["region"]=record["region_id"]
    entity["region_binding"].update(method="gpt_object_region_fallback",
                                    selected_region=record["region_id"])
    entity["region_binding"].pop("requires_gpt_region_review",None)
    return entity["region"]


def bind_object_regions(data, floors, *, require_bound=False):
    """Recompute ownership after any region partition or object replay."""
    regions=data["semantic"]["regions"]
    reviews=data["semantic"].get("region_boundary_reviews",{})
    # Only retain evidence from the immutable captured views of this map.
    refs={f"{fid}:{view}" for fid,frame in data.get("frames",{}).items() for view in frame.get("views",{})}
    valid_reviews={key:r for key,r in reviews.items()
                   if isinstance(r,dict) and r.get("evidence_refs") and
                   isinstance(r["evidence_refs"],list) and
                   all(isinstance(ref,str) and ref in refs for ref in r["evidence_refs"])}
    physical_audit=build_region_footprints(regions,floors,data["semantic"].get("region_groups"),
                                           reviews=valid_reviews,
                                           surface_votes=observed_surface_sides(regions,floors,data["semantic"]["entities"]))
    # Cells no longer matching the current partition must be re-reviewed.
    physical_audit["stale_reviews"]=sorted(set(reviews)-set(valid_reviews) |
        (set(valid_reviews)-set(physical_audit["boundary_groups"])))
    data["semantic"]["region_boundary_reviews"]={key:r for key,r in valid_reviews.items()
        if key in physical_audit["boundary_groups"] and key not in physical_audit["invalid_reviews"]}
    index = ObjectRegionIndex(regions, floors)
    data["source"]["region_physical_footprint_protocol"]=FOOTPRINT_PROTOCOL
    data.setdefault("semantic_observation_audit",{})["region_physical_footprints"]=physical_audit
    counts = Counter()
    priority = priority_region_policy(data)
    pending_core, unbound_secondary = [], []
    entities = data["semantic"]["entities"]
    previous = data.setdefault("semantic_observation_audit", {}).get("object_region_binding", {})
    historical = dict(previous.get("historical_exclusions", {}))
    excluded = dict(previous.get("excluded_entities", {}))
    if priority:
        historical.update(excluded)
        excluded = {}
    for eid, obj in list(entities.items()):
        if obj.get("status") == "rejected":
            continue
        fallback=obj.get("object_region_fallback")
        if fallback and (not isinstance(fallback,dict) or
                not isinstance(fallback.get("evidence_refs"),list) or
                not all(isinstance(ref,str) and ref in refs for ref in fallback["evidence_refs"])):
            obj.pop("object_region_fallback",None)
        index.bind(obj, priority_policy=priority)
        # For point landmarks, a viewing station is a navigation-region
        # proxy, not a claim about measured object footprint ownership.
        if obj.get("localization_mode")=="semantic_point_only_v1" and obj["region"] is None:
            nodes=data.get("geometry",{}).get("nodes",{})
            votes=Counter(rid for view in obj.get("views",[])
                          for rid in nodes.get(view.get("node"),{}).get("regions",[])
                          if rid in regions)
            if not votes:
                votes.update(rid for t in obj.get("targets",[])
                             for rid in nodes.get(t.get("node"),{}).get("regions",[]) if rid in regions)
            if votes:
                region=min(votes,key=lambda rid:(-votes[rid],rid))
                obj["region"]=region
                obj["region_binding"].update(method="point_observation_region_proxy",
                    selected_region=region,region_is_approximate=True)
        if priority and obj["region"] is None:
            if core_region_required(obj):
                pending_core.append(eid)
                obj["region_binding"]["requires_gpt_region_review"] = True
            else:
                unbound_secondary.append(eid)
                obj["region_binding"]["requires_gpt_region_review"] = False
        method = obj["region_binding"]["method"]
        counts[method] += 1
        if require_bound and not priority and obj["region"] is None and obj.get("localization_mode") != "semantic_point_only_v1":
            # Preserve unresolved evidence in the audit, but never expose it as
            # a navigable map object with an invented room assignment.
            excluded[eid] = {"category":obj.get("category"), "position":obj.get("position"),
                             "reason":method, "evidence_refs":obj.get("evidence_refs", []),
                             "status":obj.get("status"),"detector_evidence":obj.get("detector_evidence"),
                             "confidence":obj.get("confidence"),
                             "candidates":obj["region_binding"].get("candidates", [])}
            del entities[eid]
        else:
            excluded.pop(eid, None)
    if priority:
        data["source"]["object_region_priority_policy"] = PRIORITY_POLICY
        if pending_core:
            data["semantic_observation_audit"]["semantic_complete"] = False
    data["source"]["object_region_binding_protocol"] = PROTOCOL
    data["source"]["object_region_fallback_protocol"] = FALLBACK_PROTOCOL
    data["semantic_observation_audit"]["object_region_binding"] = {
        "counts": dict(sorted(counts.items())), "max_nearby_m": MAX_NEARBY_M,
        "boundary_margin_m": BOUNDARY_MARGIN_M,
        "max_object_height_m": MAX_OBJECT_HEIGHT_M,
        "floor_tolerance_m": FLOOR_TOLERANCE_M,
        "floor_ambiguity_m": FLOOR_AMBIGUITY_M,
        "require_bound":require_bound and not priority,
        **({"priority_policy":PRIORITY_POLICY,
            "core_region_binding_complete":not pending_core,
            "pending_core_ids":sorted(pending_core),
            "unbound_secondary_ids":sorted(unbound_secondary),
            "unbound_secondary_count":len(unbound_secondary),
            "historical_exclusions":historical} if priority else {}),
        "excluded_count":len(excluded), "excluded_entities":excluded,
        "unbound_retained":sum(obj.get("region") is None and obj.get("status")!="rejected"
                               for obj in entities.values()),
    }


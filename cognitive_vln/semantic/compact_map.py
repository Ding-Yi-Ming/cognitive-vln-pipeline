"""Final navigation-only map. Raw RGB-D/SAM and mapping journals stay in place."""
from collections import Counter, defaultdict
from copy import deepcopy
from math import cos, dist, hypot, isclose, isfinite, radians

from .nearby_landmarks import landmark_name, nearby_duplicates
from .navigation_protocol import (NAVIGATION_PROTOCOL as PROTOCOL, OFFICIAL_PROTOCOL,
                                  OFFICIAL_PRUNING_POLICY, REGION_POLICY, PRUNING_POLICY)

APPROACH_DIRECTION_DEG = 35.0
ENTITY_FIELDS=("name","category","aliases","position","region","attributes","landmark_extent",
               "anchor","decision_anchor","coarse_anchor","navigation_role","threshold","connections",
               "localization_mode","localization_quality")
TARGET_FIELDS=("node","kind","approach_range_m","object_range_m","approach_side","approach_role")
REGION_FIELDS=("category","label","features","floor","nodes","cells","anchors","entities","portals",
               "parent_region","children","leaf_regions","area_m2")
# These are provenance, not actual semantic/spatial facts.
DROP={"evidence_refs","evidence_ref","label_evidence","representative_views","visibility_method",
      "visibility_evidence_refs","observation_offset_m","review_evidence","detector_evidence",
      "mask_geometry_evidence","instance_observations","vlm_annotation","gpt_object_review",
      "confidence","semantic_confidence","source","boundary_status","description_evidence",
      "geometry_attributes","topology_attributes","semantic_attributes","observation_entities",
      "view_anchors","views","detections","raw_mask_id","directional_source","measured_surface_xyz"}

def _clean(value):
    if isinstance(value,dict):return {k:_clean(v) for k,v in value.items() if k not in DROP}
    if isinstance(value,list):return [_clean(v) for v in value]
    return deepcopy(value)

def _pick(row,keys):
    return {k:_clean(row[k]) for k in keys if k in row}


def _same_direction(nodes, center, first, second):
    a, b = nodes[first], nodes[second]
    if (a.get("floor") is None or a["floor"] != b.get("floor")
            or a.get("position") is None or b.get("position") is None):
        return False
    x, z = center
    u, v = a["position"], b["position"]
    ux, uz = u[0] - x, u[2] - z
    vx, vz = v[0] - x, v[2] - z
    scale = hypot(ux, uz) * hypot(vx, vz)
    if scale <= 1e-8:
        return hypot(ux - vx, uz - vz) <= 1e-8
    return ux * vx + uz * vz >= scale * cos(radians(APPROACH_DIRECTION_DEG))


def _directional_winners(entities, evidence, nodes, audit=None, *, preserve=()):
    """Resolve all names and directions once, without redistributing lost bids."""
    winners = {}
    for eid, obj in entities.items():
        name = landmark_name(obj, eid)
        raw = evidence.get(eid, {})
        views = len(set(raw.get("evidence_refs") or ()))
        attrs = sum(bool(v) for v in (obj.get("attributes") or {}).values())
        for index, target in enumerate(obj["targets"]):
            if target.get("kind") != "near_landmark":
                continue  # thresholds carry connectivity, not proximity
            key = target["node"], name
            gap = target.get("approach_range_m")
            rank = (target.get("geometry_verified") is not True,
                    obj.get("localization_quality") == "approximate",
                    -views, -attrs, gap if gap is not None else float("inf"),
                    target.get("approach_role") != "primary", eid, index)
            if key not in winners or rank < winners[key]:
                winners[key] = rank

    # Do not redistribute a direction to another instance after pruning.
    by_entity = defaultdict(list)
    for (nid, _), rank in winners.items():
        eid, index = rank[-2:]
        center, point = entities[eid].get("position"), nodes[nid].get("position")
        radius = dist(center[::2], point[::2]) if center is not None and point is not None else float("inf")
        by_entity[eid].append((radius, nid, index))

    keep = set()
    for eid, candidates in by_entity.items():
        center = entities[eid].get("position")
        selected = []
        for _, nid, index in sorted(candidates):
            if center is not None and any(_same_direction(nodes, center[::2], nid, n) for n in selected):
                continue
            selected.append(nid)
            keep.add((eid, index))
    # A confirmed instance can share its last safe node with a namesake.
    # This protects identity without restoring redundant approach directions.
    for eid in preserve:
        if eid in by_entity:
            continue
        row = entities[eid]
        choices = [(t["node"] != row.get("anchor"), t.get("approach_range_m", float("inf")), i)
                   for i, t in enumerate(row["targets"]) if t.get("kind") == "near_landmark"]
        if choices:
            keep.add((eid, min(choices)[-1]))
    if audit is not None:
        audit["node_name_wins"] = {eid: len(rows) for eid, rows in by_entity.items()}
        audit["direction_wins"] = dict(Counter(eid for eid, _ in keep))
    return keep


def _select_node_landmarks(entities, evidence, graph, nodes, audit=None, *, preserve=()):
    """Keep final node assignments and refresh anchors and reverse memberships."""
    high = set(graph.get("nodes", ()))
    keep = _directional_winners(entities, evidence, nodes, audit, preserve=preserve)
    for eid, obj in list(entities.items()):
        before = obj["targets"]
        targets = [t for i,t in enumerate(before)
                   if t.get("kind") != "near_landmark" or (eid,i) in keep]
        if not targets:
            del entities[eid]
            continue
        if len(targets) == len(before) and any(t.get("approach_role") == "primary" for t in targets):
            continue
        obj["targets"] = targets
        valid = {t["node"] for t in targets}
        if obj.get("anchor") not in valid:
            obj["anchor"] = min(targets, key=lambda t: (t.get("approach_role") != "primary",
                t["approach_range_m"] if t.get("approach_range_m") is not None else float("inf"), t["node"]))["node"]
        if not any(t.get("approach_role") == "primary" for t in targets):
            primary = next(t for t in targets if t["node"] == obj["anchor"])
            if primary["kind"] == "near_landmark":
                primary["approach_role"] = "primary"
        if obj.get("decision_anchor") and obj["decision_anchor"] not in valid:
            eligible = [t for t in targets if t["node"] in high and t.get("geometry_verified")]
            obj["decision_anchor"] = next((t["node"] for t in eligible if t["node"] == obj["anchor"]),
                                          eligible[0]["node"] if eligible else None)
        if obj.get("coarse_anchor") in {t["node"] for t in before} - valid:
            obj["coarse_anchor"] = obj.get("decision_anchor")
        if not obj.get("decision_anchor") and obj.get("navigation_role") == "global_landmark":
            obj["navigation_role"] = "local_object"

    bindings = {n: set() for n in nodes}
    for eid, obj in entities.items():
        for target in obj["targets"]:
            bindings[target["node"]].add(eid)
    return bindings


def _navigation_region(landings, rooms, position, measured_region):
    """Choose among final landing rooms only, without voting by station count."""
    candidates = set.union(*rooms)
    if len(candidates) == 1:
        return next(iter(candidates))
    if measured_region in candidates:
        return measured_region

    # No exclusive footprint in these rooms. Compare the closest bound node
    # per room in XYZ, leaving exact ties or missing measurements unresolved.
    if position is None or any(n.get("position") is None for n in landings):
        return None
    nearest = {}
    for node, labels in zip(landings, rooms):
        gap = dist(position, node["position"])
        if not isfinite(gap):
            return None
        for rid in labels:
            nearest[rid] = min(gap, nearest.get(rid, gap))
    first, second = sorted(nearest, key=nearest.get)[:2]
    return None if isclose(nearest[first], nearest[second], abs_tol=1e-9) else first


def _bind_navigation_regions(entities, evidence, nodes, regions, groups, already_bound):
    """Rebuild both directions of membership for objects with labelled nodes."""
    assigned = set()
    members = {rid: [] for rid in regions}
    for eid, obj in entities.items():
        landings = [nodes[t["node"]] for t in obj["targets"]]
        rooms = [set(n.get("regions", ())) & regions.keys() for n in landings]
        if not all(rooms):
            continue  # Missing node labels cannot establish consensus.
        method = (evidence[eid].get("region_binding") or {}).get("method")
        geometric = already_bound or method in {"position_cell", "physical_region_cell", "nearby_region_cell"}
        rid = _navigation_region(landings, rooms, obj["position"], obj["region"] if geometric else None)
        obj["region"] = rid
        assigned.add(eid)
        if rid is not None:
            members[rid].append(eid)
    for rid, row in regions.items():
        row["entities"] = [e for e in row.get("entities", []) if e not in assigned] + members[rid]
    for group in groups.values():
        group["entities"] = [e for e in group.get("entities", []) if e not in assigned]
        for rid in group.get("leaf_regions", ()):
            group["entities"].extend(members[rid])
    return assigned


def compact_navigation_map(data, *, pruning_audit=None):
    """Export only instances with a surviving approach or threshold binding.

    Build all reference tables from the final bindings on every export.
    Keep measured geometry and the original review data intact.
    """
    from .approach_refine import is_point_approach,verified_near_target
    from .evidence_trust import object_trust
    from ..pipeline.point_landmarks import point_only
    from .landmark_mapping import landmark_extent
    from .reflected_landmarks import reflected_landmarks
    sem=data["semantic"];geo=data["geometry"];nodes=geo["nodes"]
    out={k:deepcopy(v) for k,v in data.items() if k not in {
         "semantic","geometry","decision_graph","frames","semantic_observation_audit",
         "approach_revisit_requests","region_connectivity_audit"}}
    already_bound = out.get("source", {}).get("navigation_region_policy") == REGION_POLICY
    official = out.get("source", {}).get("training_map_protocol") == OFFICIAL_PROTOCOL
    out["source"]={**out.get("source",{}),"navigation_map_protocol":PROTOCOL,
                   "navigation_region_policy":REGION_POLICY}
    entities={}
    for eid,row in sem.get("entities",{}).items():
        if row.get("status")=="rejected":continue
        obj=_pick(row,ENTITY_FIELDS)
        obj.setdefault("name",row.get("category",eid))
        obj.setdefault("category",obj["name"])
        obj.setdefault("aliases",[])
        obj.setdefault("position",None);obj.setdefault("region",None)
        obj.setdefault("threshold",None);obj.setdefault("connections",[])
        # Preserve useful attributes, never their photo reference wrappers.
        attrs=row.get("attributes",{})
        obj["attributes"]=_clean(attrs) if isinstance(attrs,dict) else {}
        visual=(row.get("vlm_annotation") or {}).get("visual_attributes",{})
        visual={**visual,**(row.get("visual_attributes") or {})}
        for k,v in visual.items():
            if isinstance(v,dict) and isinstance(v.get("value"),str):obj["attributes"].setdefault(k,v["value"])
        extent=row.get("landmark_extent")
        if extent is None and row.get("position") is not None and row.get("detections") and not point_only(row):
            extent=landmark_extent(row)
        if isinstance(extent,dict):obj["landmark_extent"]=_clean(extent)
        targets=[]
        for t in row.get("targets",[]):
            if t.get("node") not in nodes:continue
            kind=t.get("kind")
            if kind=="near_landmark" and t.get("approach_quality") not in {None,"near"}:
                if not ((official or already_bound) and t.get("approach_quality") == "nearest"):
                    continue
            if kind=="near_landmark" and point_only(row) and not is_point_approach(t):continue
            if kind not in {"near_landmark","threshold"}:continue
            target=_pick(t,TARGET_FIELDS)
            if kind=="near_landmark":
                target["approach_quality"] = t.get("approach_quality") or "near"
                if point_only(row):
                    target["physical_proximity_method"]=t["physical_proximity_method"]
                elif verified_near_target(t):
                    target["geometry_verified"]=True
            targets.append(target)
        # A confirmed object with no measured near landing can still have a
        # same-room reference. Keep it distinct from a verified arrival goal.
        if (not targets and not official and not point_only(row)
                and object_trust(row) in {"verified", "reliable"}):
            for t in row.get("targets", []):
                if (t.get("same_region_no_wall") and t.get("node") in nodes
                        and t["node"] == row.get("anchor")
                        and row.get("region") in nodes[t["node"]].get("regions", [])
                        and t.get("approach_quality") in {"candidate_near", "candidate_fallback", "fallback_visible"}):
                    targets.append(dict(node=t["node"], kind="near_landmark", approach_quality="nearest",
                                        approach_role="primary", approach_range_m=t["approach_range_m"]))
                    break
        obj["targets"]=targets
        valid={t["node"] for t in targets}
        if obj.get("anchor") not in valid:obj["anchor"]=targets[0]["node"] if targets else None
        if obj.get("decision_anchor") not in valid:obj["decision_anchor"]=None
        entities[eid]=obj
    if official:
        entities = {eid: obj for eid, obj in entities.items() if obj["targets"]}
    preserve = {eid for eid in entities if official or already_bound
                or object_trust(sem["entities"][eid]) in {"verified", "reliable"}}
    bindings = _select_node_landmarks(entities, sem.get("entities", {}), data["decision_graph"], nodes,
                                      pruning_audit, preserve=preserve)
    if official:
        # The offline reader stores the surviving primary first.
        for obj in entities.values():
            obj["targets"].sort(key=lambda t: t["node"] != obj["anchor"])
            # A primary can change during same-name and direction pruning.
            # An alternative across an open room boundary keeps its own room.
            rooms = nodes[obj["anchor"]].get("regions", [])
            if len(rooms) == 1:
                obj["region"] = rooms[0]
    # Finalize ownership only after filtering, same-name selection and pruning.
    # Keep the upstream physical partition intact for approach generation.
    region_fields = REGION_FIELDS
    if official:
        region_fields += ("position", "landmark_extent")
    def region_table(table):
        return {rid: {**_pick(row, region_fields), "entities": [e for e in row.get("entities", []) if e in entities]}
                for rid, row in table.items()}
    regions = region_table(sem.get("regions", {}))
    groups = region_table(sem.get("region_groups", {}))
    assigned = _bind_navigation_regions(entities, sem.get("entities", {}), nodes, regions, groups,
                                        already_bound or official)
    # Run once on the final bindings. A discarded member can rule out a
    # transitive merge, and its evidence is absent on a second export.
    if official:
        out["source"]["navigation_pruning_policy"] = OFFICIAL_PRUNING_POLICY
        if pruning_audit is not None:
            pruning_audit.update(reflections={}, nearby_duplicates={})
    elif out["source"].get("navigation_pruning_policy") != PRUNING_POLICY:
        evidence = sem.get("entities", {})
        reflections = reflected_landmarks(entities, evidence, data.get("frames", {}), data.get("capture_root"))
        for eid in reflections:
            del entities[eid]
        duplicates = nearby_duplicates(entities, evidence, nodes, geo["edges"])
        for eid in duplicates:
            del entities[eid]
        if pruning_audit is not None:
            pruning_audit.update(reflections=reflections, nearby_duplicates=duplicates)
        out["source"]["navigation_pruning_policy"] = PRUNING_POLICY
        for members in bindings.values():
            members.intersection_update(entities.keys())
        for table in (regions, groups):
            for row in table.values():
                row["entities"] = [eid for eid in row["entities"] if eid in entities]
    finalization = out["source"].get("online_finalization")
    if finalization is not None:
        from .object_regions import core_region_required
        finalization["pending_core_region_count"] = sum(
            obj["region"] is None and core_region_required(obj) for obj in entities.values())
    new_nodes={}
    for n,row in nodes.items():
        clean=_clean(row)
        clean["entities"]=sorted(bindings[n])
        roles=[r for r in clean.get("roles",[]) if r not in {"landmark","semantic_goal","observation"}]
        if bindings[n]:roles.extend(("landmark","semantic_goal"))
        clean["roles"]=list(dict.fromkeys(roles))
        # Default is traversable/stoppable. Preserve explicit safety vetoes.
        attrs={k:False for k in ("can_stop","can_traverse") if row.get("navigation_attributes",{}).get(k) is False}
        if attrs:clean["navigation_attributes"]=attrs
        else:clean.pop("navigation_attributes",None)
        new_nodes[n]=clean
    portals=_clean(sem.get("portals",{}))
    allowed=set(entities)|set(regions)|set(groups)|set(portals)|set(nodes)
    relations={}
    for rid,row in sem.get("relations",{}).items():
        if row.get("type")=="visible_from":continue
        if any(row.get(k) is not None and row[k] not in allowed for k in ("subject","object","towards")):continue
        if (row.get("type") in {"object_region", "in"} and row.get("subject") in assigned
                and row.get("object") in regions and entities[row["subject"]]["region"] != row["object"]):
            continue  # Never relabel a conflicting visual assertion as new evidence.
        relations[rid]=_clean(row)
    # Carry resolved semantic relations, not temporary identities/history.
    signatures={(v.get("subject"),v.get("type"),v.get("object")) for v in relations.values()}
    for rid,entry in sem.get("online_relation_audit",{}).items():
        if entry.get("status")!="resolved_references":continue
        refs=entry.get("resolved_references",{});a,b=refs.get("subject_id"),refs.get("object_id")
        relation=entry.get("original",{}).get("relation")
        sig=(a,relation,b)
        if relation!="near" or a not in allowed or b not in allowed or a==b or sig in signatures:continue
        relations["online:"+rid]={"subject":a,"type":relation,"object":b};signatures.add(sig)
    out["semantic"]={"entities":entities,"regions":regions,"relations":relations,"portals":portals}
    if "region_groups" in sem:out["semantic"]["region_groups"]=groups
    def edges(table,high=False):
        result={}
        for eid,row in table.items():
            clean=_clean(row)
            if high:clean.pop("description",None)
            if "nearby_entity_ids" in clean:clean["nearby_entity_ids"]=[e for e in clean["nearby_entity_ids"] if e in entities]
            if "events" in clean:clean["events"]=[e for e in clean["events"] if e.get("type")!="visible_landmark" and
                    ("entity" not in e or e["entity"] in entities)]
            result[eid]=clean
        return result
    out["geometry"]={**{k:deepcopy(v) for k,v in geo.items() if k not in {"nodes","edges"}},
                     "nodes":new_nodes,"edges":edges(geo["edges"])}
    graph=data["decision_graph"]
    out["decision_graph"]={**{k:deepcopy(v) for k,v in graph.items() if k!="edges"},"edges":edges(graph["edges"],True)}
    return out

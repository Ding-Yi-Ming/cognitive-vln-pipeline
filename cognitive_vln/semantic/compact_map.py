"""Final navigation-only map. Raw RGB-D/SAM and mapping journals stay in place."""
from copy import deepcopy

PROTOCOL="navigation_only_geometry_semantics_v1"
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

def compact_navigation_map(data):
    """Remove evidence after final fusion/review, not while mapping.

    Every retained formal object is available to navigation. Only explicitly
    rejected objects are removed. Keep all measured physical edges/floors.
    Never turn a historical viewpoint into an approach or a traversable edge.
    """
    if data.get("source",{}).get("navigation_map_protocol")==PROTOCOL:return deepcopy(data)
    from .approach_refine import POINT_RAY,verified_near_target
    from ..pipeline.point_landmarks import point_only
    from .landmark_mapping import landmark_extent
    sem=data["semantic"];geo=data["geometry"];nodes=geo["nodes"]
    out={k:deepcopy(v) for k,v in data.items() if k not in {
         "semantic","geometry","decision_graph","frames","semantic_observation_audit",
         "approach_revisit_requests","region_connectivity_audit"}}
    out["source"]={**out.get("source",{}),"navigation_map_protocol":PROTOCOL}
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
            if kind=="near_landmark" and t.get("approach_quality") not in {None,"near"}:continue
            if kind=="near_landmark" and point_only(row) and t.get("physical_proximity_method")!=POINT_RAY:continue
            if kind not in {"near_landmark","threshold"}:continue
            target=_pick(t,TARGET_FIELDS)
            if kind=="near_landmark":
                target["approach_quality"]="near"
                if verified_near_target(t):target["geometry_verified"]=True
                if point_only(row):target["physical_proximity_method"]=POINT_RAY
            targets.append(target)
        obj["targets"]=targets
        valid={t["node"] for t in targets}
        if obj.get("anchor") not in valid:obj["anchor"]=targets[0]["node"] if targets else None
        if obj.get("decision_anchor") not in valid:obj["decision_anchor"]=None
        if not targets:obj["coarse_anchor"]=None
        entities[eid]=obj
    bindings={n:set() for n in nodes}
    for eid,row in entities.items():
        for t in row["targets"]:bindings[t["node"]].add(eid)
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
    def region_table(table):
        return {rid:{**_pick(row,REGION_FIELDS),**({"entities":[e for e in row.get("entities",[]) if e in entities]} if "entities" in row else {})}
                for rid,row in table.items()}
    regions=region_table(sem.get("regions",{}));groups=region_table(sem.get("region_groups",{}))
    portals=_clean(sem.get("portals",{}))
    allowed=set(entities)|set(regions)|set(groups)|set(portals)|set(nodes)
    relations={}
    for rid,row in sem.get("relations",{}).items():
        if row.get("type")=="visible_from":continue
        if any(row.get(k) is not None and row[k] not in allowed for k in ("subject","object","towards")):continue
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

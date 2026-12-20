"""Single deterministic, non-mutating model projection; native state stays local."""
from copy import deepcopy
import json
import math
from collections import defaultdict

MODEL_CONTEXT_VERSION="joint-context-v20-online-partition"
# These fields identify runtime records, not model-selectable objects.
_INTERNAL={"state_revision","agent_phase","cognition_task_id","input_evidence_ids",
           "exploration_registry_revision","exploration_policy_version","coverage_cache_stats",
           "observed_evidence_digest","local_evidence_signature","goal_revision","created_goal_revision",
           "last_assessed_revision","revision","event_fingerprint","detector_fingerprint","artifact_id",
           "evidence_id","rgb_sha256","depth_sha256","sha256","duplicate_image_aliases"}


def compact_json(value):
    return json.dumps(value,ensure_ascii=False,separators=(",",":"),allow_nan=False)


def pick(row,keys):
    return {k:deepcopy(row[k]) for k in keys if k in row}


def clean(value):
    if isinstance(value,dict):
        return {k:clean(v) for k,v in value.items() if k not in _INTERNAL}
    if isinstance(value,list):return [clean(v) for v in value]
    return deepcopy(value)


def compact_schema(schema):
    """Remove only schema annotations, never properties or constraints."""
    if isinstance(schema,list):return [compact_schema(x) for x in schema]
    if not isinstance(schema,dict):return schema
    out={}
    for k,v in schema.items():
        if k in ("title","description","default","examples"):continue
        if k in ("properties","$defs","patternProperties","dependentSchemas"):
            out[k]={name:compact_schema(child) for name,child in v.items()}
        else:out[k]=compact_schema(v)
    return out


def fold_references(context):
    """Lossless stage, also used by the archive replay oracle."""
    out=deepcopy(context)
    catalog={r["id"]:r for r in out.get("frontier_catalog",[]) if "id" in r}
    routes={r["id"]:r for r in out.get("known_frontier_routes",[]) if "id" in r}
    for row in (out.get("mapping_context") or {}).get("known_path_frontier_approaches",[]):
        src=catalog.get(row.get("id"))
        if src is not None and all(k in row for k in src):
            replacement={k:v for k,v in row.items() if k=="id" or k not in src or src[k]!=v}
            row.clear();row.update(replacement)
    for row in out.get("frontier_catalog",[]):
        fid=row.get("id")
        if fid in routes and row.get("known_route_from_current")==routes[fid]:
            row["known_route_from_current"]={"id":fid}
    return out


def restore_references(context):
    out=deepcopy(context)
    routes={r["id"]:r for r in out.get("known_frontier_routes",[]) if "id" in r}
    for row in out.get("frontier_catalog",[]):
        if row.get("known_route_from_current")=={"id":row.get("id")} and row.get("id") in routes:
            row["known_route_from_current"]=deepcopy(routes[row["id"]])
    catalog={r["id"]:r for r in out.get("frontier_catalog",[]) if "id" in r}
    for row in (out.get("mapping_context") or {}).get("known_path_frontier_approaches",[]):
        src=catalog.get(row.get("id"))
        if src is not None:
            combined={**src,**row}
            row.clear();row.update(combined)
    return out


def semantic_observation_targets(context):
    """Offer all live local task detours within the inspection budget."""
    policy=context.get("room_exploration_policy") or {}
    if (context.get("phase")!="TASK" or context.get("remaining_observation_budget",1)<=0
            or not policy.get("active_observation",True) or not policy.get("room_sufficiency",True)):
        return {}
    scoped={r["id"] for r in context.get("local_frontier_candidates",[]) if "id" in r}
    candidates={r["id"] for r in (context.get("room_context") or {}).get("room_viewpoint_candidates",[])}
    return {t["id"]:t for t in context.get("navigation_targets",[])
            if t.get("id") in candidates and t.get("frontier_id") in scoped}


def model_operations(rows,context):
    """The executor has already checked global goal admission and local motion."""
    if context.get("phase")=="POST_TASK":return list(rows)
    semantic=semantic_observation_targets(context)
    frontiers={t["id"] for t in context.get("navigation_targets",[]) if t.get("frontier_id")}
    return [r for r in rows if r.get("target_id") not in frontiers or r["target_id"] in semantic]


def operation_keys(context):
    keys=set()
    for row in context.get("operation_catalog",[]):
        if row["operation"]=="RECALL_VIEW" and row.get("target_ids_from")=="memory_views":
            keys.update(("RECALL_VIEW",ref) for ref in context["memory_views"])
        else:
            keys.add((row["operation"],row.get("target_id")))
    return keys


def _compact_recall(result):
    """Share poses without truncating the history or granting an extra target."""
    rows=result.get("operation_catalog",[])
    refs=[r["target_id"] for r in rows if r["operation"]=="RECALL_VIEW"]
    views=result.get("memory_views",{})
    if not refs or set(refs)!=set(views):
        return
    poses, indices, lookup = [], {}, {}
    for ref in refs:
        row=views[ref]
        pose=dict(row)
        if pose.get("view")==ref.partition(":")[2]:
            pose.pop("view")
        key=compact_json(pose)
        if key not in lookup:
            lookup[key]=len(poses)
            poses.append(pose)
        indices[ref]=lookup[key]
    result["memory_views"]=indices
    result["memory_poses"]=poses
    result["operation_catalog"]=[r for r in rows if r["operation"]!="RECALL_VIEW"]
    result["operation_catalog"].append({"operation":"RECALL_VIEW","target_ids_from":"memory_views"})


def _records(value):
    return value if isinstance(value,dict) else {}


def _entity(row,refs):
    fields=("category","proposed_category","detector_category","visual_description","visual_attributes",
            "navigation_role","region_id","candidate_entity_ids","canonical_entity_id","matched_entity_id","matched_landmark_id","detector_hints","position","region_binding_source","importance","visibility",
            "confidence","semantic_status","geometry_status","motion_status","detection_status","measurement_view_count","identity_status","region_binding_status",
            "status","current_view_hint","coarse_position","coarse_measurement_view_count","possible_same_as","description","opening_description","candidate_region_ids","subject_id","object_id","relation",
            "features","representative_evidence_refs","adjacent_region_ids","observation_status","evidence_refs")
    out=pick(row,fields)
    for key in ("evidence_refs","representative_evidence_refs"):
        if key in out:out[key]=[r for r in out[key] if r in refs]
    if out.get("region_binding_status")!="established" and "region_binding_status" in out:
        out.pop("region_id",None)
    return out


def _gap(row,refs):
    out=pick(row,("room_id","target_id","kind","reason","description","importance","status",
                  "evidence_refs","observation_evidence_refs","candidate_nodes"))
    for key in ("evidence_refs","observation_evidence_refs"):
        if key in out:out[key]=[r for r in out[key] if r in refs]
    return out


def _sector_summary(sectors):
    # View names alone are relative to different camera poses. Keep world yaw
    # bins (when available) and original refs so a changed heading isn't mistaken
    # for observation of a new direction.
    observed=defaultdict(set);unresolved=defaultdict(set)
    for s in sectors:
        q=(s.get("camera_pose_world") or {}).get("rotation_xyzw")
        ref=s.get("evidence_ref")
        if isinstance(q,list) and len(q)==4:
            x,y,z,w=q
            heading=round(math.degrees(math.atan2(-2*(x*z+w*y),1-2*(x*x+y*y)))/30)*30
            direction=str((heading+180)%360-180)+"deg"
        else:direction=str(ref or "unknown").split(":")[-1]
        bucket=observed if s.get("status")=="observed" else unresolved
        bucket[direction].update(s.get("evidence_refs") or ([ref] if ref else []))
    return {"observed":{k:sorted(v) for k,v in sorted(observed.items())},
            "unresolved":{k:sorted(v) for k,v in sorted(unresolved.items())},
            "evidence_count":sum(len(v) for v in observed.values())}


def project_prompt_context(context):
    """The sole production projection. No mutation or JSON truncation."""
    result=clean(context)
    result["model_context_version"]=MODEL_CONTEXT_VERSION
    if "cognition_event" in context:
        result["cognition_event"]=pick(context["cognition_event"] or {},("type","reasons"))
    refs=set(context.get("joint_evidence_refs",[]))
    # Current refs, original historical refs and ordered attachment index remain
    # meaningful. Only the duplicate retrieved list and long audit IDs disappear.
    if context.get("retrieved_evidence_refs")==context.get("joint_evidence_refs"):
        result.pop("retrieved_evidence_refs",None)
    if "evidence_manifest" in context:
        result.pop("retrieved_history_images",None)
        result["evidence_manifest"]=[pick(r,("ref","view","source","image_index_1based","roles","evidence_refs")) for r in context["evidence_manifest"]]
    semantic=semantic_observation_targets(context)
    rows=context.get("operation_catalog",[])
    offered=model_operations(rows,context)
    visible_ids={r.get("target_id") for r in offered}
    raw_frontiers={r["id"]:r for r in context.get("frontier_catalog",[]) if "id" in r}
    routes={r["id"]:r for r in context.get("known_frontier_routes",[]) if "id" in r}
    # No model-facing frontier registry or duplicated route expansion.
    for key in ("frontier_catalog","dispatch_frontiers","local_frontier_candidates",
                "current_connected_actionable_frontiers","known_frontier_routes",
                "local_frontier_candidates_ids","current_connected_actionable_frontiers_ids",
                "previous_deferred_frontiers","suspended_frontier_ids",
                "local_frontier_candidates_note","local_scope_policy"):
        result.pop(key,None)
    coverage=context.get("phase")=="POST_TASK"
    candidates="coverage_candidates" if coverage else "observation_candidates"
    result[candidates]=[]
    targets={t["id"]:t for t in context.get("navigation_targets",[])}
    if coverage:
        semantic={r["target_id"]:{**targets.get(r["target_id"],{}),"frontier_id":r["frontier_id"]}
                  for r in offered if r.get("frontier_id") and r.get("target_id")}
    for alias,t in semantic.items():
        if alias not in visible_ids:continue
        f=raw_frontiers.get(t["frontier_id"],{})
        route=routes.get(t["frontier_id"],{})
        views=f.get("goal_viewpoints",[])
        view=next((v for v in views if v.get("viewpoint_id")==route.get("viewpoint_id")),views[0] if views else {})
        result[candidates].append({"id":alias,"kind":"coverage" if coverage else "semantic_observation",
            "type":f.get("kind_flags",[]),"known_path_distance_m":t.get("known_path_distance_m"),
            "position":t.get("position"),"direction_xz":view.get("direction_xz"),
            "predicted_unknown_gain":f.get("gain_unknown"),"connectivity_gain":f.get("gain_connectivity"),
            "conflict_gain":f.get("gain_conflict"),"alternate_count":max(0,len(views)-1),
            "predicted_novelty":view.get("expected_novelty"),"status":f.get("inspection_status"),
            "frontier_position":f.get("frontier_position"),"at_approach":route.get("at_approach"),
            "attempts":f.get("attempt_count",0),"no_gain_attempts":f.get("no_gain_attempts",0),
            "recent_outcomes":[r.get("outcome") for r in f.get("recent_attempts",[])[-3:]]})
    if "navigation_targets" in context:
        result["navigation_targets"]=[pick(t,("id","kind","position","floor_id","known_path_distance_m",
                                              "crosses_height_layers","status"))
              for t in context["navigation_targets"] if t["id"] in visible_ids and t["id"] not in semantic]
    if "operation_catalog" in context:
        result["operation_catalog"]=[pick(r,("operation","target_id","observation_purpose")) for r in offered]
        result.pop("max_forward_steps_by_yaw",None)
        result.pop("scan_yaws",None)
        # Scan and motion IDs in the single catalogue are the only authority.
    if isinstance(context.get("mapping_context"),dict):
        result["mapping_context"]=pick(context["mapping_context"],("known_free_cells","occupied_cells",
                                         "reachable_observed_frontier_cells","current_frontier_distance_cells"))
    # Room summaries may reference selected records, never add records after selection.
    tables={key:deepcopy(_records(context.get(key))) for key in
            ("working_landmarks","working_portals","working_relations","open_knowledge_gaps","recent_online_instances")}
    room_context=deepcopy(context.get("room_context") or {})
    room_context.pop("new_room_gap_ids",None)
    room_context.pop("room_index",None)
    if "room_viewpoint_candidates" in room_context:
        room_context["room_viewpoint_candidate_ids"]=[v["id"] for v in room_context.pop("room_viewpoint_candidates") if v.get("id") in visible_ids]
    for ident,room in list(_records(room_context.get("rooms")).items()):
        view=pick(room,("region_id","status","phase","region_category","region_features","object_categories"))
        for key,table,dest in (("landmarks","working_landmarks","landmark_ids"),
                               ("portals","working_portals","portal_ids"),
                               ("spatial_relations","working_relations","relation_ids"),
                               ("entity_candidates","recent_online_instances","entity_candidate_ids"),
                               ("knowledge_gaps","open_knowledge_gaps","knowledge_gap_ids")):
            view[dest]=[r for r in tables[table] if r in _records(room.get(key))]
            if table=="open_knowledge_gaps":
                view[dest]=[r for r,gap in tables[table].items() if gap.get("room_id")==ident]
        if ident==room_context.get("active_room_id"):
            for key in ("object_visibility_assessment","traversable_space_assessment"):
                if room.get(key):view[key]=pick(room[key],("status","unresolved_areas"))
        room_context["rooms"][ident]=view
    if "room_context" in context:result["room_context"]=clean(room_context)
    for key,table in tables.items():
        if key in context or table:
            result[key]={ident:(_gap(row,refs) if key=="open_knowledge_gaps" else _entity(row,refs))
                         for ident,row in table.items()}
    for key in ("working_regions","recent_region_candidates"):
        if key in context:result[key]={ident:_entity(row,refs)|pick(row,("region_category",)) for ident,row in context[key].items()}
    result.pop("task_region_observations",None)
    if "prior" in context:
        result["recent_actions"]=[pick(row,("navigate_to","yaw","steps","survey","tool","ref","map_point","stop","end","reason"))
                                  for row in context.get("prior",[])[-6:]]
        result.pop("prior")
    result.pop("knowledge_summary",None)
    result.pop("retrieved_evidence_refs",None)
    if "last_action_feedback" in context and isinstance(context["last_action_feedback"],dict):
        feedback=context["last_action_feedback"]
        result["last_action_feedback"]={**pick(feedback,("purpose","reason","new_evidence_cells","failure","arrived")),
             "choice":pick(feedback.get("choice") or {},("navigate_to","yaw","steps","tool","ref","map_point","room","room_features","stop","end")),
             "motion":pick(feedback.get("motion") or {},("arrived","failure","observation_pause","perception_status","travelled_m","moves","actions","target_id","known_path_distance_m","new_evidence_cells"))}
    if isinstance(context.get("sensor_frontier_audit"),dict):
        audit=context["sensor_frontier_audit"]
        result["sensor_frontier_audit"]=pick(audit,("coverage_claim","true_coverage","actionable_frontier_groups",
            "pending_high_value_geometry_count","unresolved_sensor_limited_count","unattached_candidate_cells",
            "unattached_observed_components","unattached_visited_cells","connected_layers","observed_layers",
            "remaining_exploration_frontier_groups","suspended_frontier_groups","observation_receipts_summary"))
        result["sensor_frontier_audit"]["multilevel"]=pick(audit.get("multilevel",{}),("level_detection_status",
             "remaining_elevation_passages","remaining_local_step_inspections","remaining_substantial_elevation_passages",
             "estimated_connected_storeys","connected_floor_like_levels","elevation_search_deferred"))
    if "action_schema" in context:
        schema=result["action_schema"]=compact_schema(context["action_schema"])
        definitions=schema.get("$defs",{})
        if "AgentAction" in definitions and offered:
            props=definitions["AgentAction"]["properties"]
            props["operation"]["enum"]=sorted({r["operation"] for r in offered})
            if "NAVIGATE_TO_MAP_POINT" in props["operation"]["enum"]:
                definitions["AgentAction"].update({
                    "if":{"properties":{"operation":{"const":"NAVIGATE_TO_MAP_POINT"}}},
                    "then":{"required":["map_point"],"properties":{"map_point":{"type":"array"},"target_id":{"type":"null"}}},
                    "else":{"properties":{"map_point":{"type":"null"}}}})
            else:
                props.pop("map_point",None)
            repairs=[r["target_id"] for r in offered if r["operation"]=="REQUEST_SURVEY"
                     and (r.get("target_id") or "").startswith("repair:")]
            if repairs:
                # Keep the independent map-point condition above intact.
                definitions["AgentAction"]["allOf"]=[{
                    "if":{"required":["target_id"],"properties":{"operation":{"const":"REQUEST_SURVEY"},
                          "target_id":{"enum":repairs}}},
                    "then":{"properties":{"observations":{"properties":{"hazards":{"maxItems":0}}}}}
                }]
        if "PerceptionRequest" in definitions:
            tools=context.get("available_perception_tools",[])
            if tools:
                definitions["PerceptionRequest"]["properties"]["tool"]["enum"]=tools
            else:
                for obj in (schema,definitions.get("RoomAssessment",{})):
                    obj.get("properties",{}).get("perception_requests",{})["maxItems"]=0
    # Final visible IDs come only from the detail tables.
    if "known_semantic_ids" in result:
        old=result["known_semantic_ids"]
        result["known_semantic_ids"]={"regions":list(result.get("working_regions",{})),
            "entities":[i for i in result.get("recent_online_instances",{}) if i in old.get("entities",[])],
            "online_instances":[i for i in result.get("recent_online_instances",{}) if i in old.get("online_instances",[])],
            "portals":list(result.get("working_portals",{})),"joint_candidates":list(result.get("recent_region_candidates",{}))}
    # Trim dangling cross-scope IDs; physical target catalog is independent.
    known=set(result.get("working_regions",{}))|set(result.get("region_identity_index",{}))|set((result.get("known_semantic_ids") or {}).get("regions",[]))
    for marker in result.get("room_labels",{}).values():
        if marker.get("region_id") not in known:
            marker.pop("region_id",None)
    entities=set(result.get("recent_online_instances",{}))|set((result.get("known_semantic_ids") or {}).get("entities",[]))
    for row in result.get("working_regions",{}).values():
        if "adjacent_region_ids" in row:row["adjacent_region_ids"]=[r for r in row["adjacent_region_ids"] if r in known]
    for row in result.get("working_portals",{}).values():
        if "candidate_region_ids" in row:row["candidate_region_ids"]=[r for r in row["candidate_region_ids"] if r in known]
    for row in result.get("recent_online_instances",{}).values():
        if row.get("matched_landmark_id") not in result.get("working_landmarks",{}):
            row.pop("matched_landmark_id",None)
        else:
            # The linked landmark is the semantic authority. The physical
            # instance contributes identity/position/measurement only.
            for field in ("category","region_id","region_binding_status","region_binding_source","semantic_status","detector_hints"):
                row.pop(field,None)
    for row in result.get("working_landmarks",{}).values():
        if "possible_same_as" in row:row["possible_same_as"]=[r for r in row["possible_same_as"] if r in result.get("working_landmarks",{})]
        if "candidate_entity_ids" in row:row["candidate_entity_ids"]=[r for r in row["candidate_entity_ids"] if r in entities]
        if row.get("matched_entity_id") not in entities:row.pop("matched_entity_id",None)
        if row.get("canonical_entity_id") not in entities:row.pop("canonical_entity_id",None)
    _compact_recall(result)
    landmarks=result.get("working_landmarks",{})
    # Factor out identical status fields only. Keep evidence and IDs explicit.
    if len(landmarks)>1:
        defaults={}
        for field in ("semantic_status","geometry_status","identity_status","region_binding_status",
                      "region_binding_source","motion_status","visibility","detection_status","importance"):
            values=[row.get(field) for row in landmarks.values()]
            if values[0] is not None and all(v==values[0] for v in values):
                defaults[field]=values[0]
                for row in landmarks.values():
                    del row[field]
        if defaults:
            result["landmark_defaults"]=defaults
    for row in landmarks.values():
        for field in ("visual_description","detector_category"):
            if field in row and row[field]==row.get("proposed_category"):
                del row[field]
        for field in ("confidence","possible_same_as","candidate_entity_ids","visual_attributes"):
            if row.get(field) in (None,[]):
                row.pop(field,None)
    # A shared prefix keeps the stable schema cacheable across independent turns.
    if "action_schema" in result:
        schema=result.pop("action_schema")
        definitions=schema.get("$defs",{})
        for key in ("AgentAction","PerceptionRequest"):
            if key in definitions:
                definitions[key]=definitions.pop(key)
        result={"action_schema":schema,**result}
    return clean(result)


# Request-local aliases only for semantic identities; never alias native operations.
_ALIAS_FIELDS={"sides","keep_id","merge_id","id","room_id","active_room_id","room_candidate_id","identity_candidate_region_ids","region_id","landmark_id","portal_id","relation_id","target_id","target_knowledge_gap","gap_id","subject_id","object_id","canonical_entity_id","matched_entity_id","matched_landmark_id","candidate_entity_ids","adjacent_region_ids","candidate_region_ids","target_entity_ids","target_region_ids","target_portal_ids","important_entities","important_relations","portal_assessments","resolved_knowledge_refs","landmark_ids","possible_same_as","portal_ids","relation_ids","entity_candidate_ids","knowledge_gap_ids","regions","entities","portals","joint_candidates","online_instances"}

def alias_context(context):
    """Deterministic reversible semantic ID compression. Mapping is local, not sent."""
    tables={"working_regions":"r","region_identity_index":"ri","working_landmarks":"l","recent_online_instances":"e","working_portals":"p","working_relations":"x","open_knowledge_gaps":"g","recent_region_candidates":"c"}
    reserved={r.get("target_id") for r in context.get("operation_catalog",[])}
    reserved.update(context.get("memory_views",{}))
    reserved.update(context.get("joint_evidence_refs",[]))
    forward={}
    for key,prefix in tables.items():
        for i,ident in enumerate(sorted(context.get(key,{})),1):
            if len(ident)>20 and ident not in reserved and ident not in forward:forward[ident]=f"@{prefix}{i}"
    room=context.get("room_context") or {}
    room_ids=set(room.get("rooms",{}))|{x for x in (room.get("room_candidate_id"),room.get("active_room_id")) if x}
    active=room.get("active_room_id");candidate=room.get("room_candidate_id")
    for ident,label in ((active,"@current_room"),(candidate,"@new_room")):
        if ident and len(ident)>20 and ident not in reserved and ident not in forward:forward[ident]=label
    for i,ident in enumerate(sorted(room_ids-{active,candidate}),1):
        if len(ident)>20 and ident not in reserved and ident not in forward:forward[ident]=f"@room{i}"
    def walk(value,field=None):
        if isinstance(value,dict):
            return {forward.get(k,k) if field in {*tables,"rooms"} else k:deepcopy(v) if k=="action_schema" else walk(v,k) for k,v in value.items()}
        if isinstance(value,list):return [walk(x,field) for x in value]
        return forward.get(value,value) if isinstance(value,str) and field in _ALIAS_FIELDS else value
    return walk(context),{v:k for k,v in forward.items()}

def restore_response_aliases(response,aliases):
    """Resolve request identities before either records or notes enter memory."""
    import re
    token = re.compile(r"(?<![\w@])@(?:(?:ri|room|[rlepxgc])\d+|current_room|new_room)(?![a-zA-Z0-9_])")
    def walk(value,field=None):
        if isinstance(value,dict):return {k:walk(v,k) for k,v in value.items()}
        if isinstance(value,list):return [walk(x,field) for x in value]
        if isinstance(value,str) and field in _ALIAS_FIELDS and value.startswith("@"):
            if value not in aliases:raise ValueError(f"{field}: semantic alias {value!r} was not offered in this request")
            return aliases[value]
        if isinstance(value,str) and "@" in value:
            def expand(match):
                key=match.group()
                if key not in aliases:
                    raise ValueError(f"{field}: semantic alias {key!r} was not offered in this request")
                return aliases[key]
            return token.sub(expand,value)
        return value
    return walk(response)

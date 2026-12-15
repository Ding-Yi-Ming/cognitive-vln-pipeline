"""Single deterministic, non-mutating model projection; native state stays local."""
from copy import deepcopy
import json
import math
from collections import defaultdict

MODEL_CONTEXT_VERSION="joint-context-v10.1"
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


def model_operations(rows,context):
    """Filter offered actions only; never manufacture a native operation."""
    targets={t["id"] for t in context.get("navigation_targets",[]) if "id" in t}
    high=[r for r in rows if r.get("target_id") in targets]
    local=[r for r in rows if str(r.get("target_id")).startswith("motion:")]
    feedback=(context.get("last_action_feedback") or {}).get("motion") or {}
    event=context.get("cognition_event") or {}
    recovery=bool(not high or feedback.get("failure") or context.get("mapping_loop_recovery")
                  or any(any(word in str(reason) for word in ("ROUTE_FAILED","UNREACHABLE","RECOVERY","COLLISION"))
                         for reason in event.get("reasons",[])))
    scored={}
    for c in (context.get("mapping_context") or {}).get("candidates",[]):
        if type(c.get("yaw")) is int and type(c.get("steps")) is int:
            scored["motion:%+d:%d"%(c["yaw"],c["steps"])]=c
    def number(value,default=0):
        return value if type(value) in (int,float) and math.isfinite(value) else default
    def rank(row):
        ident=row["target_id"]
        c=scored.get(ident,{})
        _,yaw,count=ident.split(":");yaw,count=int(yaw),int(count)
        # Missing/unknown distance is not a positive information gain.
        return (number(c.get("visited_endpoint_count"),0)>0,
                -number(c.get("frontier_gain_estimate")),
                -number(c.get("frontier_distance_reduction_cells")),
                abs(yaw),count,ident)
    # Keep a bounded native recovery action for a frontier which has no
    # offered waypoint or survey. Otherwise a valid at-approach goal could
    # disappear from the model view merely because another goal has a route.
    represented={r.get("frontier_id") for r in rows
                 if not str(r.get("target_id")).startswith("motion:")}
    orphaned=[r for r in local if r.get("frontier_id") and r["frontier_id"] not in represented]
    elevation=[r for r in local if r.get("observation_purpose")=="ELEVATION"]
    chosen=[];directions=set()
    # Preserve the best native step for each distinct direction; avoid
    # spending all three slots on nearly identical strides.
    for pool in (elevation,orphaned,local if recovery else []):
        for r in sorted(pool,key=rank):
            if len(chosen)>=3:break
            direction=r["target_id"].split(":")[1]
            if direction in directions:continue
            chosen.append(r);directions.add(direction)
    chosen_ids={(r["operation"],r.get("target_id")) for r in chosen}
    return [r for r in rows if not str(r.get("target_id")).startswith("motion:")
            or (r["operation"],r.get("target_id")) in chosen_ids]


def operation_keys(context):
    return {(r["operation"],r.get("target_id")) for r in context.get("operation_catalog",[])}


def _records(value):
    return value if isinstance(value,dict) else {}


def _entity(row,refs):
    fields=("category","proposed_category","detector_category","visual_description","visual_attributes",
            "navigation_role","region_id","candidate_entity_ids","canonical_entity_id","importance","visibility",
            "confidence","semantic_status","geometry_status","motion_status","detection_status","identity_status",
            "status","description","opening_description","candidate_region_ids","subject_id","object_id","relation",
            "features","representative_evidence_refs","adjacent_region_ids","observation_status","evidence_refs")
    # All evidence links are retained; only detector artifact/task bookkeeping is omitted.
    return pick(row,fields)


def _gap(row):
    return pick(row,("room_id","target_id","kind","reason","description","importance","status",
                     "evidence_refs","observation_evidence_refs","candidate_nodes"))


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
    refs=set(context.get("joint_evidence_refs",[]))
    # Current refs, original historical refs and ordered attachment index remain
    # meaningful. Only the duplicate retrieved list and long audit IDs disappear.
    if context.get("retrieved_evidence_refs")==context.get("joint_evidence_refs"):
        result.pop("retrieved_evidence_refs",None)
    if "retrieved_history_images" in result:
        result["retrieved_history_images"]=[pick(r,("ref","evidence_ref","image_index_1based","reason","purpose"))
                                            for r in context["retrieved_history_images"]]
    raw_frontiers=context.get("frontier_catalog",[])
    canonical={r["id"]:r for r in raw_frontiers if "id" in r}
    routes={r["id"]:r for r in context.get("known_frontier_routes",[]) if "id" in r}
    for fid,row in canonical.items():
        if fid not in routes and isinstance(row.get("known_route_from_current"),dict):
            route=row["known_route_from_current"]
            if route:routes[fid]={**route,"id":fid}
    approaches={r.get("id"):r for r in (context.get("mapping_context") or {}).get("known_path_frontier_approaches",[])}
    for key in ("local_frontier_candidates","current_connected_actionable_frontiers"):
        if key in context:
            result.pop(key,None)
            # Noncanonical rows are preserved rather than silently dropped.
            result[key+"_ids"]=[r["id"] for r in context[key] if "id" in r]
            for row in context[key]:
                if "id" in row:canonical.setdefault(row["id"],row)
    if "frontier_catalog" in context:
        result["frontier_catalog"]=[]
        for fid,row in canonical.items():
            route=routes.get(fid,{})
            view=next((v for v in row.get("goal_viewpoints",[]) if v.get("viewpoint_id")==route.get("viewpoint_id")),
                      next(iter(row.get("goal_viewpoints",[])),{}))
            item=pick(row,("id","map_label","kind_flags","classification","floor_id","frontier_position",
                           "boundary_cells","expected_gain_cells","gain_unknown","gain_connectivity","gain_conflict",
                           "distance_to_original_task_route_m","inspection_status","exploration_suspended",
                           "elevation_direction","observed_height_change_m","elevation_evidence_kind"))
            for k,old in (("gain_connectivity","connectivity_review_gain"),("gain_conflict","conflict_resolution_gain")):
                if k not in item and old in row:item[k]=row[old]
            if "gain_unknown" not in item and "unknown_observation_gain" in row:
                item["unknown_observation_gain"]=row["unknown_observation_gain"]
            if route:
                item["route_id"]=fid
                item["target_id"]=route.get("target_id",row.get("map_label"))
            else:item["reachable"]=False
            if fid in approaches and "estimated_known_path_distance_m" in approaches[fid]:
                item["local_approach_distance_m"]=approaches[fid]["estimated_known_path_distance_m"]
            if view:
                item["view"]={"primary_novelty":view.get("expected_novelty"),
                              "alternate_count":max(0,len(row.get("goal_viewpoints",[]))-1)}
            failures=pick(row,("attempt_count","no_gain_attempts","route_failure_count","inspection_attempt_count"))
            failures={k:v for k,v in failures.items() if v}
            if row.get("recent_attempts"):
                last=row["recent_attempts"][-1]
                failures["last"]=pick(last,("status","reason","failure","outcome","new_evidence_cells","arrived"))
            if failures:item["attempts"]=failures
            result["frontier_catalog"].append(item)
    if "known_frontier_routes" in context or routes:
        result["known_frontier_routes"]=[pick(r,("id","target_id","floor_id","known_path_distance_m",
                "crosses_height_layers","approach_position","at_approach","viewpoint_novelty",
                "survey_available","scan_yaws","approach_adjustment_yaw")) for r in routes.values()]
    if "navigation_targets" in result:
        result["navigation_targets"]=[pick(t,("id","kind","frontier_id","position","floor_id","known_path_distance_m",
                                              "viewpoint_novelty","crosses_height_layers","status")) for t in context["navigation_targets"]]
    original_ops=context.get("operation_catalog",[])
    if "operation_catalog" in context:
        offered=model_operations(original_ops,context)
        # One compact catalogue grouped by operation on the wire; the small
        # list shape keeps existing target references and schema easy to inspect.
        result["operation_catalog"]=[pick(r,("operation","target_id","frontier_id","observation_purpose")) for r in offered]
        motions={r["target_id"] for r in offered if str(r.get("target_id")).startswith("motion:")}
        result["max_forward_steps_by_yaw"]={}
        for ident in motions:
            _,yaw,n=ident.split(":")
            result["max_forward_steps_by_yaw"][yaw]=max(int(n),result["max_forward_steps_by_yaw"].get(yaw,0))
        # This summary is explanatory, not an authorization; catalog is sole authority.
        if not motions:result.pop("max_forward_steps_by_yaw",None)
    if isinstance(context.get("mapping_context"),dict):
        m=pick(context["mapping_context"],("known_free_cells","occupied_cells",
                                           "reachable_observed_frontier_cells","current_frontier_distance_cells"))
        if not canonical:
            m["known_path_frontier_approaches"]=[pick(r,("id","estimated_known_path_distance_m"))
                                                  for r in approaches.values()]
        result["mapping_context"]=m
    # Canonical semantic entities: include room-owned records that fell outside
    # the top-level ranked list. Room summaries use references, never copies.
    tables={key:deepcopy(_records(context.get(key))) for key in
            ("working_landmarks","working_portals","working_relations","open_knowledge_gaps","recent_online_instances")}
    room_context=deepcopy(context.get("room_context") or {})
    room_context.pop("new_room_gap_ids",None)
    if "room_viewpoint_candidates" in room_context:
        room_context["room_viewpoint_candidate_ids"]=[v["id"] for v in room_context.pop("room_viewpoint_candidates") if "id" in v]
    for room in _records(room_context.get("rooms")).values():
        for key,table,dest in (("landmarks","working_landmarks","landmark_ids"),
                               ("portals","working_portals","portal_ids"),
                               ("spatial_relations","working_relations","relation_ids"),
                               ("entity_candidates","recent_online_instances","entity_candidate_ids"),
                               ("knowledge_gaps","open_knowledge_gaps","knowledge_gap_ids")):
            rows=_records(room.pop(key,{}))
            room[dest]=list(rows)
            for ident,row in rows.items():
                tables[table][ident]={**row,**tables[table].get(ident,{})}
        room["observed_view_sectors"]=_sector_summary(room.get("observed_view_sectors",[]))
        if room.get("region_features"):
            room["region_features"]=list(dict.fromkeys(room["region_features"]))
        room.pop("completion_decision_id",None)
    if "room_context" in context:result["room_context"]=clean(room_context)
    for key,table in tables.items():
        if key in context or table:
            result[key]={ident:(_gap(row) if key=="open_knowledge_gaps" else _entity(row,refs))
                         for ident,row in table.items()}
    for key in ("working_regions","recent_region_candidates"):
        if key in context:result[key]={ident:_entity(row,refs)|pick(row,("region_category",)) for ident,row in context[key].items()}
    if "task_region_observations" in context:
        result["task_region_observations"]=[pick(r,("frame","room","room_features","cues","survey_cues","phase"))
                                             for r in context["task_region_observations"]]
    if "prior" in context:
        feedback=(context.get("last_action_feedback") or {}).get("choice")
        result["prior"]=[pick(r,("navigate_to","yaw","steps","room","room_features","cues","survey_cues","stop","end"))
                         for r in context["prior"][-2:] if r!=feedback]
    if "last_action_feedback" in context and isinstance(context["last_action_feedback"],dict):
        feedback=context["last_action_feedback"]
        result["last_action_feedback"]={**pick(feedback,("new_evidence_cells","failure","arrived")),
             "choice":pick(feedback.get("choice") or {},("navigate_to","yaw","steps","room","room_features","stop","end")),
             "motion":pick(feedback.get("motion") or {},("arrived","failure","moves","actions","target_id","known_path_distance_m","new_evidence_cells"))}
    if isinstance(context.get("sensor_frontier_audit"),dict):
        audit=context["sensor_frontier_audit"]
        result["sensor_frontier_audit"]=pick(audit,("coverage_claim","true_coverage","actionable_frontier_groups",
            "pending_high_value_geometry_count","unresolved_sensor_limited_count","unattached_candidate_cells",
            "unattached_observed_components","unattached_visited_cells","connected_layers","observed_layers",
            "remaining_exploration_frontier_groups","suspended_frontier_groups","observation_receipts_summary"))
        result["sensor_frontier_audit"]["multilevel"]=pick(audit.get("multilevel",{}),("level_detection_status",
             "remaining_elevation_passages","remaining_local_step_inspections","remaining_substantial_elevation_passages",
             "estimated_connected_storeys","connected_floor_like_levels","elevation_search_deferred"))
    if "action_schema" in context:result["action_schema"]=compact_schema(context["action_schema"])
    if context.get("previous_invalid_response") is not None:
        result["previous_invalid_response"]={"rejected":True,"reason":context.get("validation_feedback","invalid decision")}
    return clean(result)

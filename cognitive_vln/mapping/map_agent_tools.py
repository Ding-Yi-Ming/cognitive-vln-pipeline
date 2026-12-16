"""Generate permitted operation IDs and translate validated operations into native tools.

The mapping executor still enforces its original swept-footprint, hazard, route,
loop and action-budget validators. This module accepts no model motion fields.
"""
from .map_agent_models import AgentAction, MapAgentPhase

def operation_catalog(request,phase):
    phase=MapAgentPhase(phase)
    task=phase==MapAgentPhase.EXPLORE_TASK
    global_phase=phase==MapAgentPhase.GLOBAL_COVERAGE
    if not (task or global_phase):raise ValueError("not a capture operation phase")
    motion="EXECUTE_TASK_WAYPOINT" if task else "NAVIGATE_TO_VIEWPOINT"
    rows={}
    def offer(op,ident,choice,description):
        if "exploration_registry_revision" in request and not (choice.get("geometry_repair") or choice.get("stop") or choice.get("end")):
            from .exploration_goals import goal_binding
            try:choice=goal_binding(request,choice)
            except ValueError:return
        key=(op,ident)
        if key in rows:raise ValueError("duplicate offered operation")
        rows[key]={"operation":op,"target_id":ident,"choice":choice,"description":description}
    exhausted=request.get("action_budget_exhausted",False)
    repair_only=request.get("geometry_repair_only_on_final_recovery",False)
    if not exhausted and not repair_only:
        for t in request.get("navigation_targets",[]):
            offer(motion,t["id"],{"navigate_to":t["id"]},"connected waypoint or frontier approach")
        for yaw in request.get("scan_yaws",[]):
            if type(yaw) is int:
                offer("REQUEST_SURVEY",f"scan:{yaw:+d}",{"yaw":yaw,"steps":0},"guarded in-place scan")
        for yaw,maximum in request.get("max_forward_steps_by_yaw",{}).items():
            for count in range(1,int(maximum)+1):
                angle=int(yaw)
                offer(motion,f"motion:{angle:+d}:{count}",{"yaw":angle,"steps":count},"guarded local motion")
        if request.get("survey_available"):
            offer("REQUEST_SURVEY","survey",{"survey":True},"capture additional sensor directions")
    if not exhausted or repair_only:
        for row in request.get("geometry_repair_candidates",[]):
            offer("REQUEST_SURVEY","repair:"+row["id"],{"geometry_repair":{"target_id":row["id"],
                "evidence_refs":row["evidence_refs"]}},"inspect program-supplied geometry hypothesis")
    if not repair_only:
        if task:offer("STOP",None,{"stop":True},"finish current task")
        elif request.get("global_geometry_ready"):
            offer("COMPLETE_GLOBAL_COVERAGE",None,{"end":True},"finish global coverage")
    blocked={"end":True}
    if global_phase:blocked["blocked"]=True
    offer("BLOCKED",None,blocked,"report specific unresolved or unsafe condition")
    return rows

def public_catalog(catalog):
    return [{"operation":row["operation"],"target_id":row["target_id"],
             "description":row["description"],
             **{k:row["choice"][k] for k in ("frontier_id","goal_id","goal_revision","viewpoint_id","observation_purpose") if k in row["choice"]}}
            for row in catalog.values()]

def execution_choice(action,request,phase,*,known_gaps=()):
    from copy import deepcopy
    from .teacher_mapping import validate_action
    if not isinstance(action,AgentAction):action=AgentAction.model_validate(action)
    if action.target_new_gap_index is not None:raise ValueError("new gap index must be bound before execution")
    catalog=operation_catalog(request,phase)
    offered=catalog.get((action.operation,action.target_id))
    if offered is None:raise ValueError("operation or target ID was not offered")
    if action.target_knowledge_gap is not None and action.target_knowledge_gap not in known_gaps:
        raise ValueError("unknown knowledge gap ID")
    if not action.reason.strip() or not action.purpose.strip():raise ValueError("operation needs a specific reason and purpose")
    choice=deepcopy(offered["choice"]);notes=action.observations.model_dump(exclude_defaults=True,exclude_none=True)
    verdict=notes.pop("repair_verdict",None)
    if verdict is not None and "geometry_repair" not in choice:raise ValueError("repair verdict without offered repair")
    if "geometry_repair" in choice:
        choice["geometry_repair"]["reason"]=action.reason
        if verdict is not None:choice["geometry_repair"]["verdict"]=verdict
    choice.update(notes,reason=action.reason)
    return validate_action(choice,request)

def validate_joint(decision,request,state,phase):
    """Only measured registered RGB evidence and offered IDs may enter proposals."""
    from .map_agent_models import JointMappingDecision
    from .object_vocabulary import BASE_OBJECTS, CORE_OBJECTS, DETAIL_OBJECTS
    from ..semantic.semantic_atoms import region_fields
    if not isinstance(decision,JointMappingDecision):
        decision=JointMappingDecision.model_validate(decision)
    policy=request.get("room_exploration_policy",{})
    if not policy.get("landmark_discovery",True) and decision.landmark_discovery:raise ValueError("landmark discovery disabled by experiment policy")
    if not policy.get("room_sufficiency",True) and decision.room_exploration:raise ValueError("room sufficiency disabled by experiment policy")
    if not policy.get("active_observation",True) and decision.observation_request:raise ValueError("active observation disabled by experiment policy")
    from .room_exploration import validate_room, proposed_gaps
    validate_room(decision,request,state)
    room_gaps=proposed_gaps(state,decision.room_exploration,request)
    choice=execution_choice(decision.navigation,request,phase,known_gaps=room_gaps)
    evidence=state["evidence_index"]
    allowed=set(request.get("joint_evidence_refs",[]))
    known=set().union(*(set(state[k]) for k in ("regions","entities","portals","approaches","knowledge_gaps")))
    known.update(state.get("joint_candidates",{}))
    regions=set(state.get("working_regions",{}))|set(state["regions"])
    known.update(regions)
    known.update(state.get("working_portals",{}))
    entity_ids=set(state["entities"])|set(state.get("online_instances",{}))
    known.update(entity_ids)
    def refs(values,*,physical=False):
        if not values or any(v not in allowed or v not in evidence or not evidence[v].get("rgb_sha256") or (physical and (evidence[v].get("source")=="matterport3d_original_rgbd" or not all(evidence[v].get(k) for k in ("camera_pose_world","camera_intrinsics","depth_sha256")))) for v in values):
            raise ValueError("proposal has no offered measured RGB evidence")
    from ..semantic.identity_merge import merge_plan
    merge_plan(state,[x.model_dump(mode="json") for x in decision.identity_merges])
    for row in decision.identity_merges:refs(row.evidence_refs)
    notes=decision.navigation.observations
    if notes.room and (not decision.scene_understanding or decision.scene_understanding.perspective!="camera_inside_candidate" or notes.room!=decision.scene_understanding.region_category):
        raise ValueError("room observation requires matching inside-camera candidate")
    proposed_regions={0:decision.scene_understanding,**{i+1:r for i,r in enumerate(decision.region_updates)}}
    def region_index(i):
        proposal=proposed_regions.get(i)
        if proposal is None or proposal.status=="uncertain" or proposal.region_action=="uncertain" or (not proposal.region_id and not proposal.region_category):
            raise ValueError("region proposal index must name a decided region in this response")
        return proposal.region_id or ("new",i)
    for row in ([decision.scene_understanding] if decision.scene_understanding else [])+decision.region_updates:
        refs(row.evidence_refs)
        if row.perspective=="camera_inside_candidate":
            current=[r for r in row.evidence_refs if evidence[r].get("frame_id")==request.get("frame")] if request.get("frame") is not None else row.evidence_refs
            refs(current,physical=True)
        if row.region_category:region_fields(row.region_category,row.features)
        if row.region_action in {"same_region","update_existing"} and row.region_id not in state.get("working_regions",{}):
            raise ValueError("region update must name an existing working region")
        if row.region_action=="create_candidate" and (row.region_id is not None or not row.region_category):
            raise ValueError("new region needs a category and a program-assigned ID")
        if row.region_id is not None and row.region_id not in state.get("working_regions",{}):raise ValueError("unknown working region ID")
        if any(r not in regions for r in row.adjacent_region_ids):raise ValueError("unknown adjacent region")
    for row in [*decision.landmark_discovery,*(decision.room_exploration.important_landmarks if decision.room_exploration else [])]:
        refs(row.evidence_refs)
        if row.region_proposal_index is not None:
            if row.region_id is not None:raise ValueError("choose either existing owner region or one region proposal")
            region_index(row.region_proposal_index)
        if row.matched_entity_id is not None and row.matched_entity_id not in entity_ids:raise ValueError("unknown matched entity ID")
        if any(ref not in row.evidence_refs or len(uv)!=2 or any(not 0<=x<=1 for x in uv) for ref,uv in row.image_points.items()):raise ValueError("invalid landmark image point")
        if row.landmark_id is not None and row.landmark_id not in state.get("working_landmarks",{}):raise ValueError("unknown landmark memory ID")
        if row.region_id is not None and row.region_id not in regions:raise ValueError("unknown landmark region")
        if not set(row.candidate_entity_ids)<=entity_ids:raise ValueError("unknown landmark entity candidate")
        if row.requested_viewpoint is not None and row.requested_viewpoint not in {t["id"] for t in request.get("navigation_targets",[])}:raise ValueError("unknown landmark observation viewpoint")
    for row in decision.entity_associations:
        refs(row.evidence_refs)
        if not row.category.strip() or len(row.category)>100 or any(v not in entity_ids for v in row.candidate_entity_ids):
            raise ValueError("unknown entity category or ID")
    # Both relations and map updates are recorded only as proposals. Keep
    # working landmark IDs separate from the instance IDs in entity_ids.
    known.update(state.get("working_landmarks",{}))
    for row in decision.spatial_relations:
        refs(row.evidence_refs)
        if row.subject_id not in known or row.object_id not in known:
            raise ValueError("unregistered spatial relation ID")
    for row in decision.portal_proposals:
        refs(row.evidence_refs)
        sides=[*row.candidate_region_ids,*(region_index(i) for i in row.region_proposal_indices)]
        if any(v not in regions for v in row.candidate_region_ids) or len(sides)>2 or len(set(sides))!=len(sides):raise ValueError("unregistered or duplicated portal side")
        if row.portal_id is not None and row.portal_id not in state.get("working_portals",{}):raise ValueError("unknown portal ID")
        if any(ref not in row.evidence_refs or len(uv)!=2 or any(not 0<=x<=1 for x in uv) for ref,uv in row.threshold_pixels.items()):raise ValueError("invalid normalized threshold pixels")
    for row in decision.map_updates:
        refs(row.evidence_refs)
        geometry={x.get("id") for x in request.get("geometry_repair_candidates",[]) if isinstance(x,dict)}
        if row.target_id not in known and not (row.operation=="request_review" and row.target_id in geometry):raise ValueError("unknown proposal target")
    for row in decision.perception_requests:
        refs(row.frame_refs,physical=row.tool in {"sam","spatial_understanding","portal_verification"})
        if row.tool not in request.get("available_perception_tools",[]):raise ValueError("perception tool is not currently available")
        vocabulary={"core":CORE_OBJECTS,"extended":DETAIL_OBJECTS,"full":BASE_OBJECTS}[row.vocabulary_tier]
        if any(not c.strip() or len(c)>100 for c in row.requested_categories) or any(v not in entity_ids for v in row.target_entity_ids):
            raise ValueError("invalid perception category or target")
        if not set(row.target_region_ids)<=set(state["working_regions"]) or not set(row.target_portal_ids)<=set(state["working_portals"]):raise ValueError("unknown spatial perception target")
        if row.tool=="spatial_understanding" and not row.target_region_ids:raise ValueError("spatial understanding requires a registered region target")
        if row.tool=="portal_verification" and not row.target_portal_ids:raise ValueError("portal verification requires a registered portal target")
    if decision.observation_request:
        if request.get("remaining_observation_budget",0)<=0:raise ValueError("observation budget exhausted")
        action=decision.navigation
        if decision.observation_request.target_id!=action.target_id:
            raise ValueError("observation target must equal offered navigation target")
        if action.operation=="REQUEST_SURVEY" and (action.target_id=="survey" or (action.target_id or "").startswith("scan:")):
            pass
        elif action.operation in {"EXECUTE_TASK_WAYPOINT","NAVIGATE_TO_VIEWPOINT"}:
            target=next((t for t in request.get("navigation_targets",[]) if t["id"]==action.target_id),None)
            if target is None or type(target.get("known_path_distance_m")) not in (int,float) or not 0<=target["known_path_distance_m"]<=request.get("max_observation_detour_m",0):
                raise ValueError("observation needs a bounded, offered connected viewpoint")
            gap=room_gaps.get(action.target_knowledge_gap)
            if not gap or gap.get("status") in {"resolved","rejected"}:raise ValueError("moving observation requires a pending knowledge gap")
        else:raise ValueError("observation must use a safe survey or connected viewpoint before STOP")
    return choice

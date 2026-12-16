"""Room exploration controller: GPT determines semantics; native tools determine safety."""
from copy import deepcopy
from .room_knowledge_state import room_candidate_id,new_room,physical,union,summarize,gap_id

def room_context(state,request,refs,scope=None,selected=None):
    from .decision_scope import build_decision_scope,select_local_records
    scope=scope or build_decision_scope(state,request)
    if selected is None:selected,_=select_local_records(state,request,scope)
    rooms=state.get("room_knowledge",{})
    visible=[r for r in refs if r in scope.current_refs and physical(state["evidence_index"].get(r,{}))]
    return {"room_candidate_id":room_candidate_id(state,request),"active_room_id":scope.current_room_id,
            "room_candidate_evidence":visible,
            "identity_candidate_region_ids":sorted(scope.identity_candidate_region_ids),
            "rooms":{k:summarize(rooms[k],selected) for k in sorted(scope.room_ids)},
            "room_viewpoint_candidates":safe_viewpoints(request)}

def safe_viewpoints(request):
    from .knowledge_acquisition import live_viewpoint_candidates
    admitted=({r["id"] for r in request.get("frontier_catalog",[]) if r.get("goal_id") and not r.get("exploration_suspended")}
              if "exploration_registry_revision" in request else None)
    return live_viewpoint_candidates(request.get("navigation_targets",[]),
                                     request.get("max_observation_detour_m",4),admitted_goals=admitted)

def _gap_resolution_evidence(state,old,refs,request):
    """Accept acquired evidence, regardless of which room the camera is in."""
    index=state.get("evidence_index",{})
    previous={index.get(r,{}).get("evidence_id",r) for r in old.get("evidence_refs",[])}
    normal={r for r in refs if request and r in request.get("joint_evidence_refs",[])
        and index.get(r,{}).get("frame_id")==request.get("frame") and physical(index.get(r,{}))
        and index.get(r,{}).get("evidence_id",r) not in previous}
    acquired=set(refs)&set(old.get("observation_evidence_refs",[]))
    if not old or not (acquired or normal or old.get("status")=="resolved"):
        raise ValueError("gap resolution requires newly acquired observation evidence")
    return sorted(acquired|normal)

def proposed_gaps(state,decision,request=None):
    """GPT may update any offered existing gap, including object/portal gaps.

    The model-view allowlist checks offered IDs before this function. Preserve
    existing ownership and target identity; camera location is provenance only.
    No semantic disposition creates a native traversability or motion edge.
    """
    result=deepcopy(state["knowledge_gaps"])
    if decision is None:return result
    explicit=set()
    for proposal in decision.unresolved_knowledge:
        ident=proposal.gap_id or gap_id(decision.room_id,proposal)
        old=result.get(ident,{})
        if proposal.gap_id and not old:
            raise ValueError("room gap ID must name an existing gap")
        if proposal.gap_id and request and "open_knowledge_gaps" in request and ident not in request["open_knowledge_gaps"]:
            raise ValueError("gap ID must be offered in this request")
        explicit.add(ident)
        # Only genuinely new room gaps belong to the currently assessed room.
        identity={} if old else {"room_id":decision.room_id,"target_id":decision.room_id}
        update={**old,**identity,
            "kind":old.get("kind",proposal.kind),
            "reason":old.get("reason",proposal.description) if proposal.status=="resolved" else proposal.description,
            "importance":proposal.importance,
            "status":proposal.status,"source":"gpt_room_exploration",
            "candidate_nodes":old.get("candidate_nodes",[]),
            "evidence_refs":union(old.get("evidence_refs",[]),proposal.evidence_refs),
            "last_assessed_room_id":decision.room_id,"revision":state["revision"]+1}
        if proposal.status=="resolved":
            acquired=_gap_resolution_evidence(state,old,proposal.evidence_refs,request)
            update.update(observation_evidence_refs=union(old.get("observation_evidence_refs",[]),acquired),
                resolution_evidence_refs=union(old.get("resolution_evidence_refs",[]),proposal.evidence_refs),
                resolution=proposal.description,resolved_revision=state["revision"]+1)
        result[ident]=update
    # resolved_knowledge_refs is itself an explicit semantic assertion. Do not
    # force GPT to duplicate it in another field when current evidence suffices.
    # An explicit contradictory pending/blocked proposal is still invalid.
    for ident in decision.resolved_knowledge_refs:
        old=result.get(ident)
        if not old or ident in explicit or old.get("status") in {"resolved","rejected"}:continue
        if request and "open_knowledge_gaps" in request and ident not in request["open_knowledge_gaps"]:
            raise ValueError("gap ID must be offered in this request")
        acquired=_gap_resolution_evidence(state,old,decision.evidence_refs,request)
        result[ident]={**old,"status":"resolved","source":"gpt_room_exploration",
            "last_assessed_room_id":decision.room_id,"revision":state["revision"]+1,
            "resolved_revision":state["revision"]+1,
            "resolution":decision.sufficiency_reason,
            "evidence_refs":union(old.get("evidence_refs",[]),decision.evidence_refs),
            "observation_evidence_refs":union(old.get("observation_evidence_refs",[]),acquired),
            "resolution_evidence_refs":union(old.get("resolution_evidence_refs",[]),decision.evidence_refs)}
    return result

def bind_new_gap(joint,state,request=None):
    """Resolve a request-local index into a deterministic program-owned ID."""
    action=joint.navigation
    index=action.target_new_gap_index
    if index is None:return joint
    d=joint.room_exploration
    if action.target_knowledge_gap is not None or d is None or joint.observation_request is None:
        raise ValueError("new gap index requires a dedicated room observation without an existing gap ID")
    if index>=len(d.unresolved_knowledge):
        raise ValueError("new gap index outside the current proposal list")
    proposal=d.unresolved_knowledge[index]
    if proposal.gap_id is not None or proposal.status!="pending":
        raise ValueError("new gap index must select a pending proposal without an ID")
    ident=gap_id(d.room_id,proposal)
    # Validate ownership and resolution conditions before binding.
    proposed_gaps(state,d,request)
    return joint.model_copy(update={"navigation":action.model_copy(update={
        "target_knowledge_gap":ident,"target_new_gap_index":None})})


def room_assessment_required(request):
    """Use the collector's semantic events, not generic replanning signals."""
    if not (request.get("room_exploration_policy") or {}).get("room_sufficiency",True):
        return False
    if request.get("geometry_repair_only_on_final_recovery"):
        return False
    event=request.get("cognition_event") or {}
    reasons={str(x).upper() for x in event.get("reasons",[])}
    kind=event.get("type") or event.get("event_type")
    if kind:reasons.add(str(kind).upper())
    # These signals reflect new semantic evidence or a room knowledge gap.
    if any(reason.startswith(("ROOM_","REGION_","KNOWLEDGE_GAP","OBSERVATION_"))
           or reason in {"APPROACH_PORTAL","NEW_LANDMARK_CANDIDATE","PERCEPTION_RESULT"}
           for reason in reasons):
        return True
    # A POST_TASK phase start is the native geometry scheduler's start,
    # not a new language-navigation task or a new room.
    if request.get("phase")=="POST_TASK" or request.get("exploration_scope")=="global_completion":
        return False
    return event.get("requires_joint_cognition") is True and bool(
        reasons & {"TASK_START","PERIODIC_COGNITION"})

def validate_room_presence(joint,request):
    if room_assessment_required(request) and joint.room_exploration is None:
        raise ValueError("room_exploration required for this cognition event: submit current room object_visibility_assessment and traversable_space_assessment (uncertain or insufficient when evidence is incomplete)")

def bind_room_identity(joint,request,state):
    """Resolve redundant room/category fields from one GPT region decision.

    Never infer room identity from proximity. Existing region IDs must first
    have passed the model-view allowlist. New regions get a program-owned ID.
    """
    d=joint.room_exploration
    scene=joint.scene_understanding
    ctx=request.get("room_context") or {}
    if d is not None and ctx:
        rid=d.room_id
        inside=scene is not None and scene.perspective=="camera_inside_candidate"
        if inside and scene.region_id and scene.region_action in {"same_region","update_existing"}:
            owners=[k for k,v in state.get("room_knowledge",{}).items() if v.get("region_id")==scene.region_id]
            if not owners:owners=[k for k,v in ctx.get("rooms",{}).items() if v.get("region_id")==scene.region_id]
            rid=owners[0] if len(owners)==1 else ctx.get("room_candidate_id") if not owners else rid
        elif inside and scene.region_action=="create_candidate":
            active=ctx.get("active_room_id")
            rid=active if active and not ctx.get("rooms",{}).get(active,{}).get("region_id") else ctx.get("room_candidate_id")
        elif rid is None:
            rid=ctx.get("active_room_id") or ctx.get("room_candidate_id")
        changes={"room_id":rid}
        if inside and scene.region_category:changes["region_category"]=scene.region_category
        d=d.model_copy(update=changes)
        joint=joint.model_copy(update={"room_exploration":d})
    notes=joint.navigation.observations
    if scene and scene.perspective=="camera_inside_candidate" and scene.region_category:
        notes=notes.model_copy(update={"room":scene.region_category,"room_features":scene.features})
    elif notes.room:
        notes=notes.model_copy(update={"room":None,"room_features":[]})
    return joint.model_copy(update={"navigation":joint.navigation.model_copy(update={"observations":notes})})

def validate_room(joint,request,state):
    validate_room_presence(joint,request)
    d=joint.room_exploration
    if d is None:return
    ctx=request.get("room_context") or room_context(state,request,request.get("joint_evidence_refs",[]))
    scene=joint.scene_understanding
    # The region identity may have been supplied as a concise index row.
    # After model-view validation, Native may derive its known room ID.
    derived={k for k,v in state.get("room_knowledge",{}).items() if scene and scene.region_id and scene.perspective=="camera_inside_candidate" and v.get("region_id")==scene.region_id}
    if d.room_id not in {ctx["room_candidate_id"],*ctx["rooms"],*derived}:
        raise ValueError("unknown room ID")
    allowed=set(request.get("joint_evidence_refs",[]))
    if not set(d.evidence_refs)<=allowed or not all(r in state["evidence_index"] for r in d.evidence_refs):
        raise ValueError("room decision requires offered evidence")
    if not set(d.evidence_refs)&set(ctx["room_candidate_evidence"]):
        raise ValueError("room decision requires current measured camera evidence")
    scene=joint.scene_understanding
    if d.room_id==ctx["room_candidate_id"] and d.exploration_status=="sufficient" and not (
            scene and scene.perspective=="camera_inside_candidate" and scene.region_category):
        raise ValueError("new room cannot be sufficient without inside-camera region candidate")
    old=state.get("room_knowledge",{}).get(d.room_id,{})
    if old.get("region_id") and scene and scene.perspective=="camera_inside_candidate" and (
            (scene.region_id and old["region_id"]!=scene.region_id) or scene.region_action=="create_candidate"):
        raise ValueError("room decision conflicts with current region")
    if scene and scene.region_id and scene.perspective=="camera_inside_candidate":
        owners=[k for k,v in state.get("room_knowledge",{}).items() if v.get("region_id")==scene.region_id]
        if owners and d.room_id not in owners:raise ValueError("reuse the existing room identity")
    if d.exploration_status=="sufficient":
        inside=set(scene.evidence_refs) if scene and scene.perspective=="camera_inside_candidate" else set(
            state.get("working_regions",{}).get(old.get("region_id"),{}).get("inside_evidence_refs",[]))
        if not inside&set(d.evidence_refs)&set(ctx["room_candidate_evidence"]):
            raise ValueError("sufficiency needs current inside-camera evidence")
    for p in d.unresolved_knowledge:
        if not set(p.evidence_refs)<=allowed:raise ValueError("gap evidence not offered")
    known=set().union(*(set(state.get(k,{})) for k in ("entities","online_instances","working_landmarks",
            "working_relations","working_portals","working_regions","knowledge_gaps","room_knowledge")))
    if not set(d.important_entities)<=set(state["entities"])|set(state.get("online_instances",{})):
        raise ValueError("unknown room entity")
    if not set(d.important_relations)<=set(state.get("working_relations",{})):
        raise ValueError("unknown room relation")
    if not set(d.portal_assessments)<=set(state.get("working_portals",{}))|set(state.get("portals",{})):
        raise ValueError("unknown room portal")
    gaps=proposed_gaps(state,d,request)
    if not set(d.resolved_knowledge_refs)<=known|allowed:raise ValueError("unknown sufficiency reference")
    if any(r in gaps and gaps[r].get("status")!="resolved" for r in d.resolved_knowledge_refs):
        raise ValueError("unresolved gap cannot be cited as resolved knowledge")
    if d.exploration_status=="sufficient":
        if not d.resolved_knowledge_refs or not d.sufficiency_reason.strip():
            raise ValueError("sufficiency requires reason and knowledge references")
        if not (d.region_category or old.get("region_category") or (scene and scene.region_category)):
            raise ValueError("sufficiency requires region understanding")
        if any(g.get("room_id")==d.room_id and g.get("importance")=="high" and g.get("status")!="resolved"
               for g in gaps.values()):
            raise ValueError("important room knowledge remains unresolved")
    if d.candidate_viewpoint_id is not None:
        offered={t["id"] for t in ctx["room_viewpoint_candidates"]}
        offered.update("scan:%+d"%y for y in request.get("scan_yaws",[]) if type(y) is int)
        if request.get("survey_available"):offered.add("survey")
        if d.exploration_status!="continue" or d.candidate_viewpoint_id not in offered or not d.next_observation_goal:
            raise ValueError("invalid room observation viewpoint")
        if not joint.observation_request or joint.observation_request.target_id!=d.candidate_viewpoint_id:
            raise ValueError("room observation must match the guarded native observation request")
        target_gap=gaps.get(joint.navigation.target_knowledge_gap)
        if not target_gap or target_gap.get("status")!="pending":
            raise ValueError("room observation must target an offered open gap")

    # Semantic sufficiency requires two independently grounded assessments.
    # Only native measured geometry may establish traversability.
    objects=d.object_visibility_assessment
    space=d.traversable_space_assessment
    index=state["evidence_index"]
    for name,assessment in (("object visibility",objects),("traversable space",space)):
        refs=set(assessment.evidence_refs)
        if not assessment.reason.strip() or not refs or not refs<=allowed or not refs<=set(index):
            raise ValueError(f"{name} assessment requires a reason and offered evidence")
        if not all(index[r].get("rgb_sha256") for r in refs):
            raise ValueError(f"{name} assessment requires actual visual evidence")
        if assessment.status=="sufficient":
            if not any(fact.strip() for fact in assessment.observed_facts):
                raise ValueError(f"{name} sufficiency requires concrete observed facts")
            if any(area.strip() for area in assessment.unresolved_areas):
                raise ValueError(f"{name} sufficiency conflicts with material unresolved areas")
    if not any(physical(index[r]) for r in space.evidence_refs):
        raise ValueError("traversable space assessment requires measured RGB-D evidence")
    if d.exploration_status=="sufficient":
        if objects.status!="sufficient" or space.status!="sufficient":
            raise ValueError("room sufficient requires both object visibility and traversable space sufficient")
        current=set(ctx["room_candidate_evidence"])
        if not set(objects.evidence_refs)&current&inside:
            raise ValueError("object visibility sufficiency requires current inside-camera evidence")
        if not set(space.evidence_refs)&current&inside:
            raise ValueError("traversable space sufficiency requires current measured inside-camera evidence")
    if d.exploration_status=="blocked" and objects.status==space.status=="sufficient":
        raise ValueError("blocked requires important unresolved uncertainty")

def observing_without_assessment(state,working,joint,request):
    """Preserve an unassessed room on missing/legacy GPT room output.

    No semantic completion is inferred. Create a new candidate only on a
    measured inside-region proposal or the initial measured task view.
    """
    refs=[r for r in request.get("joint_evidence_refs",[]) if
          physical(state["evidence_index"].get(r,{})) and state["evidence_index"][r].get("frame_id")==request.get("frame")]
    if not refs:return {}
    rooms=dict(state.get("room_knowledge",{}));prior=state.get("active_room")
    scene=joint.scene_understanding;region_id=None
    if scene and scene.perspective=="camera_inside_candidate":
        from ..semantic.candidate_resolver import region_identity
        rid=region_identity(state,f"{request['task']}:{request.get('seq')}",scene.model_dump(mode="json"))
        if rid in working.get("working_regions",{}):region_id=rid
    if region_id:
        rid=next((rid for rid,row in rooms.items() if row.get("region_id")==region_id),None)
        if rid is None and prior and not rooms.get(prior,{}).get("region_id"):rid=prior
        rid=rid or room_candidate_id(state,request)
    else:rid=prior or room_candidate_id(state,request)
    rev=state["revision"]+1
    if prior and prior!=rid and prior in rooms:
        old=rooms[prior]=deepcopy(rooms[prior]);old.update(left=True,phase="LEFT",revision=rev)
        if old["status"] not in {"sufficient","blocked"}:old["status"]="partial"
    row=deepcopy(rooms[rid]) if rid in rooms else new_room(rid,rev)
    row["task_ids"]=union(row["task_ids"],[request["task"]])
    row["evidence_refs"]=union(row["evidence_refs"],refs)
    if region_id:
        region=working["working_regions"][region_id]
        row.update(region_id=region_id,region_category=region.get("category"),
                   region_features=region.get("features",[]),
                   region_evidence_refs=region.get("inside_evidence_refs",[]))
    row.update(left=False,revision=rev)
    if row["status"] not in {"sufficient","blocked"}:
        row.update(status="observing",phase="INITIAL_OBSERVATION",source="measured_candidate")
    rooms[rid]=row
    from .decision_scope import refresh_semantic_room_memberships
    return {"room_knowledge":refresh_semantic_room_memberships(state,{**state,**working,"active_room":rid},rooms),"active_room":rid}

def apply_room(state,working,joint,request,key):
    d=joint.room_exploration
    if d is None:return observing_without_assessment(state,working,joint,request)
    rooms=dict(state.get("room_knowledge",{}))
    prior=state.get("active_room")
    rev=state["revision"]+1
    if prior and prior!=d.room_id and prior in rooms:
        previous=rooms[prior]=deepcopy(rooms[prior])
        previous.update(left=True,phase="LEFT",revision=rev)
        if previous["status"] not in {"sufficient","blocked"}:previous["status"]="partial"
    row=deepcopy(rooms[d.room_id]) if d.room_id in rooms else new_room(d.room_id,rev)
    row["task_ids"]=union(row["task_ids"],[request["task"]])
    row["left"]=False
    row["evidence_refs"]=union(row["evidence_refs"],d.evidence_refs)
    row["region_evidence_refs"]=union(row["region_evidence_refs"],[r for r in d.evidence_refs if state["evidence_index"][r].get("frame_id")==request.get("frame")])
    scene=joint.scene_understanding
    if scene and scene.perspective=="camera_inside_candidate":
        from ..semantic.candidate_resolver import region_identity
        rid=region_identity(state,key,scene.model_dump(mode="json"))
        if rid in working.get("working_regions",{}):row["region_id"]=rid
    row["region_category"]=d.region_category or (scene.region_category if scene and scene.perspective=="camera_inside_candidate" else None) or row["region_category"]
    row["region_features"]=union(row["region_features"],d.distinguishing_features)
    for ref in d.evidence_refs:
        evidence=state["evidence_index"][ref]
        if physical(evidence) and evidence.get("frame_id")==request.get("frame") and not any(v["evidence_ref"]==ref for v in row["observed_view_sectors"]):
            row["observed_view_sectors"].append(dict(evidence_ref=ref,evidence_refs=[ref],
                camera_pose_world=evidence["camera_pose_world"],source="measured",status="observed",revision=rev))
    # Model importance and shared images are not ownership evidence.
    # Validate against the pre-decision evidence; candidate resolution may
    # already have appended the same frame to a portal gap in this transaction.
    assessed=proposed_gaps(state,d,request)
    gaps=deepcopy(working.get("knowledge_gaps",state["knowledge_gaps"]))
    for gid,value in assessed.items():
        if value!=state["knowledge_gaps"].get(gid):
            gaps[gid]=value
    row["knowledge_gaps"]={k:v for k,v in gaps.items() if v.get("room_id")==d.room_id}
    row["unexplored_hypotheses"]=[v["reason"] for v in row["knowledge_gaps"].values() if v["status"]!="resolved"]
    status={"continue":"needs_more_evidence","sufficient":"sufficient","blocked":"blocked"}[d.exploration_status]
    if status=="needs_more_evidence" and request.get("remaining_observation_budget",1)<=0:
        status="partial"
    if status=="needs_more_evidence" and d.candidate_viewpoint_id:
        row["pending_observation"]={"target_id":d.candidate_viewpoint_id,
            "gap_id":joint.navigation.target_knowledge_gap,"expected_evidence":d.expected_evidence,
            "evidence_refs":d.evidence_refs,"source":"gpt","status":"planned","revision":rev}
    else:row.pop("pending_observation",None)
    # Semantic sufficiency is the GPT decision; optional metric SAM or portal checks do not revoke it.
    row.update(status=status,phase=("OBSERVATION_PLANNING" if row.get("pending_observation") else "REASSESSMENT") if status=="needs_more_evidence" else status.upper(),
        last_assessed_revision=rev,revision=rev,source="gpt_room_exploration",
        completion_decision_id=key if status=="sufficient" else None)
    row["object_visibility_assessment"]=d.object_visibility_assessment.model_dump(mode="json")
    row["traversable_space_assessment"]=d.traversable_space_assessment.model_dump(mode="json")
    row["exploration_decisions"].append({**d.model_dump(mode="json"),"decision_id":key,"revision":rev,"source":"gpt",
                                         "status":status})
    rooms[d.room_id]=row
    # Cross-room updates must immediately refresh the original room's derived
    # gap index without changing its camera/visit state or semantic assessment.
    from collections import defaultdict
    gaps_by_room=defaultdict(dict)
    for k,v in gaps.items():gaps_by_room[v.get("room_id")][k]=v
    for owner_id,owner in list(rooms.items()):
        owner_gaps=gaps_by_room.get(owner_id,{})
        if owner_gaps!=owner.get("knowledge_gaps",{}):
            owner=rooms[owner_id]=deepcopy(owner)
            owner["knowledge_gaps"]=deepcopy(owner_gaps)
            owner["unexplored_hypotheses"]=[v["reason"] for v in owner_gaps.values() if v["status"] not in {"resolved","rejected"}]
            owner["revision"]=rev
    from .decision_scope import refresh_semantic_room_memberships
    return {"room_knowledge":refresh_semantic_room_memberships(state,{**state,**working,"active_room":d.room_id,"knowledge_gaps":gaps},rooms),"active_room":d.room_id,"knowledge_gaps":gaps}

def finish_room(store,reason):
    state=store.state
    room_id=state.get("active_room")
    if not room_id:return
    rooms=deepcopy(state["room_knowledge"])
    row=rooms[room_id]
    if row["status"] not in {"sufficient","blocked"}:row["status"]="partial"
    row.update(left=True,phase="LEFT",revision=state["revision"]+1,exit_reason=reason)
    row.pop("pending_observation",None)
    row.pop("resume_task_subgoal",None)
    tasks=deepcopy(state["tasks"]);tasks.pop("active_observation",None)
    store.program_update(room_knowledge=rooms,active_room=None,tasks=tasks)

def begin_observation(store,request):
    state=store.state;key=f"{request.get('task')}:{request.get('seq')}"
    decision=state["joint_decisions"].get(key,{})
    if not decision.get("observation_request"):return
    room_id=(decision.get("room_exploration") or {}).get("room_id")
    from ..semantic.identity_merge import canonical_identity
    room_id=canonical_identity(state,"room_knowledge",room_id)
    if room_id not in state.get("room_knowledge",{}):return
    rooms=deepcopy(state["room_knowledge"]);row=rooms[room_id]
    if not row.get("pending_observation"):return
    row["pending_observation"]["status"]="executing"
    row["phase"]="OBSERVATION_EXECUTING"
    row.pop("resume_task_subgoal",None)
    tasks=deepcopy(state["tasks"])
    tasks["active_observation"]={"task":request.get("task"),"room_id":room_id,"decision_key":key}
    row["revision"]=state["revision"]+1
    store.program_update(room_knowledge=rooms,tasks=tasks)

def clear_stale_task_observation(store,task):
    """Cancel only the old task subgoal; observed facts remain intact."""
    state=store.state;tasks=deepcopy(state.get("tasks",{}))
    active=tasks.get("active_observation") or {}
    if not active or active.get("task")==task:return
    rooms=deepcopy(state.get("room_knowledge",{}))
    row=rooms.get(active.get("room_id"))
    if row is not None:
        row.pop("pending_observation",None);row.pop("resume_task_subgoal",None)
        row["phase"]="REASSESSMENT";row["revision"]=state["revision"]+1
    tasks.pop("active_observation",None)
    store.program_update(room_knowledge=rooms,tasks=tasks)

def record_observation(store,room_id,refs,result,gap_id=None,*,decision_key=None):
    state=store.state
    from ..semantic.identity_merge import canonical_identity
    room_id=canonical_identity(state,"room_knowledge",room_id)
    if room_id not in state.get("room_knowledge",{}):return
    rooms=deepcopy(state["room_knowledge"]);row=rooms[room_id]
    row["evidence_refs"]=union(row["evidence_refs"],refs)
    active=(state.get("tasks",{}).get("active_observation") or {})
    if decision_key is not None and active and active.get("decision_key")!=decision_key:
        # The execution ledger preserves the late receipt. Do not overwrite a newer plan.
        store.program_update(room_knowledge=rooms)
        return
    row["phase"]="REASSESSMENT"
    row.pop("pending_observation",None)
    row["revision"]=state["revision"]+1
    row["last_observation"]={"evidence_refs":list(refs),"status":"new_evidence_unverified" if refs and not result.get("failure") else "unresolved",
                              "source":"capture_executor","revision":row["revision"],"gap_id":gap_id}
    row["knowledge_gaps"]={k:deepcopy(v) for k,v in state["knowledge_gaps"].items() if v.get("room_id")==room_id}
    for ref in refs:
        evidence=state["evidence_index"].get(ref,{})
        if physical(evidence) and not any(v["evidence_ref"]==ref for v in row["observed_view_sectors"]):
            row["observed_view_sectors"].append(dict(evidence_ref=ref,evidence_refs=[ref],
                camera_pose_world=evidence["camera_pose_world"],source="measured",status="observed",revision=row["revision"]))
    tasks=deepcopy(state["tasks"])
    if (tasks.get("active_observation") or {}).get("room_id")==room_id:
        tasks.pop("active_observation",None)
    row.pop("resume_task_subgoal",None)
    store.program_update(room_knowledge=rooms,tasks=tasks)

def update_landmark_detection(state,result,*,rebuild_rooms=True,candidate_ids=None):
    """Track actual per-category detector completion; never infer identity."""
    old_rows=state.get("working_landmarks",{})
    landmarks=dict(old_rows)
    for lid in (old_rows if candidate_ids is None else candidate_ids):
        if lid not in old_rows:continue
        original=old_rows[lid]
        landmark=deepcopy(original)
        category=landmark.get("detector_category")
        if not category:continue
        tasks=dict(landmark.get("detection_tasks",{}))
        for view in result.get("views",[]):
            ref=view.get("ref")
            from .landmark_measurement import canonical_ref
            index=state.get("evidence_index",{})
            matching=[r for r in landmark.get("evidence_refs",[]) if canonical_ref(r,index)==canonical_ref(ref,index)]
            if matching and category in view.get("category_status",{}):
                tasks[matching[0]]={"status":view["category_status"][category],
                    "evidence_id":view.get("evidence_id"),"artifact_id":view.get("artifact_id"),
                    "detector_fingerprint":view.get("detector_fingerprint"),"source":"sam_ledger",
                    "revision":state["revision"]+1}
        from .deferred_objects import apply_coarse_observations
        apply_coarse_observations(landmark,lid,result,state.get("evidence_index",{}))
        if not tasks:
            if landmark!=original:landmarks[lid]=landmark
            continue
        landmark["detection_tasks"]=tasks
        statuses={v["status"] for v in tasks.values()}
        landmark["detection_status"]="detector_mask_available" if "completed" in statuses else (
            "detector_completed_empty" if statuses=={"completed_empty"} else "partial_or_failed")
        if landmark!=original:landmarks[lid]=landmark
    updates={"working_landmarks":landmarks}
    if rebuild_rooms:
        from .decision_scope import rebuild_room_memberships
        updates["room_knowledge"]=rebuild_room_memberships({**state,**updates})
    return updates

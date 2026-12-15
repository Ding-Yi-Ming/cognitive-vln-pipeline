"""Retrieve related existing evidence, not a second keyframe selector."""
from pathlib import Path
from math import dist
from .processing_ledger import file_hash,identity

def retrieve(state,request,images,root,max_images=3,complex_max_images=4):
    event=request.get("cognition_event",{})
    complex_event=bool(request.get("geometry_repair_candidates") or request.get("route_survey") or
                       any("CONFLICT" in x or "PORTAL" in x or "GAP" in x for x in event.get("reasons",[])))
    budget=complex_max_images if complex_event else max_images
    if not 2<=max_images<=complex_max_images<=4:raise ValueError("invalid cognition image budgets")
    # Existing measured navigation preview, geometry preview and any repair/
    # survey panels are mandatory; do not delete safety-critical inputs.
    images=list(images)
    if len(images)>complex_max_images:raise ValueError("too many mandatory navigation evidence panels")
    current=request.get("frame")
    survey=set((request.get("route_survey") or {}).get("frames",{}).values())
    evidence=state["evidence_index"]
    refs=[ref for ref,row in sorted(evidence.items()) if row.get("rgb_sha256") and
          (row.get("frame_id")==current or row.get("frame_id") in survey and row.get("view")=="front")]
    seen={evidence[ref].get("evidence_id",ref) for ref in refs}
    seen_hashes={evidence[ref]["rgb_sha256"] for ref in refs}
    related=[]
    if event.get("requires_joint_cognition",True):
        previous=[v for v in state["joint_decisions"].values() if v.get("task")==request["task"]]
        last=previous[-1] if previous else {}
        gap=state["knowledge_gaps"].get(last.get("navigation",{}).get("target_knowledge_gap"),{})
        related.extend((r,"pending_gap") for r in [*gap.get("observation_evidence_refs",[]),*gap.get("evidence_refs",[])])
        room=state.get("room_knowledge",{}).get(state.get("active_room"),{})
        related.extend((r,"room_observation") for r in room.get("last_observation",{}).get("evidence_refs",[]))
        related.extend((r,"room_representative") for r in reversed(room.get("region_evidence_refs",[])))
        for portal in room.get("portals",{}).values():related.extend((r,"room_portal") for r in portal.get("evidence_refs",[]))
        for entity in room.get("entity_candidates",{}).values():related.extend((r,"room_entity") for r in entity.get("evidence_refs",[]))
        last_frame=last.get("frame")
        rooms=[(rid,row) for rid,row in state.get("working_regions",{}).items() if any(ref.split(":")[0] in {current,last_frame} for ref in row.get("inside_evidence_refs",[]))]
        for rid,row in sorted(rooms,key=lambda item:(-item[1].get("last_assessed_revision",0),item[0])):
            related.extend((r,"related_region:"+rid) for r in row.get("representative_evidence_refs",[]))
    # Keep task-critical images first; rank historical candidates by their
    # purpose, availability of metric evidence, proximity and freshness.
    reasons=" ".join(event.get("reasons",[]))
    priorities={"pending_gap":0,"room_portal":1 if "PORTAL" in reasons else 3,
                "room_observation":1,"room_representative":2,"room_entity":4}
    pose=request.get("pose") or {}
    xyz=pose.get("position") if isinstance(pose,dict) else pose
    def rank(item):
        ref,reason=item; row=evidence.get(ref,{})
        camera=row.get("camera_pose_world") or {}
        pos=camera.get("position") if isinstance(camera,dict) else None
        try: distance=dist(xyz,pos)
        except (TypeError,ValueError): distance=float("inf")
        frame=str(row.get("frame_id","")).lstrip("f")
        return (priorities.get(reason,5),not bool(row.get("depth_sha256")),
                distance,-int(frame) if frame.isdecimal() else 0,ref)
    selected=[]
    from .information_retriever import _near_duplicate
    selected_rows=[evidence[ref] for ref in refs]
    for ref,reason in sorted(related,key=rank):
        if len(images)>=budget:break
        row=evidence.get(ref,{})
        eid=row.get("evidence_id",ref)
        if eid in seen or row.get("rgb_sha256") in seen_hashes or not row.get("rgb_path") or row.get("source")=="matterport3d_original_rgbd":continue
        if any(_near_duplicate(row,old) for old in selected_rows):continue
        from ..io import relpath
        try:path=relpath(root,row["rgb_path"])
        except ValueError:continue
        if not path.is_file() or file_hash(path)!=row.get("rgb_sha256"):continue
        images.append(path);refs.append(ref);seen.add(eid);seen_hashes.add(row["rgb_sha256"])
        selected_rows.append(row)
        selected.append({"ref":ref,"evidence_id":eid,"image_index_1based":len(images),"reason":reason,
                         "frame":row.get("frame_id"),"view_direction":row.get("view"),
                         "timestamp_or_sequence":row.get("timestamp") or row.get("frame_id")})
    return refs,images,selected

def rank_records(state,section,refs,limit):
    """Retain the existing bounded semantic context, with evidence-first ranking."""
    active=state.get("active_room")
    room=state.get("room_knowledge",{}).get(active,{})
    region=room.get("region_id")
    local={region} if region is not None else set()
    local.update(state.get("working_regions",{}).get(region,{}).get("adjacent_region_ids",[]))
    refs=set(refs)
    rows=list(state.get(section,{}).items())
    def rank(pair):
        i,(ident,row)=pair
        rowrefs=set(row.get("evidence_refs",[]))|set(row.get("representative_evidence_refs",[]))|set(row.get("region_evidence_refs",[]))
        regional=ident in local or row.get("region_id") in local or bool(local.intersection(row.get("candidate_region_ids",[])))
        return (not bool(refs&rowrefs),not regional,not (active is not None and row.get("room_id")==active),-i)
    return [pair for _,pair in sorted(enumerate(rows),key=rank)[:limit]]


def cognition_fingerprint(request,state,refs,images,model,prompt):
    # Exclude audit/budget-only revisions: they do not change semantic evidence.
    relevant={key:state.get(key,{}) for key in ("working_regions","working_portals","working_landmarks","online_instances","knowledge_gaps","room_knowledge","active_room")}
    safety={key:request.get(key) for key in ("pose","instruction","navigation_targets","scan_yaws","max_forward_steps_by_yaw","remaining_action_budget","last_action_feedback","task_region_observations","route_survey","geometry_repair_candidates","exploration_registry_revision","frontier_catalog","global_geometry_ready")}
    return identity({"task":request["task"],"event":request.get("cognition_event"),"evidence_ids":sorted(state["evidence_index"][ref].get("evidence_id",ref) for ref in refs),"image_hashes":[file_hash(p) for p in images],"relevant_state":relevant,"navigation":safety,"model":model,"prompt":prompt})


def request_fingerprint(request,state,refs,images,model,prompt):
    """Stable input key for replay of one concrete decision, not semantic state."""
    fields=("task","seq","frame","phase","instruction","pose","cognition_event","navigation_targets",
            "scan_yaws","max_forward_steps_by_yaw","remaining_action_budget","last_action_feedback",
            "route_survey","geometry_repair_candidates","survey_available","action_budget_exhausted",
            "exploration_registry_revision","frontier_catalog","global_geometry_ready")
    return identity({"request":{k:request.get(k) for k in fields},
        "evidence":[(ref,state["evidence_index"][ref].get("evidence_id"),state["evidence_index"][ref].get("rgb_sha256")) for ref in refs],
        "images":[file_hash(p) for p in images],"model":model,"prompt":prompt})

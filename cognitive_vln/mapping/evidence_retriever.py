"""Retrieve related existing evidence, not a second keyframe selector."""
from pathlib import Path
from math import dist
from .processing_ledger import file_hash,identity

def similar_rgbd_ref(a,b,evidence,root,cache):
    """Conservatively suppress a redundant optional historical RGB panel.

    Reuse the existing semantic RGB-D change test, not a pose-only rule.
    No capture or raw SAM evidence is deleted; unavailable data keeps the view.
    """
    from .landmark_measurement import _close_view
    if not _close_view(a,b,evidence):return False
    from ..semantic.semantic_keyframes import rgb_profile,depth_profile,similar_observation
    import numpy as np
    def profile(ref):
        if ref in cache:return cache[ref]
        row=evidence.get(ref,{})
        result=None
        try:
            if row.get("rgb_path") and row.get("depth_path"):
                rgb=Path(root)/row["rgb_path"];depth=Path(root)/row["depth_path"]
                if (row.get("rgb_sha256") and row.get("depth_sha256") and
                        file_hash(rgb)==row["rgb_sha256"] and file_hash(depth)==row["depth_sha256"]):
                    raw=np.load(depth,allow_pickle=False)
                    if isinstance(raw,np.lib.npyio.NpzFile):
                        with raw as data:d=depth_profile(data["depth"])
                    else:d=depth_profile(raw)
                    result=(d,rgb_profile(rgb))
        except (OSError,ValueError,KeyError,TypeError):
            pass
        cache[ref]=result
        return result
    x,y=profile(a),profile(b)
    return x is not None and y is not None and similar_observation(x,y)

def memory_views(state,current_frame):
    """Expose measured images from decision poses without attaching them all."""
    poses={row["frame"]:row for row in state["joint_decisions"].values() if row.get("frame")}
    choices={}
    for ref,row in state["evidence_index"].items():
        frame=row.get("frame_id")
        if (frame not in poses or frame==current_frame or not row.get("rgb_sha256")
                or not row.get("rgb_path") or row.get("source")=="matterport3d_original_rgbd"):
            continue
        pose=row.get("camera_pose_world") or {}
        choices[ref]={"view":row.get("view"),"task":poses[frame]["task"],
                      "position":pose.get("position") if isinstance(pose,dict) else None}
    return choices


def retrieve(state,request,images,root,max_images=3,complex_max_images=4,*,selected_records=None):
    event=request.get("cognition_event",{})
    recall=request.get("recall_view")
    complex_event=bool(recall or request.get("geometry_repair_candidates") or request.get("route_survey") or
                       any("CONFLICT" in x or "PORTAL" in x or "GAP" in x for x in event.get("reasons",[])))
    budget=complex_max_images if complex_event or "EXPLORATION_ARRIVAL" in event.get("reasons",[]) else max_images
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
    related=[(recall,"requested_view")] if recall else []
    # Offer measured views from the preceding completed exploration macro.
    for observation in reversed(state.get("observation_history",[])):
        if observation.get("task")!=request.get("task"):continue
        motion=observation.get("result",{})
        if motion.get("exploration_locked") and motion.get("arrived"):
            if observation.get("seq")==request.get("seq",0)-1:
                related.extend((r,"exploration_route") for r in observation.get("evidence_refs",[])
                    if evidence.get(r,{}).get("view")=="front"
                    and evidence[r].get("depth_sha256")
                    and evidence[r].get("frame_id")!=current)
        break
    if event.get("requires_joint_cognition",True):
        from .decision_scope import select_local_records
        if selected_records is None:selected_records,_=select_local_records(state,request)
        for section,reason in (("knowledge_gaps","pending_gap"),("working_portals","room_portal"),
                               ("working_regions","room_representative"),("working_landmarks","room_entity"),
                               ("online_instances","room_entity"),("entities","room_entity")):
            for row in selected_records[section].values():
                related.extend((r,reason) for r in [*row.get("observation_evidence_refs",[]),
                    *row.get("representative_evidence_refs",[]),*row.get("evidence_refs",[])])
    # Keep task-critical images first; rank historical candidates by their
    # purpose, availability of metric evidence, proximity and freshness.
    reasons=" ".join(event.get("reasons",[]))
    priorities={"requested_view":-2,"exploration_route":-1,"pending_gap":0,"room_portal":1 if "PORTAL" in reasons else 3,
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
                -distance if reason=="exploration_route" and distance!=float("inf") else distance,-int(frame) if frame.isdecimal() else 0,ref)
    selected=[];profile_cache={}
    for ref,reason in sorted(related,key=rank):
        if len(images)>=budget:break
        row=evidence.get(ref,{})
        eid=row.get("evidence_id",ref)
        if (reason!="requested_view" and (eid in seen or row.get("rgb_sha256") in seen_hashes)) or not row.get("rgb_path") or row.get("source")=="matterport3d_original_rgbd":continue
        path=Path(root)/row["rgb_path"]
        if not path.is_file() or file_hash(path)!=row.get("rgb_sha256"):continue
        # Explicit pending-gap evidence may show a small but critical change;
        # preserve it, as well as all mandatory navigation/repair panels.
        if reason not in {"pending_gap","requested_view"} and any(similar_rgbd_ref(ref,old,evidence,root,profile_cache) for old in refs):continue
        images.append(path);refs.append(ref);seen.add(eid);seen_hashes.add(row["rgb_sha256"])
        selected.append({"ref":ref,"evidence_id":eid,"image_index_1based":len(images),"reason":reason})
    return refs,images,selected

def attachment_manifest(state,request,refs,images):
    """Exact panel indices after deduplication; never claim unattached RGB."""
    evidence=state.get("evidence_index",{})
    history={v["image_index_1based"]:v for v in request.get("retrieved_history_images",[])}
    survey=set((request.get("route_survey") or {}).get("frames",{}).values())
    unique=[];manifest=[];aliases=[];hashes={}
    for i,path in enumerate(images,1):
        name=Path(path).name
        if i in history:
            role={"exploration_route":"exploration_route_rgb","requested_view":"requested_history_rgb"}.get(history[i].get("reason"),"history_rgb")
            panel_refs=[history[i]["ref"]]
        elif name==request.get("geometry_repair_image"):
            role="geometry_repair";panel_refs=[r for row in request.get("geometry_repair_candidates",[]) for r in row.get("evidence_refs",[]) if evidence.get(r,{}).get("rgb_sha256")]
        elif name==request.get("survey_image"):
            role="survey_rgb";panel_refs=[r for r in refs if evidence.get(r,{}).get("frame_id") in survey and evidence[r].get("view")=="front"]
        elif i==1:
            role="current_rgb";panel_refs=[r for r in refs if evidence.get(r,{}).get("frame_id")==request.get("frame")]
        elif i==2:
            role="local_grid";panel_refs=[]
        else:
            role="other_panel";panel_refs=[]
        if role=="geometry_repair":
            refs=list(dict.fromkeys([*refs,*panel_refs]))
        panel_refs=[r for r in panel_refs if r in refs]
        key=file_hash(path)
        if key in hashes:
            j=hashes[key]
            manifest[j]["roles"]=sorted(set(manifest[j]["roles"])|{role})
            manifest[j]["evidence_refs"]=sorted(set(manifest[j]["evidence_refs"])|set(panel_refs))
            aliases.append({"duplicate_index":i,"representative_index":j+1})
        else:
            hashes[key]=len(unique);unique.append(path)
            manifest.append({"image_index_1based":len(unique),"roles":[role],"evidence_refs":panel_refs})
    offered={r for panel in manifest for r in panel["evidence_refs"]}
    return [r for r in refs if r in offered],unique,manifest,aliases

def rank_records(state,section,refs,limit,request=None):
    """Compatibility for offline callers; never refill a sparse eligible set."""
    from .decision_scope import select_local_records
    if request is None:
        frames={state.get("evidence_index",{}).get(r,{}).get("frame_id") for r in refs}-{None}
        request={"frame":next(iter(frames))} if len(frames)==1 else {}
    selected,_=select_local_records(state,request)
    return list(selected.get(section,{}).items())[:limit]


def cognition_fingerprint(request,state,refs,images,model,prompt):
    # Exclude audit/budget-only revisions: they do not change semantic evidence.
    relevant={key:state.get(key,{}) for key in ("semantic_cuts","working_regions","working_portals","working_landmarks","online_instances","knowledge_gaps","room_knowledge","active_room")}
    safety={key:request.get(key) for key in ("pose","instruction","navigation_targets","scan_yaws","max_forward_steps_by_yaw","remaining_action_budget","last_action_feedback","task_region_observations","route_survey","geometry_repair_candidates","exploration_registry_revision","frontier_catalog","global_geometry_ready","map_selection","recall_view","perception_available")}
    return identity({"task":request["task"],"event":request.get("cognition_event"),"evidence_ids":sorted(state["evidence_index"][ref].get("evidence_id",ref) for ref in refs),"image_hashes":[file_hash(p) for p in images],"relevant_state":relevant,"navigation":safety,"model":model,"prompt":prompt})


def request_fingerprint(request,state,refs,images,model,prompt):
    """Stable input key for replay of one concrete decision, not semantic state."""
    fields=("task","seq","frame","phase","instruction","pose","cognition_event","navigation_targets",
            "scan_yaws","max_forward_steps_by_yaw","remaining_action_budget","last_action_feedback",
            "route_survey","geometry_repair_candidates","survey_available","action_budget_exhausted",
            "exploration_registry_revision","frontier_catalog","global_geometry_ready","map_selection","recall_view","perception_available")
    return identity({"request":{k:request.get(k) for k in fields},
        "evidence":[(ref,state["evidence_index"][ref].get("evidence_id"),state["evidence_index"][ref].get("rgb_sha256")) for ref in refs],
        "images":[file_hash(p) for p in images],"model":model,"prompt":prompt})

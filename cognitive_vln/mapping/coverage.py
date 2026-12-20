"""Sensor-only connected mapping and task-boundary frontier assessment.

No map reference, simulator pathfinder, goal, or unobserved region is an input.
Observed convergence is not a claim of complete real-world coverage.
"""
from collections import deque
from copy import copy,deepcopy
from contextlib import nullcontext
import numpy as np
from scipy.ndimage import binary_dilation, label

from ..io import digest
from .geometry import Floor, MAX_UNVERIFIED_STEP_M, component_sets, graph_distances
from .multilevel import elevation_passages, multilevel_audit
from .spatial_tiles import (SpatialTiles, TILE_CELLS, graph_links, graph_components,
    approach_cells, frontier_components, bounded_frontier_window, fingerprint, window, boundary_masks)

CARDINAL=((-1,0),(1,0),(0,-1),(0,1))


def candidate_floor(source,radius,*,spatial=None):
    """Build evidence-constrained intra-layer links, before reachability filtering."""
    forbidden=source.blocked
    walk=getattr(source,"walk",np.zeros_like(source.nav)) & ~forbidden
    base=source.nav & source.free & ~forbidden
    candidates=base|walk
    clear=source.clearance.copy(); clear[walk]=np.maximum(clear[walk],radius)
    offsets=np.zeros((*source.nav.shape,2),dtype=float)
    heights=source.heights.copy() if source.heights is not None else np.full(source.nav.shape,source.y,dtype=float)
    for key,p in getattr(source,"walk_points",{}).items():
        if walk[key]:
            offsets[key]=np.asarray(p)[[0,2]]-(np.asarray(key)+source.origin+.5)*source.cell
            heights[key]=p[1]
    links=set()
    traversed=getattr(source,"walk_links",set())
    f=Floor(source.id,source.y,source.cell,source.origin,source.free,source.occupied,clear,candidates,
            links=links,heights=heights,offsets=offsets,hazard=source.hazard,
            suspected_hazard=source.suspected_hazard,hazard_regions=source.hazard_regions,
            support_boundary=source.support_boundary)
    f.cross_links=set(source.cross_links)
    f.support_heights=source.support_heights
    f.walk=walk.copy()
    f.walk_links=set(traversed)
    def edge_at(a):
        for dx,dz in ((1,0),(0,1),(1,1),(1,-1)):
            b=(a[0]+dx,a[1]+dz)
            if not f.contains(b): continue
            edge=tuple(sorted((a,b)))
            if edge in traversed:
                yield b;continue
            if abs(heights[a]-heights[b])>MAX_UNVERIFIED_STEP_M:
                continue
            if base[a] and base[b] and (not dx or not dz or base[a[0]+dx,a[1]] and base[a[0],a[1]+dz]):
                yield b;continue
            if (walk[a] and base[b] or walk[b] and base[a]) and (not dx or not dz or
                    source.free[a[0]+dx,a[1]] and source.free[a[0],a[1]+dz]):
                samples=[f.index(p) for p in np.linspace(f.xyz(a),f.xyz(b),5)]
                if all(f.contains(q) and source.free[q] and not source.occupied[q] for q in samples):
                    yield b
    if spatial is None or np.any(np.abs(offsets)>source.cell):
        if spatial is not None:spatial.retain("edge_tiles",())
        for x,z in np.argwhere(candidates):
            a=(int(x),int(z))
            links.update((a,b) for b in edge_at(a))
    else:
        f.links=graph_links(f,source,base,walk,traversed,spatial,edge_at)
    return f,walk,base


def pose_floor(floors,position):
    """Select the observed layer at this XYZ, never by XZ overlap alone."""
    candidates=[f for f in floors if f.contains(f.index(position))]
    return min(candidates,key=lambda f:abs(f.xyz(f.index(position))[1]-position[1]),default=None)


def audit_floor(source,f,walk,base,active,*,frontier_min_width_m=.2,frontier_approach_m=.5,local_radius_m=.5,parts=None,spatial=None):
    parts=component_sets(f) if parts is None else parts
    candidates=f.nav.copy()
    nav=np.zeros_like(candidates)
    for i,part in enumerate(parts):
        if i in active: nav[tuple(part.T)]=True
    f.nav=nav
    f.walk &= nav
    f.walk_links={e for e in f.walk_links if nav[e[0]] and nav[e[1]]}
    f.links={e for e in f.links if nav[e[0]] and nav[e[1]]}
    # Unknown is never relabelled as occupied or navigable. Only interfaces approached
    # via observed free evidence within the configured distance are actionable frontiers.
    unknown=~(source.free|source.blocked)
    # A provisional patch enclosed by observed floor can be inspected from
    # its perimeter. A suspected barrier at an opening still stops exploration
    # there until real evidence resolves it.
    suspected=source.suspected_hazard & ~(source.occupied|source.hazard|source.support_boundary)
    if suspected.any():
        labels,_=label(suspected)
        outside=binary_dilation(~(source.free|suspected))
        exposed=np.unique(np.concatenate((labels[outside],labels[0],labels[-1],labels[:,0],labels[:,-1])))
        unknown|=suspected & ~np.isin(labels,exposed)
    # Outside the currently acquired raster is also unknown, not a wall.
    # Cardinal contact avoids artificial frontiers diagonal to known wall corners.
    # An enclosed unknown sliver narrower than the robot's minimum passage is
    # retained as unknown evidence, but is not a reachable opening to navigate into.
    unknown_labels,unknown_count=label(unknown)
    exterior=set(unknown_labels[0,:])|set(unknown_labels[-1,:])|set(unknown_labels[:,0])|set(unknown_labels[:,-1])
    min_cells=max(1,int(np.ceil(frontier_min_width_m/source.cell-1e-8)))
    sizes=np.bincount(unknown_labels.ravel(),minlength=unknown_count+1)
    small=sizes<min_cells
    small[0]=False
    small[list(exterior)]=False
    small_holes=small[unknown_labels]
    conflict=getattr(source,"review_conflict",np.zeros_like(unknown)) & source.occupied
    other=candidates & ~nav
    if spatial is not None:
        border,seam,adjacent=boundary_masks(source,unknown,small_holes,other,conflict,spatial)
    else:
        border=binary_dilation(unknown&~small_holes)&source.free
        border[0,:]|=source.free[0,:];border[-1,:]|=source.free[-1,:]
        border[:,0]|=source.free[:,0];border[:,-1]|=source.free[:,-1]
        far_clear=binary_dilation(other,iterations=max(1,int(np.ceil(.35/source.cell))))
        seam=conflict & far_clear & ~source.hazard & ~source.support_boundary & ~source.suspected_hazard
        adjacent=binary_dilation(seam)&source.free
    # A raster edge or a free/blocked conflict is not a measured open
    # interface. Keep connectivity seams separate from genuine unknown cells.
    border &= binary_dilation(unknown&~small_holes)&source.free&~source.blocked
    max_steps=max(1,int(np.ceil(frontier_approach_m/source.cell)))
    if spatial is not None:
        depth,approach=approach_cells(f,source.free,border|adjacent,max_steps,spatial,MAX_UNVERIFIED_STEP_M)
    else:
        depth={tuple(p):0 for p in np.argwhere(nav)}
        approach={p:p for p in depth};queue=deque(depth)
        while queue:
            p=queue.popleft()
            if depth[p]>=max_steps: continue
            for dx,dz in CARDINAL:
                q=(p[0]+dx,p[1]+dz)
                if q not in depth and f.contains(q,source.free) and abs(f.heights[p]-f.heights[q])<=MAX_UNVERIFIED_STEP_M:
                    depth[q]=depth[p]+1;approach[q]=approach[p];queue.append(q)
    eligible=np.zeros_like(border);recheck=np.zeros_like(border)
    for p in depth:
        if border[p]:eligible[p]=True
        if adjacent[p]:recheck[p]=True
    if spatial is None:
        groups,count=label(eligible|recheck,structure=np.ones((3,3),dtype=int))
        coords=np.argwhere(groups)
        if len(coords):
            ids=groups[tuple(coords.T)]
            order=np.argsort(ids,kind="stable")
            clusters=np.split(coords[order],np.flatnonzero(np.diff(ids[order]))+1)
        else:clusters=[]
    else:
        clusters=frontier_components(eligible|recheck,source.origin,spatial)
    frontier=[];minor=0
    min_cells=max(1,int(np.ceil(frontier_min_width_m/source.cell-1e-8)))
    row_keys=set()
    for cells in clusters:
        # Preserve the legacy label and width filter; new decisions read both interfaces.
        review=not bool(eligible[tuple(cells.T)].any()) and bool(recheck[tuple(cells.T)].any())
        if len(cells)<min_cells and not review:
            minor+=len(cells);continue
        pad=max(1,int(np.ceil(local_radius_m/source.cell)))
        lo,hi=bounded_frontier_window(cells,source.nav.shape,pad)
        sl=window(lo,hi)
        if spatial is not None:
            # Exact row dependencies include every reachable approach, its
            # offset candidates and the measured local evidence.
            key=tuple(map(tuple,cells+source.origin))
            row_keys.add(key)
            app=tuple((tuple(np.asarray(approach[tuple(c)])+source.origin),depth[tuple(c)]) for c in cells)
            app_cells=np.asarray([approach[tuple(c)] for c in cells])
            low=np.maximum(0,np.minimum(lo,app_cells.min(axis=0)-3))
            high=np.minimum(source.nav.shape,np.maximum(hi,app_cells.max(axis=0)+4))
            row_sig=fingerprint(source.origin,low,high,
                (source.free,source.occupied,source.hazard,source.suspected_hazard,source.support_boundary,
                 candidates,nav,conflict,unknown,other,seam,eligible,recheck,f.heights,f.offsets),
                (app,source.cell,pad))
            old=spatial.entries["frontier_rows"].get(key)
            if old is not None and old[0]==row_sig:
                spatial.stats["frontier_rows_hits"]+=1
                frontier.append(old[1]);continue
        center=cells.mean(axis=0)
        p=tuple(min(cells,key=lambda q:(float(np.linalg.norm(q-center)),tuple(q))))
        q=approach[p]
        # Several sensor-confirmed, spatially separated observing poses along
        # this frontier. A single centroid can be obstructed or uninformative.
        choices={approach[tuple(c)] for c in cells}
        # A short offset from the nearest approach can reveal an occluded edge.
        for dx,dz in CARDINAL:
            z=(q[0]+dx*3,q[1]+dz*3)
            if f.contains(z,nav) and abs(f.heights[z]-f.heights[q])<=MAX_UNVERIFIED_STEP_M:
                choices.add(z)
        viewpoints=[q]
        for _ in range(3):
            remaining=[r for r in choices if min(np.linalg.norm(np.subtract(r,v)) for v in viewpoints)*source.cell>=.24]
            if not remaining: break
            viewpoints.append(max(remaining,key=lambda r:(min(np.linalg.norm(np.subtract(r,v)) for v in viewpoints),r)))
        # Count neighbouring unknown cells (not an invented room size).
        # This is a cheap local expected information gain proxy.
        target_mask=np.zeros(tuple(hi-lo),dtype=bool);target_mask[tuple((cells-lo).T)]=True
        neighbourhood=binary_dilation(target_mask,iterations=pad)
        gain=int((neighbourhood & (unknown[sl]|other[sl])).sum())
        def global_cells(mask):
            return (np.argwhere(mask)+lo+source.origin).astype(int).tolist()
        unknown_interfaces=global_cells(target_mask&eligible[sl])
        conflict_interfaces=global_cells(target_mask&recheck[sl])
        unknown_targets=global_cells(neighbourhood&unknown[sl])
        connectivity_gain=int((neighbourhood&other[sl]).sum())
        conflict_gain=int((neighbourhood&seam[sl]).sum())
        # Record actual local seam and both measured sides separately.
        # A nearby disconnected cell alone is not a repair hypothesis.
        seam_targets=global_cells(neighbourhood&seam[sl])
        two_sided=seam[sl]&binary_dilation(nav[sl],iterations=2)&binary_dilation(other[sl],iterations=2)
        repair_targets=global_cells(neighbourhood&two_sided)
        local_evidence=[(kind,(np.argwhere(mask[sl])+lo+source.origin).tolist())
                        for kind,mask in (("free",source.free),("occupied",source.occupied),
                                          ("hazard",source.hazard),("suspected",source.suspected_hazard),
                                          ("support_boundary",source.support_boundary),
                                          ("candidate",candidates),("connected",nav),("review_conflict",conflict))]
        signature=digest([(cells+source.origin).tolist(),local_evidence])
        frontier.append({"frontier_position":f.xyz(p),"approach_position":f.xyz(q),
                         "local_evidence_signature":signature,
                         "floor_id":source.id,
                         "boundary_xz_cells":[[int(v) for v in cell+source.origin] for cell in cells],
                         "boundary_cells":len(cells),"approach_distance_m":depth[p]*source.cell,
                         "classification":"contradictory_passage" if review else "unconfirmed_open_boundary",
                         "approach_positions":[f.xyz(v) for v in viewpoints],
                         "expected_gain_cells":gain,
                         "unknown_interface_cells":unknown_interfaces,"conflict_interface_cells":conflict_interfaces,
                         "unknown_target_cells":unknown_targets,"unknown_observation_gain":len(unknown_targets),
                         "connectivity_review_gain":connectivity_gain,"conflict_resolution_gain":conflict_gain,
                         "conflict_seam_cells":seam_targets,"two_sided_conflict_cells":repair_targets})
        if spatial is not None:
            spatial.entries["frontier_rows"][key]=(row_sig,frontier[-1])
            spatial.stats["frontier_rows_rebuilds"]+=1
    if spatial is not None:spatial.retain("frontier_rows",row_keys)
    # Keep per-state evidence separate so a newly measured occupied cell or changed classification
    # cannot be hidden by a net-area delta. Coordinates are globally aligned within this floor.
    observed={(int(x+source.origin[0]),int(z+source.origin[1]),kind,source.id)
              for mask,kind in ((source.free,"free"),(source.occupied,"occupied"),(source.hazard,"non_traversable"),
                                (source.suspected_hazard,"suspected_non_traversable"),
                                (source.support_boundary,"support_boundary")) for x,z in np.argwhere(mask)}
    audit={"geometry_mode":"sensor_connected","true_coverage":None,
           "reference_used":False,"known_free_cells":int(source.free.sum()),"known_occupied_cells":int(source.occupied.sum()),
           "confirmed_non_traversable_cells":int(source.hazard.sum()),
           "suspected_non_traversable_cells":int(source.suspected_hazard.sum()),
           "support_boundary_cells":int(source.support_boundary.sum()),
           "observed_free_beyond_path_cells":int((source.free&~walk).sum()),
           "active_cells":int(nav.sum()),"components":int(bool(nav.any())),
           "unattached_candidate_cells":int((candidates&~nav).sum()),
           "unattached_observed_components":len(parts)-len(active),
           "unattached_visited_cells":int((walk&~nav).sum()),
           "visited_cells_recovered_from_clearance":int((walk&~base&nav).sum()),
           "actionable_frontier_groups":len(frontier),"actionable_frontiers":frontier,
           "minor_frontier_cells":minor,"enclosed_subwidth_unknown_cells":int(small_holes.sum()),"other_unconfirmed_boundary_cells":int((border&~eligible).sum()),
           "observed_evidence_digest":digest(sorted(observed)),"cell_m":source.cell}
    return f,audit,observed


def connected_floor(source,start,*,radius,frontier_min_width_m=.2,frontier_approach_m=.5):
    """Compatibility helper for a single-layer map."""
    f,walk,base=candidate_floor(source,radius)
    root=f.index(start)
    active={i for i,part in enumerate(component_sets(f)) if any(tuple(p)==root for p in part)}
    return audit_floor(source,f,walk,base,active,frontier_min_width_m=frontier_min_width_m,
                       frontier_approach_m=frontier_approach_m)


def validate_task_traces(traces,mapping_task_budget=None):
    """Task-integrated capture forbids local extensions after a fixed task endpoint."""
    ids=set()
    for task_index,t in enumerate(traces,1):
        final=len(t["steps"])-1;boundary=t.get("task_end_step")
        if t["episode_id"] in ids or type(boundary)!=int or not 0<=boundary<=final:
            raise ValueError("invalid task boundary or repeated mapping task")
        ids.add(t["episode_id"])
        if "route_station_checks" in t:
            checked=set()
            for row in t["route_station_checks"]:
                step=row.get("step_index")
                if (type(step)!=int or not 0<=step<=boundary or step in checked
                        or row.get("position")!=t["steps"][step]["position"]
                        or not row.get("frame") or not row.get("captured_views")
                        or not set(row.get("valid_depth_views",[]))<=set(row["captured_views"])):
                    raise ValueError("invalid evidence station check")
                checked.add(step)
            if any(i-1 not in checked for i in range(1,boundary+1)
                   if t["steps"][i].get("action")=="move_forward"):
                raise ValueError("task forward action lacks a preceding evidence station check")
        previous=-1;task=[];post=[]
        for d in t["decisions"]:
            index=d.get("step_index")
            if type(index)!=int or not previous<=index<=final:
                raise ValueError("invalid decision action index")
            previous=index
            phase=d.get("phase")
            if phase=="TASK" and not post and index<=boundary:
                task.append(d)
            elif phase=="POST_TASK" and index>=boundary:
                post.append(d)
            else:
                raise ValueError("invalid task/post-task phase ordering")
            if "continued_global_pass" in d and (
                    d["continued_global_pass"] is not True or phase!="POST_TASK"
                    or t.get("post_task",{}).get("scope")!="global_completion"
                    or d["choice"].get("end") is not True or d["choice"].get("blocked") is not True
                    or "motion" in d):
                raise ValueError("invalid previously blocked global decision")
        for rows,endpoint in ((task,boundary),(post,final)):
            for i,d in enumerate(rows):
                if d["choice"].get("navigate_to"):
                    motion=d.get("motion",{})
                    a=d["step_index"]; n=motion.get("actions")
                    next_index=rows[i+1]["step_index"] if i+1<len(rows) else endpoint
                    paused=motion.get("observation_pause",False)
                    if (motion.get("target_id")!=d["choice"]["navigate_to"] or type(n)!=int
                            or not 0<=n<=next_index-a or type(motion.get("arrived")) is not bool
                            or type(paused) is not bool
                            or motion["arrived"]!=(motion.get("failure") is None and not paused)
                            or motion.get("start")!=t["steps"][a]["position"]
                            or motion.get("end")!=t["steps"][a+n]["position"]):
                        raise ValueError("destination navigation trace disagrees with actual motion")
                    if paused:
                        points=np.asarray([step["position"] for step in t["steps"][a:a+n+1]])
                        distance=np.linalg.norm(np.diff(points[:,[0,2]],axis=0),axis=1).sum()
                        requested=motion.get("observe_after_m")
                        if (motion.get("exploration_locked") or motion.get("failure") is not None
                                or type(requested) not in (int,float) or not .25 <= requested <= distance+1e-6
                                or not np.isclose(distance,motion.get("travelled_m",-1),atol=.00051)):
                            raise ValueError("observation pause disagrees with actual motion")
                    if motion["arrived"]:
                        delta=np.subtract(motion["end"],motion["target_position"])
                        if np.linalg.norm(delta[[0,2]])>.22+1e-6 or abs(delta[1])>.24+1e-6:
                            raise ValueError("destination marked arrived outside its tolerance")
                if not d.get("continued_global_pass") and (d["choice"].get("stop") or d["choice"].get("end")):
                    if i!=len(rows)-1 or "motion" in d or d["step_index"]!=endpoint:
                        raise ValueError("motion after terminal phase decision")
        stopped=bool(task and task[-1]["choice"].get("stop"))
        if stopped!=(t["terminal"]=="teacher_stop"):
            raise ValueError("task stop decision and terminal disagree")
        meta=t.get("post_task",{"requested":False,"termination":None,"actions":0})
        global_pass=meta.get("scope")=="global_completion"
        if mapping_task_budget is not None:
            if task_index>mapping_task_budget or global_pass!=(task_index==mapping_task_budget):
                raise ValueError("global completion pass must follow the final fixed random task")
            if meta.get("scope") not in {"task_integrated","global_completion"}:
                raise ValueError("missing explicit local/global scope")
        if any(d["choice"].get("explore_after_stop") for d in task):
            raise ValueError("task stop must not schedule local exploration")
        skipped=meta.get("termination")=="skipped_by_request"
        if skipped and (not global_pass or task_index!=len(traces) or t["terminal"]=="teacher_error"):
            raise ValueError("only the last completed task may skip global exploration")
        if global_pass:
            request=t["terminal"]!="teacher_error" and not skipped
            if meta.get("termination")=="global_complete" and (not post or
                    not post[-1]["choice"].get("end") or post[-1]["choice"].get("blocked") or post[-1]["choice"].get("partial")):
                raise ValueError("global completion requires an explicit final unblocked review decision")
            if meta.get("termination")=="global_partial" and (not post or not post[-1]["choice"].get("end")
                    or not post[-1]["choice"].get("partial") or post[-1]["choice"].get("blocked")
                    or not post[-1]["choice"].get("reason") or post[-1].get("continued_global_pass")):
                raise ValueError("partial coverage requires an explicit reasoned finish")
            if meta.get("termination")=="global_blocked" and (not post or
                    post[-1].get("continued_global_pass") or not post[-1]["choice"].get("end")
                    or not post[-1]["choice"].get("blocked")):
                raise ValueError("blocked global pass requires an explicit blocked decision")
        else:
            if meta.get("local_review_required",False) or post or final!=boundary or any(d["choice"].get("explore_after_stop") for d in task):
                raise ValueError("post-task local mapping is forbidden")
            request=False
        if meta.get("requested")!=request or meta.get("actions")!=final-boundary:
            raise ValueError("post-task metadata disagrees with the scheduled scope and task boundary")
        if (post or final>boundary) and not request:
            raise ValueError("unrequested local exploration or invalid global pass")
        if any(d["choice"].get("stop") for d in post):
            raise ValueError("optional exploration may not change the recorded task result")
        if final>boundary and not any("motion" in d and d["step_index"]<final for d in post):
            raise ValueError("unlogged post-task movement")
        for survey in t.get("route_surveys",[]):
            a,b=survey["start_step"],survey["end_step"]
            targets=survey.get("targets",[])
            expected=["front"]+[f'yaw_{r["yaw"]:+d}' for r in targets]
            if (not 0<=a<b<=final or not targets or len(expected)!=len(set(expected))
                    or set(survey["frames"])!=set(expected)):
                raise ValueError("invalid route survey interval or frame bindings")
            if ((survey.get("phase")=="TASK" and b>boundary) or
                (survey.get("phase")=="POST_TASK" and (not request or a<boundary)) or
                survey.get("phase") not in {"TASK","POST_TASK"}):
                raise ValueError("survey crosses task boundary")
            expected_actions=[]
            for target in targets:
                yaw=target["yaw"]
                if type(yaw)!=int or yaw==0 or abs(yaw)>180 or yaw%15:
                    raise ValueError("invalid survey yaw")
                n=abs(yaw)//15
                expected_actions+=["turn_left" if yaw>0 else "turn_right"]*n
                expected_actions+=["turn_right" if yaw>0 else "turn_left"]*n
            actual=t["steps"][a+1:b+1]
            if ([step.get("action") for step in actual]!=expected_actions or
                    any(np.linalg.norm(np.subtract(step["position"],t["steps"][a]["position"]))>.001 for step in actual)):
                raise ValueError("survey must consist of actual in-place official turns")


def geometry_safety_reasons(audit):
    """Hard export requirements. Unknown space is not a physical obstacle."""
    reasons=[]
    if audit["components"]!=1 or audit.get("active_cells",0)<2:
        reasons.append("missing start-connected component")
    if not audit["observed_free_beyond_path_cells"]:
        reasons.append("no observed free space beyond the walked trajectory")
    if audit["unattached_visited_cells"]:
        reasons.append("visited locations still not connected")
    return reasons


def geometry_completion_reasons(audit):
    """Strict exploration completion, distinct from a safe exportable map."""
    reasons=geometry_safety_reasons(audit)
    if "pending_high_value_geometry_count" in audit:
        if audit["pending_high_value_geometry_count"]:reasons.append("unresolved observation goals")
        if audit.get("unresolved_sensor_limited_count"):reasons.append("unresolved sensor-limited or diagnostic boundaries")
    elif audit["actionable_frontier_groups"]: reasons.append("unresolved actionable frontiers")  # standalone historical audit only
    if audit.get("multilevel",{}).get("remaining_elevation_passages"): reasons.append("unresolved elevation entrances")
    if audit.get("multilevel",{}).get("elevation_search_deferred"): reasons.append("elevation search deferred")
    return reasons


def completion_status(audit,history,traces,mapping_task_budget=None):
    """Allow a bounded, evidence-connected partial map, not fabricated coverage.

    The fixed task sequence and a recorded final global pass still have to finish.
    A sensor-limited or budget-limited pass is not a claim of resolved frontiers.
    """
    validate_task_traces(traces,mapping_task_budget)
    ids=[t["episode_id"] for t in traces]
    current=bool(history and history[-1]["observed_evidence_digest"]==audit["observed_evidence_digest"]
                 and history[-1].get("task_ids")==ids)
    reasons=geometry_safety_reasons(audit)
    coverage_reasons=geometry_completion_reasons(audit)
    if audit.get("multilevel",{}).get("elevation_evidence_available"):
        previous=history[-1].get("multilevel",{}) if history else {}
        if not previous.get("elevation_evidence_available"):
            coverage_reasons.append("capture predates multi-level entrance audit")
        elif previous.get("elevation_passage_digest")!=audit["multilevel"]["elevation_passage_digest"]:
            coverage_reasons.append("multi-level entrance audit changed during replay")
    if not any(t["terminal"]=="teacher_stop" for t in traces):
        reasons.append("no task ended with teacher STOP")
    final=traces[-1] if traces else {}
    post=final.get("post_task",{})
    termination=post.get("termination")
    global_pass=bool(post.get("scope")=="global_completion" and post.get("requested")
                     and any(d.get("phase")=="POST_TASK" for d in final.get("decisions",[])))
    global_finished=global_pass and termination in {"global_complete","global_blocked","global_partial","action_budget","decision_budget"}
    global_complete=global_finished and termination=="global_complete" and not coverage_reasons
    if mapping_task_budget is not None:
        if len(traces)!=mapping_task_budget:
            reasons.append("fixed random mapping tasks not yet finished")
        if not global_finished:
            reasons.append("final global completion pass not finished")
        if not global_complete:
            coverage_reasons.append("final global completion pass not accepted")
    elif audit["actionable_frontier_groups"]:
        # Backward-compatible standalone geometry monitoring, without a staged pass.
        reasons.append("unresolved actionable frontiers")
    if not current: reasons.append("missing current task-boundary evidence check")
    ready=not reasons
    return {"ready":ready,"stop_reasons":reasons,"coverage_status":
                "not_ready" if not ready else "partial" if coverage_reasons else "observed_frontiers_resolved",
            "unresolved_coverage_reasons":coverage_reasons,"global_pass_finished":global_finished,
            "global_pass_termination":termination if global_pass else None,
            "tasks_executed":len(traces),
            "tasks_teacher_stopped":sum(t["terminal"]=="teacher_stop" for t in traces),
            "local_exploration_actions":sum(t.get("post_task",{}).get("actions",0) for t in traces
                                            if t.get("post_task",{}).get("scope")!="global_completion"),
            "global_exploration_actions":sum(t.get("post_task",{}).get("actions",0) for t in traces
                                             if t.get("post_task",{}).get("scope")=="global_completion"),
            "global_pass_accepted":global_complete,
            "multilevel_exploration_complete":bool(ready and global_complete and
                audit.get("multilevel",{}).get("elevation_evidence_available") and
                audit.get("multilevel",{}).get("all_connected_levels_observed_frontiers_resolved")),
            "completion_claim":"task_integrated_then_global_sensor_evidence_only"}


def prepared_candidate(source,radius,*,fusion=None,incremental=True,reset_stats=False):
    """Shared native edge cache for route replans and coverage."""
    cache=getattr(fusion,"_coverage_cache",None) if incremental else None
    fid=source.id
    eligible=(cache is not None and getattr(fusion,"_finalized_layers",{}).get(fid) is source
              and fid not in getattr(fusion,"_dirty_layers",set()))
    entry=cache.get(fid) if eligible else None
    spatial=entry["spatial"] if entry is not None and entry.get("radius",radius)==radius else SpatialTiles() if eligible else None
    if spatial is not None and reset_stats:spatial.begin()
    if entry is not None and entry.get("source") is source and entry.get("radius")==radius:
        return entry,True
    candidate=candidate_floor(source,radius,spatial=spatial)
    entry={"source":source,"radius":radius,"candidate":candidate,"spatial":spatial}
    if eligible:cache[fid]=entry
    return entry,False


def assess(floors,start,mapping,*,fusion=None,previous_passages=(),timed=None,search_elevation=True,incremental=True,stair_marks=()):
    """One coverage algorithm with world-aligned local dependencies."""
    from .exploration_goals import policy
    radius=mapping["robot_clearance_m"]
    config=mapping.get("frontier",{})
    params=(config.get("frontier_min_width_m",.2),config.get("frontier_approach_m",.5),policy(mapping)["local_radius_m"])
    by_id={source.id:source for source in floors}
    cache=getattr(fusion,"_coverage_cache",None) if incremental else None
    stats={"candidate_hits":0,"candidate_rebuilds":0,"audit_hits":0,"audit_rebuilds":0,"tile_cells":TILE_CELLS}
    candidates={};owners={};parts_by_id={};entries={}
    if cache is not None:
        for fid in set(cache)-set(by_id):del cache[fid]
    for fid,source in by_id.items():
        with (timed("coverage_candidate_tiles") if timed else nullcontext()):
            entry,hit=prepared_candidate(source,radius,fusion=fusion,incremental=incremental,reset_stats=True)
            stats["candidate_hits" if hit else "candidate_rebuilds"]+=1
            if "parts" not in entry:
                f=entry["candidate"][0];spatial=entry["spatial"]
                parts=graph_components(f,spatial) if spatial is not None and spatial.entries["edge_tiles"] else component_sets(f)
                entry["parts"]=parts
                entry["owners"]={tuple(p):i for i,part in enumerate(parts) for p in part}
        candidates[fid]=entry["candidate"];owners[fid]=entry["owners"]
        parts_by_id[fid]=entry["parts"];entries[fid]=entry
    # Reachability is recomputed even on a cache hit: changes in cross-layer
    # links or in the start component must propagate across unchanged layers.
    adjacency={}
    for fid,(f,_,_) in candidates.items():
        for a,other,b in f.cross_links:
            if other not in candidates: continue
            dest=candidates[other][0]
            u=owners[fid].get(tuple(np.asarray(a)-f.origin))
            v=owners[other].get(tuple(np.asarray(b)-dest.origin))
            if u is not None and v is not None and (b,fid,a) in dest.cross_links:
                adjacency.setdefault((fid,u),set()).add((other,v))
    root=pose_floor([row[0] for row in candidates.values()],start)
    active=set()
    if root is not None and abs(root.xyz(root.index(start))[1]-start[1])<=.24:
        key=(root.id,owners[root.id][root.index(start)])
        pending=[key];active.add(key)
        while pending:
            for q in adjacency.get(pending.pop(),()):
                if q not in active:
                    active.add(q);pending.append(q)
    results=[];audits=[];observed=set()
    for fid,(f,walk,base) in sorted(candidates.items()):
        active_parts={i for layer,i in active if layer==fid}
        entry=entries[fid];key=(frozenset(active_parts),params)
        if entry.get("audit_key")==key:
            f,audit,evidence=entry["audit_result"]
            stats["audit_hits"]+=1
        else:
            # audit_floor prunes the graph and edits walk in place. Keep the
            # cached candidate unpruned and isolate the derived result.
            f=copy(f);f.walk=f.walk.copy()
            with (timed("coverage_frontier_tiles") if timed else nullcontext()):
                f,audit,evidence=audit_floor(by_id[fid],f,walk,base,active_parts,
                    frontier_min_width_m=params[0],frontier_approach_m=params[1],local_radius_m=params[2],parts=parts_by_id[fid],spatial=entry["spatial"])
            entry["audit_key"]=key;entry["audit_result"]=(f,audit,evidence)
            stats["audit_rebuilds"]+=1
        # Downstream filtering must not mutate the cached layer or its audit.
        results.append(copy(f));audits.append(deepcopy(audit));observed.update(evidence)
    # Omit cross-links with inactive endpoints, but retain all observed layers
    # as evidence. Unknown or disconnected observations cannot become graph nodes.
    active_floors={f.id:f for f in results}
    for f in results:
        f.cross_links={(a,i,b) for a,i,b in f.cross_links if i in active_floors
                       and f.contains(tuple(np.asarray(a)-f.origin))
                       and active_floors[i].contains(tuple(np.asarray(b)-active_floors[i].origin))
                       and (b,f.id,a) in active_floors[i].cross_links}
    additive=("known_free_cells","known_occupied_cells","confirmed_non_traversable_cells","suspected_non_traversable_cells","support_boundary_cells","observed_free_beyond_path_cells","active_cells",
              "unattached_candidate_cells","unattached_observed_components","unattached_visited_cells",
              "visited_cells_recovered_from_clearance","minor_frontier_cells","other_unconfirmed_boundary_cells",
              "enclosed_subwidth_unknown_cells")
    with (timed("elevation_passage_search") if timed and search_elevation else nullcontext()):
        passages=elevation_passages(fusion,results,previous_passages,incremental=incremental,entrances=stair_marks) if search_elevation and stair_marks else []
    frontiers=[row for a in audits for row in a["actionable_frontiers"]]+passages
    audit={**{k:sum(a[k] for a in audits) for k in additive},
           "geometry_mode":"sensor_connected","true_coverage":None,"reference_used":False,
           "components":int(bool(active)),"observed_layers":len(results),
           "connected_layers":sum(bool(f.nav.any()) for f in results),
           "verified_cross_layer_links":sum(len(f.cross_links) for f in results)//2,
           "layer_audits":[{"floor_id":f.id,"height_m":f.y,**{k:v for k,v in a.items() if k!="actionable_frontiers"}} for f,a in zip(results,audits)],
           "actionable_frontier_groups":len(frontiers),"actionable_frontiers":frontiers,
           "multilevel":{**multilevel_audit(results,audits,passages),"elevation_evidence_available":fusion is not None and search_elevation,
                         "stair_source":"gpt_rgb","reported_stairs":list(stair_marks),
                         "passage_search_executed":bool(stair_marks) and search_elevation and fusion is not None,
                         "elevation_search_deferred":not search_elevation,
                         "passage_search_stats":(fusion._passage_index.last_stats.copy()
                             if incremental and search_elevation and stair_marks and fusion is not None and hasattr(fusion,"_passage_index") else {})},
           "observed_evidence_digest":digest(sorted(observed)),"cell_m":mapping.get("cell_m",floors[0].cell if floors else .1)}
    from .exploration_goals import build_observation_goals
    with (timed("observation_goal_audit") if timed else nullcontext()):
        audit.update(build_observation_goals(frontiers,results,mapping,
            spatial_by_floor={fid:entry["spatial"] for fid,entry in entries.items() if entry["spatial"] is not None}))
    for fid,entry in entries.items():
        if entry["spatial"] is not None:
            for k,v in entry["spatial"].stats.items():stats[k]=stats.get(k,0)+v
            for k,v in getattr(by_id[fid],"clearance_tile_stats",{}).items():
                stats["last_finalize_"+k]=stats.get("last_finalize_"+k,0)+v
    stats["changed_spatial_tiles"]=[{"floor_id":int(fid),"stage":stage,"tiles":[list(map(int,k)) for k in sorted(keys)]}
        for fid,entry in sorted(entries.items()) if entry["spatial"] is not None
        for stage,keys in sorted(entry["spatial"].changed.items()) if stage.endswith("_tiles") and keys]
    audit["coverage_cache_stats"]=stats
    if not search_elevation:
        audit["multilevel"]["all_connected_levels_observed_frontiers_resolved"]=False
    return results,audit,observed


class TaskMapMonitor:
    def __init__(self,mapping,history=None,seen=None):
        self.mapping=mapping;self.history=list(history or []);self.seen={tuple(x) for x in (seen or [])}
        self.connected_layers=[]

    def observe(self,floors,start,traces,*,fusion=None,previous_passages=(),timed=None):
        self.connected_layers,audit,observed=assess(floors,start,self.mapping,fusion=fusion,previous_passages=previous_passages,timed=timed,
                                stair_marks=traces[-1].get("reported_stairs",[]) if traces else [])
        new=observed-self.seen;self.seen.update(observed)
        entry={**audit,"task_ids":[t["episode_id"] for t in traces],
               "new_observed_cells":len(new),"new_free_cells":sum(p[2]=="free" for p in new),
               "new_occupied_cells":sum(p[2]=="occupied" for p in new)}
        self.history.append(entry)
        entry.update(completion_status(audit,self.history,traces,self.mapping.get("mapping_task_budget")))
        return entry


def assert_connected_graph(nodes, edges, high=None):
    """Check actual graph reachability, not only node degrees or 2D proximity."""
    if not nodes:
        raise ValueError("empty active navigation graph")
    if len(graph_distances(nodes,edges,next(iter(nodes)))[0]) != len(nodes):
        raise ValueError("active navigation graph is disconnected")
    if any(f'{e["to"]}>{e["from"]}' not in edges for e in edges.values()):
        raise ValueError("geometry graph is not bidirectionally connected")
    if len(nodes)>1 and any(not n["adjacent"] for n in nodes.values()):
        raise ValueError("isolated node in active navigation graph")
    for start,node in nodes.items():
        for c in node.get("elevation_connections",[]):
            end=c["to"];chain=c["geometry_edges"]
            if (end not in nodes or not chain or any(e not in edges for e in chain)
                    or edges[chain[0]]["from"]!=start or edges[chain[-1]]["to"]!=end
                    or any(edges[a]["to"]!=edges[b]["from"] for a,b in zip(chain,chain[1:]))):
                raise ValueError("elevation anchor pair has no verified continuous route")
            dy=nodes[end]["position"][1]-node["position"][1]
            if abs(dy)<.20 or abs(dy-c["height_change_m"])>.001 or c["direction"]!=("up" if dy>0 else "down"):
                raise ValueError("elevation anchor has inconsistent height or direction")
            rev=[f'{edges[e]["to"]}>{edges[e]["from"]}' for e in chain[::-1]]
            if not any(x["id"]==c["id"] and x["to"]==start and x["geometry_edges"]==rev
                       for x in nodes[end].get("elevation_connections",[])):
                raise ValueError("missing reciprocal elevation connector")
            if high is not None and (start not in high["nodes"] or end not in high["nodes"]
                    or high["edges"].get(f"{start}>{end}",{}).get("geometry_edges")!=chain):
                raise ValueError("elevation connector missing from decision graph")
    if high is not None:
        hs = set(high["nodes"])
        for eid,e in edges.items():
            if nodes[e["from"]].get("floor")!=nodes[e["to"]].get("floor"):
                if e["from"] not in hs or e["to"] not in hs or eid not in high["edges"]:
                    raise ValueError("cross-layer endpoint is missing from decision graph")
        if not hs or not hs <= nodes.keys():
            raise ValueError("empty or invalid decision graph")
        for e in high["edges"].values():
            chain=e["geometry_edges"]
            if (not chain or any(k not in edges for k in chain)
                    or edges[chain[0]]["from"]!=e["from"] or edges[chain[-1]]["to"]!=e["to"]
                    or any(edges[a]["to"]!=edges[b]["from"] for a,b in zip(chain,chain[1:]))):
                raise ValueError("decision edge has an invalid physical route")
        for reverse in (False,True):
            adj={n:[] for n in hs}
            for e in high["edges"].values():
                a,b=e["from"],e["to"]
                if a not in hs or b not in hs:
                    raise ValueError("decision edge endpoint not in decision graph")
                adj[b if reverse else a].append(a if reverse else b)
            seen={next(iter(hs))}; todo=list(seen)
            while todo:
                for q in adj[todo.pop()]:
                    if q not in seen:
                        seen.add(q);todo.append(q)
            if seen!=hs:
                raise ValueError("decision graph is not strongly connected")


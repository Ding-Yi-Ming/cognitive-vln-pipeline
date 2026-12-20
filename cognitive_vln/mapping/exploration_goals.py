"""Versioned observation-goal admission. Read-only on native geometry.

Predictions are conservative 2-D opportunities, not sensor receipts or proof of
visibility, free space, or traversability. The existing native guards remain authoritative.
"""
import numpy as np
from collections import defaultdict
from math import floor as floor_int
from copy import deepcopy
from ..io import digest
from .spatial_tiles import fingerprint

POLICY_VERSION="unified-observation-goals-v5"
DEFAULTS={"overlap_fraction":.7,"local_radius_m":.5,"max_duplicate_distance_m":1.5}

def policy(mapping):
    result={**DEFAULTS,**mapping.get("exploration_goals",{})}
    if set(result)!=set(DEFAULTS):
        raise ValueError("obsolete exploration strategy options: use the current configuration")
    if not 0<result["overlap_fraction"]<=1 or result["local_radius_m"]<=0 or result["max_duplicate_distance_m"]<=0:
        raise ValueError("invalid observation goal parameters")
    return result

def cells(values):
    return {tuple(map(int,v)) for v in values}

def serial(values):
    return [list(v) for v in sorted(values)]

def candidate_id(row):
    return "candidate:"+digest([row["floor_id"],serial(cells(row.get("boundary_xz_cells",[]))),
                                row.get("elevation_direction")])[:24]

def ray_cells(a,b):
    """Supercover grid ray: crossing a corner must not bypass a known obstacle."""
    ax,az=a; bx,bz=b
    dx=bx-ax; dz=bz-az
    nx=abs(dx); nz=abs(dz); sx=1 if dx>0 else -1; sz=1 if dz>0 else -1
    x,z=ax,az; ix=iz=0
    yield x,z
    while ix<nx or iz<nz:
        lhs=(1+2*ix)*nz; rhs=(1+2*iz)*nx
        if lhs==rhs:
            yield x+sx,z
            yield x,z+sz
            x+=sx; z+=sz; ix+=1; iz+=1
        elif lhs<rhs:
            x+=sx; ix+=1
        else:
            z+=sz; iz+=1
        yield x,z

def visible_potential(floor,start,target,blocked=None):
    """Only first unknown can be a direct predicted surface; no ray through a wall."""
    blocked=floor.blocked if blocked is None else blocked
    sx,sz=floor.free.shape
    for cell in ray_cells(start,target):
        if not (0<=cell[0]<sx and 0<=cell[1]<sz) or blocked[cell]:
            return False
        if not floor.free[cell]:
            return cell==target
    return False

def safe_viewpoints(row,floor,p,blocked=None):
    targets=cells(row.get("unknown_target_cells",[]))
    origin=tuple(map(int,floor.origin))
    blocked=floor.blocked if blocked is None else blocked
    result=[]
    # Existing approach generation and connected nav mask provide positions.
    for position in row.get("approach_positions") or [row["approach_position"]]:
        start=floor.index(position)
        if not floor.contains(start) or blocked[start] or not floor.free[start] or not floor.nav[start]:
            continue
        potential=set()
        for target in targets:
            local=(target[0]-origin[0],target[1]-origin[1])
            if visible_potential(floor,start,local,blocked):
                potential.add(target)
        seam_visible=set()
        for target in cells(row.get("conflict_seam_cells",[])):
            local=(target[0]-origin[0],target[1]-origin[1])
            if local==start or not floor.contains(local) or not floor.occupied[local]:continue
            ray=list(ray_cells(start,local))
            if all(floor.contains(c,floor.free) and not blocked[c] for c in ray[:-1]):
                seam_visible.add(target)
        # Orient toward the boundary, not toward a global unknown component.
        direction=np.asarray(row["frontier_position"])[[0,2]]-np.asarray(position)[[0,2]]
        norm=float(np.linalg.norm(direction))
        if norm>1e-8: direction=direction/norm
        result.append({"viewpoint_id":"view:"+digest([row["floor_id"],position,row["candidate_id"]])[:24],
            "position":position,"floor_id":row["floor_id"],"direction_xz":direction.tolist(),
            "known_safe_cell":True,"visibility_confirmed":[],"visibility_potential":serial(potential),
            "visibility_blocked":serial(targets-potential),"conflict_visibility_potential":serial(seam_visible),
            "expected_novelty":len(potential),
            "clearance_m":float(floor.clearance[start]),"aperture_width_m":None})
    return sorted(result,key=lambda v:(-v["expected_novelty"],v["viewpoint_id"]))

def compatible(a,b,p,floor,blocked=None):
    """Require overlap, compatible directions and a known unobstructed approach link."""
    if a["floor_id"]!=b["floor_id"] or not a["viewpoints"] or not b["viewpoints"]:
        return False
    if "ELEVATION" in a["kind_flags"] or "ELEVATION" in b["kind_flags"]:return False
    va,vb=a["viewpoints"][0],b["viewpoints"][0]
    sa=set().union(*(cells(v["visibility_potential"]) for v in a["viewpoints"]))
    sb=set().union(*(cells(v["visibility_potential"]) for v in b["viewpoints"]))
    ca,cb=cells(a["conflict_evidence_cells"]),cells(b["conflict_evidence_cells"])
    def overlaps(x,y):return bool(x and y and len(x&y)/min(len(x),len(y))>=p["overlap_fraction"])
    if not (overlaps(sa,sb) or overlaps(ca,cb)):return False
    # Distinct conflict questions may not be discarded by unknown overlap.
    # A mixed target may absorb a pure unknown target; two independent conflict
    # sets must retain their own review instead of being silently conflated.
    if ca and cb and (ca-cb and cb-ca) and not overlaps(ca,cb):return False
    independent_a=cells(a.get("admission_evidence",{}).get("independent_conflict_cells",[]))
    independent_b=cells(b.get("admission_evidence",{}).get("independent_conflict_cells",[]))
    if independent_a and independent_b and independent_a!=independent_b:return False
    blocked=floor.blocked if blocked is None else blocked
    # A shared predicted cell needs a compatible pair of viewing poses.
    # Different unknown components are not required; distinct directions or
    # inaccessible approach links can be informative independent views.
    for va in a["viewpoints"]:
        for vb in b["viewpoints"]:
            if not (cells(va["visibility_potential"])&cells(vb["visibility_potential"]) or overlaps(ca,cb)):
                continue
            if float(np.dot(va["direction_xz"],vb["direction_xz"]))<.5:continue
            if np.linalg.norm(np.subtract(va["position"],vb["position"]))>p["max_duplicate_distance_m"]:continue
            if all(floor.contains(c,floor.nav) and not blocked[c] for c in
                   ray_cells(floor.index(va["position"]),floor.index(vb["position"]))):
                return True
    return False


def admission_evidence(row,views):
    """Measured interface, predicted opportunity and independent conflict are separate.

    No minimum boundary width here: a narrow opening can have real information.
    A boundary marked at a raster edge alone, or a nearby unknown proxy, is
    insufficient. A predicted ray must reach an actual unknown cell adjacent to
    the measured interface. Native two-sided seams remain a separate review.
    """
    targets=cells(row.get("unknown_target_cells",[]))
    interfaces=cells(row.get("unknown_interface_cells",[]))
    direct={p for p in interfaces if any((p[0]+dx,p[1]+dz) in targets
                                        for dx,dz in ((1,0),(-1,0),(0,1),(0,-1)))}
    potential=set().union(*(cells(v["visibility_potential"]) for v in views)) if views else set()
    direct_visible={p for p in direct if any((p[0]+dx,p[1]+dz) in potential
                                            for dx,dz in ((1,0),(-1,0),(0,1),(0,-1)))}
    conflict=cells(row.get("conflict_interface_cells",[]))
    seams=cells(row.get("conflict_seam_cells",[]))
    repair=cells(row.get("two_sided_conflict_cells",[]))
    # A measured seam must be associated with this very interface, not just
    # some unrelated disconnected region inside its enclosing rectangle.
    visible_seams=set().union(*(cells(v.get("conflict_visibility_potential",[])) for v in views)) if views else set()
    independent={p for p in repair&seams&visible_seams if any(abs(p[0]-q[0])+abs(p[1]-q[1])<=1 for q in conflict)}
    evidence={"boundary_count":len(cells(row.get("boundary_xz_cells",[]))),
              "direct_unknown_interface_cells":serial(direct),
              "direct_predicted_interface_cells":serial(direct_visible),
              "nearby_unknown_count":len(targets),
              "predicted_unknown_cells":serial(potential),
              "blocked_or_occluded_prediction_cells":serial(targets-potential),
              "conflict_interface_cells":serial(conflict),
              "conflict_seam_cells":serial(seams),
              "independent_conflict_cells":serial(independent),
              "safe_viewpoint_count":len(views)}
    if not views:return False,"no_safe_viewpoint",evidence
    if row.get("elevation_direction"):
        if not row.get("continuation_supported",False):
            return False,"elevation_continuation_unconfirmed",evidence
        return True,"elevation_native_review",evidence
    if direct_visible:return True,"direct_unknown_boundary_with_safe_view",evidence
    if independent:return True,"independent_conflict_review",evidence
    if not direct:return False,"insufficient_direct_unknown_boundary",evidence
    return False,"requires_sensor_validation",evidence


def local_height_patch(floor,by_floor):
    """A tiny connected height band is a tread/threshold, not a new storey.

    Keep its native graph and cross links. Do not send an ordinary planar
    exploration mission to that patch merely because its band differs.
    """
    area=float(floor.nav.sum())*floor.cell**2
    if area>=.20 or not floor.cross_links:return False
    from .multilevel import MIN_STOREY_SEPARATION
    return any(other in by_floor and
               abs(floor.y-by_floor[other].y)<MIN_STOREY_SEPARATION and
               by_floor[other].nav.sum()*by_floor[other].cell**2>=.20
               for _,other,_ in floor.cross_links)


def useful_unknown_space(floor,row,views,blocked):
    """Conservative local reachable opportunity, not confirmed free ground.

    Flood only from directly predicted unknown cells, inside a 1m window.
    Measure the wider portion behind the opening; a small entrance can still
    be retained if it opens onto a larger patch. Do not use reference maps.
    """
    from scipy.ndimage import label,distance_transform_edt
    center=np.asarray(floor.index(row["frontier_position"]))
    radius=max(1,int(np.ceil(1./floor.cell)))
    lo=np.maximum(0,center-radius);hi=np.minimum(floor.nav.shape,center+radius+1)
    sl=tuple(slice(int(a),int(b)) for a,b in zip(lo,hi))
    if any(hi<=lo):return 0.,False
    x,z=np.ogrid[lo[0]:hi[0],lo[1]:hi[1]]
    disk=((x-center[0])**2+(z-center[1])**2)<=radius**2
    candidate=disk&~blocked[sl]&~floor.nav[sl]
    groups,_=label(candidate)
    seeds=set().union(*(cells(v["visibility_potential"]) for v in views)) if views else set()
    ids=set()
    for seed in seeds:
        p=np.asarray(seed)-floor.origin-lo
        if all(p>=0) and all(p<hi-lo) and groups[tuple(p)]:
            ids.add(int(groups[tuple(p)]))
    if not ids:return 0.,False
    # Compute EDT on a slightly padded actual obstacle mask, not on the
    # candidate mask (known navigable cells are not obstacles).
    pad=max(1,int(np.ceil(.20/floor.cell)))
    a=np.maximum(0,lo-pad);b=np.minimum(floor.nav.shape,hi+pad)
    wider=tuple(slice(int(i),int(j)) for i,j in zip(a,b))
    crop=tuple(slice(int(i),int(j)) for i,j in zip(lo-a,hi-a))
    clear=distance_transform_edt(~blocked[wider])[crop]*floor.cell
    connected=np.isin(groups,list(ids))
    area=float((connected&(clear>=.20-1e-8)).sum())*floor.cell**2
    # A finite sensor raster is not a wall. Preserve a measured interface
    # with a continuous wide exit at the actual raster boundary, not a crop.
    need=max(2,int(np.ceil(.30/floor.cell-1e-8)))
    def wide_run(mask):
        return len(mask)>=need and np.convolve(mask.astype(int),np.ones(need,dtype=int),"valid").max()>=need
    exit_open=((lo[0]==0 and wide_run(connected[0,:])) or
               (hi[0]==floor.nav.shape[0] and wide_run(connected[-1,:])) or
               (lo[1]==0 and wide_run(connected[:,0])) or
               (hi[1]==floor.nav.shape[1] and wide_run(connected[:,-1])))
    direct=cells(row.get("unknown_interface_cells",[]))
    return area,bool(exit_open and len(direct)>=need)


def build_observation_goals(raw_candidates,floors,config,*,spatial_by_floor=None):
    """One deterministic, stage-independent registry. Retain all raw candidates."""
    p=policy(config); by_floor={f.id:f for f in floors}
    blocked_by_floor={f.id:f.blocked for f in floors}
    raw=[]; admitted=[]; diagnostic=[]
    spatial_by_floor=spatial_by_floor or {}
    view_keys={fid:set() for fid in spatial_by_floor}
    for old in raw_candidates:
        row={**old,"candidate_id":candidate_id(old),"raw_classification":old.get("classification"),
             "legacy_local_gain_proxy":old.get("expected_gain_cells",0)}
        raw.append(row)
        floor=by_floor.get(row["floor_id"])
        is_elevation=bool(row.get("elevation_direction"))
        unknown=cells(row.get("unknown_interface_cells",[]))
        conflict=cells(row.get("conflict_interface_cells",[]))
        kinds=(["ELEVATION"] if is_elevation else
               (["OPEN_UNKNOWN"] if unknown else [])+(["CONNECTIVITY_REVIEW"] if conflict else []))
        spatial=spatial_by_floor.get(row["floor_id"])
        if spatial is not None and floor is not None:
            # A supercover ray lies entirely inside the bounding rectangle of
            # its endpoints. Include every candidate pose and target, plus
            # clearance and the actual safe/blocked masks, not just the frontier.
            positions=row.get("approach_positions") or [row["approach_position"]]
            endpoints=[floor.index(v) for v in positions]+[tuple(np.asarray(t)-floor.origin) for t in sorted(cells(row.get("unknown_target_cells",[]))|cells(row.get("conflict_seam_cells",[])))]
            endpoints=np.asarray(endpoints)
            lo=np.maximum(0,endpoints.min(axis=0));hi=np.minimum(floor.nav.shape,endpoints.max(axis=0)+1)
            key=row["candidate_id"];view_keys[row["floor_id"]].add(key)
            clearance=tuple(float(floor.clearance[ij]) if floor.contains(ij) else None
                            for ij in map(floor.index,positions))
            sig=fingerprint(floor.origin,lo,hi,(floor.nav,floor.free,floor.occupied,blocked_by_floor[floor.id]),
                (POLICY_VERSION,digest([positions,row["frontier_position"],row.get("unknown_target_cells",[]),row.get("conflict_seam_cells",[]),p]),floor.cell,clearance))
            # Goal merging extends lists: always copy the cached native views.
            views=deepcopy(spatial.get("visibility_goals",key,sig,
                lambda:safe_viewpoints(row,floor,p,blocked_by_floor[floor.id])))
        else:
            views=safe_viewpoints(row,floor,p,blocked_by_floor[floor.id]) if floor is not None else []
        potential=set().union(*(cells(v["visibility_potential"]) for v in views)) if views else set()
        admit,reason,evidence=admission_evidence(row,views)
        if admit and not is_elevation and floor is not None:
            if local_height_patch(floor,by_floor):
                admit,reason=False,"local_height_patch_not_storey"
            elif reason=="direct_unknown_boundary_with_safe_view":
                area,open_exit=useful_unknown_space(floor,row,views,blocked_by_floor[floor.id])
                evidence["potential_wide_area_m2"]=round(area,4)
                evidence["open_raster_exit"]=open_exit
                # A 0.2m² cut would wrongly exclude narrow real entrances.
                # At least five 10cm cells of potential interior are enough
                # for a first inspection; leave genuinely unknown data intact.
                if area<.05-1e-8 and not open_exit:
                    admit,reason=False,"insufficient_potential_space"
        # Preserve elevation hypotheses in diagnostics if no safe pose is known.
        row["admission_evidence"]=evidence
        goal={"goal_id":"goal:"+row["candidate_id"].split(":")[1],
              "goal_revision":row.get("local_evidence_signature"),"policy_version":POLICY_VERSION,
              "floor_id":row["floor_id"],"source_candidate_ids":[row["candidate_id"]],
              "kind_flags":kinds,"observation_question":"inspect local boundary and its measured evidence",
              "viewpoints":views,"primary_viewpoint_id":views[0]["viewpoint_id"] if views else None,
              "alternate_viewpoint_ids":[v["viewpoint_id"] for v in views[1:]],
              "gain_unknown":len(potential),"gain_connectivity":row.get("connectivity_review_gain",0),
              "gain_conflict":row.get("conflict_resolution_gain",0),
              "conflict_evidence_cells":serial(conflict),
              "remaining_unobserved_target_refs":serial(cells(row.get("unknown_target_cells",[]))),
              "evidence_confidence":"predicted_2d_not_sensor_validated",
              "status":"AVAILABLE",
              "scheduling_role":"PRIMARY" if admit else "DIAGNOSTIC",
              "admission_evidence":evidence,
              "admission_reason":reason,"source":row}
        (admitted if admit else diagnostic).append(goal)
    for fid,spatial in spatial_by_floor.items():spatial.retain("visibility_goals",view_keys[fid])
    primary=[];aliases=[];nearby=defaultdict(list)
    size=p["max_duplicate_distance_m"]
    def bucket(goal):
        pos=goal["viewpoints"][0]["position"]
        return (goal["floor_id"],floor_int(pos[0]/size),floor_int(pos[2]/size))
    for goal in sorted(admitted,key=lambda g:(-g["gain_unknown"],-g["gain_connectivity"],g["goal_id"])):
        parent=None;key=None
        if goal["viewpoints"] and "ELEVATION" not in goal["kind_flags"]:
            fid,x,z=key=bucket(goal)
            local=sorted(i for dx in range(-2,3) for dz in range(-2,3) for i in nearby[(fid,x+dx,z+dz)])
            parent=next((primary[i] for i in local if compatible(goal,primary[i],p,by_floor[fid],blocked_by_floor[fid])),None)
        if parent is None:
            if key is not None:nearby[key].append(len(primary))
            primary.append(goal);continue
        # Unique prediction is computed against the parent's pre-merge
        # predicted views, not all nearby unknown cells.
        parent_potential=set().union(*(cells(v["visibility_potential"]) for v in parent["viewpoints"]))
        unique_prediction=cells(goal["admission_evidence"]["predicted_unknown_cells"])-parent_potential
        parent["source_candidate_ids"]+=goal["source_candidate_ids"]
        parent["alternate_viewpoint_ids"] += [v["viewpoint_id"] for v in goal["viewpoints"]]
        parent["viewpoints"]+=goal["viewpoints"]
        parent["kind_flags"]=sorted(set(parent["kind_flags"])|set(goal["kind_flags"]))
        parent["conflict_evidence_cells"]=serial(cells(parent["conflict_evidence_cells"])|cells(goal["conflict_evidence_cells"]))
        parent["gain_unknown"]=len(set().union(*(cells(v["visibility_potential"]) for v in parent["viewpoints"])))
        parent["gain_conflict"]=max(parent["gain_conflict"],goal["gain_conflict"])
        parent["gain_connectivity"]=max(parent["gain_connectivity"],goal["gain_connectivity"])
        remaining=cells(parent["remaining_unobserved_target_refs"])
        unique=cells(goal["remaining_unobserved_target_refs"])-remaining
        parent["remaining_unobserved_target_refs"]=serial(remaining|cells(goal["remaining_unobserved_target_refs"]))
        aliases.append({**goal,"parent_goal_id":parent["goal_id"],"status":"AVAILABLE","scheduling_role":"ALTERNATE",
                        "admission_reason":"overlaps_primary_view",
                        "suppression_reason":"overlapping_predicted_observation",
                        "unique_predicted_unknown_cells":serial(unique_prediction),
                        "unique_unobserved_target_refs":serial(unique)})
    dispatch=[]
    signatures={r["candidate_id"]:r.get("local_evidence_signature") for r in raw}
    raw_by_id={r["candidate_id"]:r for r in raw}
    for g in primary:
        row=g["source"]
        views=g["viewpoints"]
        dispatch.append({**row,"goal_id":g["goal_id"],"goal_revision":g["goal_revision"],
                         "kind_flags":g["kind_flags"],"scheduling_role":"PRIMARY","gain_unknown":g["gain_unknown"],
                         "gain_connectivity":g["gain_connectivity"],"gain_conflict":g["gain_conflict"],
                         "approach_position":views[0]["position"] if views else row["approach_position"],
                         "approach_positions":[v["position"] for v in views] if views else row["approach_positions"],
                         "alternate_viewpoint_ids":g["alternate_viewpoint_ids"],
                         "source_candidate_ids":g["source_candidate_ids"],
                         "conflict_interface_cells":g["conflict_evidence_cells"],
                         "boundary_xz_cells":serial(set().union(*(cells(raw_by_id[cid]["boundary_xz_cells"]) for cid in g["source_candidate_ids"]))),
                         "goal_viewpoints":[{k:v[k] for k in ("viewpoint_id","position","direction_xz","expected_novelty")} for v in views],
                         "unknown_target_cells":g["remaining_unobserved_target_refs"],
                         "local_evidence_signature":digest([[(cid,signatures[cid]) for cid in g["source_candidate_ids"]],
                              [(v["viewpoint_id"],v["visibility_potential"]) for v in views]])})
    for row in dispatch:
        row["goal_revision"]=row["local_evidence_signature"]
    for goal,row in zip(primary,dispatch):
        goal["goal_revision"]=row["goal_revision"]
    roles={cid:(g["scheduling_role"],g["admission_reason"]) for g in primary+aliases+diagnostic
           for cid in g["source_candidate_ids"]}
    for row in raw:
        row["scheduling_role"],row["admission_reason"]=roles[row["candidate_id"]]
    return {"exploration_policy_version":POLICY_VERSION,
            "exploration_registry_revision":digest([POLICY_VERSION,
                [(x["candidate_id"],x.get("local_evidence_signature"),x["scheduling_role"],x["admission_evidence"]) for x in raw],
                [(g["goal_id"],g["goal_revision"]) for g in primary]]),
            "raw_frontier_candidates":raw,"observation_goals":primary,"alternate_viewpoints":aliases,
            "suppression_audit":diagnostic,"dispatch_frontiers":dispatch,
            "raw_frontier_count":len(raw),"primary_goal_count":len(primary),
            "schedulable_goal_count":len(primary),"alternate_viewpoint_count":len(aliases),
            "diagnostic_goal_count":len(diagnostic),
            "unresolved_sensor_limited_count":len(diagnostic),
            "pending_high_value_geometry_count":len(primary),
            "coverage_claim":"partial_unresolved" if raw else "observed_boundary_convergence_candidate"}

def dispatch_rows(audit):
    """Only the unified goal registry is executable; raw candidates are audit data."""
    return audit["dispatch_frontiers"]

def select_scope(goals,scope,*,path_costs=None,budget_m=None):
    """Local budget is not rejection; global selection preserves the same identity."""
    if scope not in {"local","global"}:raise ValueError("unknown exploration scope")
    available=[];deferred=[]
    for row in goals:
        cost=(path_costs or {}).get(row["goal_id"])
        if scope=="local" and budget_m is not None and (cost is None or cost>budget_m):
            deferred.append({"goal_id":row["goal_id"],"scope_status":"DEFERRED_LOCAL"})
        else:available.append(row)
    return available,deferred

from .model_context import project_prompt_context


def goal_binding(request,choice,*,allow_semantic=False):
    """Bind active-mode choices to the current native catalogue.

    Called after the normal action validator. It adds program-owned metadata;
    does not authorize motion, alter geometry or trust a model-supplied purpose.
    """
    # Standalone native validation without a mapping registry is not a
    # production mapping context. Recorder always supplies the revision.
    if "exploration_registry_revision" not in request:
        return choice
    choice=dict(choice)
    if choice.get("stop") or choice.get("end") or choice.get("geometry_repair") or choice.get("tool"):
        return choice
    goals={row["id"]:row for row in request.get("frontier_catalog",[])
           if row.get("goal_id") and not row.get("exploration_suspended")}
    routes={row["id"]:row for row in request.get("known_frontier_routes",[]) if row["id"] in goals}
    fid=choice.get("frontier_id")
    if fid is not None and fid not in goals:
        raise ValueError("observation goal is not currently admitted")
    if choice.get("navigate_to"):
        target=next((t for t in request.get("navigation_targets",[]) if t["id"]==choice["navigate_to"]),None)
        if target is None:
            raise ValueError("destination not offered")
        if target.get("kind")=="map_point":
            if not request.get("map_selection") or not target.get("map_point") or choice.get("map_point")!=target["map_point"]:
                raise ValueError("navigation.map_point requires a live sensor map binding")
            return {**choice,"observation_purpose":"MODEL_MAP_POINT"}
        fid=target.get("frontier_id")
        if fid is not None and fid not in routes:
            raise ValueError("observation destination lacks a current goal route")
        if request.get("phase")=="POST_TASK" and fid is None:
            raise ValueError("global observation waypoint must bind an admitted goal")
    elif request.get("phase")=="POST_TASK" and not allow_semantic:
        # An in-place inspection can serve a model-selected viewpoint even
        # when no frontier route ends here. Movement still needs a binding.
        yaw=choice.get("yaw")
        count=choice.get("steps")
        elevation=request.get("observed_elevation_steps",{}).get(f"{yaw:+d}",{}) if type(yaw) is int else {}
        native_elevation=count==1 and elevation.get("exploration_candidate",elevation.get("unvisited",False))
        if choice.get("survey") or count==0:
            candidates=[key for key,route in routes.items() if route.get("at_approach") and
                         (route.get("survey_available",request.get("survey_available")) if choice.get("survey") else
                          type(yaw) is int and yaw in route.get("scan_yaws",request.get("scan_yaws",[])))]
        else:
            candidates=[key for key,route in routes.items() if route.get("next_action")=={"yaw":yaw,"steps":count} or
                        (count==1 and route.get("at_approach") and route.get("approach_adjustment_yaw")==yaw and "ELEVATION" in goals[key].get("kind_flags",[]))]
            if count==1:
                from ..habitat import signed_turn
                pose=request.get("pose",{})
                rotation=pose.get("rotation_xyzw")
                if rotation and pose.get("position"):
                    axis=np.asarray(rotation[:3]);w=rotation[3]
                    forward=np.array([0.,0.,-1.])
                    forward+=2*np.cross(axis,np.cross(axis,forward)+w*forward)
                    from .multilevel import PASSAGE
                    for key,route in routes.items():
                        goal=goals[key]
                        if goal.get("classification")==PASSAGE:
                            # A direction aligned with a staircase is insufficient.
                            # Require a live supported step matching its entrance.
                            if route.get("at_approach") and native_elevation and elevation.get("position"):
                                sign=1 if goal.get("elevation_direction")=="up" else -1
                                delta=np.subtract(elevation["position"],pose["position"])
                                expected=np.subtract(goal["frontier_position"],goal["approach_position"])
                                if (sign*elevation["rise_m"]>.074 and np.linalg.norm(delta[[0,2]]-expected[[0,2]])<=.16
                                        and np.linalg.norm(np.subtract(elevation["position"],goal["frontier_position"]))<=.35):
                                    candidates.append(key)
                            continue
                        if not route.get("at_approach") or (goal.get("classification")=="contradictory_passage" and "OPEN_UNKNOWN" not in goal.get("kind_flags",[])):
                            continue
                        turn=signed_turn(forward,np.subtract(goal["frontier_position"],pose["position"]))
                        if type(yaw) is int and abs((yaw-turn+180)%360-180)<=31:
                            candidates.append(key)
        if fid is not None and fid not in candidates and not native_elevation:
            raise ValueError("global observation action is not supported by its current goal route")
        if fid is None and candidates:
            fid=sorted(candidates)[0]
        if fid is None and request.get("map_selection") and (choice.get("survey") or count==0):
            return {**choice,"observation_purpose":"INSPECT_CURRENT_VIEW"}
        if fid is None and not native_elevation and not request.get("mapping_loop_recovery"):
            raise ValueError("global mapping action requires an admitted observation goal or explicit native recovery")
        if fid is None:
            choice["observation_purpose"]="ELEVATION" if native_elevation else "SAFETY_RECOVERY"
    if fid is not None:
        if request.get("phase")=="TASK" and "local_frontier_candidates" in request and fid not in {g["id"] for g in request["local_frontier_candidates"]}:
            raise ValueError("observation goal deferred outside local scope")
        goal=goals[fid]
        if choice.get("goal_revision") is not None and choice["goal_revision"]!=goal.get("goal_revision"):
            raise ValueError("observation goal revision no longer offered")
        if choice.get("goal_id") is not None and choice["goal_id"]!=goal["goal_id"]:
            raise ValueError("observation goal identity no longer offered")
        if choice.get("viewpoint_id") and routes.get(fid,{}).get("viewpoint_id")!=choice["viewpoint_id"]:
            raise ValueError("observation viewpoint no longer offered")
        if routes.get(fid,{}).get("viewpoint_id"):choice["viewpoint_id"]=routes[fid]["viewpoint_id"]
        choice.update(frontier_id=fid,goal_id=goal["goal_id"],goal_revision=goal.get("goal_revision"),
                      observation_purpose="MAP_UNKNOWN_SPACE" if "OPEN_UNKNOWN" in goal.get("kind_flags",[]) else "VERIFY_CONNECTIVITY")
    return choice

def audit_history(audit,history,*,tracked=None):
    """Add resume-safe counters; do not infer coverage from suspension."""
    if tracked is None:
        tracked=history.update(dispatch_rows(audit))
    # Project persistent goal identities onto the audit and offline export.
    by_candidate={cid:r for r in tracked for cid in r.get("source_candidate_ids",[])}
    for goal in audit.get("observation_goals",[]):
        current=next((by_candidate[cid] for cid in goal["source_candidate_ids"] if cid in by_candidate),None)
        if current:
            goal["goal_id"]=current["goal_id"]
            goal["goal_revision"]=current["goal_revision"]
            goal["parent_goal_ids"]=current.get("parent_goal_ids",[])
            goal["status"]="BLOCKED" if current.get("exploration_suspended") else "AVAILABLE"
    for alias in audit.get("alternate_viewpoints",[]):
        current=next((by_candidate[cid] for cid in alias["source_candidate_ids"] if cid in by_candidate),None)
        if current:alias["parent_goal_id"]=current["goal_id"]
    paused=[r["id"] for r in tracked if r.get("exploration_suspended")]
    audit.update(suspended_frontier_groups=len(paused),suspended_frontier_ids=paused,
                 remaining_exploration_frontier_groups=len(tracked)-len(paused))
    audit["observation_receipts_summary"]={"count":len(history.observation_receipts),
         "camera_verified_count":sum(bool(r.get("camera_attribution_verified")) for r in history.observation_receipts.values())}
    audit["schedulable_goal_count"]=len(tracked)-len(paused)
    audit["unresolved_sensor_limited_count"]=len(audit.get("suppression_audit",[]))+len(paused)
    return audit

"""Persistent sensor frontier identities and known-space approach routing.

An attempted or disappeared frontier is not proof that the surrounding area is
fully observed. Exhausted targets remain unknown and can reopen with new evidence.
"""
from heapq import heappop, heappush
from math import dist

import numpy as np

from ..habitat import heading_vector, signed_turn
from ..pipeline.planning import yaw_from_forward
from .coverage import pose_floor
from .multilevel import PASSAGE


# An arrival alone is not evidence gain. A bounded number of unchanged arrivals,
# inspections or failed routes is enough to pause the *exploration target*.
NO_GAIN_OUTCOMES={"arrived","advanced","view_inspected","collision","depth_guard","hazard_guard",
                  "route_blocked","route_stalled","route_unreachable","route_replan_limit"}


class FrontierHistory:
    def __init__(self, state=None, max_no_gain_attempts=3):
        state=state or {}
        self.records=state.get("records",{})
        self.serial=state.get("serial",0)
        self.observation_receipts=state.get("observation_receipts",{})
        self.current_ids=set(state.get("current_ids",self.records))
        self.max_no_gain_attempts=max(1,int(max_no_gain_attempts))

    def state(self):
        return {"records":self.records,"serial":self.serial,"observation_receipts":self.observation_receipts,"current_ids":sorted(self.current_ids),"schema_version":2}

    @staticmethod
    def boundary(row):
        return {tuple(p) for p in row.get("boundary_xz_cells",[])}

    def update(self, frontiers):
        """Match by layer and boundary overlap rather than unstable centroid bins."""
        prior_records=dict(self.records)
        matches=[]
        for i,row in enumerate(frontiers):
            points=self.boundary(row)
            for ident,old in prior_records.items():
                if old["floor_id"]!=row["floor_id"]: continue
                if (old.get("classification")==PASSAGE)!=(row.get("classification")==PASSAGE): continue
                if row.get("classification")==PASSAGE and old.get("elevation_direction")!=row.get("elevation_direction"): continue
                previous=self.boundary(old)
                overlap=len(points&previous)
                distance=dist(row["frontier_position"],old["frontier_position"])
                shared=set(row.get("source_candidate_ids",[]))&set(old.get("source_candidate_ids",[]))
                if overlap or shared or (not row.get("goal_id") and distance<=.30):
                    matches.append((-len(shared),-overlap,distance,i,ident))
        assigned={};used=set()
        for _,_,_,i,ident in sorted(matches):
            old=prior_records[ident]
            old_sources=old.get("source_candidate_ids",[])
            new_sources=frontiers[i].get("source_candidate_ids",[])
            # A previously absorbed alternate promoted on its own has a
            # separate identity; it still receives lineage from the parent.
            if old_sources and new_sources and new_sources[0] in old_sources[1:] and old_sources[0] not in new_sources:
                continue
            if i not in assigned and ident not in used:
                assigned[i]=ident;used.add(ident)
        result=[]
        for i,row in enumerate(frontiers):
            ident=assigned.get(i)
            if ident is None:
                ident=f'frontier:{row["floor_id"]}:{self.serial}'
                self.serial+=1
            prev=self.records.get(ident,{})
            attempts=list(prev.get("attempts",[]))
            if row.get("goal_id"):
                # One-to-one identity for dispatch, many-to-many lineage for
                # split/merge audit. Never transfer a failure to a changed signature.
                from ..io import digest
                parents=[prior_records[k] for _,_,_,j,k in matches if j==i and k in prior_records]
                prior_goals={p["goal_id"] for p in parents if p.get("goal_id")}
                prior_goals.update(prev.get("parent_goal_ids",[]))
                seen={digest(v) for v in attempts}
                for p in parents:
                    for v in p.get("attempts",[]):
                        sig=digest(v)
                        if sig not in seen:attempts.append(v);seen.add(sig)
                row={**row,"parent_goal_ids":sorted(prior_goals-{prev.get("goal_id",row["goal_id"])}),
                     "created_goal_revision":prev.get("created_goal_revision",row.get("goal_revision"))}
            # Compare against evidence at the start of the attempt. Changes near
            # this boundary reactivate it; remote map growth does not. Legacy
            # attempts without signatures are retained but cannot suspend a target.
            signature=row.get("local_evidence_signature")
            matching=[a for a in attempts if a.get("local_evidence_signature")==signature] if signature else attempts
            no_gain=sum(a["outcome"] in NO_GAIN_OUTCOMES for a in matching) if signature else 0
            if row.get("goal_id") and signature:
                no_gain=sum(a["outcome"]=="view_inspected" for a in matching)
                route_failures=sum(a["outcome"] in NO_GAIN_OUTCOMES-{"arrived","advanced","view_inspected"} for a in matching)
                suspended=max(no_gain,route_failures)>=self.max_no_gain_attempts
            else:
                suspended=no_gain>=self.max_no_gain_attempts
            if row.get("goal_id"):
                row={**row,"goal_id":prev.get("goal_id",row["goal_id"])}
            result.append({**row,"id":ident,"attempt_count":len(attempts),
                           "no_gain_attempts":no_gain,"exploration_suspended":suspended,
                           "recent_attempts":matching[-4:],
                           "route_failure_count":sum(a.get("outcome") in {"collision","depth_guard","hazard_guard","route_blocked","route_stalled","route_unreachable","route_replan_limit"} for a in attempts),
                           "inspection_attempt_count":sum(a.get("outcome")=="view_inspected" for a in attempts),
                           "inspection_status":"sensor_limited" if suspended else "attempted_unresolved" if attempts else "uninspected"})
            self.records[ident]={**row,"attempts":attempts,
                                 "status":"BLOCKED" if suspended else "OBSERVED_PARTIAL" if any(a.get("outcome")=="view_inspected" for a in attempts) else "AVAILABLE"}
        self.current_ids={row["id"] for row in result}
        return result

    def record_camera_observation(self,frame,view,camera,receipt,phase,*,min_valid_fraction=.15):
        """Bind native valid depth returns to current goal cells; not final occupancy.

        Only Fusion-produced ground/hit/lower returns qualify as directly observed
        target cells. Traversed rays are kept separately; they do not prove ground
        support. No-return, low-validity or duplicate captures cannot satisfy a goal.
        """
        from ..io import digest
        if not receipt or receipt.get("sampled_valid_depth_fraction",0)<min_valid_fraction:
            return []
        out=[]
        for ident in sorted(self.current_ids):
            row=self.records.get(ident,{})
            if row.get("floor_id")!=receipt.get("floor_id"):continue
            target=self.boundary({"boundary_xz_cells":row.get("unknown_target_cells",[])})
            if not target:continue
            # Set intersection may retain Fusion's NumPy integer tuples. Normalize
            # only the matched cells before computing the ID and persisting them.
            evidence={k:sorted((int(x),int(z)) for x,z in target.intersection(receipt.get(k,()))) for k in
                      ("ground_returns","obstacle_returns","lower_returns","ray_cells")}
            endpoints=set().union(*(set(evidence[k]) for k in ("ground_returns","obstacle_returns","lower_returns")))
            if not endpoints and not evidence["ray_cells"]:continue
            key=digest(["camera",frame,view,ident,receipt["floor_id"],evidence])
            if key in self.observation_receipts:continue
            record={"observation_id":key,"source":"native_rgbd_return","frame":frame,"view":view,"phase":phase,
                    "floor_id":row["floor_id"],"frontier_id":ident,"goal_id":row.get("goal_id"),
                    "goal_revision":row.get("goal_revision"),"actual_camera_pose":camera,
                    "sampled_valid_depth_fraction":receipt["sampled_valid_depth_fraction"],
                    "camera_attribution_verified":bool(endpoints),"actual_covered_target_cells":[list(v) for v in sorted(endpoints)],
                    "measured_return_cells":{k:[list(v) for v in cells] for k,cells in evidence.items()},
                    "geometry_resolution_verified":False}
            self.observation_receipts[key]=record;out.append(record)
        return out

    def record_fused_changes(self,floors,frame,phase):
        """Cumulative fusion audit, not a per-camera visibility receipt."""
        from ..io import digest
        by_id={layer.id:layer for layer in floors}
        blocked={layer.id:layer.blocked for layer in floors}
        committed=[]
        for ident in sorted(self.current_ids):
            row=self.records[ident]
            layer=by_id.get(row["floor_id"])
            if layer is None:continue
            origin=tuple(map(int,layer.origin))
            actual=[]
            for cell in row.get("unknown_target_cells",[]):
                local=tuple(int(v)-o for v,o in zip(cell,origin))
                if not (0<=local[0]<layer.free.shape[0] and 0<=local[1]<layer.free.shape[1]):continue
                state=("occupied" if layer.occupied[local] else
                       "free" if layer.free[local] and not blocked[layer.id][local] else None)
                if state is not None:actual.append([*cell,state])
            if not actual:continue
            key=digest([ident,sorted(actual)])
            if key in self.observation_receipts:continue
            receipt={"observation_id":key,"source":"fused_cell_change_audit","frame":frame,"phase":phase,
                     "frontier_id":ident,"goal_id":row.get("goal_id"),"floor_id":row["floor_id"],
                     "observed_cell_states":sorted(actual),"camera_attribution_verified":False}
            self.observation_receipts[key]=receipt;committed.append(receipt)
        return committed

    def summary(self,frontiers):
        tracked=self.update(frontiers)
        paused=[r["id"] for r in tracked if r["exploration_suspended"]]
        return {"suspended_frontier_groups":len(paused),"suspended_frontier_ids":paused,
                "remaining_exploration_frontier_groups":len(tracked)-len(paused)}

    def record(self,ident,frame,pose,yaw,outcome,heading=None,approach_position=None):
        if ident not in self.records: return
        record=self.records[ident]
        record["attempts"].append({"frame":frame,"position":list(pose),
                                   "yaw":yaw,"heading_deg":heading,"outcome":outcome,
                                   "boundary_cells":record.get("boundary_cells",0),
                                   "local_evidence_signature":record.get("local_evidence_signature"),
                                   "approach_position":list(approach_position) if approach_position is not None else None})


def known_routes(floors,position,target=None):
    """Dijkstra catalogue or A* route in the active 3-D sensor cell network."""
    source=pose_floor(floors,position)
    if source is None or abs(source.xyz(source.index(position))[1]-position[1])>.24:
        return {},{}
    by_id={f.id:f for f in floors}
    root=(source.id,source.index(position))
    cross={}
    for f in floors:
        for a,i,b in f.cross_links:
            if i not in by_id: continue
            g=by_id[i]
            a,b=tuple(np.asarray(a)-f.origin),tuple(np.asarray(b)-g.origin)
            if f.contains(a) and g.contains(b) and (tuple(np.asarray(b)+g.origin),f.id,tuple(np.asarray(a)+f.origin)) in g.cross_links:
                cross.setdefault((f.id,a),[]).append(((i,b),dist(f.xyz(a),g.xyz(b))))
    # Dijkstra for the destination catalogue, A* for a single known goal.
    destination=by_id[target[0]].xyz(target[1]) if target is not None else None
    def heuristic(node):
        return dist(by_id[node[0]].xyz(node[1]),destination) if destination is not None else 0.
    costs={root:0.};parents={};queue=[(heuristic(root),0.,root)]
    while queue:
        _,cost,here=heappop(queue)
        if cost!=costs[here]: continue
        if here==target: break
        f=by_id[here[0]]
        neighbors=[((f.id,q),d) for q,d in f.neighbors(here[1])]
        for other,d in neighbors+cross.get(here,[]):
            total=cost+d
            if total<costs.get(other,float("inf")):
                costs[other]=total;parents[other]=here;heappush(queue,(total+heuristic(other),total,other))
    return costs,parents


def frontier_routes(floors,position,forward,options,frontiers,graph=None,*,survey_yaws=None,scan_yaws=()):
    """Route to known approach cells; expose at most one safe next macro per target.

    A route is not permission to blindly execute it. Each new macro is selected
    from the current RGB-D guard and re-planned after real movement.
    """
    costs,parents=graph if graph is not None else known_routes(floors,position)
    by_id={f.id:f for f in floors}
    routes=[]
    for row in frontiers:
        if row.get("exploration_suspended"): continue
        f=by_id.get(row["floor_id"])
        if f is None: continue
        turn=signed_turn(forward,np.subtract(row["frontier_position"],position))
        directed_survey=survey_yaws is not None and any(
            abs((y["yaw"]-turn+180)%360-180)<=60 for y in survey_yaws)
        directed_scan=[yaw for yaw in scan_yaws if abs((yaw-turn+180)%360-180)<=60]
        advance= (row.get("classification")!="contradictory_passage" or "OPEN_UNKNOWN" in row.get("kind_flags",[])) and any(
            limit>0 and abs((int(yaw)-turn+180)%360-180)<=31
            for yaw,limit in options.items()) and dist(row["frontier_position"],position)>.18
        points=row.get("approach_positions") or [row["approach_position"]]
        recent=row.get("recent_attempts",[])
        options_at=[]
        for point in points:
            key=(f.id,f.index(point))
            if key not in costs: continue
            actual=f.xyz(key[1])
            failures=sum(a.get("outcome") in NO_GAIN_OUTCOMES and
                dist(a.get("approach_position") or a["position"],actual)<=.25
                for a in recent)
            # Arriving at a site does not inspect it. Allow one actual
            # observation at the current approach before moving elsewhere.
            just_arrived=bool(recent and recent[-1].get("outcome")=="arrived" and
                              dist(recent[-1]["position"],actual)<=.25 and
                              dist(position,actual)<=.25)
            current_site=costs[key]<=.26 and dist(position,actual)<=.24
            if survey_yaws is not None and current_site and not (directed_survey or directed_scan or advance):
                # Full current-pose panorama has already been captured.
                # A different safe observation point is more useful here.
                failures+=2
                just_arrived=False
            options_at.append((not just_arrived,failures,costs[key],key))
        if not options_at: continue
        target=min(options_at)[-1]
        path=[target]
        while path[-1] in parents: path.append(parents[path[-1]])
        path.reverse()
        points=[by_id[i].xyz(p) for i,p in path]
        result={"id":row["id"],"floor_id":f.id,"known_path_distance_m":round(costs[target],2),
                **{k:row[k] for k in ("goal_id","goal_revision","kind_flags") if k in row},
                "crosses_height_layers":len({i for i,_ in path})>1,
                "approach_position":points[-1],
                "next_action":None}
        if row.get("goal_viewpoints"):
            view=min(row["goal_viewpoints"],key=lambda v:dist(v["position"],points[-1]))
            if dist(view["position"],points[-1])<=.15:
                result["viewpoint_id"]=view["viewpoint_id"]
                result["viewpoint_novelty"]=view["expected_novelty"]
        # Arrived at the confirmed approach: inspect the opening using live
        # evidence, not an automatic move into the unknown boundary.
        arrived=(costs[target]<=.26 and np.linalg.norm((np.asarray(position)-np.asarray(points[-1]))[[0,2]])<=.22
                 and abs(position[1]-points[-1][1])<=.24 and path[0][0]==target[0])
        if not arrived:
            p=np.asarray(position)
            waypoint=next((np.asarray(q) for q in points[1:] if np.linalg.norm((np.asarray(q)-p)[[0,2]])>=.22),None)
            if waypoint is not None:
                turn=signed_turn(forward,waypoint-p)
                choices=[]
                for key,limit in options.items():
                    if not limit: continue
                    angle=int(key)
                    error=abs((angle-turn+180)%360-180)
                    if error>31: continue
                    heading=yaw_from_forward(forward)+angle
                    # Avoid immediate identical failed approaches. Evidence growth
                    # or a genuinely different viewpoint permits reconsideration.
                    if any(a.get("outcome") in {"collision","depth_guard","hazard_guard"}
                           and a.get("heading_deg") is not None
                           and dist(a["position"],position)<=.15
                           and abs((heading-a["heading_deg"]+180)%360-180)<16
                           and a.get("boundary_cells")==row.get("boundary_cells")
                           for a in row.get("recent_attempts",[])):
                        continue
                    end=p+heading_vector(heading)*.25
                    # Follow the beginning of the route, not a geometrically close
                    # parallel corridor or a distant endpoint beyond an obstacle.
                    near=min(float(np.linalg.norm((end-np.asarray(q))[[0,2]])) for q in points[1:8])
                    if near<=.18:
                        choices.append((near+.003*error,angle))
                if choices:
                    _,angle=min(choices)
                    result["next_action"]={"yaw":angle,"steps":1}
        result["at_approach"]=bool(arrived)
        if arrived and row.get("classification")==PASSAGE:
            p=np.asarray(position);goal=np.asarray(points[-1]);adjustments=[]
            for yaw,limit in options.items():
                if limit<=0: continue
                end=p+heading_vector(yaw_from_forward(forward)+int(yaw))*.25
                cell=f.index(end)
                if (f.contains(cell) and abs(f.xyz(cell)[1]-p[1])<=.075 and
                        dist(end,goal)+.04<dist(p,goal)):
                    adjustments.append((dist(end,goal),int(yaw)))
            if adjustments:
                result["approach_adjustment_yaw"]=min(adjustments)[1]
        if survey_yaws is not None and arrived:
            result["survey_available"]=bool(directed_survey)
        if arrived:result["scan_yaws"]=directed_scan
        if result["next_action"] is None and not result["at_approach"]:
            result["next_action_unavailable"]="no current safe, non-repeated route step; inspect or choose another approach"
        routes.append(result)
    by_frontier={row["id"]:row for row in frontiers}
    def rank(r):
        row=by_frontier[r["id"]]
        recent=row.get("recent_attempts",[])
        just_arrived=bool(r["at_approach"] and recent and recent[-1].get("outcome")=="arrived")
        # Finish an actual arrived observation, otherwise favour untouched
        # boundaries, then informative approaches per metre of known route.
        gain=max(1,row.get("gain_unknown",row.get("expected_gain_cells",row.get("boundary_cells",1))))
        conflict_gain=row.get("gain_conflict",0)
        novelty=r.get("viewpoint_novelty",0)
        return (not just_arrived,r["next_action"] is None and not r["at_approach"],
                row.get("classification")==PASSAGE and len(row.get("elevation_path",[]))<3,
                row.get("no_gain_attempts",0),not (row.get("classification")==PASSAGE and
                     row.get("observed_height_change_m",0)>=.30 and len(row.get("elevation_path",[]))>=3),
                row.get("attempt_count",0),
                -gain/(1+r["known_path_distance_m"]),-novelty,-conflict_gain/(1+r["known_path_distance_m"]),r["id"])
    return sorted(routes,key=rank)



def route_points(floors,parents,target):
    by_id={f.id:f for f in floors}
    path=[target]
    while path[-1] in parents:
        path.append(parents[path[-1]])
    return [(i,by_id[i].xyz(p)) for i,p in reversed(path)]


def navigation_targets(floors,position,forward,frontiers,routes,graph,limit=18,permitted=None):
    """Offer exact, connected destinations, not guessed points in unknown space.

    All reachable frontier approaches are retained. A compact set of ordinary
    waypoints fills angular sectors and distance bands for instruction navigation.
    """
    costs,parents=graph
    by_id={f.id:f for f in floors}
    targets=[]
    def can_start(key):
        return permitted is None or next_route_angle(
            position,forward,route_points(floors,parents,key),permitted) is not None
    offered={r["id"]:r for r in routes}
    for row in frontiers:
        route=offered.get(row["id"])
        if not route or route["at_approach"]:
            continue
        f=by_id[row["floor_id"]]
        key=(f.id,f.index(route.get("approach_position",row["approach_position"])))
        if not can_start(key): continue
        # Preserve repeated-failure suppression for this approach only.
        point_for_route=f.xyz(key[1])
        if any(a.get("boundary_cells")==row.get("boundary_cells") and
               dist(a["position"],position)<.18 and
               dist(a.get("approach_position") or point_for_route,point_for_route)<.25 and a.get("outcome") in
               {"collision","depth_guard","hazard_guard","route_blocked","route_stalled","route_unreachable"}
               for a in row.get("recent_attempts",[])):
            continue
        point=f.xyz(key[1])
        targets.append({"id":row["map_label"],"kind":"frontier_approach",
                        "frontier_id":row["id"],"position":point,"floor_id":f.id,
                        **{k:row[k] for k in ("goal_id","goal_revision","kind_flags") if k in row},
                        **{k:route[k] for k in ("viewpoint_id","viewpoint_novelty") if k in route},
                        "known_path_distance_m":route["known_path_distance_m"]})
        route["target_id"]=row["map_label"]
    # Choose diverse reachable goals; farther waypoints are selected by path
    # distance, rather than a straight line that may cross a wall.
    chosen={}
    for (fid,cell),cost in costs.items():
        if cost<.65: continue
        f=by_id[fid];point=f.xyz(cell)
        turn=signed_turn(forward,np.subtract(point,position))
        sector=int(round(turn/60))%6
        band=0 if cost<=1.25 else 1 if cost<=3.5 else 2 if cost<=7.0 else 3
        key=(fid,sector,band)
        if key not in chosen or cost>chosen[key][0]:
            chosen[key]=(cost,point,fid,cell)
    # Interleave near, medium and far bands so a cap cannot hide all long goals.
    groups=[sorted((v for k,v in chosen.items() if k[2]==band),key=lambda x:-x[0])
            for band in range(4)]
    count=0
    while any(groups) and count<limit:
        for group in groups:
            if not group or count>=limit: continue
            cost,point,fid,cell=group.pop(0)
            if not can_start((fid,cell)): continue
            count+=1
            targets.append({"id":f"P{count}","kind":"waypoint","position":point,"floor_id":fid,
                            "known_path_distance_m":round(cost,2)})
    return targets


def next_route_angle(position,forward,path,permitted):
    """Track a short prefix of the graph route with native 15-degree turns.

    The controller's footprint guard must accept every candidate displacement.
    Never aim straight at a distant destination or shortcut around a corner.
    """
    p=np.asarray(position)
    prefix=[p]
    length=0.
    for _,point in path[1:]:
        q=np.asarray(point)
        length+=dist(prefix[-1],q)
        prefix.append(q)
        if length>=.40: break
    if len(prefix)<2: return None
    samples=np.asarray(prefix)
    turn=signed_turn(forward,samples[-1]-p)
    candidates=[]
    for angle in range(-165,181,15):
        direction=heading_vector(yaw_from_forward(forward)+angle)
        end=p+direction*.25
        # Distance to the short polyline, including its segments.
        probe=p+direction*.125
        def offset(v):
            a=samples[:-1][:,[0,2]];b=samples[1:][:,[0,2]]
            delta=b-a;rel=v[[0,2]]-a
            t=np.clip(np.sum(rel*delta,axis=1)/np.maximum(np.sum(delta*delta,axis=1),1e-9),0,1)
            return float(np.min(np.linalg.norm(rel-t[:,None]*delta,axis=1)))
        near=offset(end)
        error=abs((angle-turn+180)%360-180)
        progress=float(np.linalg.norm((p-samples[-1])[[0,2]])-np.linalg.norm((end-samples[-1])[[0,2]]))
        if near<=.13 and offset(probe)<=.13 and progress>.045 and error<=75:
            candidates.append((near+.0015*error-.35*progress,abs(angle),angle))
    for _,_,angle in sorted(candidates):
        if permitted(p,p+heading_vector(yaw_from_forward(forward)+angle)*.25):
            return angle
    return None


def elevation_frontier(row):
    """Only a transition that expands observed connectivity is a mapping target."""
    return bool(row.get("exploration_candidate",row.get("unvisited",False)))


def automatic_global_choice(request):
    """Known-path exploration first, GPT only when geometry cannot progress."""
    if request.get("phase")!="POST_TASK" or request.get("exploration_scope")!="global_completion":
        return None
    if request.get("global_geometry_ready"):
        return {"end":True,"reason":"All observed planar and elevation frontiers are resolved."}
    if request.get("action_budget_exhausted"):
        return {"end":True,"blocked":True,"reason":"Action budget exhausted with unresolved sensor evidence."}
    if request.get("no_navigation_exploration_goals"):
        return {"end":True,"blocked":True,
                "reason":"No navigation-relevant exploration goal remains; retain unresolved sensor diagnostics without claiming complete coverage."}
    steps=request.get("max_forward_steps_by_yaw",{})
    frontiers={f["id"]:f for f in request.get("frontier_catalog",[])}
    # No executable primary is a cognition trigger, not evidence of completion.
    for route in request.get("known_frontier_routes",[]):
        f=frontiers.get(route["id"])
        if f is None or f.get("exploration_suspended") or f.get("scheduling_role","PRIMARY")!="PRIMARY":
            continue
        pose=request["pose"]["position"]
        recent=f.get("recent_attempts",[])
        # Reconsider a changed boundary, but do not endlessly repeat the same
        # unsuccessful action or inspected viewpoint with unchanged evidence.
        stuck=any(a.get("boundary_cells")==f.get("boundary_cells") and
                  dist(a["position"],pose)<.18 and
                  a.get("outcome") in {"collision","depth_guard","hazard_guard","view_inspected","route_blocked","route_stalled","route_unreachable"}
                  for a in recent)
        if stuck and (not route.get("target_id") and
                      not (route.get("at_approach") and (route.get("survey_available",request.get("survey_available")) or route.get("scan_yaws")))):
            continue
        if route.get("target_id") and not route.get("at_approach"):
            return {"navigate_to":route["target_id"],"frontier_id":route["id"],
                    "reason":"Navigate directly to the known safe frontier approach."}
        if route.get("next_action") and not route.get("at_approach"):
            action=route["next_action"]
            if steps.get(f"{action['yaw']:+d}",0)>=action["steps"]:
                return {"frontier_id":route["id"],**action,
                        "reason":"Follow the precomputed safe native route to a sensor frontier."}
            if "navigation_targets" not in request:
                return {"frontier_id":route["id"],"follow_frontier_route":True,
                        "reason":"Follow the precomputed safe route to a sensor frontier."}
        if route.get("at_approach"):
            if f.get("classification")==PASSAGE:
                # Remote evidence is not permission to climb. Match one live
                # full-width supported action to the detected entrance.
                expected=np.subtract(f["frontier_position"],f["approach_position"])
                sign=1 if f["elevation_direction"]=="up" else -1
                choices=[]
                for yaw,row in request.get("observed_elevation_steps",{}).items():
                    delta=np.subtract(row["position"],pose)
                    if (steps.get(yaw,0)>0 and sign*row["rise_m"]>.074 and
                            np.linalg.norm(delta[[0,2]]-expected[[0,2]])<=.16 and
                            dist(row["position"],f["frontier_position"])<=.35):
                        choices.append((dist(row["position"],f["frontier_position"]),int(yaw)))
                failed_move=any(a.get("outcome") in {"collision","depth_guard","hazard_guard"} and
                                dist(a["position"],pose)<.18 for a in recent)
                if choices and not failed_move:
                    return {"frontier_id":route["id"],"yaw":min(choices)[1],"steps":1,
                            "reason":"Take one live-supported native step along the observed elevation passage."}
                if route.get("survey_available",request.get("survey_available")):
                    return {"frontier_id":route["id"],"survey":True,
                            "reason":"Inspect the suspected stair entrance from its known approach."}
                if route.get("scan_yaws"):
                    return {"frontier_id":route["id"],"yaw":route["scan_yaws"][0],"steps":0,
                            "reason":"Inspect the native elevation target with an available directed scan."}
                adjustment=route.get("approach_adjustment_yaw")
                if (adjustment is not None and not stuck and
                        f"{adjustment:+d}" not in request.get("observed_elevation_steps",{})):
                    return {"frontier_id":route["id"],"yaw":adjustment,"steps":1,
                            "reason":"Align on known level ground nearer the staircase approach."}
                # Never use an ordinary flat step to enter a stair candidate.
                continue
            # Only inspect new viewpoints actually offered by the controller.
            if route.get("survey_available",request.get("survey_available")):
                return {"frontier_id":route["id"],"survey":True,
                        "reason":"Acquire a new view from a known safe frontier approach."}
            if route.get("scan_yaws"):
                return {"frontier_id":route["id"],"yaw":route["scan_yaws"][0],"steps":0,
                        "reason":"Acquire a directed new observation from the selected native frontier approach."}
            rotation=request["pose"]["rotation_xyzw"]
            axis=np.asarray(rotation[:3]);w=rotation[3]
            forward=np.array([0.,0.,-1.])
            forward+=2*np.cross(axis,np.cross(axis,forward)+w*forward)
            turn=signed_turn(forward,np.subtract(f["frontier_position"],pose))
            options=request.get("max_forward_steps_by_yaw",{})
            candidates=[(abs((int(k)-turn+180)%360-180),int(k)) for k,v in options.items() if v>0]
            if candidates and (f.get("classification")!="contradictory_passage" or "OPEN_UNKNOWN" in f.get("kind_flags",[])):
                error,yaw=min(candidates)
                if error<=31 and dist(f["frontier_position"],pose)>.18:
                    return {"frontier_id":route["id"],"yaw":yaw,"steps":1,
                            "reason":"Advance one verified step toward the observed frontier."}
    # New locally supported treads remain available, but cannot starve
    # other reachable entrances merely because the robot has never walked
    # on every already-mapped paving stone.
    for yaw,row in sorted(request.get("observed_elevation_steps",{}).items(),key=lambda item:abs(int(item[0]))):
        if elevation_frontier(row) and steps.get(yaw,0)>0 and (
                "exploration_registry_revision" not in request or
                any(f.get("classification")==PASSAGE and
                    dist(f["frontier_position"],row["position"])<=.35
                    for f in frontiers.values())):
            return {"yaw":int(yaw),"steps":1,
                    "reason":"Observe a new supported stair or ramp tread using the native forward action."}
    return None


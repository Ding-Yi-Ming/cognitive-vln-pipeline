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


# An arrival alone is not evidence gain. A bounded number of unchanged arrivals,
# inspections or failed routes is enough to pause the *exploration target*.
NO_GAIN_OUTCOMES={"arrived","view_inspected","collision","depth_guard","hazard_guard",
                  "route_blocked","route_stalled","route_unreachable","route_replan_limit"}


class FrontierHistory:
    def __init__(self, state=None, max_no_gain_attempts=3):
        state=state or {}
        self.records=state.get("records",{})
        self.serial=state.get("serial",0)
        self.max_no_gain_attempts=max(1,int(max_no_gain_attempts))

    def state(self):
        return {"records":self.records,"serial":self.serial}

    @staticmethod
    def boundary(row):
        return {tuple(p) for p in row.get("boundary_xz_cells",[])}

    def update(self, frontiers):
        """Match by layer and boundary overlap rather than unstable centroid bins."""
        matches=[]
        for i,row in enumerate(frontiers):
            points=self.boundary(row)
            for ident,old in self.records.items():
                if old["floor_id"]!=row["floor_id"]: continue
                previous=self.boundary(old)
                overlap=len(points&previous)
                distance=dist(row["frontier_position"],old["frontier_position"])
                if overlap or distance<=.30:
                    matches.append((-overlap,distance,i,ident))
        assigned={};used=set()
        for _,_,i,ident in sorted(matches):
            if i not in assigned and ident not in used:
                assigned[i]=ident;used.add(ident)
        result=[]
        for i,row in enumerate(frontiers):
            ident=assigned.get(i)
            if ident is None:
                ident=f'frontier:{row["floor_id"]}:{self.serial}'
                self.serial+=1
            prev=self.records.get(ident,{})
            attempts=prev.get("attempts",[])
            # Compare against evidence at the start of the attempt. Changes near
            # this boundary reactivate it; remote map growth does not. Legacy
            # attempts without signatures are retained but cannot suspend a target.
            signature=row.get("local_evidence_signature")
            matching=[a for a in attempts if a.get("local_evidence_signature")==signature] if signature else attempts
            no_gain=sum(a["outcome"] in NO_GAIN_OUTCOMES for a in matching) if signature else 0
            suspended=no_gain>=self.max_no_gain_attempts
            result.append({**row,"id":ident,"attempt_count":len(attempts),
                           "no_gain_attempts":no_gain,"exploration_suspended":suspended,
                           "recent_attempts":matching[-4:],
                           "inspection_status":"sensor_limited" if suspended else "attempted_unresolved" if attempts else "uninspected"})
            self.records[ident]={**row,"attempts":attempts}
        return result

    def summary(self,frontiers):
        tracked=self.update(frontiers)
        paused=[r["id"] for r in tracked if r["exploration_suspended"]]
        return {"suspended_frontier_groups":len(paused),"suspended_frontier_ids":paused,
                "remaining_exploration_frontier_groups":len(tracked)-len(paused)}

    def record(self,ident,frame,pose,yaw,outcome,heading=None):
        if ident not in self.records: return
        record=self.records[ident]
        record["attempts"].append({"frame":frame,"position":list(pose),
                                   "yaw":yaw,"heading_deg":heading,"outcome":outcome,
                                   "boundary_cells":record.get("boundary_cells",0),
                                   "local_evidence_signature":record.get("local_evidence_signature")})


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


def frontier_routes(floors,position,forward,options,frontiers,graph=None):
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
        target=(f.id,f.index(row["approach_position"]))
        if target not in costs: continue
        path=[target]
        while path[-1] in parents: path.append(parents[path[-1]])
        path.reverse()
        points=[by_id[i].xyz(p) for i,p in path]
        result={"id":row["id"],"floor_id":f.id,"known_path_distance_m":round(costs[target],2),
                "crosses_height_layers":len({i for i,_ in path})>1,
                "next_action":None}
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
        result["at_approach"]=arrived
        if result["next_action"] is None and not result["at_approach"]:
            result["next_action_unavailable"]="no current safe, non-repeated route step; inspect or choose another approach"
        routes.append(result)
    attempts={row["id"]:row.get("no_gain_attempts",0) for row in frontiers}
    return sorted(routes,key=lambda r:(r["next_action"] is None and not r["at_approach"],
                                       attempts[r["id"]],r["known_path_distance_m"],r["id"]))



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
        key=(f.id,f.index(row["approach_position"]))
        if not can_start(key): continue
        # Preserve repeated-failure suppression from the frontier history.
        if any(a.get("boundary_cells")==row.get("boundary_cells") and
               dist(a["position"],position)<.18 and a.get("outcome") in
               {"collision","depth_guard","hazard_guard","route_blocked","route_stalled","route_unreachable"}
               for a in row.get("recent_attempts",[])):
            continue
        point=f.xyz(key[1])
        targets.append({"id":row["map_label"],"kind":"frontier_approach",
                        "frontier_id":row["id"],"position":point,"floor_id":f.id,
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


def automatic_global_choice(request):
    """Known-path exploration first, GPT only when geometry cannot progress."""
    if request.get("phase")!="POST_TASK" or request.get("exploration_scope")!="global_completion":
        return None
    if request.get("global_geometry_ready"):
        return {"end":True,"reason":"All currently actionable sensor frontiers are resolved."}
    if request.get("action_budget_exhausted"):
        return {"end":True,"blocked":True,"reason":"Action budget exhausted with unresolved sensor evidence."}
    steps=request.get("max_forward_steps_by_yaw",{})
    for yaw,row in sorted(request.get("observed_elevation_steps",{}).items(),key=lambda item:abs(int(item[0]))):
        if row.get("unvisited") and steps.get(yaw,0)>0:
            return {"yaw":int(yaw),"steps":1,
                    "reason":"Observe a new supported stair or ramp tread using the native forward action."}
    frontiers={f["id"]:f for f in request.get("frontier_catalog",[])}
    if (request.get("suspended_frontier_groups",0) and not frontiers
            and not any(r.get("unvisited") for r in request.get("observed_elevation_steps",{}).values())):
        if request.get("survey_available"):
            return {"survey":True,"reason":"Acquire an untried view; suspended boundaries remain unknown."}
        return {"end":True,"blocked":True,"reason":"Remaining boundaries repeatedly yielded no local geometry evidence; retained as unknown."}
    for route in request.get("known_frontier_routes",[]):
        f=frontiers.get(route["id"])
        if f is None or f.get("exploration_suspended"):
            continue
        pose=request["pose"]["position"]
        recent=f.get("recent_attempts",[])
        # Reconsider a changed boundary, but do not endlessly repeat the same
        # unsuccessful action or inspected viewpoint with unchanged evidence.
        stuck=any(a.get("boundary_cells")==f.get("boundary_cells") and
                  dist(a["position"],pose)<.18 and
                  a.get("outcome") in {"collision","depth_guard","hazard_guard","view_inspected","route_blocked","route_stalled","route_unreachable"}
                  for a in recent)
        if stuck and not (route.get("at_approach") and request.get("survey_available")):
            continue
        if route.get("target_id") and not route.get("at_approach"):
            return {"navigate_to":route["target_id"],"frontier_id":route["id"],
                    "reason":"Navigate directly to the known safe frontier approach."}
        if "navigation_targets" not in request and route.get("next_action") and not route.get("at_approach"):
            return {"frontier_id":route["id"],"follow_frontier_route":True,
                    "reason":"Follow the precomputed safe route to a sensor frontier."}
        if route.get("at_approach"):
            # Only inspect new viewpoints actually offered by the controller.
            if request.get("survey_available"):
                return {"frontier_id":route["id"],"survey":True,
                        "reason":"Acquire a new view from a known safe frontier approach."}
            rotation=request["pose"]["rotation_xyzw"]
            axis=np.asarray(rotation[:3]);w=rotation[3]
            forward=np.array([0.,0.,-1.])
            forward+=2*np.cross(axis,np.cross(axis,forward)+w*forward)
            turn=signed_turn(forward,np.subtract(f["frontier_position"],pose))
            options=request.get("max_forward_steps_by_yaw",{})
            candidates=[(abs((int(k)-turn+180)%360-180),int(k)) for k,v in options.items() if v>0]
            if candidates:
                error,yaw=min(candidates)
                if error<=31 and dist(f["frontier_position"],pose)>.18:
                    return {"frontier_id":route["id"],"yaw":yaw,"steps":1,
                            "reason":"Advance one verified step toward the observed frontier."}
    return None

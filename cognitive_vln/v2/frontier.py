"""Persistent sensor frontier identities and known-space approach routing.

An attempted or disappeared frontier is not proof that the surrounding area is
fully observed. Only the geometry audit controls completion.
"""
from heapq import heappop, heappush
from math import dist

import numpy as np

from ..habitat import heading_vector, signed_turn
from ..pipeline.planning import yaw_from_forward
from .coverage import pose_floor


class FrontierHistory:
    def __init__(self, state=None):
        state=state or {}
        self.records=state.get("records",{})
        self.serial=state.get("serial",0)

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
            # Keep history even when measurements move the boundary. A new pose
            # or changed boundary evidence is a reason to reconsider it.
            result.append({**row,"id":ident,"attempt_count":len(attempts),
                           "recent_attempts":attempts[-4:],
                           "inspection_status":"attempted_unresolved" if attempts else "uninspected"})
            self.records[ident]={**row,"attempts":attempts}
        return result

    def record(self,ident,frame,pose,yaw,outcome,heading=None):
        if ident not in self.records: return
        record=self.records[ident]
        record["attempts"].append({"frame":frame,"position":list(pose),
                                   "yaw":yaw,"heading_deg":heading,"outcome":outcome,
                                   "boundary_cells":record.get("boundary_cells",0)})


def known_routes(floors,position):
    """Shortest paths in the active 3-D cell network, including walked transitions."""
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
            if f.contains(a) and g.contains(b):
                cross.setdefault((f.id,a),[]).append(((i,b),dist(f.xyz(a),g.xyz(b))))
    costs={root:0.};parents={};queue=[(0.,root)]
    while queue:
        cost,here=heappop(queue)
        if cost!=costs[here]: continue
        f=by_id[here[0]]
        neighbors=[((f.id,q),d) for q,d in f.neighbors(here[1])]
        for other,d in neighbors+cross.get(here,[]):
            total=cost+d
            if total<costs.get(other,float("inf")):
                costs[other]=total;parents[other]=here;heappush(queue,(total,other))
    return costs,parents


def frontier_routes(floors,position,forward,options,frontiers):
    """Route to known approach cells; expose at most one safe next macro per target.

    A route is not permission to blindly execute it. Each new macro is selected
    from the current RGB-D guard and re-planned after real movement.
    """
    costs,parents=known_routes(floors,position)
    by_id={f.id:f for f in floors}
    routes=[]
    for row in frontiers:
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
        if costs[target]>.15:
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
        result["at_approach"]=costs[target]<=.15
        if result["next_action"] is None and not result["at_approach"]:
            result["next_action_unavailable"]="no current safe, non-repeated route step; inspect or choose another approach"
        routes.append(result)
    return sorted(routes,key=lambda r:(r["next_action"] is None and not r["at_approach"],r["known_path_distance_m"],r["id"]))


def automatic_global_choice(request):
    """Known-path exploration first, GPT only when geometry cannot progress."""
    if request.get("phase")!="POST_TASK" or request.get("exploration_scope")!="global_completion":
        return None
    if request.get("global_geometry_ready"):
        return {"end":True,"reason":"All currently actionable sensor frontiers are resolved."}
    if request.get("action_budget_exhausted"):
        return {"end":True,"blocked":True,"reason":"Action budget exhausted with unresolved sensor evidence."}
    frontiers={f["id"]:f for f in request.get("frontier_catalog",[])}
    for route in request.get("known_frontier_routes",[]):
        f=frontiers.get(route["id"])
        if f is None:
            continue
        pose=request["pose"]["position"]
        recent=f.get("recent_attempts",[])
        # Reconsider a changed boundary, but do not endlessly repeat the same
        # unsuccessful action or inspected viewpoint with unchanged evidence.
        stuck=any(a.get("boundary_cells")==f.get("boundary_cells") and
                  dist(a["position"],pose)<.18 and
                  a.get("outcome") in {"collision","depth_guard","hazard_guard","view_inspected"}
                  for a in recent)
        if stuck:
            continue
        if route.get("next_action") and not route.get("at_approach"):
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

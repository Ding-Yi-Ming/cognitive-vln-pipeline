"""Global geometry planning and high-level route scoring for the frozen V2 map."""
from collections import Counter
import json
from math import dist
from time import perf_counter

import numpy as np

from ..habitat import direction, heading_vector, signed_turn
from ..pipeline.navigation import LocalController
from ..pipeline.planning import yaw_from_forward
from ..pipeline.state import TaskState
from ..pipeline.world import Grid, clearance, length, vector
from ..render_quality import background_fraction
from .geometry import edge_route, graph_distances
from .manual import panorama, safe
from .retrieval import DecisionEvidenceRetriever, instruction_focus
from .semantic import relevance, route_events, route_points


def line_checked(floor,a,b,skip=0.):
    n=max(2,round(dist(a,b)/(.4*floor.cell))+1)
    cells=[floor.index(p) for p in np.linspace(a,b,n) if dist(a,p)>=skip]
    if not all(floor.contains(p) for p in cells):
        return False
    return all(p==q or q in dict(floor.neighbors(p)) for p,q in zip(cells,cells[1:]))


def smooth_path(floor,points):
    if len(points)<3:
        return points
    selected=[points[0]]
    start=0
    while start<len(points)-1:
        end=start+1
        for j in range(start+2,len(points)):
            if not line_checked(floor,points[start],points[j]):
                break
            end=j
        selected.append(points[end])
        start=end
    return selected


def motion_events(events):
    return [{"type":e["type"],"s_m":e["s_m"],"labels":[e["label"]],"confidence":e.get("confidence",1.),
             "status":"observed" if e["status"] in {"metric_projection","geometry_verified"} else "inferred",
             "entity_id":e.get("entity"),"side":e.get("side"),"reference_tangent_xyz":[0.,0.,-1.]}
            for e in events]


class Live:
    def __init__(self,sim,planner,cfg):
        self.sim,self.planner,self.cfg=sim,planner,cfg
        self.local=Grid(cfg["mapping"]["cell_m"],cfg["mapping"]["floor_bin_m"],planner.safety)
        self.position=None

    def capture(self,obs,action=None,collided=False):
        position=self.sim.pose()["position"]
        if self.position is None or not collided and dist(position,self.position)>.02:
            self.local.traverse(self.position or position,position)
        self.position=position
        free,hit=set(),set()
        usable=False
        for view,item in panorama(obs).items():
            depth=item["depth"]
            if (np.count_nonzero(np.isfinite(depth)&(depth>.04))/depth.size < self.cfg["mapping"]["min_depth_fraction"]
                or background_fraction(item)>self.cfg["mapping"]["max_background_fraction"]):
                continue
            usable=True
            a,b=self.local.observe(depth,self.sim.camera(view),position,self.cfg["mapping"]["max_depth_m"])
            free.update(a)
            hit.update(b)
        self.planner.live_free,self.planner.live_occupied=free-hit,hit
        return usable


class GlobalPlanner:
    def __init__(self,data,floors,cfg):
        self.nodes=data["geometry"]["nodes"]
        self.edges=data["geometry"]["edges"]
        self.high=data["decision_graph"]["nodes"]
        self.entities=data["semantic"]["entities"]
        self.floors=floors
        self.safety=data["settings"]["robot_clearance_m"]
        self.cfg=cfg["decision"]
        self.live_free,self.live_occupied=set(),set()
        self.collisions=set()
        self.blocked=set()
        self.targets=Counter()

    def floor(self,p):
        f=min(self.floors,key=lambda floor:abs(p[1]-floor.y))
        return f if abs(p[1]-f.y)<.48 else None

    def collision(self,key):
        self.collisions.add(key)

    def allowed(self,path,local):
        if any(local.key(p) in self.collisions for p in path[1:]):
            return False
        for a,b in zip(path,path[1:]):
            f=self.floor(a)
            if f is not None and any(f.contains(f.index(p), f.occupied)
                                     for p in clearance(a,b,self.safety) if dist(a,p)>.16):
                return False
            if safe(local,self.live_free,self.live_occupied,a,b):
                continue
            if not f or not line_checked(f,a,b,skip=.075) or local.key(b) in self.live_occupied:
                return False
        return True

    def attach(self,point,local):
        f=self.floor(point)
        if f is None:
            return None
        candidates=sorted((dist(point,node["position"]),key) for key,node in self.nodes.items() if node["floor"]==f.id)
        return next((key for d,key in candidates if d<=.84 and
                     (d<=.14 or self.allowed([point,self.nodes[key]["position"]],local))),None)

    def labels(self,node):
        if not node:
            return []
        return list(dict.fromkeys(label for eid in self.nodes[node]["entities"] for label in
                   [self.entities[eid]["category"],*self.entities[eid]["aliases"]]))

    def locate(self,node):
        if not node:
            return {"region":"unmapped"}
        row=self.nodes[node]
        return {"node":node,"region":row["regions"] or ["unknown"],
                "roles":[r for r in row["roles"] if r!="transit"]}

    def candidate(self,point,forward,goal,path,edges,edge_events,score,kind,regions,proximity=None):
        first=next((p for p in path[1:] if dist(point,p)>=.32),path[-1])
        angle=signed_turn(forward,vector(point,first)) if len(path)>1 else 0.
        return {"goal":goal,"key":goal,"kind":kind,"path":path,"edges":edges,"events":motion_events(edge_events),
                "evidence":edge_events,"distance_m":length(path),"angle_deg":angle,"direction":direction(angle),
                "regions":regions,"repeat":self.targets[goal],"score_prior":score,"stop_evidence":proximity or {},
                "clearance":min((self.edges[i]["clearance_m"] for i in edges),default=self.safety)}

    def plan(self,point,forward,local,state):
        anchor=self.attach(point,local)
        proposed=[]
        focus,target=instruction_focus(state.instruction,state)
        phase=state.active
        nearby=self.labels(anchor)
        regions=self.nodes[anchor]["regions"] if anchor else []
        ready=max((relevance(target,item) for item in nearby+regions),default=0)
        if anchor:
            f=self.floor(point)
            costs,parents=graph_distances(self.nodes,self.edges,anchor,self.blocked)
            shortlist=[]
            for gid,row in self.nodes.items():
                if gid==anchor or gid not in costs or costs[gid]<.58 or self.targets[gid]>=3:
                    continue
                labels=self.labels(gid)+row["regions"]
                topical=max((relevance(focus,x) for x in labels),default=0)
                final=max((relevance(target,x) for x in labels),default=0)
                if gid not in self.high and not topical and not final:
                    continue
                priority=1.22*topical+.7*final+min(1.7,row["importance"])*.32-.22*costs[gid]-.65*self.targets[gid]
                shortlist.append((priority,gid,topical,final))
            shortlist.sort(reverse=True)
            nearest=sorted(shortlist,key=lambda row:costs[row[1]])[:15]
            global_targets=[row for row in shortlist if row[2] or row[3]][:self.cfg["global_targets"]]
            ranked=list(dict.fromkeys([*global_targets,*nearest,*shortlist[:8]]))
            for rank,gid,topical,final in ranked:
                eids=edge_route(self.edges,parents,gid)
                path=route_points(self.edges,eids,point)
                if len(path)<2:
                    continue
                if not self.allowed(path[:2],local):
                    continue
                line=smooth_path(f,path)
                events=route_events(self.nodes,self.edges,self.entities,eids,line)
                row=self.candidate(point,forward,gid,line,eids,events,rank,"known",self.nodes[gid]["regions"])
                if phase and phase.kind=="turn" and row["direction"]==phase.label:
                    row["score_prior"]+=.9
                proposed.append(row)
        yaw=yaw_from_forward(forward)
        preferred,_=state.preferred(forward,self.cfg["local_target_m"])
        yaws=[0,-45,45,-90,90,180]
        if preferred is not None:
            yaws=list(dict.fromkeys([round(preferred),*yaws]))
        for angle in yaws:
            for size in (self.cfg["local_target_m"],1.,.50,.25):
                p=(np.asarray(point)+heading_vector(yaw+angle)*size).tolist()
                if self.allowed([point,p],local):
                    key=f"local:{local.key(p)}"
                    if self.targets[key]>=2:
                        break
                    n=self.attach(p,local)
                    reg=self.nodes[n]["regions"] if n else []
                    rank=.18+.22*size-abs(angle)/165-.65*self.targets[key]
                    if phase and phase.kind=="turn" and direction(angle)==phase.label:
                        rank+=.75
                    proposed.append(self.candidate(point,forward,key,[point,p],[],[],rank,"frontier",reg))
                    break
        # Preserve directional alternatives and task-related global targets, avoiding many nearby cells on one ray.
        groups=Counter()
        paths=set()
        routes=[]
        for row in sorted(proposed,key=lambda r:(-r["score_prior"],r["distance_m"],r["key"])):
            sector=round(row["angle_deg"]/40)%9
            signature=(row["edges"][0] if row["edges"] else None, row["direction"],tuple(row["regions"]))
            if (signature in paths and not row["regions"]) or groups[sector]>=2 or state.hard_blocked(row,forward):
                continue
            groups[sector]+=1
            paths.add(signature)
            routes.append(row)
            if len(routes)>=self.cfg["target_count"]-1:
                break
        if state.stop_allowed() and (ready or not routes or state.hard and state.active is None):
            labels=sorted(nearby+regions,key=lambda item:-relevance(target,item))[:4]
            prior=(.9+min(ready,3)*.47 if ready else -.7)-.26*max(0,len(state.phases)-state.index)
            if state.hard and state.active is None:
                prior=20.
            routes.append(self.candidate(point,forward,"STOP",[point],[],[],prior,"stop",regions,
                                         {"matching_cues":labels,"open_stages":len(state.phases)-state.index}))
        for i,row in enumerate(routes):
            row["id"]=chr(65+i)
        return anchor,routes


def rank(worker,request,choices,cfg,state):
    priors={c["id"]:c["score_prior"] for c in choices}
    if len(choices)==1 or state.hard or worker is None:
        return priors,{"mode":"deterministic_bypass"}
    request={"ids":list(priors),"system":"Choose exactly one candidate letter for an indoor navigation goal. "
             "Use direction, ordered cues, region, and STOP evidence. Prefer task-relevant progress and "
             "verified stopping. An inferred or visible cue does not alone prove arrival.",
             "prompt":json.dumps(request,ensure_ascii=False,separators=(",",":"))+"\nBest letter:"}
    response=worker.call(request)
    logits=response["scores"]
    if set(logits)!=set(priors):
        raise ValueError("worker returned invalid options")
    ceiling=max(logits.values())
    student=cfg["student"]
    scores={key:value+student["qwen_weight"]*max(-student["logit_clip"],logits[key]-ceiling)
            for key,value in priors.items()}
    return scores,{"mode":"qwen_logits","input":request,**response}


def navigate(sim,task,data,floors,cfg,worker):
    started=perf_counter()
    planner=GlobalPlanner(data,floors,cfg)
    live=Live(sim,planner,cfg)
    state=TaskState(task.instruction,np.array([0.,0.,-1.]),True)
    limits=dict(cfg["execution"],macro_actions=cfg["execution"]["max_actions"])
    controller=LocalController(sim,live,planner,state,limits)
    retriever=DecisionEvidenceRetriever(cfg["decision"])
    valid=controller.reset(task)
    state.heading=sim.forward()
    reason="decision_budget" if valid else "invalid_observation"
    decisions=[]
    stopped=False
    for i in range(cfg["decision"]["max_decisions"] if valid else 0):
        if not controller.in_budget():
            reason="action_or_distance_budget"
            break
        pose,forward=sim.pose(),sim.forward()
        point=pose["position"]
        anchor,routes=planner.plan(point,forward,live.local,state)
        if not routes:
            reason="no_safe_candidate"
            break
        state.current_labels=planner.labels(anchor)
        payload,info=retriever.choose(routes,state,planner.locate(anchor))
        try:
            scores,scoring=rank(worker,payload,routes,cfg,state)
        except (RuntimeError,TimeoutError,OSError,ValueError) as error:
            scores={r["id"]:r["score_prior"] for r in routes}
            scoring={"mode":"rules_fallback","error":type(error).__name__}
        chosen=next(r for r in routes if r["id"]==max(scores,key=scores.get))
        planner.targets[chosen["goal"]]+=1
        state.decisions+=1
        row={"index":i,"position":point,"pose":pose,"decision_input":payload,"retrieval":info,
             "candidates":routes,"masked_ids":[],"selected_id":chosen["id"],
             "scores":scores,"scoring":scoring,"state":state.describe()}
        decisions.append(row)
        if chosen["kind"]=="stop":
            reason,stopped="stop",True
            row["result"]="stop"
            break
        status=controller.execute(chosen)
        row["result"]=status
        if status=="invalid_observation":
            reason=status
            break
        if status=="budget":
            reason="action_or_distance_budget"
            break
        if status not in {"arrived","stage_advanced"}:
            controller.blocked[status]+=1
            current=sim.pose()["position"]
            edges=chosen["edges"]
            if edges:
                nearest=min(edges,key=lambda e:min(dist(current,p) for p in planner.edges[e]["path"]))
                planner.blocked.add(nearest)
            else:
                planner.targets[chosen["goal"]]+=1
    calls=[r["scoring"] for r in decisions if r["scoring"]["mode"]=="qwen_logits"]
    values={"calls":len(calls),"input_tokens":sum(x["input_tokens"] for x in calls),
            "output_tokens":sum(x["output_tokens"] for x in calls),"compute_seconds":sum(x["seconds"] for x in calls),
            "bypasses":sum(r["scoring"]["mode"]=="deterministic_bypass" for r in decisions),
            "fallbacks":sum(r["scoring"]["mode"]=="rules_fallback" for r in decisions)}
    return {"terminal":reason,"stopped":stopped,"decisions":decisions,"steps":controller.steps,"gpt_calls":0,
            "llm":values,"task_state":state.describe(),"completed_stages":state.completed,
            "replans_after_failure":sum(controller.blocked.values()),"execution_failures":dict(controller.blocked),
            "seconds":perf_counter()-started}

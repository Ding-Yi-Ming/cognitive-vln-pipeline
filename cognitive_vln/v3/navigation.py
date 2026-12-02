"""V3 closed-loop planner, objective history, and reachable-goal scoring."""
from collections import Counter
import json
from math import dist, isfinite
import re
from time import perf_counter

import numpy as np

from ..habitat import MOVES, direction, heading_vector, signed_turn
from ..pipeline.planning import yaw_from_forward
from ..pipeline.world import clearance, length, vector
from ..v2.geometry import edge_route, graph_distances
from ..v2.manual import safe
from ..v2.navigation import Live, line_checked, smooth_path
from ..v2.semantic import route_points
from .map import horizontal, nearest, project_on_path, route_evidence
from .retrieval import decision_input, keywords


def similarity(text, label):
    query=keywords(text)
    words=keywords(label)
    special={"shower":"bathroom","restroom":"bathroom","arch":"sofa","counter":"counter","bar":"counter",
             "stool":"chair","archway":"door","doorway":"door","picture":"painting","vanity":"sink"}
    query|={special[k] for k in query if k in special}
    words|={special[k] for k in words if k in special}
    return len(query & words)


def terminal_phrase(text):
    parts=[p.strip() for p in re.split(r"[.!?;]|\bthen\b",text,flags=re.I) if p.strip()]
    if not parts:
        return text
    # A trailing "stop" carries no landmark label. Keep the preceding spatial clause.
    tail=parts[-1]
    if len(keywords(tail))<1 and len(parts)>1:
        return parts[-2] + " " + tail
    return tail


def resolution(distance_to_target, has_region_target, recover=False):
    """Choose a retrieval scale from current map evidence, without retaining a phase."""
    if recover:
        return "region_topology"
    if distance_to_target <= 2.3:
        return "fine"
    if has_region_target and distance_to_target > 4.1:
        return "region_topology"
    return "topology"


def traversed_nodes(points,nodes):
    ordered=[]
    for point in points:
        ident=nearest(nodes,point,.35)
        if ident and (not ordered or ident!=ordered[-1]):
            ordered.append(ident)
    return ordered


def record_history(data, steps, result, goal):
    points=[]
    yaw=travel=0.
    turns=[]
    for step in steps:
        p=step["position"]
        action=step.get("action")
        if points and dist(p,points[-1])>.02:
            if abs(yaw)>=30:
                turns.append({"type":"turn","label":direction(yaw),"s_m":round(travel,3),
                              "confidence":"executed_actions"})
            yaw=0.
            travel+=dist(points[-1],p)
            points.append(p)
        elif not points:
            points.append(p)
        elif action in {"turn_left","turn_right"}:
            yaw+=15. if action=="turn_left" else -15.
    if abs(yaw)>=30:
        turns.append({"type":"turn","label":direction(yaw),"s_m":round(travel,3),
                      "confidence":"executed_actions"})
    ids=traversed_nodes(points,data["geometry"]["nodes"])
    events=[e for e in route_evidence(data,points,ids) if e["type"] not in {"turn","visible_landmark"}]
    events=sorted([*events,*turns],key=lambda event:event["s_m"])
    regions=list(dict.fromkeys(r for n in ids for r in data["geometry"]["nodes"][n]["regions"]))
    return {"nodes":ids,"regions":regions,"events":events,
            "result":result,"target":goal,"moved_m":round(length(points),3)}


class Planner:
    def __init__(self,data,floors,cfg):
        self.data,self.floors,self.cfg=data,floors,cfg["evidence"]
        self.nodes,self.edges=data["geometry"]["nodes"],data["geometry"]["edges"]
        self.entities=data["semantic"]["entities"]
        self.regions=data["semantic"]["regions"]
        self.high=set(data["decision_graph"]["nodes"])
        self.safety=data["settings"]["robot_clearance_m"]
        self.live_free,self.live_occupied=set(),set()
        self.collisions=set()
        self.blocked=set()
        self.visits=Counter()
        self.goals=Counter()
        self.recent_positions=[]
        self.targets={}
        for eid,e in self.entities.items():
            for target in e["targets"]:
                self.targets.setdefault(target["node"],[]).append((eid,target["kind"]))
        self.adjoining={}
        for eid,e in self.entities.items():
            if e["threshold"]:
                self.adjoining.setdefault(e["threshold"],[]).append(eid)

    def floor(self,p):
        f=min(self.floors,key=lambda row:abs(p[1]-row.y))
        return f if abs(p[1]-f.y)<.48 else None

    def steerable(self,a,b,local):
        if local.key(b) in self.collisions:
            return False
        f=self.floor(a)
        swept=clearance(a,b,self.safety)
        beyond=[p for p in swept if horizontal(p,a)>.17]
        if f and any(f.contains(f.index(p),f.occupied) for p in beyond):
            return False
        if any(local.key(p) in self.live_occupied for p in beyond):
            return False
        # Clearance is baked into navigation cells. Depth can fill a short live-only segment.
        return bool(f and line_checked(f,a,b,skip=.16) or safe(local,self.live_free,self.live_occupied,a,b))

    def anchor_list(self,p,local):
        floor=self.floor(p)
        if not floor:
            return []
        ranked=sorted((dist(p,row["position"]),n) for n,row in self.nodes.items() if row["floor"]==floor.id)
        return [(d,n) for d,n in ranked[:9] if d<=.94 and (d<=.21 or self.steerable(p,self.nodes[n]["position"],local))][:3]

    def place(self,n):
        row=self.nodes[n]
        return {"node":n,"roles":[role for role in row["roles"] if role!="transit"],
                "regions":row["regions"],"targets":[{"entity":e,"name":self.entities[e]["name"],"kind":k}
                                                      for e,k in self.targets.get(n,[])]}

    def access(self,n):
        result=[]
        place=self.nodes[n]
        seen=set(place["regions"])
        dist_,parents=graph_distances(self.nodes,self.edges,n,self.blocked)
        for end,cost in sorted(dist_.items(),key=lambda item:item[1]):
            if not .3<=cost<=5.0:
                continue
            for r in self.nodes[end]["regions"]:
                if r in seen:
                    continue
                seen.add(r)
                route=edge_route(self.edges,parents,end)
                ev=[name for key in route for name in self.adjoining.get(self.edges[key]["to"],[])]
                result.append({"region":r,"label":self.regions[r]["label"],"m":round(cost,2),
                               "via_doors":list(dict.fromkeys(ev))})
        return result

    def goal_cues(self,n):
        cues=[]
        for eid,kind in self.targets.get(n,[]):
            obj=self.entities[eid]
            cues.append(" ".join([obj["name"]," ".join(obj["aliases"]),kind.replace("_"," ")]))
        cues.extend(self.regions[r]["label"]+" "+self.regions[r]["category"] for r in self.nodes[n]["regions"])
        return cues

    def candidate(self,p,forward,goal,path,geometry_edges,via,kind,prior):
        start=next((q for q in path[1:] if horizontal(p,q)>.24),path[-1])
        angle=signed_turn(forward,vector(p,start))
        info=self.place(goal) if goal in self.nodes else {"node":None,"roles":[],"regions":[],"targets":[]}
        return {"goal":goal,"kind":kind,"path":path,"edges":geometry_edges,"distance_m":length(path),
                "direction":direction(angle),"angle_deg":angle,"prior":prior,"destination":info,
                "evidence":route_evidence(self.data,path,via),"onward":self.access(goal) if goal in self.nodes else [],
                "visits":self.visits[goal],"regions":info["regions"]}

    def stop_evidence(self,p,anchor,text,history):
        if not anchor or not history["movements"]:
            return []
        target=terminal_phrase(text)
        near=[]
        for ident,obj in self.entities.items():
            name=" ".join([obj["name"],*obj["aliases"]])
            if not similarity(target,name):
                continue
            for mark in obj["targets"]:
                pose=self.nodes[mark["node"]]["position"]
                compatible=not obj["region"] or obj["region"] in self.nodes[anchor]["regions"] or mark["node"]==anchor
                # Reachable approach anchors are required, with the observer separate.
                if mark["kind"]!="near_landmark" and any(w in target.lower() for w in ("foot","head","inside","outside")):
                    compatible &= any(w in mark["kind"] for w in ("foot","head","inside","outside"))
                if compatible and dist(p,pose)<=self.cfg["stop_anchor_m"]:
                    near.append({"entity":ident,"name":obj["name"],"near":mark["kind"],"node":mark["node"],
                                 "distance_m":round(dist(p,pose),2)})
        if near:
            return sorted(near,key=lambda r:r["distance_m"])[:4]
        # Region-only completions are permitted when the final clause names the room rather than an object.
        regions=self.nodes[anchor]["regions"]
        if any(k in target.lower().split() for k in ("enter","into","inside","in")) and not any(
                similarity(target,e["name"]) for e in self.entities.values() if e["category"]!="door"):
            for r in regions:
                if similarity(target,self.regions[r]["category"]):
                    return [{"current_region":r,"name":self.regions[r]["label"]}]
        return []

    def options(self,p,forward,local,instruction,history,rejections):
        anchors=self.anchor_list(p,local)
        current=anchors[0][1] if anchors else None
        goals={}
        for initial,anchor in anchors:
            costs,parents=graph_distances(self.nodes,self.edges,anchor,self.blocked)
            for n,cost in costs.items():
                actual=initial+cost
                if not .60<=actual<=self.cfg["max_route_m"]:
                    continue
                if actual < goals.get(n,(float("inf"),None,None))[0]:
                    goals[n]=(actual,anchor,parents)
        end_phrase=terminal_phrase(instruction)
        objective_regions=set()
        objective_nodes=set()
        for rid, region in self.regions.items():
            if similarity(end_phrase,region["category"]):
                objective_regions.add(rid)
        named_targets=[]
        for eid,obj in self.entities.items():
            match=similarity(end_phrase," ".join([obj["name"],*obj["aliases"]]))
            if match and obj["targets"]:
                named_targets.append((match,eid,obj))
        if named_targets:
            strength=max(row[0] for row in named_targets)
            for match,eid,obj in named_targets:
                if match==strength:
                    objective_nodes.update(t["node"] for t in obj["targets"])
                    if obj["region"]:
                        objective_regions.add(obj["region"])
        if not objective_nodes:
            objective_nodes.update(n for rid in objective_regions for n in self.regions[rid]["anchors"])
        aligned=[goals[n][0] for n in objective_nodes if n in goals]
        aligned.extend(dist(p,self.nodes[n]["position"]) for n in objective_nodes if
                       n==current or n not in goals and dist(p,self.nodes[n]["position"])<.60)
        last=history["movements"][-2:]
        recover=bool(rejections) or bool(len(last)==2 and all(x["result"]!="arrived" for x in last))
        level=resolution(min(aligned,default=float("inf")),bool(objective_regions),recover)
        ranked=[]
        for n,(distance,anchor,parents) in goals.items():
            cues=self.goal_cues(n)
            relevance=max((similarity(instruction,l) for l in cues),default=0)
            target=max((similarity(end_phrase,l) for l in cues),default=0)
            if n not in self.high and n not in self.targets and not relevance and level!="fine":
                continue
            importance=min(2.2,self.nodes[n]["importance"])
            prior=.32*min(relevance,3)+.30*min(target,3)+.10*importance-.095*distance-.33*self.goals[n]
            prior-=.13*min(self.visits[n],3)
            if level=="fine" and n in objective_nodes:
                prior+=.42
            if level=="region_topology" and objective_regions.intersection(self.nodes[n]["regions"]):
                prior+=.26
            if n in rejections:
                prior-=1.5
            ranked.append((prior,n,relevance+target,distance))
        ranked.sort(reverse=True)
        proposals=[]
        entrances=[]
        if level=="region_topology":
            by_region={}
            for row in sorted(ranked,key=lambda item:item[3]):
                for rid in self.nodes[row[1]]["regions"]:
                    if (not current or rid not in self.nodes[current]["regions"]) and rid not in by_region:
                        by_region[rid]=row
            entrances=[by_region[r] for r in sorted(by_region,key=lambda rid:(rid not in objective_regions,by_region[rid][3]))]
        shortlist=list(dict.fromkeys([*entrances,*ranked[:9],*sorted(ranked,key=lambda row:row[3])[:9]]))
        for prior,n,_,_ in shortlist:
            _,anchor,parents=goals[n]
            route=edge_route(self.edges,parents,n)
            path=route_points(self.edges,route,p)
            if not route or len(path)<2 or not self.steerable(p,path[1],local):
                continue
            path=smooth_path(self.floor(p),path)
            if horizontal(p,path[-1])<.34 or length(path)<.38:
                continue
            row=self.candidate(p,forward,n,path,route,[anchor,*[self.edges[e]["to"] for e in route]],"known",prior)
            if level=="region_topology" and any(n==entry[1] for entry in entrances):
                row["region_goal"]=row["regions"]
                row["prior"]+=.22
            proposals.append(row)
        yaw=yaw_from_forward(forward)
        short=[]
        for angle in (0,-30,30,-60,60,-90,90,180):
            for distance in (self.cfg["low_step_m"],.50,.25):
                end=(np.asarray(p)+heading_vector(yaw+angle)*distance).tolist()
                if self.steerable(p,end,local):
                    key="local:"+",".join(map(str,local.key(end)))
                    if self.goals[key]<2 and key not in rejections:
                        nd=nearest(self.nodes,end,.29)
                        repeat=sum(horizontal(old,end)<.24 for old in self.recent_positions[-6:])
                        item=self.candidate(p,forward,key,[p,end],[],[x for x in (current,nd) if x],
                                            "local",.14-.0015*abs(angle)-.28*self.goals[key]-.24*repeat)
                        if nd:
                            item["destination"]=self.place(nd)
                            item["regions"]=item["destination"]["regions"]
                        short.append(item)
                    break
        # A short feasible action in each nearby heading is represented before long goals consume the budget.
        kept=[]
        for sector in ("straight","left","right"):
            item=next((r for r in short if r["direction"]==sector),None)
            if item:
                kept.append(item)
        if level=="region_topology":
            gateway=next((r for r in sorted(proposals,key=lambda v:-v["prior"]) if r.get("region_goal")),None)
            topology=next((r for r in sorted(proposals,key=lambda v:-v["prior"])
                           if r["goal"] in self.high and r is not gateway),None)
            for item in (gateway,topology):
                if item and len(kept)<self.cfg["max_moves"] and not any(
                        horizontal(r["path"][-1],item["path"][-1])<.25 for r in kept):
                    kept.append(item)
        shortest_branch={}
        for r in kept:
            shortest_branch[r["direction"]]=1
        for row in sorted(proposals+short,key=lambda r:(-r["prior"],r["distance_m"],r["goal"])):
            if row in kept or len(kept)>=self.cfg["max_moves"]:
                continue
            if shortest_branch.get(row["direction"],0)>=3:
                continue
            if any(horizontal(r["path"][-1],row["path"][-1])<.31 for r in kept):
                continue
            kept.append(row)
            shortest_branch[row["direction"]]=shortest_branch.get(row["direction"],0)+1
        if kept:
            stop=self.stop_evidence(p,current,instruction,history)
            if stop:
                proximity=min((r.get("distance_m",.70) for r in stop),default=.70)
                stop_prior=.57+1.1*max(0.,.74-proximity)
                kept.append({"goal":"STOP","kind":"stop","direction":None,"distance_m":0.,"path":[p],
                             "edges":[],"evidence":[],"onward":[],"prior":stop_prior,"regions":[],
                             "destination":{},"stop_evidence":stop})
            if history["replans"]<self.cfg["replan_limit"] and len(kept)>1:
                kept.append({"goal":"REPLAN","kind":"replan","direction":None,"distance_m":0.,"path":[p],
                             "edges":[],"evidence":[],"onward":[],"prior":-.88,"regions":[],"destination":{}})
        for i,row in enumerate(kept):
            row["id"]=chr(65+i)
        return current,kept,level

    def block(self,selected,point):
        edges=selected["edges"]
        if edges:
            key=min(edges,key=lambda e:horizontal(point,self.nodes[self.edges[e]["from"]]["position"]))
            self.blocked.add(key)


class Motor:
    def __init__(self,sim,planner,live,cfg):
        self.sim,self.planner,self.live=sim,planner,live
        self.config=cfg["execution"]
        self.arrival=cfg["evidence"]["arrival_m"]
        self.steps=[]
        self.distance=0.

    def reset(self,task):
        raw=self.sim.reset(task.start,task.rotation)
        self.steps=[self.sim.pose()]
        return self.live.capture(raw)

    def available(self):
        return len(self.steps)-1<self.config["max_actions"] and self.distance<self.config["max_travel_m"]

    def action(self,key):
        if not self.available():
            return "budget"
        previous=self.steps[-1]["position"]
        obs=self.sim.step(key)
        row=self.sim.steps[-1]
        move=dist(previous,row["position"])
        self.steps.append(row)
        self.distance+=move
        if key=="move_forward":
            if not self.live.capture(obs,key,row["collided"]):
                return "invalid_observation"
            if row["collided"] or move<.06:
                point=(np.asarray(previous)+self.sim.forward()*MOVES["move_forward"]).tolist()
                self.planner.collisions.add(self.live.local.key(point))
                return "collision"
        return None

    def execute(self,route):
        path=route["path"]
        best=0.
        initial=horizontal(self.sim.pose()["position"],path[-1])
        tolerance=min(self.arrival,max(.10,initial*.40))
        while self.available():
            p=self.sim.pose()["position"]
            remaining=horizontal(p,path[-1])
            if remaining<=tolerance and dist(p,path[-1])<=tolerance+.12:
                return "arrived"
            projection=project_on_path(path,p)
            if projection is None or projection[0]>.65:
                return "left_route"
            best=max(best,projection[1])
            forward=self.sim.forward()
            yaw=yaw_from_forward(forward)
            options=[]
            for i in range(-11,13):
                point=(np.asarray(p)+heading_vector(yaw+i*15)*MOVES["move_forward"]).tolist()
                where=project_on_path(path,point)
                end=horizontal(point,path[-1])
                advance=where[1]-best
                if where[0]<=max(.29,projection[0]+.04) and (advance>.045 or end<remaining-.085):
                    priority=1.75*advance-1.5*where[0]+.65*(remaining-end)-.026*abs(i)
                    options.append((priority,i,point))
            valid=next(((i,q) for _,i,q in sorted(options,key=lambda x:-x[0])
                        if self.planner.steerable(p,q,self.live.local)),None)
            if not valid:
                return "local_unverified"
            steps,_=valid
            for _ in range(abs(steps)):
                status=self.action("turn_left" if steps>0 else "turn_right")
                if status:
                    return status
            status=self.action("move_forward")
            if status:
                return status
        return "budget"


def rank(worker,payload,options,cfg):
    priors={row["id"]:row["prior"] for row in options}
    request={"ids":list(priors),"system":"Select one letter to advance the indoor instruction. Read current context, "
             "executed history and local topology. STOP requires evidence of being at the target. "
             "REPLAN means the provided routes do not fit; it never completes the episode.",
             "prompt":json.dumps(payload,ensure_ascii=False,separators=(",",":"))+"\nBest letter:"}
    if len(options)==1:
        return priors,{"mode":"deterministic_bypass","input":None}
    out=worker.call(request)
    logits=out["scores"]
    if set(logits)!=set(priors) or not all(isfinite(x) for x in logits.values()):
        raise ValueError("invalid Qwen response")
    top=max(logits.values())
    weights=cfg["student"]
    combined={k:priors[k]+weights["qwen_weight"]*max(-weights["logit_clip"],logit-top) for k,logit in logits.items()}
    return combined,{"mode":"qwen_logits","input":request,**out}


def navigate(sim,task,data,floors,cfg,worker,mode):
    started=perf_counter()
    planner=Planner(data,floors,cfg)
    live=Live(sim,planner,cfg)
    motor=Motor(sim,planner,live,cfg)
    ready=motor.reset(task)
    history={"movements":[],"replans":0}
    rejected=set()
    logs=[]
    stopped=False
    terminal="decision_budget" if ready else "invalid_observation"
    for index in range(cfg["decision"]["max_decisions"] if ready else 0):
        if not motor.available():
            terminal="action_or_distance_budget"
            break
        pose=sim.pose()
        anchor,options,level=planner.options(pose["position"],sim.forward(),live.local,task.instruction,history,rejected)
        if not options:
            terminal="no_safe_candidate"
            break
        payload=decision_input(planner,anchor,pose["position"],sim.forward(),options,history,task.instruction,mode,level)
        try:
            scores,scoring=rank(worker,payload,options,cfg)
        except (RuntimeError,TimeoutError,OSError,ValueError) as error:
            terminal="model_error"
            logs.append({"index":index,"position":pose["position"],"decision_input":payload,"candidates":options,
                         "masked_ids":[],"selected_id":None,"result":terminal,"scoring":{"mode":"error","error":type(error).__name__}})
            break
        chosen=next(r for r in options if r["id"]==max(scores,key=scores.get))
        log={"index":index,"position":pose["position"],"decision_input":payload,"candidates":options,"resolution":level,
             "masked_ids":[],"selected_id":chosen["id"],"scoring":scoring,"scores":scores,
             "action_index_start":len(motor.steps)-1}
        logs.append(log)
        if chosen["kind"]=="stop":
            terminal,stopped="stop",True
            log["result"]="stop"
            log["action_index_end"]=len(motor.steps)-1
            break
        if chosen["kind"]=="replan":
            recent=sorted((o for o in options if o["kind"]=="known"),key=lambda o:-o["prior"])
            rejected.update(r["goal"] for r in recent[:2])
            history["replans"]+=1
            history["movements"].append({"result":"requested_replan","nodes":[],"regions":[],"events":[],
                                         "target":"REPLAN","moved_m":0.})
            log["result"]="replan"
            log["action_index_end"]=len(motor.steps)-1
            continue
        planner.goals[chosen["goal"]]+=1
        result=motor.execute(chosen)
        log["result"]=result
        log["action_index_end"]=len(motor.steps)-1
        receipt=record_history(data,motor.steps[log["action_index_start"]:],result,chosen["goal"])
        history["movements"].append(receipt)
        planner.visits.update(dict.fromkeys(receipt["nodes"]).keys())
        planner.recent_positions.append(sim.pose()["position"])
        log["executed"]=receipt
        if result=="budget":
            terminal="action_or_distance_budget"
            break
        if result=="invalid_observation":
            terminal=result
            break
        if result!="arrived":
            planner.block(chosen,sim.pose()["position"])
        elif receipt["moved_m"]>.24:
            rejected.clear()
    calls=[r["scoring"] for r in logs if r["scoring"]["mode"]=="qwen_logits"]
    values={"calls":len(calls),"input_tokens":sum(x["input_tokens"] for x in calls),
            "output_tokens":sum(x["output_tokens"] for x in calls),"compute_seconds":sum(x["seconds"] for x in calls),
            "bypasses":sum(r["scoring"]["mode"]=="deterministic_bypass" for r in logs)}
    fails=Counter(r["result"] for r in logs if r["result"] not in {"arrived","stop","replan","budget"})
    return {"terminal":terminal,"stopped":stopped,"decisions":logs,"steps":motor.steps,"history":history,"gpt_calls":0,
            "llm":values,"execution_failures":dict(fails),"replans_after_failure":sum(fails.values()),
            "seconds":perf_counter()-started}

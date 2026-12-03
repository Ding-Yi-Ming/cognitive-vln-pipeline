"""Sensor-only connected mapping and task-boundary frontier assessment.

No map reference, simulator pathfinder, goal, or unobserved region is an input.
Observed convergence is not a claim of complete real-world coverage.
"""
from collections import deque
import numpy as np
from scipy.ndimage import binary_dilation, label

from ..io import digest
from .geometry import Floor, component_sets, graph_distances

CARDINAL=((-1,0),(1,0),(0,-1),(0,1))


def connected_floor(source,start,*,radius,frontier_min_width_m=.2,frontier_approach_m=.5):
    """Keep the start-connected sensor-supported graph, never bridge gaps.

    Successful actual motion protects traversed cells against clearance erosion.
    Unconnected observations are retained as evidence, not activated as nodes.
    """
    walk=getattr(source,"walk",np.zeros_like(source.nav)) & ~source.occupied
    base=source.nav & source.free & ~source.occupied
    candidates=base|walk
    clear=source.clearance.copy(); clear[walk]=np.maximum(clear[walk],radius)
    offsets=np.zeros((*source.nav.shape,2),dtype=float)
    heights=np.full(source.nav.shape,source.y,dtype=float)
    for key,p in getattr(source,"walk_points",{}).items():
        if not base[key] and walk[key]:
            offsets[key]=np.asarray(p)[[0,2]]-(np.asarray(key)+source.origin+.5)*source.cell
            heights[key]=p[1]
    links=set()
    traversed=getattr(source,"walk_links",set())
    f=Floor(source.id,source.y,source.cell,source.origin,source.free,source.occupied,clear,candidates,
            links=links,heights=heights,offsets=offsets)
    for x,z in np.argwhere(candidates):
        a=(int(x),int(z))
        for dx,dz in ((1,0),(0,1),(1,1),(1,-1)):
            b=(a[0]+dx,a[1]+dz)
            if not f.contains(b): continue
            edge=tuple(sorted((a,b)))
            if edge in traversed:
                links.add(edge);continue
            # A separately observed free island is NOT connected merely by proximity.
            if base[a] and base[b] and (not dx or not dz or base[a[0]+dx,a[1]] and base[a[0],a[1]+dz]):
                links.add(edge);continue
            # A genuine visited center can attach to adjacent clearance-proven free space,
            # only via an observed unobstructed center segment; not across an unknown corner.
            if (walk[a] and base[b] or walk[b] and base[a]) and (not dx or not dz or
                    source.free[a[0]+dx,a[1]] and source.free[a[0],a[1]+dz]):
                samples=[f.index(p) for p in np.linspace(f.xyz(a),f.xyz(b),5)]
                if all(f.contains(q) and source.free[q] and not source.occupied[q] for q in samples):
                    links.add(edge)
    parts=component_sets(f)
    root=f.index(start)
    active=next((part for part in parts if any(tuple(p)==root for p in part)),None)
    nav=np.zeros_like(candidates)
    if active is not None: nav[tuple(active.T)]=True
    f.nav=nav
    f.links={e for e in links if nav[e[0]] and nav[e[1]]}
    # Unknown is never relabelled as occupied or navigable. Only interfaces approached
    # via observed free evidence within the configured distance are actionable frontiers.
    unknown=~(source.free|source.occupied)
    # Outside the currently acquired raster is also unknown, not a wall.
    border=binary_dilation(unknown) & source.free
    border[0,:]|=source.free[0,:];border[-1,:]|=source.free[-1,:]
    border[:,0]|=source.free[:,0];border[:,-1]|=source.free[:,-1]
    depth={tuple(p):0 for p in np.argwhere(nav)}
    approach={p:p for p in depth}; queue=deque(depth)
    max_steps=max(1,int(np.ceil(frontier_approach_m/source.cell)))
    while queue:
        p=queue.popleft()
        if depth[p]>=max_steps: continue
        for dx,dz in CARDINAL:
            q=(p[0]+dx,p[1]+dz)
            if q not in depth and f.contains(q,source.free):
                depth[q]=depth[p]+1;approach[q]=approach[p];queue.append(q)
    eligible=np.zeros_like(border)
    for p in depth:
        if border[p]: eligible[p]=True
    groups,count=label(eligible,structure=np.ones((3,3),dtype=int))
    frontier=[];minor=0
    min_cells=max(1,int(np.ceil(frontier_min_width_m/source.cell-1e-8)))
    for ident in range(1,count+1):
        cells=np.argwhere(groups==ident)
        if len(cells)<min_cells:
            minor+=len(cells);continue
        center=cells.mean(axis=0)
        p=tuple(min(cells,key=lambda q:(float(np.linalg.norm(q-center)),tuple(q))))
        q=approach[p]
        frontier.append({"frontier_position":f.xyz(p),"approach_position":f.xyz(q),
                         "boundary_cells":len(cells),"approach_distance_m":depth[p]*source.cell})
    # Keep per-state evidence separate so a newly measured occupied cell or changed classification
    # cannot be hidden by a net-area delta. Coordinates are globally aligned within this floor.
    observed={(int(x+source.origin[0]),int(z+source.origin[1]),kind)
              for mask,kind in ((source.free,"free"),(source.occupied,"occupied")) for x,z in np.argwhere(mask)}
    audit={"geometry_mode":"sensor_connected","true_coverage":None,
           "reference_used":False,"known_free_cells":int(source.free.sum()),"known_occupied_cells":int(source.occupied.sum()),
           "observed_free_beyond_path_cells":int((source.free&~walk).sum()),
           "active_cells":int(nav.sum()),"components":int(bool(nav.any())),
           "unattached_candidate_cells":int((candidates&~nav).sum()),
           "unattached_observed_components":len(parts)-int(active is not None),
           "unattached_visited_cells":int((walk&~nav).sum()),
           "visited_cells_recovered_from_clearance":int((walk&~base&nav).sum()),
           "actionable_frontier_groups":len(frontier),"actionable_frontiers":frontier,
           "minor_frontier_cells":minor,"other_unconfirmed_boundary_cells":int((border&~eligible).sum()),
           "observed_evidence_digest":digest(sorted(observed)),"cell_m":source.cell}
    return f,audit,observed


def validate_task_traces(traces,mapping_task_budget=None):
    """Preserve task endpoints; local extensions are optional, the last global pass is distinct."""
    ids=set()
    for task_index,t in enumerate(traces,1):
        final=len(t["steps"])-1;boundary=t.get("task_end_step")
        if t["episode_id"] in ids or type(boundary)!=int or not 0<=boundary<=final:
            raise ValueError("invalid task boundary or repeated mapping task")
        ids.add(t["episode_id"])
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
        for rows,endpoint in ((task,boundary),(post,final)):
            for i,d in enumerate(rows):
                if d["choice"].get("stop") or d["choice"].get("end"):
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
            if meta.get("scope") not in {"local_region","global_completion"}:
                raise ValueError("missing explicit local/global scope")
        if global_pass:
            request=t["terminal"]!="teacher_error"
            if meta.get("termination")=="global_complete" and (not post or
                    not post[-1]["choice"].get("end") or post[-1]["choice"].get("blocked")):
                raise ValueError("global completion requires an explicit final unblocked review decision")
            if meta.get("termination")=="global_blocked" and (not post or
                    not post[-1]["choice"].get("end") or not post[-1]["choice"].get("blocked")):
                raise ValueError("blocked global pass requires an explicit blocked decision")
        else:
            request=bool(stopped and task[-1]["choice"].get("explore_after_stop"))
        if meta.get("requested")!=request or meta.get("actions")!=final-boundary:
            raise ValueError("post-task metadata disagrees with the scheduled scope and task boundary")
        if (post or final>boundary) and not request:
            raise ValueError("unrequested local exploration or invalid global pass")
        if not global_pass and mapping_task_budget is not None:
            for d in post:
                c=d["choice"]
                if c.get("steps",0)>0 and c.get("local_intent") not in {
                        "fill_nearby_gap","inspect_ambiguous_boundary","return_to_local_gap"}:
                    raise ValueError("local mapping motion lacks a local gap intent")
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


def geometry_completion_reasons(audit):
    """Sensor-only global blockers; never interpret an unknown area as a wall."""
    reasons=[]
    if audit["components"]!=1: reasons.append("missing start-connected component")
    if not audit["observed_free_beyond_path_cells"]:
        reasons.append("no observed free space beyond the walked trajectory")
    if audit["unattached_visited_cells"]: reasons.append("visited locations still not connected")
    if audit["actionable_frontier_groups"]: reasons.append("unresolved actionable frontiers")
    return reasons


def completion_status(audit,history,traces,mapping_task_budget=None):
    """A staged capture cannot freeze before the scheduled final global completion pass."""
    validate_task_traces(traces,mapping_task_budget)
    ids=[t["episode_id"] for t in traces]
    current=bool(history and history[-1]["observed_evidence_digest"]==audit["observed_evidence_digest"]
                 and history[-1].get("task_ids")==ids)
    reasons=geometry_completion_reasons(audit)
    if not any(t["terminal"]=="teacher_stop" for t in traces):
        reasons.append("no task ended with teacher STOP")
    global_complete=bool(traces and traces[-1].get("post_task",{}).get("scope")=="global_completion"
                         and traces[-1]["post_task"].get("termination")=="global_complete")
    if mapping_task_budget is not None:
        if len(traces)!=mapping_task_budget:
            reasons.append("fixed random mapping tasks not yet finished")
        if not global_complete:
            reasons.append("final global completion pass not accepted")
    if not current: reasons.append("missing current task-boundary evidence check")
    return {"ready":not reasons,"stop_reasons":reasons,"tasks_executed":len(traces),
            "tasks_teacher_stopped":sum(t["terminal"]=="teacher_stop" for t in traces),
            "local_exploration_actions":sum(t.get("post_task",{}).get("actions",0) for t in traces
                                            if t.get("post_task",{}).get("scope")!="global_completion"),
            "global_exploration_actions":sum(t.get("post_task",{}).get("actions",0) for t in traces
                                             if t.get("post_task",{}).get("scope")=="global_completion"),
            "global_pass_accepted":global_complete,
            "completion_claim":"local_then_global_sensor_evidence_only"}


def assess(floors,start,mapping):
    if len(floors)!=1: raise ValueError("sensor-connected protocol currently supports one observed floor")
    return connected_floor(floors[0],start,radius=mapping["robot_clearance_m"],
                           frontier_min_width_m=mapping.get("frontier",{}).get("frontier_min_width_m",.2),
                           frontier_approach_m=mapping.get("frontier",{}).get("frontier_approach_m",.5))


class TaskMapMonitor:
    def __init__(self,mapping,history=None,seen=None):
        self.mapping=mapping;self.history=list(history or []);self.seen={tuple(x) for x in (seen or [])}

    def observe(self,floors,start,traces):
        _,audit,observed=assess(floors,start,self.mapping)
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
    if high is not None:
        hs = set(high["nodes"])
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

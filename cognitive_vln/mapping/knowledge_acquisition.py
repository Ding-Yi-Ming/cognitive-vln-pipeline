"""Plan knowledge-gap inspection on an existing verified navigation graph.

Plans are diagnostic candidates, not commands or verified new observations.
A live executor must independently revalidate path, footprint and budget.
"""
from heapq import heappush, heappop
from math import isfinite

def live_viewpoint_candidates(targets,max_distance_m,*,admitted_goals=None):
    """Filter native route catalogue only; execution still applies the live guard.

    IDs and measured distances are supplied by navigation_targets, never GPT.
    """
    if not isfinite(max_distance_m) or max_distance_m<0:raise ValueError("invalid observation detour")
    return [{"id":t["id"],"known_path_distance_m":t["known_path_distance_m"],
             "status":"requires_live_guard","can_traverse":True,"can_stop":True,
             "footprint_safety":"revalidate_at_execution","detour_estimate_m":t["known_path_distance_m"],
             **({k:t[k] for k in ("frontier_id","goal_id","goal_revision") if k in t}),
             "observation_purpose":"MAP_UNKNOWN_SPACE" if t.get("frontier_id") else "RESOLVE_SEMANTIC_GAP"}
            for t in targets if type(t.get("known_path_distance_m")) in (float,int)
            and isfinite(t["known_path_distance_m"]) and 0<=t["known_path_distance_m"]<=max_distance_m
            and t.get("can_stop",True) and t.get("can_traverse",True)
            and (admitted_goals is None or not t.get("frontier_id") or
                 t.get("frontier_id") in admitted_goals)]

def inspection_plans(graph,gaps,start_node,*,max_distance_m=20.0):
    nodes=graph["nodes"]; edges=graph["edges"]
    if start_node not in nodes or not isfinite(max_distance_m) or max_distance_m<0:
        raise ValueError("invalid inspection start or distance budget")
    def traversable(n):
        return n in nodes and nodes[n].get("navigation_attributes",{}).get("can_traverse",True)
    if not traversable(start_node):return {}
    adj={}
    for eid,e in edges.items():
        a,b=e.get("from"),e.get("to")
        distance=e.get("length_m")
        if not traversable(a) or not traversable(b) or e.get("status")!="geometry_verified":continue
        if type(distance) not in (float,int) or not isfinite(distance) or distance<0:continue
        adj.setdefault(a,[]).append((b,float(distance),eid))
    costs={start_node:0.}; parents={}; queue=[(0.,start_node)]
    while queue:
        cost,node=heappop(queue)
        if cost!=costs[node]:continue
        for other,length,eid in sorted(adj.get(node,[])):
            total=cost+length
            if total<=max_distance_m and total<costs.get(other,float("inf")):
                costs[other]=total;parents[other]=(node,eid);heappush(queue,(total,other))
    out={}
    for gid,gap in sorted(gaps.items()):
        if gap.get("status")!="pending":continue
        candidates=[]
        for node in sorted(set(gap.get("candidate_nodes",[]))):
            if node not in costs or not nodes[node].get("navigation_attributes",{}).get("can_stop",True):continue
            here=node; route=[]
            while here!=start_node:
                here,eid=parents[here];route.append(eid)
            candidates.append({"gap_id":gid,"target_node":node,"distance_m":costs[node],
                "geometry_edges":list(reversed(route)),"status":"requires_live_validation"})
        out[gid]={"candidates":sorted(candidates,key=lambda x:(x["distance_m"],x["target_node"])),
                  "status":"candidate_paths" if candidates else "blocked_no_verified_route"}
    return out

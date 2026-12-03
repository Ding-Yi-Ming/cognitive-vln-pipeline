"""Sensor-only connected mapping and observable frontier convergence.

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
           "active_cells":int(nav.sum()),"components":int(bool(nav.any())),
           "unattached_candidate_cells":int((candidates&~nav).sum()),
           "unattached_observed_components":len(parts)-int(active is not None),
           "unattached_visited_cells":int((walk&~nav).sum()),
           "visited_cells_recovered_from_clearance":int((walk&~base&nav).sum()),
           "actionable_frontier_groups":len(frontier),"actionable_frontiers":frontier,
           "minor_frontier_cells":minor,"other_unconfirmed_boundary_cells":int((border&~eligible).sum()),
           "observed_evidence_digest":digest(sorted(observed)),"cell_m":source.cell}
    return f,audit,observed


def exploration_count(traces):
    return sum(d.get("phase")=="EXPLORE" and "motion" in d and
               (d["motion"].get("moves",0)>0 or d["choice"].get("steps")==0 and not d["motion"].get("failure"))
               for t in traces for d in t["decisions"])


def completion_status(audit,history,mapping,decisions):
    """Heuristic convergence, never 100% physical coverage."""
    settings=mapping.get("exploration_stop",{})
    checks=settings.get("stable_checks",3); interval=settings.get("check_every_decisions",5)
    latest=history[-checks:]
    stable=(len(latest)==checks and latest[-1]["exploration_decisions"]-latest[0]["exploration_decisions"]>=(checks-1)*interval
            and all(r["new_observed_cells"]<=settings.get("max_new_cells_per_check",10)
                    and r["actionable_frontier_groups"]==0 for r in latest))
    current=bool(history and history[-1]["observed_evidence_digest"]==audit["observed_evidence_digest"]
                 and history[-1]["exploration_decisions"]==decisions)
    reasons=[]
    if audit["components"]!=1: reasons.append("missing start-connected component")
    if audit["unattached_visited_cells"]: reasons.append("visited locations still not connected")
    if audit["actionable_frontier_groups"]: reasons.append("unresolved actionable frontiers")
    if decisions<settings.get("min_exploration_decisions",15): reasons.append("insufficient exploration observations")
    if not stable or not current: reasons.append("observed evidence has not demonstrated convergence")
    return {"ready":not reasons,"stop_reasons":reasons,"exploration_decisions":decisions,
            "evidence_converged":bool(stable and current),"completion_claim":"observable_frontier_convergence_only"}


def assess(floors,start,mapping):
    if len(floors)!=1: raise ValueError("sensor-connected protocol currently supports one observed floor")
    return connected_floor(floors[0],start,radius=mapping["robot_clearance_m"],
                           frontier_min_width_m=mapping.get("exploration_stop",{}).get("frontier_min_width_m",.2),
                           frontier_approach_m=mapping.get("exploration_stop",{}).get("frontier_approach_m",.5))


class ExplorationMonitor:
    def __init__(self,mapping,history=None,seen=None):
        self.mapping=mapping;self.history=list(history or []);self.seen={tuple(x) for x in (seen or [])}

    def observe(self,floors,start,decisions):
        _,audit,observed=assess(floors,start,self.mapping)
        new=len(observed-self.seen);self.seen.update(observed)
        if self.history and self.history[-1]["exploration_decisions"]==decisions:
            new+=self.history.pop()["new_observed_cells"]
        entry={**audit,"exploration_decisions":decisions,"new_observed_cells":new}
        self.history.append(entry)
        entry.update(completion_status(audit,self.history,self.mapping,decisions))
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

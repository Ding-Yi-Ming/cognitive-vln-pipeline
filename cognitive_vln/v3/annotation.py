"""Deterministic spatial annotation and evidence-grounded approach positions.

Room partitions are geometric proposals (not claims of room identity). A semantic
review may name them, but never modify the observed occupancy or navigation graph.
"""
from collections import defaultdict
from heapq import heappop, heappush
from math import dist, atan2, degrees
import numpy as np

from ..v2.geometry import component_sets


def partition_regions(floors, nodes):
    """Seed clearance basins, then expand along verified cell links only."""
    regions={}; owner_by_floor={}
    for f in floors:
        owners={}; costs={}; queue=[]
        for part in component_sets(f):
            cells={tuple(map(int,p)) for p in part}
            # A wide core on either side of a bottleneck creates separate basins.
            # Search several clearances; prefer stable, nontrivial cores.
            choices=[]
            for threshold in (.30,.40,.50,.60):
                pending={p for p in cells if f.clearance[p]>=threshold}; cores=[]
                while pending:
                    p=min(pending);pending.remove(p);core={p};stack=[p]
                    while stack:
                        for q,_ in f.neighbors(stack.pop()):
                            if q in pending:
                                pending.remove(q);core.add(q);stack.append(q)
                    if len(core)*f.cell**2>=.36-1e-9: cores.append(core)
                if cores: choices.append((threshold,cores))
            if choices:
                counts=defaultdict(int)
                for _,cores in choices: counts[len(cores)]+=1
                _,cores=max(choices,key=lambda item:(counts[len(item[1])],len(item[1]),-item[0]))
            else:
                cores=[{max(cells,key=lambda p:(f.clearance[p],p))}]
            for core in sorted(cores,key=lambda x:min(x)):
                rid=f"region_{len(regions):04d}"
                regions[rid]={"label":"mapped area","category":"area","features":[],
                    "anchors":[],"nodes":[],"entities":[],"portals":[],"evidence_refs":[],
                    "floor":f.id,"status":"geometry_only","source":"clearance_watershed_partition"}
                for p in core:
                    priority=(-float(f.clearance[p]),0.,rid)
                    owners[p]=rid;costs[p]=priority;heappush(queue,(*priority,p))
        # Marker-controlled flooding on the negative clearance surface. Prefer
        # paths with the highest minimum clearance, then geodesic distance.
        while queue:
            bottleneck,cost,rid,p=heappop(queue)
            if (bottleneck,cost,rid)!=costs[p]: continue
            for q,w in f.neighbors(p):
                new=(max(bottleneck,-float(f.clearance[q])),cost+w,rid)
                if new<costs.get(q,(float("inf"),float("inf"),"")):
                    costs[q]=new;owners[q]=rid;heappush(queue,(*new,q))
        owner_by_floor[f.id]=owners
        for rid in [r for r in regions if regions[r]["floor"]==f.id]:
            pts=[p for p,r in owners.items() if r==rid]
            regions[rid]["area_m2"]=round(len(pts)*f.cell**2,3)
            regions[rid]["label"]=f'mapped area ({regions[rid]["area_m2"]:g} m²)'
            regions[rid]["cells"]=[list(p) for p in sorted(pts)]
            regions[rid]["observed_bounds_xz"]=[f.xyz((min(p[0] for p in pts),min(p[1] for p in pts)))[::2],
                f.xyz((max(p[0] for p in pts),max(p[1] for p in pts)))[::2]]
    for ident,n in nodes.items():
        owner=owner_by_floor[n["floor"]].get(tuple(n["cell"]))
        if owner is None: raise ValueError("geometry node outside verified region partition")
        n["regions"]=[owner];regions[owner]["nodes"].append(ident)
    # Small basins without graph nodes cannot be navigation destinations; retain
    # their cells in the partition and expose them as unrepresented evidence.
    for r in regions.values():
        r["anchors"]=sorted(r["nodes"],key=lambda n:(-nodes[n]["clearance_m"],n))[:1]
    return regions


def approach_clear(floor, position, point, limit=1.10):
    """Navigable landing and observed, unobstructed support toward the object."""
    gap=dist((point[0],point[2]),(position[0],position[2]))
    if gap>limit or abs(position[1]-point[1])>2. or not floor.contains(floor.index(point)):
        return False
    stop=max(0.,1.-floor.cell/max(gap,.001))
    pts=np.linspace(point,position,max(2,int(gap/(floor.cell*.5))+1))
    checked=[q for q in pts if dist((point[0],point[2]),(q[0],q[2]))<=gap*stop]
    return all(floor.contains(floor.index(q),floor.free) and
               not floor.contains(floor.index(q),floor.occupied) for q in checked)


def approach_nodes(nodes, floors, position, view_anchors, limit=1.10):
    """Select existing, connected landing points, never the occupied object pixel.

    A ray may end on occupied object surfaces, but must not pass through an
    earlier wall. The approach must share a verified connected floor with an
    actual view; geometry is not created by a detection.
    """
    if position is None or not view_anchors: return []
    by_floor={f.id:f for f in floors}
    viewed={nodes[n]["floor"] for n in view_anchors if n in nodes}
    reachable={n for n in view_anchors if n in nodes};pending=list(reachable)
    while pending:
        for edge_id in nodes[pending.pop()]["adjacent"]:
            end=edge_id.split(">",1)[-1]
            if end in nodes and end not in reachable:
                reachable.add(end);pending.append(end)
    candidates=[]
    for ident,row in nodes.items():
        if ident not in reachable or row.get("floor") not in viewed or not row["adjacent"]: continue
        f=by_floor[row["floor"]];p=row["position"]
        gap=dist((p[0],p[2]),(position[0],position[2]))
        if not approach_clear(f,position,p,limit): continue
        candidates.append((gap,-row.get("clearance_m",0),ident))
    # Preserve different sides of the same object rather than just its closest two
    # nodes. An axis in world coordinates is not a semantic front/back claim.
    selected=[]; sectors=set()
    for _,__,ident in sorted(candidates):
        p=nodes[ident]["position"]
        angle=degrees(atan2(p[2]-position[2],p[0]-position[0]))
        sector=int((angle+202.5)//45)%8
        if sector in sectors or any(dist(p,nodes[n]["position"])<.35 for n in selected):
            continue
        selected.append(ident);sectors.add(sector)
        if len(selected)==6: break
    return selected


def approach_fact(nodes, position, node, kind="near_landmark", **evidence):
    row={"node":node,"kind":kind,"status":"verified_landing_near_observed_object",**evidence}
    if position is not None:
        p=nodes[node]["position"]
        offset=[round(p[0]-position[0],3),round(p[2]-position[2],3)]
        row.update(object_to_node_xz_m=offset,object_range_m=round(dist(offset,[0,0]),3))
    return row


def bind_automatic_relations(nodes, edges, entities, regions):
    """Geometry generates regional adjacency; vision may name the portal."""
    relations={}
    for e in edges.values():
        ra=nodes[e["from"]].get("regions",[]);rb=nodes[e["to"]].get("regions",[])
        if not ra or not rb or ra==rb: continue
        a,b=sorted((ra[0],rb[0]));key=f"geometry:{a}:{b}"
        r=relations.setdefault(key,{"subject":a,"type":"connected_passage","object":b,
            "status":"verified_geometry","edges":[],"evidence_refs":[]})
        r["edges"].append(f'{e["from"]}>{e["to"]}')
    for eid,obj in entities.items():
        if obj.get("threshold") not in nodes: continue
        n=obj["threshold"];a=nodes[n].get("regions",[])
        adjacent={nodes[edges[e]["to"]]["regions"][0] for e in nodes[n]["adjacent"]
                  if nodes[edges[e]["to"]].get("regions")}
        pairs={tuple(sorted((x,y))) for x in a for y in adjacent if x!=y}
        if len(pairs)==1:
            a,b=next(iter(pairs));obj["connections"]=[a,b]
            for r in (a,b): regions[r]["portals"].append(eid)
            relations[f"portal:{eid}"]={"subject":a,"type":"connected_by_door","object":b,
                "via":eid,"status":"verified_geometry_and_visual","evidence_refs":obj["evidence_refs"],
                "edges":relations.get(f"geometry:{a}:{b}",{}).get("edges",[])}
    return relations

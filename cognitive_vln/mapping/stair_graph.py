"""Explicit paired elevation anchors from continuous, executed navigation traces.

An elevation run may be a staircase or a ramp. Never infer a whole connector
from proximity, a reset, the official NavMesh, or a language-model label.
"""
from itertools import groupby
from math import dist
import numpy as np

ELEVATION_CONNECTOR_PROTOCOL = "walked_elevation_connectors_v1"
MIN_STAIR_FLIGHT_LENGTH_M = 2.0
MIN_STAIR_FLIGHT_RISE_M = .75
MIN_STAIR_FLIGHT_RISING_ACTIONS = 4


def full_flight_dimensions(points):
    """A complete physical flight, not the length of a route leading to it."""
    if len(points)<2:
        return False
    return (abs(points[-1][1]-points[0][1])+1e-8>=MIN_STAIR_FLIGHT_RISE_M
            and sum(dist(a,b) for a,b in zip(points,points[1:]))+1e-8>=MIN_STAIR_FLIGHT_LENGTH_M)


def trace_runs(traces):
    """Group successive rises/falls, including a short intermediate landing."""
    for trace in traces:
        active=[];sign=0;last=0;flat=0.
        step_indices=[]
        def flush():
            points=active[:last+1]
            if (full_flight_dimensions(points) and
                    sum(abs(b[1]-a[1])>=.035 for a,b in zip(points,points[1:]))>=MIN_STAIR_FLIGHT_RISING_ACTIONS):
                return {"points":points,"episode":trace["episode_id"],
                        "start_step":step_indices[0],"end_step":step_indices[last]}
        for i,(before,after) in enumerate(zip(trace["steps"],trace["steps"][1:]),1):
            a,b=before["position"],after["position"]
            travel=dist(a,b);horizontal=np.linalg.norm(np.subtract(b,a)[[0,2]])
            if after.get("action")!="move_forward" and travel<.02:
                continue
            if (after.get("action")!="move_forward" or after.get("collided")
                    or not .10<=travel<=.50 or horizontal<.04):
                row=flush()
                if row: yield row
                active=[];sign=0;last=0;flat=0.;step_indices=[]
                continue
            dy=b[1]-a[1]
            direction=1 if dy>=.035 else -1 if dy<=-.035 else 0
            if direction:
                if sign and direction!=sign:
                    row=flush()
                    if row: yield row
                    active=[];step_indices=[]
                if not active:
                    active=[a];step_indices=[i-1]
                sign=direction;flat=0.
                active.append(b);step_indices.append(i);last=len(active)-1
            elif active:
                flat+=horizontal
                if flat>.50:
                    row=flush()
                    if row: yield row
                    active=[];sign=0;last=0;flat=0.;step_indices=[]
                else:
                    active.append(b);step_indices.append(i)
        row=flush()
        if row: yield row


def traced_cells(floors,traces,layer_height):
    """Reconstruct the same sampled centre chain used by Fusion.motion."""
    by_id={f.id:f for f in floors}
    rows=[]
    for run in trace_runs(traces):
        chain=[];valid=True
        points=run["points"]
        for a,b in zip(points,points[1:]):
            for p in np.linspace(a,b,max(7,int(np.ceil(dist(a,b)/(floors[0].cell*.25)))+1)):
                fid=int(np.floor(p[1]/layer_height+.5))
                f=by_id.get(fid)
                if f is None: valid=False;break
                c=f.index(p)
                if not f.contains(c) or not f.contains(c,f.walk):
                    valid=False;break
                key=(fid,c)
                if chain and chain[-1]==key:
                    continue
                if chain:
                    old,d=chain[-1]
                    g=by_id[old]
                    if old==fid:
                        valid=tuple(sorted((d,c))) in f.walk_links and c in dict(f.neighbors(d))
                    else:
                        u,v=tuple(np.asarray(d)+g.origin),tuple(np.asarray(c)+f.origin)
                        valid=(u,fid,v) in g.cross_links and (v,old,u) in f.cross_links
                    if not valid: break
                chain.append(key)
            if not valid: break
        if not valid or len(chain)<2:
            raise ValueError(f"Executed elevation passage {run['episode']}:{run['start_step']}-{run['end_step']} "
                             "has no continuous walked-cell route; rebuild/inspect before freezing")
        if points[-1][1]<points[0][1]: chain.reverse()
        if by_id[chain[-1][0]].xyz(chain[-1][1])[1]-by_id[chain[0][0]].xyz(chain[0][1])[1]<.20:
            raise ValueError("Observed elevation passage lost its endpoint height separation")
        if (len({fid for fid,_ in chain})<2 or
                not full_flight_dimensions([by_id[fid].xyz(c) for fid,c in chain])):
            # Keep all ordinary walked cells/edges; do not promote a short
            # rasterized passage into paired staircase anchors.
            continue
        rows.append({"chain":chain,"episode_id":run["episode"],"step_range":[run["start_step"],run["end_step"]]})
    # Repeated traversals of the same exact path should not multiply nodes.
    kept=[]
    for row in sorted(rows,key=lambda r:(-len(r["chain"]),r["episode_id"],r["step_range"])):
        cells=set(row["chain"])
        if any(row["chain"][0]==r["chain"][0] and row["chain"][-1]==r["chain"][-1]
               and len(cells&set(r["chain"]))>=.8*len(cells) for r in kept):
            continue
        kept.append(row)
    return kept


def segments(chain):
    return [(fid,[cell for _,cell in group]) for fid,group in groupby(chain,key=lambda p:p[0])]


def register_connectors(floors,nodes,edges,endpoints,runs):
    """Build exact trace-backed low-level edges and a paired whole-flight route."""
    by_id={f.id:f for f in floors}
    for run in runs:
        route=[];parts=segments(run["chain"])
        previous=None
        for fid,cells in parts:
            f=by_id[fid]
            def node(c): return endpoints[(fid,tuple(np.asarray(c)+f.origin))]
            start,end=node(cells[0]),node(cells[-1])
            if previous is not None:
                bridge=f"{previous}>{start}"
                if bridge not in edges: raise ValueError("observed elevation connector missing cross-layer link")
                route.append(bridge)
            if start!=end:
                path=[f.xyz(c) for c in cells]
                radius=float(min(f.clearance[c] for c in cells))
                length=sum(dist(a,b) for a,b in zip(path,path[1:]))
                for a,b,ordered,pts in ((start,end,cells,path),(end,start,cells[::-1],path[::-1])):
                    eid=f"{a}>{b}"
                    edges[eid]={"from":a,"to":b,"path":pts,
                                "cells":[[int(v) for v in c] for c in ordered],
                                "length_m":length,"clearance_m":radius,"width_estimate_m":2*radius,
                                "status":"geometry_verified","evidence":"executed continuous motion within elevation passage"}
                    if eid not in nodes[a]["adjacent"]: nodes[a]["adjacent"].append(eid)
                route.append(f"{start}>{end}")
            previous=end
        if not route: continue
        lower,upper=edges[route[0]]["from"],edges[route[-1]]["to"]
        if lower==upper: continue
        rise=nodes[upper]["position"][1]-nodes[lower]["position"][1]
        if rise<.20: raise ValueError("Elevation connector has inconsistent anchor heights")
        reverse=[f"{edges[e]['to']}>{edges[e]['from']}" for e in route[::-1]]
        ident=f"elevation:{lower}:{upper}"
        for start,end,travel,chain in ((lower,upper,"up",route),(upper,lower,"down",reverse)):
            row={"id":ident,"to":end,"direction":travel,"kind":"stairs_or_ramp",
                 "height_change_m":round(rise if travel=="up" else -rise,4),
                 "geometry_edges":chain,"episode_id":run["episode_id"],"step_range":run["step_range"]}
            connections=nodes[start].setdefault("elevation_connections",[])
            if not any(c["id"]==ident for c in connections): connections.append(row)


def elevation_summary(path):
    """Physical path height variation, including small same-layer steps."""
    if len(path)<2: return None
    heights=np.asarray(path,dtype=float)[:,1]
    if float(np.ptp(heights))<.12: return None
    delta=float(heights[-1]-heights[0])
    changes=np.diff(heights)
    up=float(changes[changes>0].sum());down=float(-changes[changes<0].sum())
    direction=("up" if up>=.12 and (down<.12 or up>=3*down)
               else "down" if down>=.12 and (up<.12 or down>=3*up) else "up_and_down")
    return {"direction":direction,"height_change_m":round(delta,2),
            "ascent_m":round(max(0.,up),2),"descent_m":round(max(0.,down),2)}


def verified_elevation_direction(nodes,edge):
    """Only an explicit, walked cross-layer edge establishes a layer transition."""
    if edge.get("status")!="geometry_verified":
        return None
    source=nodes.get(edge["from"],{}).get("floor")
    dest=nodes.get(edge["to"],{}).get("floor")
    if (source is None or dest is None or source==dest or
            edge.get("from_floor")!=source or edge.get("to_floor")!=dest):
        return None
    return "up" if dest>source else "down"


def qualified_flight_connections(nodes,edges):
    """Index only full, trace-backed flights with a continuous verified route.

    Recheck dimensions on the frozen geometry, including older maps. A short
    walked step must never become a stair just because it crosses a height band.
    """
    qualified={}
    for start,node in nodes.items():
        for connection in node.get("elevation_connections",[]):
            chain=connection["geometry_edges"]
            steps=connection.get("step_range",[])
            if (not chain or any(e not in edges for e in chain)
                    or len(steps)!=2 or steps[1]-steps[0]<MIN_STAIR_FLIGHT_RISING_ACTIONS
                    or not connection.get("episode_id")):
                continue
            points=[];previous=start;crossed=False
            for eid in chain:
                edge=edges[eid]
                if edge.get("status")!="geometry_verified" or edge["from"]!=previous:
                    break
                previous=edge["to"]
                points.extend(edge["path"])
                crossed |= verified_elevation_direction(nodes,edge) is not None
            else:
                if (previous==connection["to"] and crossed and full_flight_dimensions(points)):
                    qualified.setdefault(start,[]).append(connection)
    return qualified


def qualified_flight_edges(nodes,edges):
    return {eid for connections in qualified_flight_connections(nodes,edges).values()
            for c in connections for eid in c["geometry_edges"]}


def route_elevation_summary(nodes,edges,route,path,*,storey_levels=None,flight_edges=None):
    """Navigation-level elevation requires a verified transition between map layers.

    A height range alone is not evidence of stairs: a single layer can contain
    uneven ground and noisy measured cell heights. Use only walked cross-layer
    edges of this particular route, not the presence of other floors elsewhere.
    Keep the raw physical summary separate for action validation and smoothing.
    """
    # Height bands are not necessarily different storeys. The optional
    # storey audit is required for reserving high-level candidate groups.
    level_by_layer=None
    if storey_levels is not None:
        if len(storey_levels)<2:
            return None
        level_by_layer={fid:i for i,level in enumerate(storey_levels)
                        for fid in level["height_layer_ids"]}
    # A verified cross-layer edge can be a single doorstep. It is staircase
    # evidence only if it belongs to an independently qualified full flight.
    crossing=[]
    for eid in route:
        edge=edges.get(eid,{})
        direction=verified_elevation_direction(nodes,edge)
        if not direction:
            continue
        if level_by_layer is not None:
            a=level_by_layer.get(edge["from_floor"])
            b=level_by_layer.get(edge["to_floor"])
            if a is None or b is None or a==b:
                continue
        crossing.append((eid,direction))
    if not crossing:
        return None
    if flight_edges is None:
        flight_edges=qualified_flight_edges(nodes,edges)
    directions={direction for eid,direction in crossing if eid in flight_edges}
    if not directions:
        return None
    vertical=elevation_summary(path)
    if vertical:
        vertical["direction"]=next(iter(directions)) if len(directions)==1 else "up_and_down"
    return vertical


def connector_catalog(nodes):
    """Human-readable map index; individual anchor records store both routes."""
    rows={}
    for lower,node in nodes.items():
        for c in node.get("elevation_connections",[]):
            if c["direction"]!="up": continue
            upper=c["to"]
            reverse=next(r for r in nodes[upper]["elevation_connections"] if r["id"]==c["id"])
            rows[c["id"]]={"kind":c["kind"],"lower_node":lower,"upper_node":upper,
                           "height_change_m":c["height_change_m"],"up_geometry_edges":c["geometry_edges"],
                           "down_geometry_edges":reverse["geometry_edges"],
                           "evidence":{"episode_id":c["episode_id"],"step_range":c["step_range"]}}
    return rows

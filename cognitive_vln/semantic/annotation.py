"""Deterministic spatial annotation and evidence-grounded approach positions.

Room partitions are geometric proposals (not claims of room identity). A semantic
review may name them, but never modify the observed occupancy or navigation graph.
"""
from collections import defaultdict
from heapq import heappop, heappush
from math import dist, atan2, degrees
import numpy as np

from ..mapping.geometry import component_sets, Floor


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
                regions[rid]={"label":"area","category":"area","features":[],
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



GLOBAL_REGION_PROTOCOL = "gpt_global_seeded_region_hierarchy_v1"


def geometry_review_scopes(floors, nodes):
    """Physical connected components, NOT semantic regions or clearance basins.

    A scope is only the domain within which GPT may assign semantic seeds.
    No room identity, count or internal boundary is inferred from clearance.
    """
    scopes={}; owners={}
    for floor in floors:
        for part in component_sets(floor):
            cells={tuple(map(int,p)) for p in part}
            rid=f"scope_{len(scopes):04d}"
            lo=(min(p[0] for p in cells),min(p[1] for p in cells))
            hi=(max(p[0] for p in cells),max(p[1] for p in cells))
            scopes[rid]={"label":"area","category":"area","features":[],"floor":floor.id,
                "status":"geometry_only","source":"physical_review_scope","anchors":[],"nodes":[],
                "entities":[],"portals":[],"evidence_refs":[],"cells":[list(p) for p in sorted(cells)],
                "area_m2":round(len(cells)*floor.cell**2,3),
                "observed_bounds_xz":[floor.xyz(lo)[::2],floor.xyz(hi)[::2]]}
            owners.update({(floor.id,p):rid for p in cells})
    for n,row in nodes.items():
        rid=owners.get((row["floor"],tuple(row["cell"])))
        if rid is None: raise ValueError("geometry node outside physical scope")
        row["regions"]=[rid];scopes[rid]["nodes"].append(n)
    for scope in scopes.values():
        scope["anchors"]=sorted(scope["nodes"],key=lambda n:(-nodes[n]["clearance_m"],n))[:1]
    return scopes


def audit_region_hierarchy(data):
    """Validate containment without overlapping physical leaf memberships."""
    nodes=data["geometry"]["nodes"];edges=data["geometry"]["edges"]
    leaves=data["semantic"]["regions"]; groups=data["semantic"].get("region_groups",{})
    if set(leaves)&set(groups):
        raise ValueError("region group and leaf IDs overlap")
    all_regions={**leaves,**groups}
    floors={f.id:f for f in (Floor.load(row) for row in data["floor_maps"])}
    def cells_connected(f,cells):
        reached={min(cells)};pending=list(reached)
        while pending:
            for q,_ in f.neighbors(pending.pop()):
                if q in cells and q not in reached: reached.add(q);pending.append(q)
        return reached==cells
    by_floor=defaultdict(set)
    for rid,r in leaves.items():
        cells={tuple(c) for c in r["cells"]};f=floors[r["floor"]]
        if not cells or len(cells)!=len(r["cells"]) or cells&by_floor[f.id] or any(not f.contains(c) for c in cells):
            raise ValueError("invalid or overlapping semantic leaf cells: "+rid)
        if not cells_connected(f,cells): raise ValueError("semantic leaf cells disconnected: "+rid)
        by_floor[f.id].update(cells)
        if any(tuple(nodes[n]["cell"]) not in cells for n in r["nodes"]):
            raise ValueError("leaf node outside assigned cells: "+rid)
        if r["nodes"] and len(region_components(nodes,edges,r["nodes"]))!=1:
            raise ValueError("semantic leaf navigation subgraph disconnected: "+rid)
    for f in floors.values():
        expected={tuple(map(int,p)) for p in np.argwhere(f.nav)}
        if by_floor[f.id]!=expected:
            raise ValueError("semantic leaves do not cover observed navigable cells")
    seen=set()
    def visit(rid, ancestors):
        if rid in ancestors or rid in seen or rid not in all_regions:
            raise ValueError("cyclic, duplicate or unknown region child")
        seen.add(rid);r=all_regions[rid]
        if rid in leaves:
            return {rid}
        children=r["children"]
        if len(children)<2 or len(set(children))!=len(children):
            raise ValueError("semantic group needs distinct children")
        descendants=set()
        for child in children:
            if child not in all_regions or all_regions[child].get("parent_region")!=rid:
                raise ValueError("invalid reciprocal parent/child link")
            descendants.update(visit(child,ancestors|{rid}))
        members={n for leaf in descendants for n in leaves[leaf]["nodes"]}
        cells={tuple(c) for leaf in descendants for c in leaves[leaf]["cells"]}
        if (set(r["leaf_regions"])!=descendants or set(r["nodes"])!=members or
                any(leaves[leaf]["floor"]!=r["floor"] for leaf in descendants) or
                not members or len(region_components(nodes,edges,members))!=1 or
                not r["anchors"] or not set(r["anchors"])<={a for leaf in descendants for a in leaves[leaf]["anchors"]}):
            raise ValueError("semantic group is not a connected union of its children: "+rid)
        # A connected child-navigation union alone is insufficient if cell labels
        # are fragmented; verify the original traversable links too.
        if not cells_connected(floors[r["floor"]],cells): raise ValueError("semantic group cell union disconnected: "+rid)
        return descendants
    for rid,r in all_regions.items():
        if r.get("parent_region") is None:
            visit(rid,set())
    if seen!=set(all_regions): raise ValueError("region hierarchy has unreachable or cyclic members")
    return {"leaf_regions":len(leaves),"parent_regions":len(groups),"connected":True}

def crosses_binding_wall(floor, point, contact):
    """Check a semantic association against walls, never against floor clearance."""
    start, end = floor.index(point), floor.index(contact)
    if start == end:
        return False
    xz = np.asarray([point, contact], dtype=float)[:, ::2]
    steps = max(1, int(np.ceil(np.linalg.norm(xz[1] - xz[0]) / (.4 * floor.cell))))
    cells = np.floor(np.linspace(*xz, steps + 1) / floor.cell).astype(int) - floor.origin
    # Wall-mounted objects may end on a wall. Do not skip intervening walls.
    cells = cells[(cells != end).any(1)]
    cells = cells[((cells >= 0) & (cells < floor.binding_walls.shape)).all(1)]
    return bool(floor.binding_walls[tuple(cells.T)].any())


def approach_clear(floor, position, point, limit=1.10):
    """Navigable landing and same-side association, independent of the ground in between."""
    gap=dist((point[0],point[2]),(position[0],position[2]))
    if gap>limit or abs(position[1]-point[1])>2. or not floor.contains(floor.index(point)):
        return False
    cell = floor.index(point)
    return (not any(mask[cell] for mask in (floor.occupied, floor.hazard, floor.suspected_hazard,
                                           floor.support_boundary))
            and not crosses_binding_wall(floor, point, position))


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


def region_components(nodes, edges, members):
    """Actual graph components induced by the supplied region members."""
    pending=set(members); sizes=[]
    while pending:
        seed=pending.pop(); queue=[seed]; count=1
        while queue:
            n=queue.pop()
            for eid in nodes[n]["adjacent"]:
                other=edges[eid]["to"]
                if other in pending:
                    pending.remove(other); queue.append(other); count+=1
        sizes.append(count)
    return sorted(sizes,reverse=True)


def audit_region_connectivity(data):
    """Verify the semantic region graph against physical edges, not door detections."""
    nodes=data["geometry"]["nodes"]; edges=data["geometry"]["edges"]
    regions=data["semantic"]["regions"]; relations=data["semantic"]["relations"]
    high=set(data["decision_graph"]["nodes"])
    owner={}; represented=set(); components={}
    for rid,r in regions.items():
        members=r["nodes"]
        if len(members)!=len(set(members)) or any(n not in nodes or n in owner or
                nodes[n]["regions"]!=[rid] or nodes[n]["floor"]!=r["floor"] for n in members):
            raise ValueError("invalid or overlapping region membership: "+rid)
        owner.update({n:rid for n in members})
        if members:
            represented.add(rid)
            if not r["anchors"] or not set(r["anchors"])<=set(members):
                raise ValueError("region has no valid representative: "+rid)
            if (data.get("source",{}).get("landmark_hierarchy_protocol") or
                    data.get("source",{}).get("region_partition_protocol")==GLOBAL_REGION_PROTOCOL) and not high.intersection(r["anchors"]):
                raise ValueError("represented region is missing its high-level anchor: "+rid)
            components[rid]=region_components(nodes,edges,members)
    if set(owner)!=set(nodes):
        raise ValueError("geometry node missing a unique region")
    expected=defaultdict(set)
    for eid,e in edges.items():
        a,b=owner[e["from"]],owner[e["to"]]
        if a!=b:
            expected[tuple(sorted((a,b)))].add(eid)
    actual={}
    for r in relations.values():
        if r["type"] not in {"connected_passage","connected_by_door"}:
            continue
        pair=tuple(sorted((r["subject"],r["object"])))
        witnessed=set(r["edges"])
        if not witnessed or not witnessed<=expected.get(pair,set()):
            raise ValueError("region connection without a verified cross-region edge: "+str(pair))
        if r["type"]=="connected_passage":
            if pair in actual or witnessed!=expected[pair]:
                raise ValueError("incomplete or duplicate geometric region connection: "+str(pair))
            actual[pair]=witnessed
    if actual!=dict(expected):
        raise ValueError("physical crossing missing from semantic region connections")
    adj={r:set() for r in represented}
    for a,b in expected:
        witnesses=expected[a,b]
        if any(f'{edges[e]["to"]}>{edges[e]["from"]}' not in witnesses for e in witnesses):
            raise ValueError("region connection lacks reciprocal verified edge")
        adj[a].add(b);adj[b].add(a)
    seen={min(represented)} if represented else set(); queue=list(seen)
    while queue:
        for neighbor in adj[queue.pop()]-seen:
            seen.add(neighbor);queue.append(neighbor)
    if not represented or seen!=represented:
        raise ValueError("region graph is disconnected")
    hierarchy=(audit_region_hierarchy(data) if data.get("source",{}).get("region_partition_protocol")==GLOBAL_REGION_PROTOCOL else None)
    return {"connected":True,"represented_regions":len(represented),
            **({"hierarchy":hierarchy} if hierarchy is not None else {}),
            "unrepresented_regions":sorted(set(regions)-represented),
            "connection_pairs":len(expected),"directed_cross_region_edges":sum(map(len,expected.values())),
            "region_pairs":[{"from":a,"to":b,"edge_count":len(expected[a,b]),
                "geometry_edges":sorted(expected[a,b])} for a,b in sorted(expected)],
            "internal_graph_components":components,
            "regions_with_high_level_anchor":sum(bool(high.intersection(regions[r]["anchors"])) for r in represented)}

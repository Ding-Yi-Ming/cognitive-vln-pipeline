"""Observation-bound semantics and a sparse semantic decision graph."""
from collections import defaultdict
from heapq import heappop, heappush
from math import dist
import re

import numpy as np

from ..habitat import direction, signed_turn
from ..pipeline.world import length, projection, vector
from .geometry import edge_route, graph_distances


ALIASES = {
    "sofa": {"sofa","couch","settee","loveseat"},
    "bed": {"bed","bedstead"},
    "chair": {"chair","chairs","armchair","stool"},
    "table": {"table","desk"},
    "door": {"door","doorway","threshold","entrance","exit","opening"},
    "mirror": {"mirror","mirrors"},
    "bathroom": {"bathroom","restroom","washroom","toilet","shower"},
    "dresser": {"dresser","drawers","cabinet","credenza"},
    "television": {"television","tv"},
    "vanity": {"vanity","washbasin","sink"},
}


def concepts(text):
    tokens = set(re.findall(r"[a-z]+",text.lower()))
    for label, aliases in ALIASES.items():
        if aliases & tokens:
            tokens |= {label}
    return tokens


def relevance(query, label):
    relevant = concepts(query) & concepts(label)
    return len(relevant - {"a","an","the","or","and","to","then","at","in","by","with","room"})


def nearest(nodes, pos, limit=1.):
    candidates = [(dist(pos,r["position"]),key) for key,r in nodes.items()]
    d,key = min(candidates,default=(float("inf"),None))
    return key if d<=limit else None


def normalize_region(label):
    if label.startswith("bedroom") and not label.endswith("doorway"):
        return "bedroom"
    if label in {"living room entrance","living and dining transition"}:
        return "living room"
    return label


def bind(nodes, edges, frames, traces, detected, *, advanced=True):
    for node in nodes.values():
        node.update(roles=["transit"], regions=[], entities=[], importance=0., evidence_refs=[])
    rooms, entities, relations = {}, {}, {}
    key_to_entity = {}
    view_to_entities = defaultdict(list)

    for ident, obj in detected.items():
        metric = obj["position"]
        anchor = nearest(nodes, metric, 2.) if metric is not None else None
        view_anchors = sorted({node for v in obj["views"] if (node := nearest(
            nodes,frames[v.split(":")[0]]["pose"]["position"], .80))})
        if not (anchor or view_anchors):
            continue
        eid = f"e{len(entities):05}"
        category = obj["category"]
        row = {"category":category,"aliases":[],"position":metric,"anchor":anchor,
               "view_anchors":view_anchors,"evidence_refs":sorted(obj["views"]),
               "source":"yoloe_depth","confidence":obj["confidence"], "kind":"portal" if
               category in {"door","doorway"} else "landmark"}
        entities[eid] = row
        for ref in row["evidence_refs"]:
            view_to_entities[ref].append(eid)

    if advanced:
        for trace in traces:
            for decision in trace["decisions"]:
                evidence, choice = decision["frame"],decision["choice"]
                if evidence not in frames:
                    continue
                anchor = nearest(nodes,frames[evidence]["pose"]["position"],.80)
                if anchor is None:
                    continue
                text = choice.get("room")
                if text:
                    text = normalize_region(text)
                    if "doorway" in text:
                        roles = nodes[anchor]["roles"]
                        if "portal" not in roles:
                            roles.append("portal")
                        nodes[anchor]["evidence_refs"].append(evidence)
                    else:
                        key = text.casefold()
                        if key not in rooms:
                            rooms[key] = {"label":text,"anchors":[],"evidence_refs":[],"status":"visually_inferred"}
                        room = rooms[key]
                        if anchor not in room["anchors"]:
                            room["anchors"].append(anchor)
                        room["evidence_refs"].append(evidence)
                view_labels=[(f"{evidence}:{view}",labels) for view,labels in choice.get("cues",{}).items()
                             if view in frames[evidence]["views"]]
                for view,labels in choice.get("survey_cues",{}).items():
                    captured=(decision.get("route_survey") or {}).get("frames",{}).get(view)
                    if captured in frames and "front" in frames[captured]["views"]:
                        view_labels.append((f"{captured}:front",labels))
                for ref, labels in view_labels:
                    for text in labels:
                        matches = [e for e in view_to_entities[ref] if relevance(text,entities[e]["category"]) and
                                   (concepts(text) & concepts(entities[e]["category"]) & ALIASES.keys() or
                                    text.casefold()==entities[e]["category"].casefold())]
                        if len(matches)==1:
                            eid = matches[0]
                            if text not in entities[eid]["aliases"]:
                                entities[eid]["aliases"].append(text)
                            entities[eid]["source"]="codex_validated_yoloe_depth"
                        else:
                            # Ambiguous observations remain view-bound; they never establish coordinates.
                            name = text.casefold()
                            related = key_to_entity.setdefault(name, [])
                            eid = next((k for k in related if any(dist(nodes[a]["position"],nodes[anchor]["position"])<=2.4
                                       for a in entities[k]["view_anchors"])),None)
                            if eid is None:
                                eid = f"e{len(entities):05}"
                                related.append(eid)
                                entities[eid] = {"category":text,"aliases":[],"position":None,"anchor":None,
                                    "view_anchors":[],"evidence_refs":[],"source":"codex_visual",
                                    "confidence":.79,"kind":"portal" if "doorway" in text else "landmark"}
                        entity = entities[eid]
                        if ref not in entity["evidence_refs"]:
                            entity["evidence_refs"].append(ref)
                        if anchor not in entity["view_anchors"]:
                            entity["view_anchors"].append(anchor)

    # Region support follows validated graph distance. Unlabeled cells remain unlabeled.
    memberships = {}
    for rid,room in rooms.items():
        for anchor in room["anchors"]:
            costs,_ = graph_distances(nodes,edges,anchor)
            for node,cost in costs.items():
                if cost <= 2.4 and (cost,rid)<memberships.get(node,(float("inf"),"")):
                    memberships[node]=(cost,rid)
    for node,(_,rid) in memberships.items():
        nodes[node]["regions"]=[rid]

    if advanced:
        entities = {eid:obj for eid,obj in entities.items()
                    if obj["source"].startswith("codex") or
                    (obj["position"] is not None and obj["confidence"] >= .55
                     and len({ref.split(":")[0] for ref in obj["evidence_refs"]}) >= 2
                     and bool(concepts(obj["category"]) & ALIASES.keys()))}
    for eid,obj in entities.items():
        refined = obj["source"].startswith("codex")
        for node in ({obj["anchor"]} if obj["anchor"] else set()) | set(obj["view_anchors"]):
            nodes[node]["entities"].append(eid)
            if refined and "landmark" not in nodes[node]["roles"]:
                nodes[node]["roles"].append("landmark")

    for ident,row in nodes.items():
        adj = [edges[e] for e in row["adjacent"]]
        describe_topology(row,nodes,adj)
        for edge in adj:
            end=nodes[edge["to"]]
            if row["regions"] and end["regions"] and row["regions"] != end["regions"]:
                key=f"{row['regions'][0]}>{end['regions'][0]}"
                relation=relations.setdefault(key,{"from":row["regions"][0],"to":end["regions"][0],
                    "status":"inferred_from_visually_anchored_regions_and_geometry","edges":[],"evidence_refs":[]})
                relation["edges"].append(f"{ident}>{edge['to']}")
                relation["evidence_refs"]=sorted(set(rooms[relation["from"]]["evidence_refs"]+
                                                        rooms[relation["to"]]["evidence_refs"]))
    return rooms,entities,relations


def describe_topology(row, nodes, adj):
    """Set structural roles and importance for one geometry node."""
    directions = [signed_turn([0.,0.,-1.],vector(row["position"],p["path"][1])) for p in adj]
    spread = len({int(round(a/50))%7 for a in directions})
    changes = any(row["regions"] != nodes[p["to"]]["regions"] and row["regions"] and nodes[p["to"]]["regions"]
                  for p in adj)
    if changes:
        row["roles"].append("region_transition")
    if len(adj) <= 1:
        row["roles"].append("endpoint")
    if spread >= 3 and row["clearance_m"] < .66:
        row["roles"].append("junction")
    if len(adj)==2 and abs((directions[0]-directions[1]+180)%360-180)<143:
        row["roles"].append("corner")
    if row["clearance_m"] < .32 and adj and max(p["clearance_m"] for p in adj)>=.20:
        row["roles"].append("constriction")
    row["importance"] = round(
        1.8*("portal" in row["roles"]) + 1.25*changes + .85*("junction" in row["roles"]) +
        .7*("corner" in row["roles"]) + .65*("constriction" in row["roles"]) +
        .7*("landmark" in row["roles"]) + .5*("endpoint" in row["roles"]),3)
    row["evidence_refs"]=sorted(set(row["evidence_refs"]))


def route_points(edges, ids, start=None):
    points = [] if start is None else [list(start)]
    for ident in ids:
        for p in edges[ident]["path"]:
            if not points or dist(points[-1],p) > .015:
                points.append(p)
    return points


def route_events(nodes, edges, entities, route, path):
    if not route:
        return []
    seen, out, offset = set(), [], 0.
    for eid in route:
        edge = edges[eid]
        a,b = nodes[edge["from"]],nodes[edge["to"]]
        offset += edge["length_m"]
        if a["regions"] and b["regions"] and a["regions"]!=b["regions"]:
            out.append({"type":"enter_region","label":b["regions"][0],"s_m":offset,"status":"inferred"})
        if "portal" in b["roles"]:
            out.append({"type":"cross_portal","label":"doorway","s_m":offset,"status":"geometry_at_visual_portal",
                        "node":edge["to"],"evidence_refs":b["evidence_refs"]})
        for objid in b["entities"]:
            if objid in seen:
                continue
            obj = entities[objid]
            if obj["position"] is None:
                if obj["source"].startswith("codex"):
                    seen.add(objid)
                    out.append({"type":"visible_landmark","label":obj["category"],"aliases":obj["aliases"],
                                "s_m":offset,"entity":objid,"status":"view_bound","confidence":obj["confidence"],
                                "evidence_refs":obj["evidence_refs"]})
                continue
            if len(path)<2:
                continue
            result=projection(obj["position"],path)
            if result is None:
                continue
            gap,arc,side,height = result
            if gap>1.25 or height>1.75:
                continue
            seen.add(objid)
            out.append({"type":"pass_landmark","label":obj["category"],"aliases":obj["aliases"],
                        "s_m":arc,"side":side,"entity":objid,"confidence":obj["confidence"],
                        "status":"metric_projection","evidence_refs":obj["evidence_refs"]})
    arc = 0.
    last_turn = -.6
    for i in range(1,len(path)-1):
        corner=path[i]
        arc+=dist(path[i-1],corner)
        before=i-1
        while before>0 and dist(path[before],corner)<.38:
            before-=1
        after=i+1
        while after<len(path)-1 and dist(path[after],corner)<.38:
            after+=1
        if min(dist(path[before],corner),dist(path[after],corner))<.23:
            continue
        angle=signed_turn(vector(path[before],corner),vector(corner,path[after]))
        if 37<=abs(angle)<150 and arc-last_turn>=.62:
            out.append({"type":"turn","label":direction(angle),"s_m":arc,"status":"geometry_verified"})
            last_turn=arc
    return sorted(out,key=lambda row:row["s_m"])


def decision_graph(nodes, edges, entities, events_builder=None):
    important = set()
    remaining=set(nodes)
    while remaining:
        seed=min(remaining)
        part=set(graph_distances(nodes,edges,seed)[0])
        remaining-=part
        ranked = sorted(part, key=lambda n:(-nodes[n]["importance"],n))
        for ident in ranked:
            row=nodes[ident]
            spacing=.79 if "portal" in row["roles"] else 1.28
            if row["importance"]>=.65 and all(dist(nodes[n]["position"],row["position"])>=spacing
                                              for n in important & part):
                important.add(ident)
        if not part & important:
            important.add(ranked[0])
    owners, costs, parents, queue = {}, {}, {}, []
    for ident in sorted(important):
        owners[ident] = ident
        costs[ident] = 0.
        heappush(queue,(0.,ident,ident))
    while queue:
        cost, owner, node = heappop(queue)
        if (cost,owner)!=(costs[node],owners[node]):
            continue
        for ident in nodes[node]["adjacent"]:
            edge=edges[ident]
            end=edge["to"]
            total=cost+edge["length_m"]
            if (total,owner)<(costs.get(end,float("inf")),owners.get(end,"")):
                owners[end],costs[end],parents[end]=owner,total,ident
                heappush(queue,(total,owner,end))
    bridges={}
    for ident,edge in sorted(edges.items()):
        a,b=edge["from"],edge["to"]
        owner,remote=owners[a],owners[b]
        if owner==remote:
            continue
        value=(costs[a]+edge["length_m"]+costs[b],ident)
        if value<bridges.get((owner,remote),(float("inf"),"")):
            bridges[owner,remote]=value
    high_edges={}
    for (start,end),(cost,bridge) in sorted(bridges.items()):
        a,b=edges[bridge]["from"],edges[bridge]["to"]
        tail=edge_route(edges,parents,b)
        reverse=[f"{edges[key]['to']}>{edges[key]['from']}" for key in reversed(tail)]
        route=[*edge_route(edges,parents,a),bridge,*reverse]
        points=route_points(edges,route)
        events=(events_builder(route,points) if events_builder else route_events(nodes,edges,entities,route,points))
        high_edges[f"{start}>{end}"]={"from":start,"to":end,"geometry_edges":route,
            "length_m":cost,"from_regions":nodes[start]["regions"],"to_regions":nodes[end]["regions"],
            "clearance_m":min(edges[e]["clearance_m"] for e in route),"events":events,
            "description":" → ".join(dict.fromkeys([*nodes[start]["regions"],
                *(e["label"] for e in events if e["type"] in {"turn","enter_region","cross_portal"}),
                *nodes[end]["regions"]])) or "observed passage"}
    return {"nodes":sorted(important),"edges":high_edges}

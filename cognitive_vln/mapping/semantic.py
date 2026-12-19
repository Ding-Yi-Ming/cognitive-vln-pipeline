"""Observation-bound semantics and a sparse semantic decision graph."""
from collections import defaultdict
from heapq import heappop, heappush
from math import dist
import re

import numpy as np

from ..habitat import direction, signed_turn
from ..pipeline.world import length, projection, vector
from .geometry import edge_route, graph_distances
from .stair_graph import route_elevation_summary, qualified_flight_edges
from .object_vocabulary import object_category, mentioned_object_categories, object_family_terms
from .landmark_tiers import is_core_review_category, core_risk_needs_visual_review


LANDMARK_HIERARCHY_PROTOCOL = "region_landmark_local_approaches_v1"
CORE_LANDMARK_POLICY = "core_vocabulary_reliable_landmarks_v1"
SPARSE_DECISION_ANCHOR_POLICY = "semantic_junction_anchors_no_distance_cover_v1"
LOCAL_OBJECT_ACTIVATION_M = 2.3


ALIASES = {
    "sofa": {"sofa","couch","settee","loveseat"},
    "bed": {"bed","bedstead"},
    "chair": {"chair","chairs","armchair","stool"},
    "table": {"table","desk"},
    "door": {"door","doorway","threshold","entrance","exit","opening"},
    "mirror": {"mirror","mirrors"},
    "bathroom": {"bathroom","restroom","washroom"},
    "dresser": {"dresser","drawers","cabinet","credenza"},
    "television": {"television","tv"},
    "theater": {"theater","theatre","cinema"},
    "vanity": {"vanity","washbasin","sink"},
    "stairs": {"stairs","staircase","stairway","steps","upstairs","downstairs"},
}


def concepts(text):
    tokens = set(re.findall(r"[a-z]+",text.lower()))
    # Family terms only supply a retrieval hint; no new semantic observation.
    detected_types = set(mentioned_object_categories(text))
    if "stand" not in detected_types:
        tokens.discard("stand")  # action verb is not the object type
    for category in detected_types:
        for family in object_family_terms(category):
            tokens.update(family.split())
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


def bind(nodes, edges, frames, traces, detected, *, advanced=True, atomic_objects=False,
         include_gpt_object_cues=True, frozen_rooms=None):
    for node in nodes.values():
        node.update(roles=["transit"], regions=[], entities=[], evidence_refs=[])
    rooms, entities, relations = {}, {}, {}
    key_to_entity = {}
    view_to_entities = defaultdict(list)

    from ..pipeline.object_fusion import detector_status

    for ident, obj in detected.items():
        if atomic_objects and object_category(obj["category"]) is None:
            continue
        metric = obj["position"]
        anchor = nearest(nodes, metric, 2.) if metric is not None else None
        view_anchors = sorted({node for v in obj["views"] if (node := nearest(
            nodes,frames[v.split(":")[0]]["pose"]["position"], .80))})
        eid = f"e{len(entities):05}"
        category = obj["category"]  # retain the admitted detector label
        backend = "sam31" if obj.get("source") == "sam31_rgbd" else "yoloe"
        row = {"category":category,"aliases":[],"position":metric,"anchor":anchor,
               "view_anchors":view_anchors,"evidence_refs":sorted(obj["views"]),
               "source":f"{backend}_depth" if metric is not None else f"{backend}_view_only",
               "confidence":obj["confidence"], "detections":obj.get("attributes",[]), "kind":"portal" if
               category in {"door","doorway"} else "landmark"}
        if obj.get("localization_mode"):
            row["localization_mode"] = obj["localization_mode"]
        if "detector_evidence" in obj:
            row["detector_evidence"] = obj["detector_evidence"]
        if "merged_entity_ids" in obj:
            row["merged_entity_ids"] = obj["merged_entity_ids"]
        if "glass_distance_supports" in obj:
            row["glass_distance_supports"] = obj["glass_distance_supports"]
        for key in ("supplementary_visual_observations","cross_source_aliases"):
            if key in obj:
                row[key]=obj[key]
        if "vlm_annotation" in obj:
            row["vlm_annotation"] = obj["vlm_annotation"]
            row["mask_geometry_evidence"] = obj.get("mask_geometry_evidence", {})
            row["review_evidence"] = obj["vlm_annotation"]["evidence_refs"]
            from ..semantic.landmark_mapping import landmark_extent, LANDMARK_PROTOCOL
            if obj["vlm_annotation"].get("protocol") == LANDMARK_PROTOCOL:
                row["landmark_extent"] = landmark_extent(obj)
            if obj.get("gpt_object_review") == "confirmed":
                row["gpt_object_review"] = "confirmed"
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
                if text and frozen_rooms is None:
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
                # With fixed text prompts, only localized detector instances or
                # detector view-only observations may become object records.
                # GPT room votes above are retained independently.
                if not include_gpt_object_cues:
                    continue
                view_labels=[(f"{evidence}:{view}",labels) for view,labels in choice.get("cues",{}).items()
                             if view in frames[evidence]["views"]]
                for view,labels in choice.get("survey_cues",{}).items():
                    captured=(decision.get("route_survey") or {}).get("frames",{}).get(view)
                    if captured in frames and "front" in frames[captured]["views"]:
                        view_labels.append((f"{captured}:front",labels))
                for ref, labels in view_labels:
                    for text in labels:
                        if atomic_objects:
                            text = object_category(text)
                            if text is None:
                                continue
                        matches = [e for e in view_to_entities[ref] if relevance(text,entities[e]["category"]) and
                                   (concepts(text) & concepts(entities[e]["category"]) & ALIASES.keys() or
                                    text.casefold()==entities[e]["category"].casefold())]
                        if len(matches)==1:
                            eid = matches[0]
                            if text not in entities[eid]["aliases"]:
                                entities[eid]["aliases"].append(text)
                            entities[eid]["source"]=f"codex_validated_{entities[eid]['source'].removeprefix('codex_validated_')}"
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
                                    "confidence":None,"kind":"portal" if "doorway" in text else "landmark"}
                        entity = entities[eid]
                        if ref not in entity["evidence_refs"]:
                            entity["evidence_refs"].append(ref)
                        if anchor not in entity["view_anchors"]:
                            entity["view_anchors"].append(anchor)

    if frozen_rooms is not None:
        rooms = frozen_rooms
        for rid, room in rooms.items():
            for n in room["nodes"]:
                nodes[n]["regions"] = [rid]
    else:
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

    # Keep open-vocabulary detections, even singleton/low-confidence/view-only ones.
    # Uncertainty is metadata; it is not permission to invent a navigable target.
    for obj in entities.values():
        observations=len(set(obj["evidence_refs"]))
        if obj.get("vlm_annotation", {}).get("status") == "confirmed":
            annotation = obj["vlm_annotation"]
            obj["semantic_status"] = ("uncertain" if annotation.get("protocol") == "vlm_discovery_metric_landmarks_v1"
                and annotation.get("requires_external_review") and obj.get("gpt_object_review") != "confirmed"
                else "confirmed")
            continue
        obj["semantic_status"]=("gpt_visual_cue_unconfirmed" if obj["source"].startswith("codex") else
            detector_status(obj["detector_evidence"]) if "detector_evidence" in obj else
            "multi_view_detection" if observations>=2 and obj["position"] is not None else "unconfirmed_detection")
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
    """Four independent dimensions. Geometry/topology never need a language model."""
    directions = [signed_turn([0.,0.,-1.],vector(row["position"],p["path"][1]))
                  for p in adj if len(p.get("path",[]))>1]
    # Circular clustering avoids treating -180 and +180 as different exits.
    groups=[]
    for angle in sorted(directions):
        if not any(abs((angle-other+180)%360-180)<50 for other in groups):
            groups.append(angle)
    degree=len({p["to"] for p in adj})
    changes=any(row.get("regions") and nodes[p["to"]].get("regions") and
                row["regions"]!=nodes[p["to"]]["regions"] for p in adj)
    roles=[r for r in row.get("roles",[]) if r not in
           {"endpoint","junction","corner","constriction","region_transition","isolated"}]
    if "transit" not in roles: roles.insert(0,"transit")
    if any(nodes[e["to"]].get("floor")!=row.get("floor") for e in adj):
        roles.append("height_transition")
    for connection in row.get("elevation_connections",[]):
        roles.append("lower_elevation_anchor" if connection["direction"]=="up" else "upper_elevation_anchor")
    if changes: roles.append("region_transition")
    if degree==0: roles.append("isolated")
    elif degree==1: roles.append("endpoint")
    if len(groups)>=3: roles.append("junction")
    if degree==2 and len(directions)==2 and abs((directions[0]-directions[1]+180)%360-180)<143:
        roles.append("corner")
    if row.get("clearance_m",0)<.32 and adj and max(p.get("clearance_m",0) for p in adj)>=.20:
        roles.append("constriction")
    row["roles"]=list(dict.fromkeys(roles))
    row.pop("importance",None)
    row["evidence_refs"]=sorted(set(row.get("evidence_refs",[])))
    row["geometry_attributes"]={"position":row["position"],"floor":row.get("floor"),
                                "cell":row.get("cell"),"clearance_m":row.get("clearance_m")}
    row["topology_attributes"]={"degree":degree,"exit_bearings_deg":[round(a,1) for a in groups],
        "roles":[r for r in roles if r in {"transit","isolated","endpoint","junction","corner","constriction","region_transition",
                                             "height_transition","lower_elevation_anchor","upper_elevation_anchor"}],
        "adjacent_nodes":sorted({p["to"] for p in adj})}
    row["semantic_attributes"]={"regions":list(row.get("regions",[])),"entities":list(row.get("entities",[])),
        "roles":[r for r in roles if r in {"portal","landmark","semantic_goal"}],
        "evidence_refs":row["evidence_refs"]}
    row["navigation_attributes"]={"can_traverse":degree>0,"can_stop":degree>0,
                                  "approach_entities":[],"portal_entities":[]}


def refresh_dimensions(nodes, edges, entities):
    """Derive all roles and action affordances from final, evidence-grounded semantics."""
    targets=defaultdict(list); portals=defaultdict(list)
    for eid,obj in entities.items():
        for target in obj.get("targets",[]):
            if target["node"] in nodes and target.get("approach_quality") in {None,"near"}: targets[target["node"]].append(eid)
        if obj.get("threshold") in nodes: portals[obj["threshold"]].append(eid)
    for ident,row in nodes.items():
        row["roles"]=[r for r in row.get("roles",[]) if r not in {"portal","semantic_goal","landmark"}]
        if row.get("entities"): row["roles"].append("landmark")
        if targets[ident]: row["roles"].append("semantic_goal")
        if portals[ident]: row["roles"].append("portal")
        describe_topology(row,nodes,[edges[e] for e in row["adjacent"]])
        row["navigation_attributes"]["approach_entities"]=sorted(set(targets[ident]))
        row["navigation_attributes"]["portal_entities"]=sorted(set(portals[ident]))


def articulation_branch_counts(nodes, edges):
    """Number of separate parts created by removing each articulation point."""
    adj={n:sorted({edges[e]["to"] for e in row["adjacent"]}) for n,row in nodes.items()}
    seen={}; low={}; parent={}; children=defaultdict(int); separated=defaultdict(int); clock=0
    for root in sorted(nodes):
        if root in seen: continue
        seen[root]=low[root]=clock; clock+=1
        stack=[(root,iter(adj[root]))]
        while stack:
            node,it=stack[-1]
            child=next(it,None)
            if child is not None:
                if child not in seen:
                    parent[child]=node; children[node]+=1
                    seen[child]=low[child]=clock; clock+=1
                    stack.append((child,iter(adj[child])))
                elif parent.get(node)!=child:
                    low[node]=min(low[node],seen[child])
                continue
            stack.pop()
            if node in parent:
                p=parent[node]; low[p]=min(low[p],low[node])
                if low[node]>=seen[p]: separated[p]+=1
    counts={n: (1+separated[n] if n in parent else children[n]) for n in nodes}
    return {n:count for n,count in counts.items() if count>1}


def articulation_points(nodes, edges):
    """All low-level articulation points, including ordinary corridor cuts."""
    return set(articulation_branch_counts(nodes,edges))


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


def previous_base_anchors(nodes, high, entities, *, layered=False):
    """Reuse sparse base anchors, not obsolete dense anchors on object replay.

    Preserve explicit portal thresholds even if their visual entity is removed;
    all other structural anchors of older maps are reselected.
    """
    existing = set(high.get("nodes", ())) & set(nodes)
    retained = (set(high.get("base_nodes", ())) & existing
                if high.get("anchor_policy")==SPARSE_DECISION_ANCHOR_POLICY else set())
    retained.update(n for n in existing if "portal" in nodes[n].get("roles", ()))
    retained.update(obj["threshold"] for obj in entities.values() if obj.get("threshold") in existing)
    return retained


def decision_graph(nodes, edges, entities, events_builder=None, *, region_anchors=None, mandatory_region_anchors=(),
                   core_landmarks=False, retained_base_anchors=(), sam31_landmarks=False,
                   additional_object_anchors=()):
    # Mandatory anchors cannot be suppressed by a score or Euclidean spacing.
    # Regional gateway anchors are selected from verified graph crossings.
    # Generated semantic spurs are not independently discovered structural
    # endpoints. Build base anchors on the original physical topology.
    base_geometry={n for n,row in nodes.items() if not row.get("generated_for_approach")}
    if len(base_geometry)<len(nodes) and core_landmarks:
        base_rows={n:{**nodes[n],"adjacent":[e for e in nodes[n]["adjacent"]
                   if edges[e]["to"] in base_geometry]} for n in base_geometry}
    else:
        base_geometry=set(nodes)
        base_rows=nodes
    branches=articulation_branch_counts(base_rows,edges)
    cuts=set(branches)
    junctions={n for n,count in branches.items() if count>=3}
    # Corridor cuts and ordinary endpoints stay in the physical graph.
    # Only a junction separating three or more branches is a structural choice.
    important=junctions | {n for n in mandatory_region_anchors if n in nodes} | {n for n in retained_base_anchors if n in nodes}
    # Portal and stair endpoints are mandatory even in loops, when they are
    # not articulation points. Keep both sides of every height-layer edge.
    for e in edges.values():
        if nodes[e["from"]].get("floor")!=nodes[e["to"]].get("floor"):
            important.update((e["from"],e["to"]))
    for ident,row in nodes.items():
        if "portal" in row["roles"] or row.get("elevation_connections"):
            important.add(ident)
        important.update(c["to"] for c in row.get("elevation_connections",[]))
    layered=region_anchors is not None
    for obj in entities.values():
        if obj.get("threshold") in nodes: important.add(obj["threshold"])
    gateways={}
    for e in edges.values():
        a,b=e["from"],e["to"]
        ra,rb=nodes[a].get("regions",[]),nodes[b].get("regions",[])
        if ra and rb and ra!=rb:
            key=tuple(sorted((ra[0],rb[0])))
            value=(e["length_m"],min(a,b),max(a,b))
            if value<gateways.get(key,(float("inf"),"","")): gateways[key]=value
    for _,a,b in gateways.values(): important.update((a,b))
    if layered:
        important.update(n for anchors in region_anchors.values() for n in anchors if n in nodes)
    base_nodes=set(important)
    object_nodes=set()

    # Maintain a representative in every component, without any metric
    # coverage radius or automatic spacing/endpoint promotions.
    remaining=set(nodes)
    while remaining:
        seed=min(remaining)
        part=set(graph_distances(nodes,edges,seed)[0])
        remaining-=part
        if not part&important:
            anchor=max(part&base_geometry or part,key=lambda n:(nodes[n].get("clearance_m",0),n))
            important.add(anchor); base_nodes.add(anchor)

    def coarse_targets(obj):
        # Offline multi-landing alternatives are local only. Preserve the old
        # primary and explicit semantic pins, so they cannot promote extra high
        # nodes or displace the existing coarse target. Legacy rows are unchanged.
        return {t["node"] for t in obj.get("targets",[])
                if t["node"] in nodes and t.get("approach_role")!="alternative"
                and t.get("approach_quality") in {None,"near"}}

    if not layered:
        object_nodes.update(n for obj in entities.values() for n in coarse_targets(obj))
        important.update(object_nodes)
    if layered:
        # Current detector maps use the ranked core vocabulary as the importance
        # policy. Historical maps retain the teacher-selected roles.
        # Reuse a mandatory anchor if possible; a landmark adds at most one.
        for obj in entities.values():
            targets=coarse_targets(obj)
            confirmed=obj.get("status") in {"confirmed","corrected","gpt_observed"}
            if core_landmarks:
                reliable=(obj.get("status")=="multi_view_detection" and
                          obj.get("detector_evidence",{}).get("tier")=="reliable" and
                          not obj.get("requires_gpt_confirmation",False))
                semantic_eligible=(is_core_review_category(obj.get("category")) and (confirmed or reliable)
                                   and not core_risk_needs_visual_review(obj,sam31=sam31_landmarks))
            else:
                semantic_eligible=obj.get("navigation_role")=="global_landmark" and confirmed
            eligible=(semantic_eligible and not obj.get("requires_instance_review") and bool(targets)
                      and (obj.get("position") is not None or obj.get("localization_mode") == "semantic_point_only_v1"))
            obj["navigation_role"]="global_landmark" if eligible else "local_object"
            obj["decision_anchor"]=None
            obj["coarse_anchor"]=None
            if eligible:
                anchor=min(targets,key=lambda n:(n not in important,
                    dist(obj["position"],nodes[n]["position"]) if obj["position"] is not None else 0.,-nodes[n].get("clearance_m",0),n))
                obj["decision_anchor"]=anchor
                important.add(anchor); object_nodes.add(anchor)
    # Directional alternatives participate in routing only after the primary
    # decision anchors are chosen. They must not become structural anchors.
    object_nodes.update(n for n in additional_object_anchors if n in nodes)
    important.update(object_nodes)
    for n,row in nodes.items():
        row.setdefault("navigation_attributes",{})["decision_anchor"]=n in important
        row.setdefault("topology_attributes",{})
    for n,row in nodes.items():
        row["topology_attributes"]["articulation_point"]=n in cuts
        row["topology_attributes"]["decision_junction"]=n in junctions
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
    if layered:
        # The multi-source graph distances cover even small objects. These are
        # coarse travel proxies, never semantic arrival positions.
        for obj in entities.values():
            targets=coarse_targets(obj)&owners.keys()
            if not targets:
                targets={t["node"] for t in obj.get("targets",[])
                         if t.get("approach_quality") in {"observation_only","candidate_near","candidate_fallback","fallback_visible"} and t.get("approach_role")=="primary"}&owners.keys()
            if obj["decision_anchor"] is not None:
                obj["coarse_anchor"]=obj["decision_anchor"]
            elif targets:
                nearest=min(targets,key=lambda n:(costs[n],owners[n],n))
                obj["coarse_anchor"]=owners[nearest]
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
    # Preserve the explicit full stair/ramp pair as a direct high-level
    # choice even if the Voronoi compression has intermediate decision nodes.
    flight_edges=qualified_flight_edges(nodes,edges)
    def add_elevation_edge(start,end,route,connection=None):
        points=route_points(edges,route)
        events=(events_builder(route,points) if events_builder else route_events(nodes,edges,entities,route,points))
        row={"from":start,"to":end,"geometry_edges":list(route),
             "length_m":sum(edges[e]["length_m"] for e in route),
             "from_regions":nodes[start]["regions"],"to_regions":nodes[end]["regions"],
             "clearance_m":min(edges[e]["clearance_m"] for e in route),"events":events,
             "description":"observed height transition"}
        if connection is not None:
            row["elevation_connector"]=connection["id"]
        info=route_elevation_summary(nodes,edges,route,points,flight_edges=flight_edges)
        if info:
            row["elevation"]=info
            row["description"]="observed elevation passage"
        high_edges[f"{start}>{end}"]=row
    for eid,e in edges.items():
        if nodes[e["from"]].get("floor")!=nodes[e["to"]].get("floor"):
            add_elevation_edge(e["from"],e["to"],[eid])
    for start,node in nodes.items():
        for c in node.get("elevation_connections",[]):
            add_elevation_edge(start,c["to"],c["geometry_edges"],c)
    return {"nodes":sorted(important),"edges":high_edges,
            "base_nodes":sorted(base_nodes),"object_nodes":sorted(object_nodes),
            "anchor_policy":SPARSE_DECISION_ANCHOR_POLICY}



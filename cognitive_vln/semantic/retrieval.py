"""Five-part evidence input for a small frozen language ranker."""
from collections import Counter
from math import dist

import numpy as np

from ..habitat import direction, signed_turn
from ..pipeline.point_landmarks import point_only
from ..pipeline.world import vector
from ..mapping.semantic import concepts
from ..mapping.stair_graph import route_elevation_summary
from .portal_review import portal_names_at, structural_door_hints
from .semantic_atoms import relevant_features
from .task_query import retrieve, matches_target, canonical, region_matches


IGNORED=set(("a an the and or of with next near to into in on go walk move head stop wait turn right left there "
             "continue until for your you room at from then along past after before is end pass through").split())


def keywords(text):
    return {w for w in concepts(text) if w not in IGNORED}


def concise_events(events,instruction,other_candidates):
    terms=keywords(instruction)
    structural={"cross_portal","enter_region","turn","elevation_transition"}
    ranked=[]
    for e in events:
        signature=(e["type"],e["label"])
        topical=len(keywords(e["label"]) & terms) or bool(e.get("attributes")) or bool(e.get("features"))
        different=other_candidates[signature]<=1
        if topical or e["type"] in structural or different and e["type"] in {"approach_landmark"}:
            ranked.append(e)
    # Preserve the shortest distinct discriminator when no instruction-specific event exists.
    if not ranked and events:
        ranked=[events[0]]
    return ranked


def direction_to(point,forward,target):
    if dist(point,target)<.15:
        return "here"
    return direction(signed_turn(forward,vector(point,target)))


def local_map(planner,anchor,point,forward,compact):
    if anchor is None:
        return []
    output=[]
    for eid in planner.nodes[anchor]["adjacent"]:
        if eid in planner.blocked:
            continue
        edge=planner.edges[eid]
        end=edge["to"]
        place=planner.place(end)
        nxt=next((q for q in edge["path"][1:] if dist(point,q)>.27),edge["path"][-1])
        exits=planner.access(end)
        entry={"node":end,"direction":direction_to(point,forward,nxt),"m":round(edge["length_m"],2),
               "region":[planner.regions[r]["label"] for r in place["regions"]],
               "nearby_targets":place["targets"],
               "nearby_doors":[planner.entities[e]["name"] for e in planner.adjoining.get(end,[])]+portal_names_at(planner.data,end),
               "onward":exits[:2] if compact else exits}
        vertical=route_elevation_summary(planner.nodes,planner.edges,[eid],edge["path"],flight_edges=planner.flight_edges)
        if vertical: entry["elevation"]=vertical
        elif planner.nodes[anchor].get("floor")!=planner.nodes[end].get("floor"):
            entry["height_change_m"]=round(planner.nodes[end]["position"][1]-planner.nodes[anchor]["position"][1],3)
        output.append(entry)
    for c in planner.flight_connections.get(anchor,[]):
        if any(e in planner.blocked for e in c["geometry_edges"]):
            continue
        end=c["to"];path=[p for e in c["geometry_edges"] for p in planner.edges[e]["path"]]
        vertical=route_elevation_summary(planner.nodes,planner.edges,c["geometry_edges"],path,flight_edges=planner.flight_edges)
        if not vertical:
            continue
        entry={"node":end,"direction":direction_to(point,forward,next((q for q in path if dist(point,q)>.27),path[-1])),
               "m":round(sum(planner.edges[e]["length_m"] for e in c["geometry_edges"]),2),
               "region":[planner.regions[r]["label"] for r in planner.nodes[end]["regions"]],
               "elevation":vertical,"source":"paired_elevation_connector"}
        if not any(r["node"]==end for r in output):
            output.append(entry)
        else:
            next(r for r in output if r["node"]==end).update(source="paired_elevation_connector",elevation=entry["elevation"])
    return output


def environment(planner,anchor,point,forward,compact):
    if anchor is None:
        return {"node":None,"region":"unmapped","nearby":[],"map_visibility":[],"doors":[],"relations":[]}
    current=planner.nodes[anchor]
    associated=set(current["entities"]) | set(current.get("observation_entities",[]))
    close,visible,doors=[],[],[]
    for eid,obj in planner.entities.items():
        p=obj["position"]
        if p is None:
            continue
        ground=[p[0],point[1],p[2]]
        distance=dist(point,ground)
        if distance>3. or (not point_only(obj) and abs(p[1]-point[1])>2.):
            continue
        item={"id":eid,"label":obj["name"],"side":direction_to(point,forward,ground),"m":round(distance,2)}
        targets=obj["targets"]
        approachable=any(t.get("approach_quality") in {None,"near"} and
                         dist(point,planner.nodes[t["node"]]["position"])<=.95 for t in targets)
        if approachable:
            if point_only(obj):
                close.append(dict(item,relation="near_point_estimate",requires_visual_confirmation=True))
            else:
                close.append(dict(item,relation="near_verified_approach"))
        views=any(x["node"]==anchor for x in obj.get("views",[]))
        if eid in associated and views:
            visible.append(dict(item,relation="seen_from_map_viewpoint"))
        if obj["threshold"] and dist(point,planner.nodes[obj["threshold"]]["position"])<=3.:
            doors.append(dict(item,to=[planner.regions[r]["label"] for r in obj["connections"]]))
    doors.extend(structural_door_hints(planner,anchor,point,forward,direction_to))
    order=lambda row:(row["m"],row["id"])
    close.sort(key=order); visible.sort(key=order); doors.sort(key=order)
    if compact:
        close,visible,doors=close[:4],visible[:3],doors[:4]
    included={row["id"] for row in close+visible+doors}|set(current["regions"])
    relations=[]
    for rel in planner.data["semantic"]["relations"].values():
        if rel["subject"] in included or rel["object"] in included:
            names=lambda k:planner.entities.get(k,planner.regions.get(k,{})).get("name",
                      planner.regions.get(k,{}).get("label",k))
            bracket={"subject":names(rel["subject"]),"relation":rel["type"],"object":names(rel["object"])}
            if rel.get("towards"):
                bracket["towards"]=names(rel["towards"])
            relations.append(bracket)
    result={"node":anchor,"region":[planner.regions[r]["label"] for r in current["regions"]] or ["unknown"],
            "nearby":close,**({} if getattr(planner,"compact_map",False) else {"map_visibility":visible}),"doors":doors,"relations":relations[:4] if compact else relations}
    connections=planner.flight_connections.get(anchor,[])
    if connections:
        result["elevation_connections"]=[{k:c[k] for k in ("to","direction","height_change_m","kind")} for c in connections]
    if len(planner.floors)>1 or connections:
        result["height_m"]=round(point[1],2)
        result["height_layer"]=current.get("floor")
    return result


def local_offset(point,forward,other):
    left=np.array([forward[2],0.,-forward[0]])
    delta=vector(point,other)
    return {"forward_m":round(float(np.dot(delta,forward)),2),
            "left_m":round(float(np.dot(delta,left)),2)}


def history_window(movements, recent_count, earlier_count):
    """Chronological factual receipts: bounded samples of older history plus recent detail."""
    split=max(0,len(movements)-recent_count)
    earlier=[(i,row) for i,row in enumerate(movements[:split])
             if row["moved_m"]>0 or row["events"] or row["regions"]]
    if earlier_count<=0:
        earlier=[]
    elif len(earlier)>earlier_count:
        indexes=[round(i*(len(earlier)-1)/(earlier_count-1)) for i in range(earlier_count)] if earlier_count>1 else [0]
        earlier=[earlier[i] for i in indexes]
    return [(i,row,True) for i,row in earlier]+[(i,row,False) for i,row in enumerate(movements[split:],split)]


def relevant_queries(planner, anchor, candidates, task_queries, limit=3):
    """Select bounded map evidence by actual position and offered routes, not guessed progress."""
    ids=set(planner.nodes[anchor]["entities"]) if anchor else set()
    regions=set(planner.nodes[anchor]["regions"]) if anchor else set()
    for option in candidates:
        ids.update(e["entity"] for e in option["evidence"] if "entity" in e)
        ids.update(e["entity"] for e in option.get("destination",{}).get("targets",[]) if "entity" in e)
        regions.update(option.get("regions",[]))
        regions.update(e["region"] for e in option["evidence"] if "region" in e)
    matched=[]
    for q in task_queries["route_targets"]:
        if q["kind"]=="object":
            relevant=any(matches_target(q,planner.entities[eid],planner.regions,relaxed=True)
                         for eid in ids if eid in planner.entities)
        else:
            relevant=any(region_matches(q["category"],planner.regions[rid])
                         for rid in regions if rid in planner.regions)
        if relevant:
            matched.append(q)
    # Keep final-goal evidence available, while giving local route cues most of the budget.
    goals=task_queries["goal_targets"]
    return [*matched[:max(0,limit-min(1,len(goals)))],*goals][:limit]


def decision_input(planner,anchor,point,forward,candidates,history,instruction,mode,level):
    if mode not in {"full","compact"}:
        raise ValueError("unsupported evidence representation")
    compact=mode=="compact"
    task_queries=planner.task_queries or {"route_targets":[],"goal_targets":[]}
    queries=[*task_queries["route_targets"],*task_queries["goal_targets"]]
    # Relevance uses indexed atomic facts retrieved by the text encoder.
    query_terms=" ".join(w for q in queries for w in [q["category"],q["region"],*q["references"],*q["attributes"].values()])
    terms=keywords(query_terms)
    def attributes(obj):
        if not queries:
            return obj.get("attributes",{})
        relevant=[q for q in queries if matches_target(q,obj,planner.regions,relaxed=True)]
        keys={k for q in relevant for k in q["attributes"]}
        return {k:v for k,v in obj.get("attributes",{}).items() if canonical(k) in keys or (relevant and not keys)}
    def qualify_event(event):
        row=dict(event)
        if event.get("entity") in planner.entities:
            attrs=attributes(planner.entities[event["entity"]])
            if attrs:
                row["attributes"]=attrs
        if event.get("region") in planner.regions:
            features=relevant_features(planner.regions[event["region"]],query_terms)
            if features:
                row["features"]=features
        return row
    def qualify_target(target):
        row=dict(target)
        entity=target.get("entity",target.get("id"))
        if entity in planner.entities:
            attrs=attributes(planner.entities[entity])
            if attrs:
                row["attributes"]=attrs
        return row
    index=Counter((e["type"],e["label"]) for r in candidates for e in r["evidence"])
    all_options=[]
    for option in candidates:
        row={"id":option["id"],"action":option["kind"],"goal":option["goal"]}
        if option["kind"]=="stop":
            row["meaning"]="Finish at the current position if the instruction is complete"
            row["current_position_observations"]=[qualify_target(t) for t in option["stop_evidence"]]
        elif option["kind"]=="replan":
            row["meaning"]="Reject these choices and regenerate alternatives"
        elif option["kind"]=="scan":
            row["meaning"]="Rotate in place to inspect a new real camera view for the missing landmark"
        else:
            events=[qualify_event(e) for e in option["evidence"]]
            if level=="region_topology":
                events=[e for e in events if e["type"] in {"enter_region","cross_portal","turn","elevation_transition"} or
                        bool(keywords(e["label"])&terms) or e.get("attributes") or e.get("features")]
            if compact:
                events=concise_events(events,query_terms,index)
            dest=option["destination"]
            row.update(start_heading=option["direction"],distance_m=round(option["distance_m"],2),
                       region=[planner.regions[r]["label"] for r in option["regions"]],
                       node_roles=dest.get("roles", []), at_destination=[qualify_target(t) for t in dest["targets"]], events=events,
                       onward=option["onward"][:2] if compact else option["onward"])
            details={rid:relevant_features(planner.regions[rid],query_terms) for rid in option["regions"]}
            if any(details.values()):
                row["region_features"]={rid:f for rid,f in details.items() if f}
            if option.get("region_goal"):
                row["region_gateway"]=True
            if option.get("elevation"):
                row["elevation"]=option["elevation"]
            if dest.get("elevation_connections"):
                row["connected_elevation_anchors"]=dest["elevation_connections"]
            distinctions=[e["label"] for e in events if index[e["type"],e["label"]]==1]
            if distinctions:
                row["distinctive_cues"]=list(dict.fromkeys(distinctions))[:3 if compact else 7]
            if level=="fine":
                row["destination_offset"]=local_offset(point,forward,option["path"][-1])
        all_options.append(row)
    live_history=[]
    count=planner.cfg["history_compact"] if compact else planner.cfg["history_full"]
    for i,row,earlier in history_window(history["movements"],count,4 if compact else 8):
        events=[qualify_event(e) for e in row["events"]]
        if (compact or earlier) and queries:
            events=[e for e in events if e["type"] in {"cross_portal","enter_region","turn","elevation_transition"} or
                    bool(keywords(e["label"])&terms) or e.get("attributes") or e.get("features")]
        if earlier and len(events)>6:
            events=events[:3]+events[-3:]
        live_history.append({"scope":"sampled_earlier" if earlier else "recent","receipt_index":i,
                             "nodes":row["nodes"] if not (compact or earlier) or len(row["nodes"])<=2 else
                             [row["nodes"][0],row["nodes"][-1]],
                             "regions":[planner.regions[r]["label"] for r in row["regions"]],
                             "events":events,"result":row["result"],"target":row["target"],"moved_m":row["moved_m"]})
    now=environment(planner,anchor,point,forward,compact or level=="region_topology")
    now["decision_resolution"]=level
    selected_queries=relevant_queries(planner,anchor,candidates,task_queries)
    if selected_queries:
        now["task_landmarks"]=retrieve(planner,selected_queries)
    for key in ("nearby","map_visibility","doors"):
        if key in now:now[key]=[qualify_target(t) for t in now[key]]
    if anchor:
        details={rid:relevant_features(planner.regions[rid],query_terms) for rid in planner.nodes[anchor]["regions"]}
        if any(details.values()):
            now["region_features"]={rid:f for rid,f in details.items() if f}
    if planner.search_state:
        now["target_search"]=planner.search_state
        if planner.search_state["state"]=="not_yet_grounded":
            now["mapped_regions"]=[{"id":rid,"label":r["label"],"category":r["category"],
                                     "features":r.get("features",[])} for rid,r in planner.regions.items() if r["anchors"]]
    if not any(o["kind"] in {"known","local"} for o in candidates):
        now["movement_options"]="No movement is currently verified. REPLAN can request a wider search."
    network=local_map(planner,anchor,point,forward,compact or level=="region_topology")
    if level=="region_topology":
        regions=set(r for o in candidates for r in o.get("regions",[]))
        if anchor:
            regions.update(planner.nodes[anchor]["regions"])
        connections=[r for r in planner.data["semantic"]["relations"].values() if r["type"]=="connected_by_door"]
        relevant=[r for r in connections if r["subject"] in regions or r["object"] in regions]
        now["region_network"]=[
            {"from":planner.regions[r["subject"]]["label"],"to":planner.regions[r["object"]]["label"],
             "door":(planner.data["semantic"]["portals"][r["portal"]]["kind"] if r.get("portal") in planner.data["semantic"].get("portals",{}) else planner.entities[r["via"]]["name"])}
            for r in relevant or connections]
        if not relevant:
            now["region_network_scope"]="map context; connection from this position is unverified"
        if not network:
            network=[
                {"node":r["goal"],"direction":r["direction"],"m":round(r["distance_m"],2),
                 "source":"verified short segment from live depth" if r["kind"]=="local" else "mapped route",
                 "region":[planner.regions[k]["label"] for k in r["regions"]]}
                for r in candidates if r["kind"] in {"local","known"}]
    elif level=="fine":
        for row in now["nearby"]:
            row["object_offset"]=local_offset(point,forward,planner.entities[row["id"]]["position"])
        for edge in network:
            edge["node_offset"]=local_offset(point,forward,planner.nodes[edge["node"]]["position"])
    return {"instruction":instruction,"environment":now,
            "history":live_history,"local_topology":network,
            "candidates":all_options}


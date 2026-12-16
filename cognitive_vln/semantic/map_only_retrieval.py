"""Five-part frozen-map evidence pack, with explicit semantic trust."""
from collections import Counter
from math import dist
import re

import numpy as np

from ..habitat import direction, signed_turn
from ..pipeline.world import vector
from ..mapping.semantic import concepts
from .portal_review import portal_names_at, structural_door_hints
from .semantic_atoms import GENERIC, REGION_NAMING_PROTOCOL, relevant_features
from .evidence_trust import usable_object, semantic_hint, object_trust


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
        topical=len(keywords(e["label"]) & terms)
        different=other_candidates[signature]<=1
        if topical or e["type"] in structural or different and e["type"]=="approach_landmark":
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
        output.append({"node":end,"direction":direction_to(point,forward,nxt),"m":round(edge["length_m"],2),
                       "region":[planner.regions[r]["label"] for r in place["regions"]],
                       "nearby_targets":place["targets"],
                       "nearby_doors":[planner.entities[e]["name"] for e in planner.adjoining.get(end,[])]+portal_names_at(planner.data,end),
                       "onward":exits[:2] if compact else exits})
    return output


def scoped_events(planner, events):
    return [e for e in events if "entity" not in e or (
            e["entity"] in planner.entities and object_trust(planner.entities[e["entity"]]) not in {"possible","rejected"}
            and (not getattr(planner,"layered_landmarks",False) or e["type"]=="cross_portal" or
                 e["entity"] in planner.active_entity_ids))]


def environment(planner,anchor,point,forward,compact):
    if anchor is None:
        return {"node":None,"region":"unmapped","nearby":[],"map_visibility":[],"doors":[],"relations":[]}
    current=planner.nodes[anchor]
    associated=set(current["entities"])
    close,visible,doors=[],[],[]
    for eid,obj in planner.entities.items():
        if not usable_object(obj,getattr(planner,"possible_target_ids",()),eid):
            continue
        p=obj["position"]
        if obj.get("localization_mode") == "semantic_point_only_v1":
            targets=[t for t in obj.get("targets",[]) if t["node"] in planner.nodes
                     and t["kind"]=="near_landmark"]
            if targets:
                t=min(targets,key=lambda t:dist(point,planner.nodes[t["node"]]["position"]))
                gap=dist(point,planner.nodes[t["node"]]["position"])
                if gap<=.95 and (not getattr(planner,"layered_landmarks",False) or
                    any(e==eid for e,_ in planner.decision_targets.get(t["node"],[]))):
                    close.append({"id":eid,"label":obj["name"],"side":"unknown",
                        "m":round(gap,2),"distance_is_approach_node":True,
                        "relation":"near_point_approach",**semantic_hint(obj)})
            if eid in associated and any(v["node"]==anchor for v in obj.get("views",[])):
                visible.append({"id":eid,"label":obj["name"],"side":"unknown",
                    "m":round(dist(point,current["position"]),2),"distance_is_viewpoint":True,
                    "relation":"seen_from_map_viewpoint",**semantic_hint(obj)})
            continue
        if p is None:
            continue
        ground=[p[0],point[1],p[2]]
        distance=dist(point,ground)
        if distance>3. or abs(p[1]-point[1])>2.:
            continue
        item={"id":eid,"label":obj["name"],"side":direction_to(point,forward,ground),"m":round(distance,2)}
        item.update(semantic_hint(obj))
        targets=obj["targets"]
        approachable=any(t.get("approach_quality") in {None,"near"} and
                         dist(point,planner.nodes[t["node"]]["position"])<=.95 and
                         (not getattr(planner,"layered_landmarks",False) or
                          any(e==eid for e,_ in planner.decision_targets.get(t["node"],[]))) for t in targets)
        if approachable:
            close.append(dict(item,relation="near_verified_approach"))
        views=any(x["node"]==anchor for x in obj.get("views",[]))
        if eid in associated and views and (not getattr(planner,"layered_landmarks",False) or
                eid in planner.active_entity_ids or distance<=planner.local_object_activation_m and not targets):
            visible.append(dict(item,relation="seen_from_map_viewpoint"))
        if obj["threshold"] and dist(point,planner.nodes[obj["threshold"]]["position"])<=3.:
            doors.append(dict(item,to=[planner.regions[r]["label"] for r in obj["connections"]]))
    doors.extend(structural_door_hints(planner,anchor,point,forward,direction_to))
    order=lambda row:("status" in row,row["m"],row["id"])
    close.sort(key=order); visible.sort(key=order); doors.sort(key=order)
    if compact:
        close,visible,doors=close[:4],visible[:3],doors[:4]
    included={row["id"] for row in close+visible+doors}|set(current["regions"])
    relations=[]
    for rel in planner.data["semantic"]["relations"].values():
        if any(k in planner.entities and object_trust(planner.entities[k]) in {"possible","rejected"}
               for k in (rel["subject"],rel["object"],rel.get("towards"))):
            continue
        if getattr(planner,"layered_landmarks",False) and any(
                k in planner.entities and k not in included and k not in planner.active_entity_ids
                for k in (rel["subject"],rel["object"])):
            continue
        if rel["subject"] in included or rel["object"] in included:
            names=lambda k:planner.entities.get(k,planner.regions.get(k,{})).get("name",
                      planner.regions.get(k,{}).get("label",k))
            bracket={"subject":names(rel["subject"]),"relation":rel["type"],"object":names(rel["object"])}
            if rel.get("towards"):
                bracket["towards"]=names(rel["towards"])
            relations.append(bracket)
    return {"node":anchor,"region":[planner.regions[r]["label"] for r in current["regions"]] or ["unknown"],
            "nearby":close,**({} if getattr(planner,"compact_map",False) else {"map_visibility":visible}),"doors":doors,"relations":relations[:4] if compact else relations}


def local_offset(point,forward,other):
    left=np.array([forward[2],0.,-forward[0]])
    delta=vector(point,other)
    return {"forward_m":round(float(np.dot(delta,forward)),2),
            "left_m":round(float(np.dot(delta,left)),2)}


def atomic_region_names(planner):
    return planner.data.get("source",{}).get("region_naming_protocol")==REGION_NAMING_PROTOCOL


def decision_input(planner,anchor,point,forward,candidates,history,instruction,mode,level):
    if mode not in {"full","compact"}:
        raise ValueError("unsupported evidence representation")
    compact=mode=="compact"
    terms=keywords(instruction)
    atomic=atomic_region_names(planner)
    included_regions=set()
    events_by_id={r["id"]:scoped_events(planner,r["evidence"]) for r in candidates}
    index=Counter((e["type"],e["label"]) for events in events_by_id.values() for e in events)
    all_options=[]
    for option in candidates:
        row={"id":option["id"],"action":option["kind"],"goal":option["goal"]}
        if option["kind"]=="stop":
            row["meaning"]="Finish at the current position if the instruction is complete"
            # The distance is to the approach node, not to the object itself.
            # Keep it for planner proximity checks and raw diagnostics only.
            row["current_position_observations"]=[
                {k:v for k,v in fact.items() if k!="distance_m"}
                for fact in option["stop_evidence"]]
        elif option["kind"]=="replan":
            row["meaning"]="Reject these choices and regenerate alternatives"
        else:
            events=events_by_id[option["id"]]
            if level=="region_topology":
                events=[e for e in events if e["type"] in {"enter_region","cross_portal","turn","elevation_transition"} or
                        bool(keywords(e["label"])&terms)]
            if compact:
                events=concise_events(events,instruction,index)
            dest=option["destination"]
            row.update(start_heading=option["direction"],distance_m=round(option["distance_m"],2),
                       region=[planner.regions[r]["label"] for r in option["regions"]],
                       node_roles=dest.get("roles", []), at_destination=dest["targets"], events=events,
                       onward=option["onward"][:2] if compact else option["onward"])
            if atomic:
                row["region_ids"]=option["regions"]
                included_regions.update(option["regions"])
                included_regions.update(e["region"] for e in events if e.get("region") in planner.regions)
                included_regions.update(e["region"] for e in row["onward"] if e.get("region") in planner.regions)
            hints=getattr(planner,"coarse_object_hints",{}).get(option["goal"])
            if hints:
                row["coarse_target_hints"]=hints
            if option.get("elevation"):
                row["elevation"]=option["elevation"]
            if option.get("region_goal"):
                row["region_gateway"]=True
            distinctions=[e["label"] for e in events if index[e["type"],e["label"]]==1]
            if distinctions:
                row["distinctive_cues"]=list(dict.fromkeys(distinctions))[:3 if compact else 7]
            if level=="fine":
                row["destination_offset"]=local_offset(point,forward,option["path"][-1])
        all_options.append(row)
    live_history=[]
    count=planner.cfg["history_compact"] if compact else planner.cfg["history_full"]
    for row in history["movements"][-count:]:
        events=scoped_events(planner,row["events"])
        if compact:
            events=[e for e in events if e["type"] in {"cross_portal","enter_region","turn","elevation_transition"} or
                    bool(keywords(e["label"])&keywords(instruction))]
        live_history.append({"nodes":row["nodes"] if not compact or len(row["nodes"])<=2 else
                             [row["nodes"][0],row["nodes"][-1]],
                             "regions":[planner.regions[r]["label"] for r in row["regions"]],
                             "events":events,"result":row["result"],"target":row["target"],"moved_m":row["moved_m"]})
        if atomic:
            live_history[-1]["region_ids"]=row["regions"]
            included_regions.update(row["regions"])
            included_regions.update(e["region"] for e in events if e.get("region") in planner.regions)
    now=environment(planner,anchor,point,forward,compact or level=="region_topology")
    now["decision_resolution"]=level
    if not any(o["kind"] in {"known","local"} for o in candidates):
        now["movement_options"]="No movement is currently verified. REPLAN can request a wider search."
    network=local_map(planner,anchor,point,forward,compact or level=="region_topology")
    if level=="region_topology":
        regions=set(r for o in candidates for r in o.get("regions",[]))
        if anchor:
            regions.update(planner.nodes[anchor]["regions"])
        # A door is an optional visual description of an existing crossing,
        # not the source of connectivity. Deduplicate a passage and its door.
        geometric=(getattr(planner,"layered_landmarks",False) or
                   bool(planner.data.get("source",{}).get("region_refinement_protocol")))
        if geometric:
            by_pair={}
            for r in planner.data["semantic"]["relations"].values():
                if r["type"] not in {"connected_passage","connected_by_door"} or not r.get("edges"):
                    continue
                pair=tuple(sorted((r["subject"],r["object"])))
                if pair not in by_pair or r["type"]=="connected_by_door":
                    by_pair[pair]=r
            connections=list(by_pair.values())
        else:
            connections=[r for r in planner.data["semantic"]["relations"].values() if r["type"]=="connected_by_door"]
        relevant=[r for r in connections if r["subject"] in regions or r["object"] in regions]
        now["region_network"]=[
            {"from":planner.regions[r["subject"]]["label"],"to":planner.regions[r["object"]]["label"],
             **({"door":planner.data["semantic"]["portals"][r["portal"]]["kind"]} if r.get("portal") in planner.data["semantic"].get("portals",{}) else
                {"door":planner.entities[r["via"]]["name"]} if r["type"]=="connected_by_door" and r.get("via") in planner.entities and
                    object_trust(planner.entities[r["via"]]) not in {"possible","rejected"} else
                {"connection":"verified passage"})}
            for r in relevant or connections]
        if atomic:
            for row,relation in zip(now["region_network"],relevant or connections):
                row.update(from_id=relation["subject"],to_id=relation["object"])
                included_regions.update((relation["subject"],relation["object"]))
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
    if atomic:
        current=planner.nodes[anchor]["regions"] if anchor else []
        now["region_ids"]=current
        included_regions.update(current)
        for row in network:
            if row["node"] in planner.nodes:
                row["region_ids"]=planner.nodes[row["node"]]["regions"]
                included_regions.update(row["region_ids"])
            included_regions.update(e["region"] for e in row.get("onward",[]) if e.get("region") in planner.regions)
        # Keep observed distinctions separate from names and emit once per relevant
        # physical region, even if many candidates refer to that region.
        counts=Counter(r["category"] for r in planner.regions.values())
        details={}
        for rid in sorted(included_regions):
            region=planner.regions[rid]
            features=(region.get("features",[]) if counts[region["category"]]>1
                      else relevant_features(region,instruction))
            if features:
                details[rid]=features
        if details:
            now["region_features"]=details
        groups=planner.data["semantic"].get("region_groups",{})
        visible={gid for gid,g in groups.items() if set(g["leaf_regions"])&included_regions}
        if visible:
            now["region_hierarchy"]={gid:{"name":groups[gid]["category"],
                "children":[c for c in groups[gid]["children"] if c in included_regions or c in visible]}
                for gid in sorted(visible)}
    payload={"instruction":instruction,"environment":now,
             "history":live_history,"local_topology":network,
             "candidates":all_options}
    return payload

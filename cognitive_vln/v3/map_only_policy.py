"""Frozen-map navigation policy, separate from the extended policy."""
import json
from math import isfinite

from ..v2.geometry import edge_route, graph_distances
from ..v2.semantic import SPARSE_DECISION_ANCHOR_POLICY

from .ordered_retrieval import instruction_mentions, encountered_mentions
from .evidence_trust import object_trust, semantic_hint
from .approach_refine import verified_near_target


def matched_target_ids(entities, instruction):
    return {eid for m in instruction_mentions(instruction,entities) for eid in m["objects"]}


def cached_mentions(planner, instruction):
    """Frozen map: match the instruction once, update spatial rank each decision."""
    if getattr(planner,"_mention_instruction",None)!=instruction:
        groups=getattr(planner,"data",{}).get("semantic",{}).get("region_groups",{})
        planner._instruction_mentions=instruction_mentions(instruction,planner.entities,planner.regions,groups)
        planner._mention_instruction=instruction
    return planner._instruction_mentions


def sparse_local_waypoint(planner, obj, targets, proxy, goals, distances, current):
    """After coarse travel, expose one existing low-level transit point.

    The object is still outside local activation, so this is only a travel
    hint, never an approach or STOP fact. Do not promote it to the high graph.
    """
    if (goals is None or distances is None or
            getattr(planner,"data",{}).get("decision_graph",{}).get("anchor_policy")!=SPARSE_DECISION_ANCHOR_POLICY):
        return proxy
    reachable=[t["node"] for t in targets if t["node"] in goals]
    if not reachable:
        return proxy
    target=min(reachable,key=lambda n:(goals[n][0],n))
    distance,anchor,parents=goals[target]
    # Only switch near the coarse proxy, in the destination region, or when
    # already closer to the landing than the proxy (avoid walking backwards).
    in_region=current in planner.nodes and obj.get("region") in planner.nodes[current].get("regions",[])
    if not in_region and distances.get(proxy,float("inf"))>planner.local_object_activation_m:
        from_proxy,_=graph_distances(planner.nodes,planner.edges,proxy,planner.blocked)
        if target in from_proxy and distance>=from_proxy[target]:
            return proxy
    route=edge_route(planner.edges,parents,target)
    travelled=distance-sum(planner.edges[e]["length_m"] for e in route)
    candidates=[]
    for eid in route:
        edge=planner.edges[eid]
        travelled+=edge["length_m"]
        node=edge["to"]
        if node in goals and node!=current and node!=target:
            candidates.append((travelled,node))
    # The furthest station within the normal local travel range advances
    # toward the object. If there is no such station, reuse the first existing
    # route station; a single checked edge may itself exceed that range.
    local=[(cost,node) for cost,node in candidates if cost<=planner.local_object_activation_m]
    if local:
        return max(local)[1]
    if candidates:
        return candidates[0][1]
    # Direct verified edge to the landing: expose only a transit hint until
    # it actually enters local activation.
    return target if route else proxy


def nearer_coarse_approach(planner, obj, targets, goals, distances, current):
    """Offer one closer verified high-level approach, without moving the map anchor.

    Only a trusted global landmark may expose a second coarse destination.
    Distances come from the existing unblocked graph search, not straight-line
    proximity. Final route feasibility is still checked by mapped_routes().
    """
    if (goals is None or distances is None or
            obj.get("navigation_role") != "global_landmark" or
            object_trust(obj) not in {"verified", "reliable"}):
        return None
    fixed = obj.get("decision_anchor")
    if fixed not in planner.high:
        return None
    # The normal local retrieval already exposes nearby approaches.
    if any(t["node"] in distances and distances[t["node"]] <= planner.local_object_activation_m
           for t in targets if verified_near_target(t)):
        return None
    fixed_cost = goals[fixed][0] if fixed in goals else float("inf")
    eligible = []
    for t in targets:
        n = t["node"]
        if (n == fixed or n == current or n not in planner.high or n not in goals
                or n not in distances or not verified_near_target(t)):
            continue
        attrs = planner.nodes[n].get("navigation_attributes", {})
        if not attrs.get("can_stop", True) or not attrs.get("can_traverse", True):
            continue
        cost = goals[n][0]
        if isfinite(cost) and cost < fixed_cost:
            eligible.append((cost, n))
    return min(eligible)[1] if eligible else None


def query_anchors(self, instruction, *, goals=None, distances=None, current=None, history=None):
    """Retrieve every instruction mention in order, then by reachable distance.

    Keep one nearest option per still-relevant mention before its alternatives.
    Encountered mentions remain available as low-priority fallback; this is
    retrieval progress only, never a restriction on the model's STOP decision.
    """
    mentions=cached_mentions(self,instruction)
    encountered=encountered_mentions(mentions,self,current,history)
    groups=getattr(self,"data",{}).get("semantic",{}).get("region_groups",{})
    self.coarse_object_hints={}
    dynamic_coarse=[]
    regions=set(); nodes=set(); ordered=[]; pending=set(); audit=[]
    alternate_rows=[]; preferred_rows=[]
    def cost(n):
        if distances is not None:
            return distances.get(n,float("inf"))
        return goals[n][0] if goals is not None and n in goals else float("inf")
    def reachable(n):
        return distances is None or n in distances
    for index,m in enumerate(mentions):
        per_node={}
        preferences=set(m.get("preferred_regions",[]))
        preferred_nodes=set(); other_object_nodes=set()
        def add(n,d,object_region=None,*,is_object=False):
            if reachable(n):
                per_node[n]=min(d,per_node.get(n,float("inf")))
                if is_object and preferences:
                    (preferred_nodes if object_region in preferences else other_object_nodes).add(n)
        explicit=set(m["regions"])
        for gid in m["groups"]:
            explicit.update(groups[gid]["leaf_regions"])
            for n in groups[gid]["anchors"]: add(n,cost(n))
        for rid in m["regions"]:
            for n in self.regions[rid]["anchors"]: add(n,cost(n))
        regions.update(explicit)
        for eid in m["objects"]:
            obj=self.entities[eid]
            targets=obj.get("targets",[])
            if not targets:
                continue
            if obj.get("region"): regions.add(obj["region"])
            if getattr(self,"layered_landmarks",False):
                primary=[t for t in targets if t.get("approach_role")=="primary" and t.get("approach_quality") in {"candidate_near","candidate_fallback","fallback_visible"}]
                targets=primary or targets
                active={t["node"] for t in targets if any(ident==eid for ident,_ in self.decision_targets.get(t["node"],[]))}
                if active:
                    for n in active: add(n,cost(n),obj.get("region"),is_object=True)
                elif obj.get("coarse_anchor") in self.high:
                    proxy=sparse_local_waypoint(self,obj,targets,obj["coarse_anchor"],goals,distances,current)
                    # Rank the object by travel to its landing, not just the
                    # proximity of its coarse proxy, which may be far from it.
                    if distances is not None and not any(reachable(t["node"]) for t in targets): continue
                    if not reachable(proxy): continue
                    add(proxy,min((cost(t["node"]) for t in targets),default=cost(proxy)),
                        obj.get("region"),is_object=True)
                    hint={"object":obj["name"],"region":self.regions.get(obj.get("region"),{}).get("label","unknown"),
                          "meaning":"coarse travel waypoint toward object; not an object approach or arrival",**semantic_hint(obj)}
                    if hint not in self.coarse_object_hints.setdefault(proxy,[]):
                        self.coarse_object_hints[proxy].append(hint)
                # Keep the historical representative. A closer high-level
                # landing is merely another coarse candidate, never an arrival
                # fact or a change to the frozen graph.
                alternate=nearer_coarse_approach(self,obj,targets,goals,distances,current)
                if alternate is not None and alternate not in active and index not in encountered:
                    dynamic_coarse.append((index,cost(alternate),alternate))
                    hint={"object":obj["name"],"region":self.regions.get(obj.get("region"),{}).get("label","unknown"),
                          "meaning":"coarse travel waypoint toward object; not an object approach or arrival",**semantic_hint(obj)}
                    if hint not in self.coarse_object_hints.setdefault(alternate,[]):
                        self.coarse_object_hints[alternate].append(hint)
            else:
                for t in targets: add(t["node"],cost(t["node"]),obj.get("region"),is_object=True)
        ranked=sorted(per_node,key=lambda n:(per_node[n],cost(n),n))
        # Move a region-consistent object forward by at most one distance
        # rank. Preserve all distances, all candidates and topology anchors.
        # An erroneous room assignment cannot veto a real object.
        fallback_nodes=other_object_nodes-preferred_nodes
        if preferred_nodes and fallback_nodes:
            raw_rank={n:i for i,n in enumerate(ranked)}
            ranked.sort(key=lambda n:(raw_rank[n]-(n in preferred_nodes),n not in preferred_nodes,raw_rank[n]))
            alternatives=[n for n in ranked if n in fallback_nodes and (goals is None or n in goals)]
            alternate_rows.extend((index in encountered,k,index,per_node[n],n) for k,n in enumerate(alternatives))
            favored=[n for n in ranked if n in preferred_nodes and (goals is None or n in goals)]
            preferred_rows.extend((index in encountered,k,index,per_node[n],n) for k,n in enumerate(favored))
        nodes.update(ranked)
        if index not in encountered: pending.update(ranked)
        # Skip stations that cannot be offered as a move (e.g. current node)
        # when allocating the first candidate to each mention.
        offerable=[n for n in ranked if goals is None or n in goals]
        ordered.extend((index in encountered,k,index,per_node[n],n) for k,n in enumerate(offerable))
        audit.append({**m,"encountered_on_route":index in encountered,"ranked_nodes":ranked,
                      "ranked_distance_m":[round(per_node[n],3) if isfinite(per_node[n]) else None for n in ranked],
                      **({"region_consistent_nodes":[n for n in ranked if n in preferred_nodes],
                          "other_region_object_nodes":[n for n in ranked if n in fallback_nodes]} if preferences else {})})
    # Allocate a round to each mention before spending slots on repeated
    # instances. Within a round combine text order and reachable-distance
    # ranks (equal ordinal weight, no scene-specific metre thresholds).
    ranked_rows=[]
    for state in (False,True):
        for round_ in sorted({row[1] for row in ordered if row[0]==state}):
            rows=[row for row in ordered if row[:2]==(state,round_)]
            by_order={row:i for i,row in enumerate(sorted(rows,key=lambda r:(r[2],r[3],r[4])))}
            by_distance={row:i for i,row in enumerate(sorted(rows,key=lambda r:(r[3],r[2],r[4])))}
            ranked_rows.extend(sorted(rows,key=lambda r:(by_order[r]+by_distance[r],by_order[r])))
    self.objective_node_priority=list(dict.fromkeys(row[-1] for row in ranked_rows))
    self.pending_objective_nodes=pending or nodes
    # A later destination can be reached directly in one valid route. Keep a
    # separate breadth slot for the last mapped mention, not a last-clause
    # filter: this is an alternative, never a prescribed final action.
    self.late_mention_nodes=next((row["ranked_nodes"] for row in reversed(audit) if row["ranked_nodes"]),[]) if len(audit)>1 else []
    self.region_hint_preferred=list(dict.fromkeys(row[-1] for row in sorted(preferred_rows)))
    self.region_hint_alternatives=list(dict.fromkeys(row[-1] for row in sorted(alternate_rows)))
    # Separate from original retrieval priority and resolution. Navigation may
    # append one extra checked candidate, without displacing rule/Blink actions.
    self.dynamic_coarse_candidates=list(dict.fromkeys(row[2] for row in sorted(dynamic_coarse)))
    self.target_retrieval={"mentions":audit,"ordered_candidate_nodes":self.objective_node_priority,
                           "later_mention_alternatives":self.late_mention_nodes,
                           "region_hint_preferred":self.region_hint_preferred,
                           "region_hint_alternatives":self.region_hint_alternatives,
                           **({"dynamic_coarse_candidates":self.dynamic_coarse_candidates}
                              if self.dynamic_coarse_candidates else {})}
    return regions,nodes


def rank(worker, payload, options, image, *, wide=False):
    if not image:
        raise ValueError("current RGB is required")
    ids = [row["id"] for row in options]
    request = {
        "ids": ids,
        "system": ("Select one action letter to follow the indoor instruction. Use the current context, "
                   "executed history, routes, and current RGB. A possible object is an unconfirmed clue, not proof "
                   "of arrival; use current RGB to resolve it. An observe_landmark is a distant view, not an approach or arrival. A candidate_landmark is a reachable waypoint with unverified object visibility; confirm it using current RGB before deciding arrival. "
                   "Choose STOP if you judge that the instruction is complete "
                   "at the current position, or REPLAN to request different executable options."),
        "prompt": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))+"\nBest letter:",
    }
    request["image"]=image
    # A single Qwen call decides every action, including STOP and REPLAN.
    if wide and any(label not in tuple("ABCDEFGHIJKLMNOP") for label in ids):
        # Experimental full-list mode only. Every code is one tokenizer token.
        request["wide_action_ids"] = True
        request["system"] = request["system"].replace("one action letter", "one exact action identifier")
        request["prompt"] = request["prompt"].removesuffix("Best letter:") + "Best identifier:"
    out=worker.call(request)
    logits=out["scores"]
    if set(logits)!=set(ids) or not all(map(isfinite,logits.values())):
        raise ValueError("invalid Qwen response")
    selected=max(ids,key=logits.__getitem__)
    return selected, {"mode":"qwen_logits","input":request,"rule":"raw_logit_argmax",**out}

"""Historical map-only navigation policy, separate from the extended policy."""
import json
import re
from math import isfinite

from .map_only_retrieval import keywords
from .semantic_atoms import GENERIC, REGION_NAMING_PROTOCOL
from .evidence_trust import object_trust, semantic_hint


def shares_concept(text, label):
    return bool(keywords(text) & keywords(label))


def terminal_phrase(text):
    parts=[p.strip() for p in re.split(r"[.!?;]|\bthen\b",text,flags=re.I) if p.strip()]
    if not parts:
        return text
    # A trailing "stop" carries no landmark label. Keep the preceding spatial clause.
    tail=parts[-1]
    if len(keywords(tail))<1 and len(parts)>1:
        return parts[-2] + " " + tail
    return tail


def matched_target_ids(entities, instruction):
    phrase=instruction
    return {eid for eid,obj in entities.items() if object_trust(obj)!="rejected" and
            shares_concept(phrase," ".join([obj["name"],*obj.get("aliases",[])]))}


def query_anchors(self, instruction):
    """Find map facts referred to by the text for granularity and candidate coverage."""
    phrase = terminal_phrase(instruction)
    regions = {rid for rid, region in self.regions.items() if shares_concept(phrase, region["category"])}
    # An unknown room with distinctive features can be retrieved as such;
    # features are not object instances or proof of a specific room function.
    atomic=getattr(self,"data",{}).get("source",{}).get("region_naming_protocol")==REGION_NAMING_PROTOCOL
    if atomic and re.search(r"\b(?:room|area|space|zone)s?\b",phrase,re.I):
        regions.update(rid for rid,r in self.regions.items() if r["category"] in GENERIC and
                       any(shares_concept(phrase,f) for f in r.get("features",[])))
    matching=matched_target_ids(self.entities,phrase)
    objects = [(eid,entity) for eid,entity in self.entities.items()
               if eid in matching and entity["targets"]]
    if getattr(self,"layered_landmarks",False):
        nodes=set()
        self.coarse_object_hints={}
        for eid,obj in objects:
            primary=[t for t in obj["targets"] if t.get("approach_role")=="primary" and t.get("approach_quality") in {"candidate_near","candidate_fallback","fallback_visible"}]
            active={t["node"] for t in (primary or obj["targets"]) if any(
                ident==eid for ident,_ in self.decision_targets.get(t["node"],[]))}
            if active:
                nodes.update(active)
            elif obj.get("coarse_anchor") in self.high:
                proxy=obj["coarse_anchor"]
                nodes.add(proxy)
                hint={"object":obj["name"],"region":self.regions.get(obj["region"],{}).get("label","unknown"),
                      "meaning":"coarse travel waypoint toward object; not an object approach or arrival",
                      **semantic_hint(obj)}
                if hint not in self.coarse_object_hints.setdefault(proxy,[]):
                    self.coarse_object_hints[proxy].append(hint)
    else:
        nodes = {t["node"] for _,obj in objects for t in obj["targets"]}
    regions.update(obj["region"] for _,obj in objects if obj["region"])
    explicit_regions=set(regions)
    groups=getattr(self,"data",{}).get("semantic",{}).get("region_groups",{})
    def matches_group(g):
        terms=keywords(g["category"]); query=keywords(phrase)
        child_terms=set().union(*(keywords(self.regions[r]["category"]) for r in g["leaf_regions"]))
        # A shared word such as bedroom alone must not turn a specific leaf
        # instruction into a goal covering a suite bathroom and balcony.
        return bool(terms and (terms<=query or (terms-child_terms)&query))
    group_hits=[g for g in groups.values() if matches_group(g)]
    regions.update(rid for g in group_hits for rid in g["leaf_regions"])
    if not nodes:
        nodes.update(n for rid in explicit_regions for n in self.regions[rid]["anchors"])
        nodes.update(n for g in group_hits for n in g["anchors"])
    return regions, nodes


def rank(worker, payload, options, image):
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
    out = worker.call(request)
    logits = out["scores"]
    if set(logits) != set(ids) or not all(map(isfinite, logits.values())):
        raise ValueError("invalid Qwen response")
    selected = max(ids, key=logits.__getitem__)
    return selected, {"mode": "qwen_logits", "input": request, "rule": "raw_logit_argmax", **out}



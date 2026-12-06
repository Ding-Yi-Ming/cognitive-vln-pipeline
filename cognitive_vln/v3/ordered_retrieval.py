"""Ordered, map-grounded instruction mentions; no task-completion classifier."""
from collections import defaultdict
import re

from ..v2.object_vocabulary import (known_object_category, object_category_relation,
                                    plausible_object_mention)
from ..v2.semantic import ALIASES as CONCEPT_ALIASES
from .evidence_trust import object_trust
from .semantic_atoms import GENERIC, ROOM_SYNONYMS


ORDERED_RETRIEVAL_PROTOCOL = "ordered_instruction_mentions_reachable_region_soft_v3"


def words(text):
    return tuple(re.findall(r"[a-z0-9]+", text.casefold()))


def _forms(text):
    """Whole phrases only. Room category names remain open vocabulary."""
    tokens=words(text)
    if tokens:
        yield tokens
        if tokens[-1] in {"room", "area"} and len(tokens)>1:
            yield (*tokens[:-1], "area" if tokens[-1]=="room" else "room")
        yield (*tokens[:-1], tokens[-1]+"s")


def _region_forms(text):
    canonical=ROOM_SYNONYMS.get(text,text)
    yield from _forms(canonical)
    for alias, name in ROOM_SYNONYMS.items():
        if name==canonical:
            yield from _forms(alias)
    if canonical in CONCEPT_ALIASES:
        for alias in CONCEPT_ALIASES[canonical]:
            yield from _forms(alias)
    # Theater/cinema are ordinary aliases for the mapped media room.
    if canonical in {"media room","theater room"}:
        for name in ("media room","theater room",*CONCEPT_ALIASES["theater"]):
            yield from _forms(name)


def _contains(tokens, phrase):
    return bool(phrase) and any(tokens[i:i+len(phrase)]==phrase for i in range(len(tokens)-len(phrase)+1))


def instruction_mentions(instruction, entities, regions=None, groups=None):
    """Extract *mentions*, not clauses or inferred actions, in text order.

    Longest phrase beats its component words (e.g. bar stool, not all chairs).
    The same vocabulary already used by the mapper supplies exact aliases;
    taxonomy fallback is used only when a mentioned type has no exact map hit.
    No target is selected or declared completed by this function.
    """
    regions=regions or {}; groups=groups or {}
    tokens=words(instruction)
    labels=defaultdict(set); categories=defaultdict(set)
    for eid,obj in entities.items():
        if object_trust(obj)=="rejected":
            continue
        name=obj.get("category",obj["name"])
        canonical=known_object_category(name,strip_modifiers=False) or " ".join(words(name))
        categories[canonical].add(eid)
        for label in (name,obj["name"],*obj.get("aliases",[])):
            labels[words(label)].add(eid)
            category=known_object_category(label,strip_modifiers=False)
            if category:
                categories[category].add(eid)
    region_labels=defaultdict(set); group_labels=defaultdict(set)
    for rid,r in regions.items():
        if r["category"] in GENERIC:
            # A generic "room" alone carries no distinct identity. Honor
            # observed descriptors, as in "the room with the television".
            if not any(_contains(tokens,words(f)) for f in r.get("features",[])):
                continue
            for name in GENERIC:
                for form in _forms(name): region_labels[form].add(rid)
        else:
            for name in (r["category"],r.get("label",r["category"])):
                for form in _region_forms(name): region_labels[form].add(rid)
    for gid,g in groups.items():
        for form in _region_forms(g["category"]): group_labels[form].add(gid)
        child_words={w for rid in g["leaf_regions"] for w in words(regions[rid]["category"])}
        for w in words(g["category"]):
            if w not in child_words:
                group_labels[(w,)].add(gid)
    max_span=max([5, *(len(s) for lookup in (labels,region_labels,group_labels) for s in lookup)])
    mentions=[]; i=0
    while i<len(tokens):
        for end in range(min(len(tokens),i+max_span),i,-1):
            phrase=tokens[i:end]; text=" ".join(phrase)
            rs=set(region_labels.get(phrase,())); gs=set(group_labels.get(phrase,()))
            exact=set(labels.get(phrase,())); family=set()
            category=known_object_category(text,strip_modifiers=False)
            if not plausible_object_mention(tokens,i,end):
                exact.clear(); category=None
            if category:
                exact.update(categories.get(category,()))
                if not exact:
                    family={eid for c,ids in categories.items() if object_category_relation(category,c)=="family_hint" for eid in ids}
            if not (rs or gs or exact or family):
                continue
            # Preserve a region qualifier even inside a recognized compound
            # object name, e.g. bathroom sink. No structural entity is needed.
            if exact or family:
                for a in range(i,end):
                    for b in range(a+1,end+1):
                        rs.update(region_labels.get(tokens[a:b],()))
                        gs.update(group_labels.get(tokens[a:b],()))
            mentions.append({"text":text,"word_index":i,"regions":sorted(rs),"groups":sorted(gs),
                             "objects":sorted(exact or family),"object_match":"exact" if exact else "family_hint" if family else None})
            i=end
            break
        else:
            i+=1
    # A direct compound ("bathroom sink") or a short locative phrase
    # ("sink in the bathroom") is a preference, never an instance filter.
    # Do not infer ownership across navigation verbs, e.g. "pass the sink
    # and enter the bathroom".
    for i,m in enumerate(mentions):
        if not m["objects"]:
            continue
        hints=set(m["regions"])|{r for gid in m["groups"] for r in groups[gid]["leaf_regions"]}
        if i+1<len(mentions):
            nxt=mentions[i+1]
            end=m["word_index"]+len(words(m["text"]))
            gap=tokens[end:nxt["word_index"]]
            if gap and gap[0] in {"in","inside","within"} and all(t in {"the","a","an","of"} for t in gap[1:]):
                hints.update(nxt["regions"])
                hints.update(r for gid in nxt["groups"] for r in groups[gid]["leaf_regions"])
        if hints:
            m["preferred_regions"]=sorted(hints)
    return mentions


def encountered_mentions(mentions, planner, current, history):
    """Soft retrieval progress, derived only from actual traversed facts.

    A single continuous encounter cannot consume multiple occurrences of the
    same landmark. Neither a proposed route nor an unconfirmed label is proof.
    """
    seen=set(); last_region=None; recent_objects=set()
    groups=getattr(planner,"data",{}).get("semantic",{}).get("region_groups",{})
    region_sets=[set(m["regions"])|{r for g in m["groups"] for r in groups[g]["leaf_regions"]} for m in mentions]
    def visit(kind,ident):
        for i,m in enumerate(mentions):
            if i not in seen and ident in (region_sets[i] if kind=="region" else m["objects"]):
                seen.add(i)
                break
    def visit_region(r):
        nonlocal last_region
        if r!=last_region:
            visit("region",r)
            last_region=r
    for row in (history or {}).get("movements",[]):
        if row.get("moved_m",0.)<=.02:
            continue
        # Receipts contain actually traversed nodes, not candidate route nodes.
        # Preserve entry/re-entry order, including a return inside one move.
        traversed=[r for n in row.get("nodes",[]) for r in getattr(planner,"nodes",{}).get(n,{}).get("regions",[])]
        for r in traversed or row.get("regions",[]): visit_region(r)
        objects=set()
        for event in row.get("events",[]):
            eid=event.get("entity")
            if (event["type"] in {"approach_landmark","pass_landmark","cross_portal"}
                    and eid in planner.entities and object_trust(planner.entities[eid]) in {"verified","reliable"}):
                if eid not in recent_objects and eid not in objects: visit("object",eid)
                objects.add(eid)
        recent_objects=objects
    for r in getattr(planner,"nodes",{}).get(current,{}).get("regions",[]): visit_region(r)
    return seen


def completed_region_occurrences(mentions, planner, current_regions, history):
    """Conservative progress evidence, not an instruction-completion classifier.

    A prior region can be deprioritized only after actual movement into a
    distinct, explicitly later mentioned region. Avoid consuming a repeated
    occurrence of that region or counting merely proposed route events.
    """
    trace = []
    for row in (history or {}).get("movements", []):
        if row.get("moved_m", 0.) <= .02:
            continue
        traversed = [rid for n in row.get("nodes", [])
                     for rid in getattr(planner, "nodes", {}).get(n, {}).get("regions", [])]
        for rid in row.get("region_ids") or traversed or row.get("regions", []):
            if not trace or trace[-1] != rid:
                trace.append(rid)
    current_regions = set(current_regions)
    if len(trace) < 2 or trace[-1] not in current_regions:
        return {}
    regions = [m for m in mentions if m.get("regions")]
    # Match a physical entry to at most one occurrence, chronologically.
    # A later repeated mention is not consumed until a real re-entry.
    matched = []
    cursor = 0
    for step,rid in enumerate(trace):
        if step == 0 and (not regions or rid not in regions[0]["regions"]):
            continue
        j=next((j for j in range(cursor,len(regions)) if rid in regions[j]["regions"]),None)
        if j is not None:
            matched.append((step,j,rid))
            cursor=j+1
    if not matched or matched[-1][0]!=len(trace)-1:
        return {}
    _,j,_=matched[-1]
    passed = {}
    for _,i,rid in matched[:-1]:
        if rid in current_regions or any(rid in m["regions"] for m in regions[j+1:]):
            continue
        passed[rid]=regions[j]["word_index"]
    return passed

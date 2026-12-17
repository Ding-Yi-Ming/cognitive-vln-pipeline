"""Transfer compact, evidence-linked semantics before the final map is stripped.

Native final instance identity, category, position and safe navigation
geometry remain authoritative. Online records are not new objects.
"""
from collections import Counter, defaultdict

PROTOCOL="online_semantics_before_navigation_v1"
from .instance_lineage import instance_lineage,resolve_online_relations
from .semantic_atoms import atom

# Interpret only explicit common attribute names or unambiguous standalone
# descriptors. Unstructured short phrases are retained verbatim as appearance.
COLORS=set("white black gray grey brown beige red blue green yellow orange purple pink gold silver cream tan".split())
MATERIALS=set("wood wooden leather fabric cloth velvet metal steel glass plastic ceramic stone marble wicker rattan".split())
SHAPES=set("round circular rectangular square oval curved triangular".split())
KEYS={"color":"color","colour":"color","material":"material","shape":"shape",
      "pattern":"pattern","style":"style","size":"size","texture":"texture",
      "cushions":"cushions","blanket":"blanket","tablecloth":"tablecloth","frame":"frame"}

def _attribute(value):
    if not isinstance(value,str):return None
    text=" ".join(value.strip().lower().split())
    key,sep,val=text.partition(":")
    if sep and key in KEYS and atom(val.strip()):return KEYS[key],val.strip()
    if not atom(text):return None
    if text in COLORS:return "color","gray" if text=="grey" else text
    if text in MATERIALS:return "material","wood" if text=="wooden" else text
    if text in SHAPES:return "shape","round" if text=="circular" else text
    return "appearance",text

def _canonical_regions(data):
    sem=data["semantic"]
    regions=sem.get("regions",{})
    aliases={rid:rid for rid in regions}
    for rid,row in data.get("source",{}).get("online_region_lineage",{}).items():
        if row.get("canonical_id") in regions:aliases[rid]=row["canonical_id"]
    return regions,aliases

def transfer_online_entities(data,state):
    """Resolve final identity and enrich entities after native ownership binding.

    Return a local plan for relation transfer after native topology is built.
    No geometric or identity changes are made.
    """
    from ..mapping.deferred_objects import final_landmark_lineage
    sem=data["semantic"];objects=sem.get("entities",{})
    retained={k:v for k,v in objects.items() if v.get("status")!="rejected"}
    regions,region_ids=_canonical_regions(data)
    lineage=instance_lineage(state.get("online_instance_history",{}),state.get("online_instances",{}),retained)
    links=final_landmark_lineage(state,retained)
    # Prefer exact native identity, never an inferred nearest-object match.
    native={}
    for pid,row in state.get("online_instances",{}).items():
        entry=lineage.get(pid+":"+row["signature"],{})
        if entry.get("canonical_id") in retained:native[pid]=entry["canonical_id"]
    grouped=defaultdict(list)
    authoritative={}
    unresolved=0
    from ..mapping.landmark_discovery import online_detection_category
    def compatible(row,obj):
        categories={online_detection_category(c) for c in
                    [obj.get("category"),obj.get("name"),*obj.get("aliases",[])]}-{None}
        return online_detection_category(row.get("detector_category") or row.get("proposed_category")) in categories
    for lid,row in state.get("working_landmarks",{}).items():
        if row.get("semantic_status")!="gpt_assessed":continue
        direct=row.get("canonical_entity_id") or native.get(row.get("matched_entity_id"))
        mapped=links.get(lid,{}).get("canonical_id")
        candidates=links.get(lid,{}).get("candidate_canonical_ids",[])
        # Conflicting final mask evidence cannot be overridden by an old ID.
        if len(candidates)>1 or (direct in retained and mapped in retained and direct!=mapped):
            unresolved+=1;continue
        eid=mapped if mapped in retained else direct if direct in retained else None
        if eid is None or not compatible(row,retained[eid]):
            unresolved+=1;continue
        grouped[eid].append(row)
        authoritative[lid]={"canonical_id":eid}
    assigned=attributes_added=region_added=attribute_conflicts=region_conflicts=0
    for eid,rows in grouped.items():
        obj=retained[eid]
        # The final category can have been corrected during review. Only
        # same-category observations may supply appearance/owner facts.
        assigned+=len(rows)
        attrs=obj.setdefault("attributes",{})
        if not isinstance(attrs,dict):continue
        proposed=defaultdict(set)
        for row in rows:
            for v in row.get("visual_attributes",[]):
                parsed=_attribute(v)
                if parsed:proposed[parsed[0]].add(parsed[1])
        # A completed native/final review wins over conflicting online facts.
        # Never turn contradictory observations into a made-up single value.
        for key,values in sorted(proposed.items()):
            if key=="appearance":
                known={v.strip().casefold() for v in str(attrs.get(key,"")).split(";") if v.strip()}
                new=values-known
                if new:
                    attrs[key]="; ".join(sorted(known|new));attributes_added+=len(new)
                continue
            if len(values)!=1:
                attribute_conflicts+=1;continue
            value=next(iter(values))
            if key in attrs and str(attrs[key]).casefold()!=value:
                attribute_conflicts+=1;continue
            if key not in attrs:attrs[key]=value;attributes_added+=1
        owners={region_ids[row["region_id"]] for row in rows if row.get("region_binding_status")=="established"
                and row.get("region_id") in region_ids}
        if len(owners)>1 or (obj.get("region") is not None and owners and obj["region"] not in owners):
            region_conflicts+=1
        elif obj.get("region") is None and len(owners)==1:
            rid=next(iter(owners))
            # Never contradict the final geometric region evidence. An
            # unbound instance may use a unique GPT owner only if native
            # region candidates (when supplied) do not exclude that room.
            audit=obj.get("region_binding") or obj.get("region_binding_audit") or {}
            candidates={c["region"] for c in audit.get("candidates",[]) if isinstance(c,dict) and c.get("region") in regions}
            if not candidates or rid in candidates:
                obj["region"]=rid
                if isinstance(obj.get("region_binding"),dict):
                    obj["region_binding"].update(method="online_gpt_region_fallback",
                        selected_region=rid,requires_gpt_region_review=False)
                members=regions[rid].setdefault("entities",[])
                if eid not in members:members.append(eid);members.sort()
                region_added+=1
            else:region_conflicts+=1
    # Ownership was supplemented after native binding. Refresh its derived
    # audit so a resolved core object no longer looks pending at freeze time.
    binding=data.get("semantic_observation_audit",{}).get("object_region_binding")
    if isinstance(binding,dict):
        unbound={eid for eid,obj in retained.items() if obj.get("region") is None}
        binding["unbound_retained"]=len(unbound)
        binding["counts"]=dict(sorted(Counter(
            obj["region_binding"]["method"] for obj in retained.values()
            if obj.get("region_binding",{}).get("method")).items()))
        for key in ("pending_core_ids","unbound_secondary_ids"):
            if key in binding:binding[key]=[eid for eid in binding[key] if eid in unbound]
        if "pending_core_ids" in binding:
            binding["core_region_binding_complete"]=not binding["pending_core_ids"]
        if "unbound_secondary_ids" in binding:
            binding["unbound_secondary_count"]=len(binding["unbound_secondary_ids"])
    return {"lineage":lineage,"authoritative":authoritative,
            "summary":{"matched_landmark_records":assigned,"unresolved_landmark_records":unresolved,
            "attributes_added":attributes_added,"region_bindings_added":region_added,
            "attribute_conflicts":attribute_conflicts,"region_conflicts":region_conflicts}}

def transfer_online_relations(data,state,plan):
    """Append only validated relations after native relations and portals exist."""
    sem=data["semantic"]
    retained={k:v for k,v in sem.get("entities",{}).items() if v.get("status")!="rejected"}
    regions,region_ids=_canonical_regions(data)
    portals=sem.get("portals",{})
    # Resolve aliases before rewriting relations. Explicitly conflicting
    # provisional identities are not used by either the attributes or relations.
    relation_audit=resolve_online_relations(state,plan["lineage"],retained,
                  {**regions,**{k:regions[v] for k,v in region_ids.items()}},portals,
                  landmark_lineage=plan["authoritative"])
    relations=sem.setdefault("relations",{})
    signatures={(v.get("subject"),v.get("type"),v.get("object")) for v in relations.values()}
    # Only semantic relations supported by the current map schema. Physical
    # connectivity must already be independently verified by the native map.
    connected={frozenset((v.get("subject"),v.get("object"))) for v in relations.values()
               if v.get("type") in {"connected_passage","connected_by_door"}}
    portal_sides={pid:set(row.get("connections",[]) or row.get("connects",[]))
                  for pid,row in {**retained,**portals}.items()}
    added=0
    for rid,entry in relation_audit.items():
        if entry.get("status")!="resolved_references":continue
        original=entry["original"]
        if original.get("semantic_status") not in {None,"gpt_assessed"}:continue
        refs=entry["resolved_references"]
        a,b=refs.get("subject_id"),refs.get("object_id")
        a,b=region_ids.get(a,a),region_ids.get(b,b)
        relation=original.get("relation")
        if a==b or a is None or b is None:continue
        if relation=="object_region":
            valid=a in retained and b in regions and retained[a].get("region")==b
        elif relation=="near":
            valid=a in retained and b in retained
        elif relation=="region_portal":
            valid=(a in regions and a in portal_sides.get(b,set())) or (b in regions and b in portal_sides.get(a,set()))
        elif relation=="connects":
            valid=(a in regions and b in regions and frozenset((a,b)) in connected) or (
                   a in regions and a in portal_sides.get(b,set())) or (
                   b in regions and b in portal_sides.get(a,set()))
        else:continue  # historical visible_from is not a static map relation
        sig=(a,relation,b)
        if not valid or sig in signatures:continue
        # No navigation edges, poses, object identities or category rewrites.
        relations["online:"+rid]={"subject":a,"type":relation,"object":b}
        signatures.add(sig);added+=1
    # The legacy compact exporter must not reintroduce rejected/unverified
    # online relations after this validated transfer.
    sem.pop("online_relation_audit",None)
    return {**plan["summary"],"relations_added":added}

def transfer_online_semantics(data,state):
    """Compatibility helper for callers which already own a complete map.

    Production mapping uses the two stages at their respective build points.
    """
    return transfer_online_relations(data,state,transfer_online_entities(data,state))

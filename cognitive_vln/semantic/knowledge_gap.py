"""Deterministic gap diagnostics; candidates are not movement commands.

Do not infer missing objects from official labels or reference trajectories.
Only registered observations and existing geometry nodes may be used.
"""
from collections import Counter

RESOLVED={"confirmed","corrected","gpt_observed","rejected"}
UNKNOWN={"unknown","uncertain","unconfirmed","pending","needs_review"}

def detect_knowledge_gaps(data,evidence):
    sem=data["semantic"];regions=sem.get("regions",{})
    nodes=data.get("geometry",{}).get("nodes",{})
    edges=data.get("geometry",{}).get("edges",{})
    incident={n for e in edges.values() for n in (e.get("from"),e.get("to"))}
    gaps={}
    def eligible(n):
        row=nodes.get(n)
        if row is None:return False
        attrs=row.get("navigation_attributes",{})
        if not attrs.get("can_stop",True) or not attrs.get("can_traverse",True):return False
        return n in incident
    def refs(row):
        return sorted({r for key in ("evidence_refs","label_evidence") for r in (row.get(key) or [])
                       if isinstance(r,str) and r in evidence})
    def region_nodes(ids):
        return [n for rid in ids if rid in regions for n in regions[rid].get("nodes",[])]
    def add(kind,ident,reason,rows,candidates):
        candidates=sorted({n for n in candidates if isinstance(n,str) and eligible(n)})[:8]
        key=f"{kind}:{ident}:{reason}"
        gaps[key]={"kind":kind,"target_id":ident,"reason":reason,"status":"pending",
                   "evidence_refs":refs(rows),"candidate_nodes":candidates,
                   "candidate_status":"requires_live_path_and_safety_validation" if candidates else "no_existing_station"}
    for rid,row in regions.items():
        if not refs(row) or row.get("status") in UNKNOWN or row.get("category") in {None,"unknown","uncertain"}:
            add("region",rid,"semantic_evidence_incomplete",row,region_nodes([rid]))
    for ident,row in sem.get("entities",{}).items():
        if row.get("status")=="rejected":continue
        target_nodes=[t.get("node") for t in row.get("targets",[]) if isinstance(t,dict)]
        region=row.get("region")
        candidates=target_nodes+region_nodes([region] if isinstance(region,str) else [])
        if row.get("status") not in RESOLVED:
            add("entity",ident,"identity_or_review_unresolved",row,candidates)
        if not isinstance(region,str) or region not in regions:
            add("entity",ident,"region_ownership_unresolved",row,candidates)
        if not any(eligible(n) for n in target_nodes if isinstance(n,str)):
            add("approach",ident,"no_existing_approach_station",row,candidates)
    portals={**sem.get("portal_discoveries",{}),**sem.get("portals",{})}
    pending=set(sem.get("portal_pending_reviews",{}))
    for ident,row in portals.items():
        ids=row.get("connections",[])
        candidates=list(row.get("anchors",[]))+[n.get("node") for n in row.get("nearest_nodes",[]) if isinstance(n,dict)]+region_nodes(ids)
        if ident in pending or row.get("photo_confirmation") in UNKNOWN|{"insufficient"} or not refs(row):
            add("portal",ident,"photo_evidence_incomplete",row,candidates)
        if len(ids)>1 and row.get("binding_status")!="verified_crossing":
            add("portal",ident,"crossing_geometry_unverified",row,candidates)
    return gaps

def gap_report(gaps):
    return {"protocol":"diagnostic_knowledge_gaps_v1","active_observation":any(g.get("room_id") and g.get("observation_evidence_refs") for g in gaps.values()),
            "count":len(gaps),"counts_by_kind":dict(Counter(g["kind"] for g in gaps.values())),
            "with_candidate_nodes":sum(bool(g["candidate_nodes"]) for g in gaps.values()),
            "gaps":gaps}

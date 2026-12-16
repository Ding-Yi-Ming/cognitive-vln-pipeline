"""Exact observed-mask lineage between provisional and exported instances."""
from hashlib import sha256
import json

def mask_observations(row):
    """World instances have an observation list; exported objects have a
    semantic attributes dictionary plus the original detections."""
    observations=row.get("attributes")
    if not isinstance(observations,list) or not observations:
        observations=row.get("detections",[])
    return [o for o in observations if isinstance(o,dict) and o.get("frame")
            and isinstance(o.get("values"),dict) and o["values"].get("polygon")]

def observation_keys(row):
    return sorted({o["values"].get("raw_mask_id") or sha256(json.dumps([o["frame"],o["values"]["polygon"]],sort_keys=True,
                                      separators=(",",":"),allow_nan=False).encode()).hexdigest()
                   for o in mask_observations(row)})

def instance_lineage(history,current,canonical):
    by_id={eid:set(observation_keys(row)) for eid,row in canonical.items() if row.get("status")!="rejected"}
    versions=dict(history)
    for pid,row in current.items():versions[pid+":"+row["signature"]]=dict(row,provisional_id=pid)
    output={}
    for version,row in sorted(versions.items()):
        keys=set(row.get("mask_observation_keys",[]))
        matches={eid:len(keys&other) for eid,other in by_id.items() if keys&other}
        exact=[eid for eid,other in by_id.items() if keys and keys==other]
        if len(exact)==1 and len(matches)==1:
            status="exact_observations";ident=exact[0]
        elif len(matches)==1:
            status="partial_overlap_unverified";ident=None
        elif matches:
            parts=[keys&by_id[eid] for eid in matches]
            split=(len(parts)>1 and set.union(*parts)==keys and sum(map(len,parts))==len(keys))
            status="split" if split else "ambiguous_or_split";ident=None
        else:
            status="no_exact_evidence_match";ident=None
        output[version]={"provisional_id":row.get("provisional_id"),"canonical_id":ident,
                         "status":status,"candidate_canonical_ids":sorted(matches),
                         "shared_observation_counts":matches,"provisional_mask_count":len(keys)}
    # Many-to-one candidates are reported but never used as identity mappings.
    by_target={}
    for version,row in output.items():
        if row["status"]=="partial_overlap_unverified":
            target=row["candidate_canonical_ids"][0];by_target.setdefault(target,[]).append(version)
    for target,ids in by_target.items():
        if len({output[v]["provisional_id"] for v in ids})>1:
            for v in ids:
                output[v]["merge_candidate"]=target
                output[v]["merge_status"]="many_to_one_candidate_unverified"
    return output

def resolve_online_relations(state,lineage,canonical,regions,portals=None,*,landmark_lineage=None):
    """Preserve historical references; only exact unique identities are executable candidates."""
    exact={}
    for pid,row in state.get("online_instances",{}).items():
        entry=lineage.get(pid+":"+row["signature"],{})
        if entry.get("canonical_id") in canonical:exact[pid]=entry["canonical_id"]
    if landmark_lineage is None:
        for lid,landmark in state.get("working_landmarks",{}).items():
            target=landmark.get("canonical_entity_id") or exact.get(landmark.get("matched_entity_id"))
            if target in canonical:exact[lid]=target
        from ..mapping.deferred_objects import final_landmark_lineage
        landmark_lineage=final_landmark_lineage(state,canonical)
        for lid,entry in landmark_lineage.items():
            if entry.get("canonical_id") is not None and lid not in exact:
                exact[lid]=entry["canonical_id"]
    else:
        # The transfer validator supplied an authoritative subset. Do not
        # recover any deliberately excluded ambiguous landmark by its old ID.
        for lid in state.get("working_landmarks",{}):exact.pop(lid,None)
        exact.update({lid:entry["canonical_id"] for lid,entry in landmark_lineage.items()
                      if entry.get("canonical_id") in canonical})
    known=set(canonical)|set(regions)|set(portals or {})
    result={}
    for rid,row in state.get("working_relations",{}).items():
        # Do not reinterpret arbitrary relation schemas or turn them into graph edges.
        refs={k:row[k] for k in ("subject_id","object_id","entity_id","region_id") if isinstance(row.get(k),str)}
        resolved={k:exact.get(v,v if v in known else None) for k,v in refs.items()}
        status="superseded" if row.get("semantic_status")=="superseded" else "resolved_references" if refs and all(resolved.values()) and row.get("semantic_status")!="unresolved" else "unresolved"
        result[rid]={"original":row,"resolved_references":resolved,"status":status}
    return result

"""Exact observed-mask lineage between provisional and exported instances."""
from hashlib import sha256
import json

def observation_keys(row):
    return sorted({o["values"].get("raw_mask_id") or sha256(json.dumps([o["frame"],o["values"]["polygon"]],sort_keys=True,
                                      separators=(",",":"),allow_nan=False).encode()).hexdigest()
                   for o in row.get("attributes",row.get("detections",[]))
                   if o.get("frame") and o.get("values",{}).get("polygon")})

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
            status="ambiguous_or_split";ident=None
        else:
            status="no_exact_evidence_match";ident=None
        output[version]={"provisional_id":row.get("provisional_id"),"canonical_id":ident,
                         "status":status,"candidate_canonical_ids":sorted(matches),
                         "shared_observation_counts":matches,"provisional_mask_count":len(keys)}
    return output

"""Pure seed selection from verified online evidence."""
from collections import defaultdict
from .candidate_resolver import evidence_matches

def online_region_plan(state,rows,scopes):
    grouped=defaultdict(list)
    unresolved={}
    for rid,record in sorted(state["working_regions"].items()):
        refs=sorted(r for r in record["inside_evidence_refs"] if rows.get(r,{}).get("binding_status")=="bound" and evidence_matches(record,r,rows[r]))
        owners={rows[r]["camera_region"] for r in refs}
        if record["semantic_status"]!="gpt_assessed" or not record.get("category") or len(owners)!=1:
            unresolved[rid]={"reason":"semantic_or_inside_scope_unresolved","refs":refs,"candidate_scopes":sorted(owners)}
            continue
        sid=next(iter(owners))
        if sid not in scopes:raise ValueError("unknown physical scope")
        grouped[sid].append((rid,{"category":record["category"],"features":record["features"],
                                    "status":"confirmed","evidence_refs":refs,"children":[]}))
    patches={};stable={};selected=set()
    for sid,items in grouped.items():
        patches[sid]={"regions":[item for _,item in items]}
        for i,(rid,item) in enumerate(items,1):
            stable[f"{sid}.r{i:03d}"]=rid
            selected.update(item["evidence_refs"])
    return patches,stable,selected,unresolved


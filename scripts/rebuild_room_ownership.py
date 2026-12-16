#!/usr/bin/env python3
"""Offline non-destructive audit and rebuild for an exported knowledge-state snapshot."""
import argparse
import hashlib
import json
from pathlib import Path
from cognitive_vln.mapping.decision_scope import rebuild_room_memberships,established_owner_region

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot",type=Path)
    parser.add_argument("output",type=Path,help="New JSON audit file; must not already exist")
    args=parser.parse_args()
    raw=args.snapshot.read_bytes()
    state=json.loads(raw)
    if not isinstance(state.get("room_knowledge"),dict):raise ValueError("expected an exported knowledge-state snapshot")
    rebuilt=rebuild_room_memberships(state)
    rows=[]
    for source,dest in (("working_landmarks","landmarks"),("entities","entity_candidates"),("online_instances","entity_candidates")):
        for ident,row in sorted(state.get(source,{}).items()):
            before=[r for r,v in state["room_knowledge"].items() if ident in v.get(dest,{})]
            after=[r for r,v in rebuilt.items() if ident in v.get(dest,{})]
            rows.append({"section":source,"id":ident,"before":before,"after":after,"established_region":established_owner_region(state,row),"status":"bound" if after else "not_established_or_no_room","changed":before!=after})
    with args.output.open("x",encoding="utf-8") as f:
        json.dump({"format":"room-ownership-audit-v1","source_revision":state.get("revision"),"source_run_id":state.get("run_id"),"source_sha256":hashlib.sha256(raw).hexdigest(),"room_knowledge":rebuilt,"audit":rows},f,ensure_ascii=False,indent=2)

if __name__=="__main__":main()

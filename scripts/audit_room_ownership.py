"""Rebuild a derived room index from an immutable historical snapshot.

Run: python -m scripts.audit_room_ownership SNAPSHOT.json REPORT.json
The report is not a resumable knowledge-state snapshot; no journal or source
record is written. Unknown bindings are listed rather than guessed.
"""
import argparse
import hashlib
import json
from pathlib import Path
from cognitive_vln.mapping.decision_scope import established_owner_region,rebuild_room_memberships

def audit(state):
    rebuilt=rebuild_room_memberships(state)
    def members(rooms):
        return {(rid,section,ident) for rid,row in rooms.items()
                for section in ("landmarks","entity_candidates","portals","spatial_relations")
                for ident in row.get(section,{})}
    old=members(state.get("room_knowledge",{}));new=members(rebuilt)
    unresolved=[{"section":section,"id":ident} for section in ("working_landmarks","entities","online_instances")
                for ident,row in state.get(section,{}).items() if established_owner_region(state,row) is None]
    return {"derived_room_index_version":1,"source_revision":state.get("revision"),"source_run_id":state.get("run_id"),
            "removed_memberships":sorted(old-new),"added_memberships":sorted(new-old),
            "unresolved_ownership":unresolved,"room_knowledge":rebuilt}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot",type=Path);parser.add_argument("report",type=Path)
    args=parser.parse_args()
    if args.snapshot.resolve()==args.report.resolve():parser.error("report must not overwrite the snapshot")
    raw=args.snapshot.read_bytes();result=audit(json.loads(raw))
    result["source_sha256"]=hashlib.sha256(raw).hexdigest()
    with args.report.open("x",encoding="utf-8") as out:
        json.dump(result,out,ensure_ascii=False,indent=2,allow_nan=False)

if __name__=="__main__":main()

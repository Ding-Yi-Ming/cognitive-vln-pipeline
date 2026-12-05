#!/usr/bin/env python3
"""Reject a paired compact evaluation if any previously successful task regresses."""
import argparse
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

RADII=("3","0.75")


def read_run(path, mode):
    path=Path(path)
    if path.is_file():
        with ZipFile(path) as z:
            return parse([(n,json.loads(z.read(n))) for n in z.namelist()
                          if n.endswith(".json") and (f"/{mode}/episodes/" in "/"+n or PurePosixPath(n).name=="protocol.json")],mode)
    return parse([(p.relative_to(path).as_posix(),json.loads(p.read_text()))
                  for p in path.rglob("*.json") if f"/{mode}/episodes/" in "/"+p.relative_to(path).as_posix() or p.name=="protocol.json"],mode)


def parse(files,mode):
    protocols={str(PurePosixPath(n).parent):r for n,r in files if PurePosixPath(n).name=="protocol.json"}
    episodes={}; hashes=set()
    for name,row in files:
        p=PurePosixPath(name)
        if len(p.parts)<3 or p.parts[-3:-1]!=(mode,"episodes"):
            continue
        eid=str(row["episode_id"])
        if eid in episodes:
            raise ValueError(f"duplicate episode {eid}")
        root=str(p.parent.parent.parent)
        protocol=protocols.get(root,{})
        digest=protocol.get("map_sha256")
        if not digest:
            raise ValueError(f"missing frozen map hash for {name}")
        hashes.add(digest)
        episodes[eid]=row
    if not episodes or len(hashes)!=1:
        raise ValueError("need a nonempty single-frozen-map run")
    return episodes,hashes.pop()


def compare(base,new):
    missing=sorted(set(base)-set(new))
    unexpected=sorted(set(new)-set(base))
    report={"missing":missing,"unexpected":unexpected,"radii":{}}
    for rad in RADII:
        prior={eid for eid,r in base.items() if r["threshold_metrics"][rad]["sr"]}
        updated={eid for eid,r in new.items() if r["threshold_metrics"][rad]["sr"]}
        report["radii"][rad]={"baseline_successes":len(prior),"new_successes":len(updated),
                             "regressions":sorted(prior-updated),"newly_successful":sorted(updated-prior)}
    report["pass"]=not (missing or unexpected or any(r["regressions"] for r in report["radii"].values()))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline",required=True,help="Archive or evaluation root")
    p.add_argument("--new",required=True,help="Archive or evaluation root")
    p.add_argument("--mode",choices=["compact","full"],default="compact")
    a=p.parse_args()
    base,bhash=read_run(a.baseline,a.mode);new,nhash=read_run(a.new,a.mode)
    if bhash!=nhash: p.error("frozen-map SHA256 differs")
    result=compare(base,new)
    print(json.dumps(result,indent=2))
    return 0 if result["pass"] else 1


if __name__=="__main__": raise SystemExit(main())

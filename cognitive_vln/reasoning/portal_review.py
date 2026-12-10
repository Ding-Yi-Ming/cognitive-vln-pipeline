"""Visual names for measured room crossings, separate from detector objects.

A portal is optional semantic evidence on an existing graph edge. Neither a
GPT response nor a portal record may create, unlock or move a geometry edge.
"""
from collections import defaultdict
from hashlib import sha256
from math import dist
from pathlib import Path
import json

import numpy as np

from ..io import write_json
from ..pipeline.teacher import TeacherError
from ..mapping.geometry import Floor
from ..mapping.teacher_mapping import MappingTeacher
from .review_cache import review_settings

PROTOCOL = "structural_crossing_visual_review_v1"
PROMPT = """Identify only actual architectural doors/doorways at the marked
existing navigable crossings. Yellow cells mark candidate crossing locations,
NOT evidence that a door exists. Use the real photographs, camera positions
and map, not the room categories alone. An open-plan seam without a physical
door/frame/opening in a wall is open_passage, NOT a door or doorway. A door
with visible leaf is door; a clearly framed/walled opening is doorway.
If views do not clearly establish which crossing corresponds to the visible
opening, return uncertain. Never infer doors from connectivity or invent
geometry, an edge, an object, or region. For each candidate select exactly one
of its measured edge IDs and cite the actual supplied image references.
Return exactly {"portals":{"candidate_id":{"kind":"door/doorway/open_passage/uncertain",
"edge":"existing edge ID","evidence_refs":["frame:view"]}}}. No other keys."""


def crossing_candidates(data):
    ns=data["geometry"]["nodes"];edges=data["geometry"]["edges"]
    regions=data["semantic"]["regions"]
    floors={f.id:f for f in map(Floor.load,data.get("floor_maps",[]))}
    labels={fid:{tuple(c):rid for rid,r in regions.items() if r.get("floor")==fid
                 for c in r.get("cells",[])} for fid in floors}
    groups=defaultdict(list)
    for eid,e in sorted(edges.items()):
        a,b=ns[e["from"]],ns[e["to"]]
        if (a.get("generated_for_approach") or b.get("generated_for_approach") or
            a.get("floor")!=b.get("floor") or a.get("floor") not in floors or
            len(a.get("regions",[]))!=1 or len(b.get("regions",[]))!=1 or a["regions"]==b["regions"]):
            continue
        fid=a["floor"];f=floors[fid];ra,rb=a["regions"][0],b["regions"][0]
        if ra not in regions or rb not in regions:
            continue
        # Locate the actual labelled crossing on the sampled measured route.
        # Never assume that the midpoint of an arbitrarily long edge is a doorway.
        changes=[];previous=None
        for p,q in zip(e["path"],e["path"][1:]):
            for point in np.linspace(p,q,max(2,int(dist(p,q)/(f.cell/2))+1)):
                rid=labels[fid].get(f.index(point))
                if rid is None:
                    continue
                if previous and previous[0]!=rid:
                    if previous[0]==ra and rid==rb and dist(previous[1],point)<=.30:
                        changes.append(((previous[1]+point)/2).tolist())
                previous=(rid,point)
        if len(changes)!=1:
            continue
        point=changes[0];pair=tuple(sorted((ra,rb)))
        cluster=next((g for g in groups[(fid,pair)] if
                      all(dist(point,p)<=.60 for p in g.values())),None)
        if cluster is None:
            cluster={};groups[(fid,pair)].append(cluster)
        cluster[eid]=point
    output={}
    for (fid,pair),clusters in sorted(groups.items()):
        for cluster in clusters:
            ident="passage_"+sha256(json.dumps([fid,pair,cluster],sort_keys=True).encode()).hexdigest()[:20]
            output[ident]={"floor":fid,"candidates":list(pair),"edges":cluster}
    return output


def _validate(row, shown):
    if not isinstance(row,dict) or set(row)!={"kind","edge","evidence_refs"}:
        raise ValueError("invalid portal record")
    kind,edge,refs=row["kind"],row["edge"],row["evidence_refs"]
    if kind not in {"door","doorway","open_passage","uncertain"} or not isinstance(edge,str) or edge not in shown["edges"]:
        raise ValueError("invalid crossing kind or edge")
    if (not isinstance(refs,list) or not refs or
        any(not isinstance(r,str) or r not in {v["ref"] for v in shown["views"]} for r in refs)):
        raise ValueError("missing or invented portal evidence")
    return {"kind":kind,"edge":edge,"evidence_refs":sorted(set(refs))}


def bind_structural_portals(data):
    """Revalidate stored visual records against the exact current geometry."""
    sem=data["semantic"]
    old_ids=set(sem.get("portals",{}))
    for r in sem["regions"].values():
        r["portals"]=[pid for pid in r.get("portals",[]) if pid not in old_ids]
    for key in list(sem.get("relations",{})):
        if key.startswith("structural:"):
            del sem["relations"][key]
    if not sem.get("portal_reviews"):
        sem["portals"]={}
        return []
    candidates=crossing_candidates(data)
    frames=data.get("frames",{});refs={f"{k}:{v}" for k,f in frames.items() for v in f.get("views",{})}
    old=sem["portal_reviews"]
    valid={};portals={};anchors=set()
    for ident,r in old.items():
        g=candidates.get(ident)
        if not g or not isinstance(r,dict) or r.get("edge") not in g["edges"] or not r.get("evidence_refs") or not set(r["evidence_refs"])<=refs:
            continue
        if r.get("kind") not in {"door","doorway","open_passage","uncertain"}:
            continue
        valid[ident]=r
        if r["kind"] not in {"door","doorway"}:
            continue
        point=g["edges"][r["edge"]]
        attached=[e for e,p in g["edges"].items() if dist(point,p)<=.45]
        edge=data["geometry"]["edges"][r["edge"]]
        a,b=edge["from"],edge["to"];anchors.update((a,b))
        portals[ident]={"kind":r["kind"],"position":point,"floor":g["floor"],
                        "connections":g["candidates"],"geometry_edges":attached,
                        "anchors":[a,b],"evidence_refs":r["evidence_refs"]}
        for rid in g["candidates"]:
            sem["regions"][rid].setdefault("portals",[]).append(ident)
        ra,rb=g["candidates"]
        sem["relations"][f"structural:{ident}"]={"subject":ra,"object":rb,
            "type":"connected_by_door","portal":ident,"status":"verified_geometry_and_visual",
            "edges":attached,"evidence_refs":r["evidence_refs"]}
    sem["portal_reviews"]=valid;sem["portals"]=portals
    return sorted(anchors)


from ..performance import timed

@timed("portal_review")
def run_portal_review(data,capture,config,dest,*,image_paths=None,max_calls=1):
    from .region_boundary_review import _view_info, _render
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    audit={"protocol":PROTOCOL,"requests":0,"api_attempts":0,"cache_hits":0,"selected":[],
           "errors":[],"updates":{},"eligible":0,"status":"not_needed"}
    def finish():
        write_json(dest/"audit.json",audit)
        return audit
    if not data.get("floor_maps") or not data.get("geometry",{}).get("edges"):
        return finish()
    candidates=crossing_candidates(data)
    previous=data["semantic"].setdefault("portal_reviews",{})
    pending=[k for k in candidates if k not in previous or not isinstance(previous[k],dict) or
             previous[k].get("kind")=="uncertain" or previous[k].get("edge") not in candidates[k]["edges"]]
    audit["eligible"]=len(pending)
    if not pending or max_calls<=0:
        if pending:audit["status"]="budget_limited"
        return finish()
    floors={f.id:f for f in map(Floor.load,data["floor_maps"])}
    # Use all actual captured views as candidates, not just sparse room seeds.
    refs={f"{fid}:{v}" for fid,f in data.get("frames",{}).items() for v in f.get("views",{})}
    try:
        teacher=MappingTeacher("gpt",{**review_settings(config["review"],capture),
            "max_calls_total":max_calls,"image_detail":"high"},dest)
    except TeacherError as error:
        audit["status"]="unavailable";audit["errors"].append(str(error))
        return finish()
    for n in range(max_calls):
        shown={};images=[]
        while pending and len(shown)<12:
            ident=pending.pop(0);g=candidates[ident];f=floors[g["floor"]]
            cells=sorted({tuple(map(int,f.index(p))) for p in g["edges"].values()})
            group={**g,"cells":[list(c) for c in cells]}
            picked=_view_info(data,group,f,capture,image_paths,4,refs)
            if not picked:
                continue
            path=dest/f"{ident}.jpg"
            row=_render(data,ident,group,f,picked,path)
            if row:
                shown[ident]={**row,"edges":g["edges"]};images.append(path)
        if not shown:break
        context={"scene":data["source"].get("scene"),"phase":"structural_portals","crossings":shown}
        audit["selected"].extend(shown);write_json(dest/f"request-{n+1:02d}.json",context)
        try:
            audit["requests"]+=1
            result=teacher.json_request(PROMPT,context,images)
            write_json(dest/f"response-{n+1:02d}.json",result)
            if not isinstance(result,dict) or set(result)!={"portals"} or not isinstance(result["portals"],dict) or set(result["portals"])!=set(shown):
                raise ValueError("expected exactly one decision per crossing")
            updates={k:_validate(result["portals"][k],s) for k,s in shown.items()}
            teacher.accept_review(PROMPT,context,images,result)
            previous.update(updates);audit["updates"].update(updates)
        except (TeacherError,OSError,ValueError,TypeError,KeyError,IndexError) as error:
            audit["errors"].append(str(error))
            teacher.reject_review(PROMPT,context,images)
    audit["api_attempts"]=teacher.calls if isinstance(teacher.calls,int) else 0
    audit["cache_hits"]=teacher.cache_hits if isinstance(teacher.cache_hits,int) else 0
    audit["status"]="partial" if pending or audit["errors"] or len(audit["updates"])<audit["eligible"] else "completed"
    return finish()


def portal_names_at(data,node):
    return [p["kind"] for p in data.get("semantic",{}).get("portals",{}).values() if node in p["anchors"]]


def structural_door_hints(planner,anchor,point,forward,direction_to):
    node=planner.nodes[anchor]
    result=[]
    for ident,p in planner.data.get("semantic",{}).get("portals",{}).items():
        if p["floor"]!=node.get("floor") or not set(node["regions"])&set(p["connections"]):
            continue
        distance=dist(point,p["position"])
        if distance<=3.:
            result.append({"id":ident,"label":p["kind"],"side":direction_to(point,forward,p["position"]),
                           "m":round(distance,2),"to":[planner.regions[r]["label"] for r in p["connections"]
                           if r not in node["regions"]],"semantic_confidence":"verified_map_crossing"})
    return result

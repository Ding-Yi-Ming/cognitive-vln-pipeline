"""GPT-first navigation entrances; semantic existence is independent of routing."""
from collections import Counter, defaultdict
from hashlib import sha256
from math import dist, isfinite
from pathlib import Path

import numpy as np

from ..io import read_json, relpath, write_json
from ..pipeline.teacher import TeacherError
from ..v2.geometry import Floor
from ..v2.original_photos import is_original
from ..v2.teacher_mapping import MappingTeacher
from .review_cache import review_settings

PROTOCOL = "gpt_space_entrance_discovery_v1"
PROMPT = """Identify all meaningful entrances and exits between distinct indoor spaces
for vision-language navigation. A portal is where a person enters or leaves
a room, functional zone, corridor, or smaller space such as a shower.
A physical door, leaf, frame, wall, or narrow passage is NOT required.
Include open-plan entrances and openings between distinct functional zones.
Discover entrances yourself from the photos, camera locations and map.
You are not restricted to any suggested graph crossing. Do not classify
door material or motion; include recognizable words such as sliding or
glass in the short description only when useful. Do not include furniture
doors, arbitrary positions inside a single space, or paths merely passing
a closed entrance. Use the coordinate-labelled grid to locate each portal.
Return {"portals":[{"cell":[x,z],"connects":["region ID","region ID"],
"description":"short navigation description","evidence_refs":["frame:view"],
"same_as":null,"edge":null}]}.
For entrances to a smaller space inside one mapped region, use just that
region ID and describe the smaller space. Coordinates are the displayed
integer grid cell indices, not world metres or image pixels. Return every
confirmed entrance you recognize. If it matches an existing known portal,
use its ID as same_as; otherwise null. edge is optional: select a supplied
edge only if it really passes through the entrance, or null. A null edge
does not invalidate the entrance. Cite only supplied photos. Return an
empty list if no entrance is supported. Do not guess missing information."""


def discovery_batches(data, capture, image_paths, views_per_batch):
    """Cover archived mapping keyframes by room, without door or width gates."""
    floors = {f.id: f for f in map(Floor.load, data["floor_maps"])}
    regions = data["semantic"]["regions"]
    owners = {(r["floor"], tuple(c)): rid for rid, r in regions.items() for c in r.get("cells", [])}
    nodes = data["geometry"]["nodes"]
    frames = data.get("frames", {})
    selected = set(data.get("semantic_observation_audit", {}).get("detector_refs", []))
    # The region evidence inventory contains every historical frame, not just
    # keyframes. Keep the SAM keyframes plus GPT naming seeds rather than
    # re-reviewing thousands of nearly identical photographs.
    selected.update(ref for r in regions.values() for ref in r.get("label_evidence", []))
    if not selected:
        selected = {fid+":"+view for fid, row in frames.items() for view in row.get("views", {})}
    # An original photograph may have a matched simulator camera. Use the
    # measured simulator pose and image, never official dataset camera poses.
    def simulator_ref(ref):
        fid, sep, view = ref.partition(":")
        row = frames.get(fid, {}).get("views", {}).get(view)
        if not sep or not row:
            return None
        if is_original(row):
            view = row.get("matched_simulator_view")
            if not view or view not in frames[fid]["views"]:
                return None
        return fid+":"+view
    refs = {r for ref in selected if (r:=simulator_ref(ref))}
    # Ensure even a region without selected detector photos can be reviewed.
    def item(ref, region_hint=None):
        fid, view = ref.split(":", 1)
        frame = frames.get(fid, {})
        row = frame.get("views", {}).get(view, {})
        camera = row.get("camera", {})
        pos = camera.get("position")
        if is_original(row) or not isinstance(pos, (list, tuple)) or len(pos)!=3 or not all(isinstance(v,(int,float)) and isfinite(v) for v in pos):
            return None
        robot = frame.get("pose", {}).get("position", pos)
        f = (floors[regions[region_hint]["floor"]] if region_hint is not None else
             min(floors.values(), key=lambda f: abs(f.y-robot[1]), default=None))
        if f is None:
            return None
        cell = f.index(robot)
        rid = region_hint or owners.get((f.id, cell))
        if rid is None:
            nearby = [(dist(robot, n["position"]), n["regions"][0]) for n in nodes.values()
                      if n["floor"]==f.id and len(n.get("regions",[]))==1]
            if not nearby:
                return None
            rid = min(nearby)[1]
        path = (image_paths or {}).get(ref)
        if path is None or not Path(path).is_file():
            if not row.get("rgb"):
                return None
            path = relpath(capture, row["rgb"])
        if not Path(path).is_file():
            return None
        return (f.id, rid), (0., ref, Path(path), camera, [rid])
    groups = defaultdict(list)
    for ref in sorted(refs):
        value = item(ref)
        if value:
            groups[value[0]].append(value[1])
    # Region naming seeds are explicitly associated with the space by GPT;
    # retain this evidence even on tiny elevated regions where the camera
    # position itself is closest to a different nominal floor.
    for rid, region in sorted(regions.items()):
        key=(region["floor"],rid)
        existing={p[1] for p in groups[key]}
        for ref in region.get("label_evidence", []):
            ref=simulator_ref(ref)
            if ref and ref not in existing and (value:=item(ref, rid)):
                groups[key].append(value[1]);existing.add(ref)
        if not groups[key]:
            # Prefer explicitly recorded room evidence for uncovered spaces.
            # One complete panorama-sized batch is enough to begin reviewing
            # a room; never claim that rooms without usable photos were reviewed.
            for ref in region.get("evidence_refs", []):
                ref=simulator_ref(ref)
                if ref and ref not in existing and (value:=item(ref, rid)):
                    groups[key].append(value[1]);existing.add(ref)
                if len(groups[key])>=views_per_batch:
                    break
    missing={rid for rid,r in regions.items() if not groups[(r["floor"],rid)]}
    if missing:
        for fid, row in sorted(frames.items()):
            for view in sorted(row.get("views", {})):
                ref=fid+":"+view
                if ref in refs:
                    continue
                value = item(ref)
                if value and value[0][1] in missing and len(groups[value[0]])<views_per_batch:
                    groups[value[0]].append(value[1])
    batches = {}
    for (fid,rid), items in sorted(groups.items()):
        # Stable spatial ordering; distinct measured camera directions retained.
        items.sort(key=lambda row: (tuple(row[3]["position"]), row[1]))
        for start in range(0,len(items),views_per_batch):
            picked=items[start:start+views_per_batch]
            key="space_"+sha256("|".join(r[1] for r in picked).encode()).hexdigest()[:20]
            batches[key]=(fid,rid,picked)
    return floors, batches, sorted(set(regions)-{rid for _,rid,_ in batches.values()})


def validate_discoveries(response, shown, known, floors):
    """Validate format/references only, not whether a GPT entrance really exists."""
    if not isinstance(response,dict) or set(response)!={"portals"} or not isinstance(response["portals"],list):
        raise ValueError("expected a list of entrances")
    f=floors[shown["floor"]]
    allowed=set(shown["candidate_categories"])
    refs={v["ref"] for v in shown["views"]}
    records=[]
    for row in response["portals"]:
        if not isinstance(row,dict) or not {"cell","connects","description","evidence_refs"}<=row.keys():
            raise ValueError("missing portal location or semantic fields")
        cell=row["cell"]; connections=row["connects"]; evidence=row["evidence_refs"]
        description=row["description"]; same=row.get("same_as"); edge=row.get("edge")
        if not isinstance(cell,list) or len(cell)!=2 or any(type(v) is not int for v in cell) or any(not 0<=v<n for v,n in zip(cell,f.nav.shape)):
            raise ValueError("portal cell must be an in-map grid coordinate")
        if not isinstance(connections,list) or not 1<=len(connections)<=2 or any(not isinstance(r,str) or r not in allowed for r in connections) or len(set(connections))!=len(connections):
            raise ValueError("portal connections must cite shown region IDs")
        if not isinstance(description,str) or not description.strip():
            raise ValueError("missing portal description")
        if not isinstance(evidence,list) or not evidence or any(not isinstance(r,str) or r not in refs for r in evidence):
            raise ValueError("portal must cite supplied photographs")
        if same is not None and (not isinstance(same,str) or same not in known or known[same]["floor"]!=f.id):
            raise ValueError("unknown existing portal ID")
        # A missing or unsupported edge cannot veto semantic existence.
        edge=edge if isinstance(edge,str) and edge in shown.get("edges",{}) else None
        records.append({"kind":"portal","floor":f.id,"cell":cell,"position":f.xyz(tuple(cell)),
                        "connections":connections,"description":description.strip(),
                        "evidence_refs":sorted(set(evidence)),"edge":edge,"same_as":same})
    return records


def run_discovery(data,capture,config,dest,*,image_paths=None,max_calls=None):
    from .region_boundary_review import _render
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    cfg=config.get("portal_review",{})
    views=cfg.get("views_per_batch",8);attempts=cfg.get("max_attempts",3)
    if type(views) is not int or not 1<=views<=12 or type(attempts) is not int or attempts<1:
        raise ValueError("invalid portal discovery batch settings")
    floors,batches,missing=discovery_batches(data,capture,image_paths,views)
    manifest={k:{"floor":fid,"region":rid,"refs":[p[1] for p in picked]} for k,(fid,rid,picked) in batches.items()}
    stored=dest/"discovery-verdicts.json"
    sem=data["semantic"]
    known={}; done=set()
    if stored.is_file():
        saved=read_json(stored)
        if saved.get("protocol")!=PROTOCOL or saved.get("batches")!=manifest:
            raise ValueError("saved portal discovery differs from current archived views")
        known=saved["portals"];done=set(saved["completed"])
    audit={"protocol":PROTOCOL,"requests":0,"api_attempts":0,"cache_hits":0,"selected":[],
           "errors":[],"updates":{},"eligible":len(batches)-len(done),"candidate_count":len(batches),
           "candidate_scopes":{"region_view_batches":len(batches)},"without_images":missing,
           "unreviewed":sorted(set(batches)-done),"status":"not_needed",
           "regions_without_images":missing,"reviewed_view_count":sum(len(manifest[k]["refs"]) for k in done)}
    write_json(dest/"discovery-batches.json",manifest)
    def finish():
        if done:
            # New discovery supersedes old architectural candidate verdicts.
            sem["portal_discovery_protocol"]=PROTOCOL
            sem["portal_reviews"]=known
        audit["unreviewed"]=sorted(set(batches)-done)
        audit["reviewed_view_count"]=sum(len(manifest[k]["refs"]) for k in done)
        audit["decisions"]={"portal":len(known)}
        if audit["status"] not in {"unavailable","budget_limited"}:
            audit["status"]="partial" if audit["unreviewed"] or missing else "completed"
        write_json(dest/"audit.json",audit)
        return audit
    if not audit["unreviewed"]:
        return finish()
    budget=max_calls if max_calls is not None else len(audit["unreviewed"])*attempts
    if budget<=0:
        audit["status"]="budget_limited";return finish()
    try:
        teacher=MappingTeacher("gpt",{**review_settings(config["review"],capture,region=True),
            "max_calls_total":budget,"image_detail":"high"},dest)
    except TeacherError as error:
        audit["status"]="unavailable";audit["errors"].append(str(error));return finish()
    regions=sem["regions"];geometry=data["geometry"];nodes=geometry["nodes"]
    for key,(fid,rid,picked) in batches.items():
        if key in done or audit["requests"]>=budget:
            continue
        f=floors[fid]
        all_regions=sorted(k for k,r in regions.items() if r["floor"]==fid)
        cells=regions[rid].get("cells") or [list(f.index(p[3]["position"])) for p in picked]
        # Existing graph paths are optional location aids, never a discovery gate.
        edges={eid:e["path"] for eid,e in geometry["edges"].items()
               if nodes[e["from"]]["floor"]==fid and nodes[e["to"]]["floor"]==fid
               and (rid in nodes[e["from"]].get("regions",[]) or rid in nodes[e["to"]].get("regions",[]))}
        group={"floor":fid,"candidates":all_regions,"cells":cells,"discovery":True}
        path=dest/(key+".jpg")
        shown=_render(data,key,group,f,picked,path)
        if not shown:
            audit["without_images"].append(key);continue
        shown.pop("cells",None)
        # Supply edge endpoints and actual paths as coordinate hints, not choices.
        shown["edges"]={eid:[list(map(int,f.index(p))) for p in points] for eid,points in edges.items()}
        shown["focus_region"]=rid
        shown["known_portals"]={k:{v:r[v] for v in ("cell","connections","description")}
                              for k,r in known.items() if r["floor"]==fid}
        context={"scene":data["source"].get("scene"),"phase":"space_entrance_discovery","map":shown}
        audit["selected"].append(key)
        for attempt in range(attempts):
            if audit["requests"]>=budget:break
            audit["requests"]+=1;n=audit["requests"]
            write_json(dest/f"request-{n:03d}.json",context)
            try:
                response=teacher.json_request(PROMPT,context,[path])
                write_json(dest/f"response-{n:03d}.json",response)
                records=validate_discoveries(response,shown,known,floors)
                teacher.accept_review(PROMPT,context,[path],response)
                for i,record in enumerate(records):
                    same=record.pop("same_as")
                    ident=same or "portal_"+sha256(f"{key}:{i}".encode()).hexdigest()[:20]
                    if same:
                        record["evidence_refs"]=sorted(set(record["evidence_refs"])|set(known[same]["evidence_refs"]))
                    known[ident]=record;audit["updates"][ident]=record
                done.add(key)
                write_json(stored,{"protocol":PROTOCOL,"batches":manifest,"completed":sorted(done),"portals":known})
                break
            except (TeacherError,OSError,ValueError,TypeError,KeyError,IndexError) as error:
                audit["errors"].append({"batch":key,"error":str(error)})
                teacher.reject_review(PROMPT,context,[path])
                context={**context,"validation_feedback":str(error)}
    audit["api_attempts"]=teacher.calls if isinstance(teacher.calls,int) else 0
    audit["cache_hits"]=teacher.cache_hits if isinstance(teacher.cache_hits,int) else 0
    return finish()


def bind_discovered(data):
    """Keep every GPT portal. Attach only already measured, compatible crossings."""
    from .portal_review import crossing_candidates, _binding
    from .map import project_on_path
    sem=data["semantic"];geometry=data["geometry"];nodes=geometry["nodes"];edges=geometry["edges"]
    candidates=crossing_candidates(data)
    portals={};unbound={};anchors=set()
    for ident,record in sem["portal_reviews"].items():
        point=record["position"];connections=record["connections"];fid=record["floor"]
        scope="between_regions" if len(connections)==2 else "within_region"
        portal={**record,"scope":scope,"motion":"unknown","material":"unknown",
                "geometry_edges":[],"directions":{},"sides":{},"normal_xz":[0.,0.],"anchors":[],
                "binding_status":"semantic_only"}
        options={}
        if scope=="between_regions":
            for g in candidates.values():
                if g["floor"]==fid and set(g["candidates"])==set(connections):
                    options.update({eid:p for eid,p in g["edges"].items() if dist(point,p)<=.40})
        else:
            # A same-room entrance may be a nearby parallel path. Require GPT
            # to explicitly identify the crossing edge before attaching it.
            selected=record.get("edge")
            if selected in edges:
                e=edges[selected]
                if all(nodes[e[k]]["floor"]==fid and connections[0] in nodes[e[k]].get("regions",[]) for k in ("from","to")):
                    where=project_on_path(e["path"],point,height_aware=True)
                    if where and where[0]<=.30 and abs(where[2][1]-point[1])<=.25:
                        options[selected]=where[2]
                        reverse=e["to"]+">"+e["from"]
                        if reverse in edges:options[reverse]=where[2]
        if options:
            selected=record.get("edge") if record.get("edge") in options else min(options,key=lambda e:(dist(point,options[e]),e))
            threshold=options[selected]
            bound=_binding(threshold,selected,options,geometry)
            if bound:
                portal.update(bound,threshold_position=threshold,binding_status="verified_crossing")
                anchors.update(bound["anchors"])
        if portal["binding_status"]=="semantic_only":
            # Expose a nearby stopping node, not a claimed traversable door.
            for rid in connections:
                choices=[(dist(point,n["position"]),nid) for nid,n in nodes.items()
                         if n["floor"]==fid and rid in n.get("regions",[]) and n.get("adjacent")
                         and n.get("navigation_attributes",{}).get("can_stop",True)
                         and n.get("navigation_attributes",{}).get("can_traverse",True)]
                if choices and min(choices)[0]<=1.10:
                    portal["anchors"].append(min(choices)[1])
            portal["anchors"]=sorted(set(portal["anchors"]))
            unbound[ident]={**portal,"reason":"no_verified_crossing"}
        portals[ident]=portal
        for rid in connections:
            sem["regions"][rid].setdefault("portals",[]).append(ident)
        if scope=="between_regions" and portal["geometry_edges"]:
            ra,rb=connections
            sem["relations"][f"structural:{ident}"]={"subject":ra,"object":rb,
                "type":"connected_by_door","portal":ident,"status":"verified_geometry_and_visual",
                "edges":portal["geometry_edges"],"evidence_refs":record["evidence_refs"]}
    sem["portals"]=portals;sem["unbound_portals"]=unbound
    return sorted(anchors)

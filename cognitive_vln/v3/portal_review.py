"""Visual names for measured room crossings, separate from detector objects.

A portal is optional semantic evidence on an existing graph edge. Neither a
GPT response nor a portal record may create, unlock or move a geometry edge.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from math import dist
from pathlib import Path
import json

import numpy as np

from ..io import read_json, write_json
from ..pipeline.teacher import TeacherError
from ..v2.geometry import Floor
from ..v2.teacher_mapping import MappingTeacher
from .review_cache import review_settings

PROTOCOL = "structural_crossing_visual_review_v2"
KINDS = {"door", "doorway", "open_passage", "uncertain"}
DOOR_MOTIONS = {"hinged", "sliding", "folding", "revolving", "unknown"}
DOOR_MATERIALS = {"glass", "wood", "metal", "mixed", "unknown"}
PORTAL_HINTS = {"door", "doorway", "shower", "shower head", "shower door",
                "shower enclosure", "shower curtain", "glass door", "sliding door"}
PROMPT = """Review only the indicated crossing or its immediate enclosure.
Yellow cells mark candidate crossing locations, not proof of a doorway.
Use the numbered photos, their camera positions, and the measured edge
locations to tell apart adjacent openings. Look for both room-to-room doors
and doors inside one room, including glass shower doors. Cupboard, cabinet,
appliance doors, mirrors, fixed shower screens and open-plan seams are not
doors that a person passes through. A visible movable leaf is door; a real
framed or walled opening without a visible leaf is doorway. For a clear
ordinary free-space seam return open_passage. If evidence is ambiguous,
return uncertain. Door motion and material may both be unknown.
Choose an existing edge only if its marked crossing actually passes through
the observed opening. For an interior candidate, use edge=null if a nearby
real door is clearly visible but its threshold cannot be tied to any
supplied edge. Never attach a door to a parallel path beside the opening.
For open_passage and uncertain, choose a provided edge as the candidate
under review. Cite only the supplied visual references for that candidate.
Return exactly {"portals":{"candidate_id":{"kind":"door/doorway/open_passage/uncertain",
"edge":"provided edge ID or null","motion":"hinged/sliding/folding/revolving/unknown",
"material":"glass/wood/metal/mixed/unknown","evidence_refs":["frame:view"]}}}.
Use unknown for motion and material when kind is not door."""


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
            output[ident]={"floor":fid,"candidates":list(pair),"edges":cluster,
                           "scope":"between_regions"}
    for (fid,rid), clusters in _interior_crossings(data, floors, labels).items():
        for cluster in clusters:
            cell = floors[fid].index(next(iter(cluster.values())))
            ident = f"interior_{rid}_{fid}_{cell[0]}_{cell[1]}"
            # Several approaches can be mapped in one small enclosure.
            if ident in output:
                ident += "_" + next(iter(cluster)).replace(">", "_")
            output[ident] = {"floor":fid, "candidates":[rid], "edges":cluster,
                             "scope":"within_region"}
    return output


def _interior_crossings(data, floors, labels):
    nodes = data["geometry"]["nodes"]
    edges = data["geometry"]["edges"]
    regions = data["semantic"]["regions"]
    hints = defaultdict(list)
    for obj in data["semantic"].get("entities", {}).values():
        pos, rid = obj.get("position"), obj.get("region")
        if (pos is not None and rid in regions and obj.get("status") in {"confirmed", "corrected", "gpt_observed"}
                and obj.get("category") in PORTAL_HINTS):
            hints[rid].append(pos)
    groups = defaultdict(list)
    paired = {(e["from"], e["to"]): eid for eid, e in edges.items()}
    for eid, edge in sorted(edges.items()):
        a, b = nodes[edge["from"]], nodes[edge["to"]]
        fid, memberships = a["floor"], a.get("regions", [])
        reverse = paired.get((edge["to"], edge["from"]))
        if (reverse is not None and reverse < eid or fid not in floors or fid != b["floor"]
                or a.get("generated_for_approach") or b.get("generated_for_approach")
                or len(memberships) != 1 or memberships != b.get("regions")):
            continue
        rid = memberships[0]
        f = floors[fid]
        path = edge["path"]
        distances = np.r_[0., np.cumsum([dist(p, q) for p, q in zip(path, path[1:])])]
        if len(path) < 2 or distances[-1] < 2 * f.cell:
            continue
        stations = np.unique(np.r_[distances, np.arange(f.cell, distances[-1], f.cell)])
        points = np.stack([np.interp(stations, distances, np.asarray(path)[:, axis]) for axis in range(3)], axis=1)
        cells = [f.index(p) for p in points]
        widths = [float(f.clearance[c]) if f.contains(c) and labels[fid].get(c) == rid else float("inf")
                  for c in cells]
        eligible = []
        for i, (along, p, clearance) in enumerate(zip(stations, points, widths)):
            if min(along, distances[-1] - along) < f.cell or not np.isfinite(clearance):
                continue
            left = [w for s, w in zip(stations[:i], widths[:i]) if along-s <= .65 and np.isfinite(w)]
            right = [w for s, w in zip(stations[i+1:], widths[i+1:]) if s-along <= .65 and np.isfinite(w)]
            bottleneck = clearance <= .42 and min(max(left, default=0), max(right, default=0)) >= clearance + .06
            fixture_range = min((dist(p[[0, 2]], (q[0], q[2])) for q in hints[rid]), default=float("inf"))
            if bottleneck or fixture_range <= 1.60:
                eligible.append((not bottleneck, clearance if bottleneck else abs(along-distances[-1]/2),
                                 fixture_range, i))
        if eligible:
            point = points[min(eligible)[-1]].tolist()
            clusters = groups[(fid, rid)]
            cluster = next((g for g in clusters if all(dist(point, p) <= .60 for p in g.values())), None)
            if cluster is None:
                cluster = {}
                clusters.append(cluster)
            cluster[eid] = point
            if reverse is not None:
                cluster[reverse] = point
    return groups


def _validate(row, shown):
    required = {"kind","edge","evidence_refs"}
    if not isinstance(row,dict) or set(row) not in (required, required|{"motion","material"}):
        raise ValueError("invalid portal record")
    kind,edge,refs=row["kind"],row["edge"],row["evidence_refs"]
    unbound = edge is None and kind in {"door","doorway"} and shown.get("scope") == "within_region"
    if kind not in KINDS or (not unbound and (not isinstance(edge,str) or edge not in shown["edges"])):
        raise ValueError("invalid crossing kind or edge")
    if (not isinstance(refs,list) or not refs or
        any(not isinstance(r,str) or r not in {v["ref"] for v in shown["views"]} for r in refs)):
        raise ValueError("missing or invented portal evidence")
    motion, material = row.get("motion", "unknown"), row.get("material", "unknown")
    if (motion not in DOOR_MOTIONS or material not in DOOR_MATERIALS
            or kind != "door" and (motion, material) != ("unknown", "unknown")):
        raise ValueError("invalid door motion or material")
    return {"kind":kind,"edge":edge,"evidence_refs":sorted(set(refs)),
            "motion":motion, "material":material}


def portal_label(portal):
    if portal["kind"] == "doorway":
        return "doorway"
    qualifiers = [portal.get(k, "unknown") for k in ("motion", "material")]
    return " ".join([q for q in qualifiers if q != "unknown"] + ["door"])


def portal_event(ident, portal, along, direction=None, *, confidence="verified_geometry_and_visual"):
    travel = {k: direction[k] for k in ("from_side","to_side","from_node","to_node","heading_xz")} if direction else {}
    return {"type":"cross_portal","label":portal_label(portal),"portal":ident,
            "s_m":along,"confidence":confidence,**travel}


def route_portal_events(data, geometry_edges, project):
    witnesses = set(geometry_edges)
    for ident, portal in data["semantic"].get("portals",{}).items():
        attached = witnesses.intersection(portal["geometry_edges"])
        if not attached:
            continue
        where = project(portal["position"],height_aware=True)
        if where and where[0]<=.30 and abs(where[2][1]-portal["position"][1])<=.25:
            edge = next(e for e in geometry_edges if e in attached)
            travel = portal.get("directions",{}).get(edge)
            yield portal_event(ident,portal,round(where[1],4),travel)


def _binding(point, selected, candidates, geometry):
    """Bind only edges whose endpoints straddle the reviewed threshold."""
    nodes, edges = geometry["nodes"], geometry["edges"]
    origin = np.asarray(point)[[0, 2]]
    chosen = edges[selected]
    a, b = chosen["from"], chosen["to"]
    axis = (np.asarray(chosen["path"][-1])-chosen["path"][0])[[0, 2]]
    norm = np.linalg.norm(axis)
    if norm < .05:
        return None
    axis /= norm
    sides = {side: {"node": nid, "position": nodes[nid]["position"],
                    "region": nodes[nid]["regions"][0]} for side, nid in (("a", a), ("b", b))}
    directions = {}
    for eid, crossing in candidates.items():
        if dist(point, crossing) > .40:
            continue
        edge = edges[eid]
        u, v = (np.asarray(nodes[edge[k]]["position"])[[0, 2]] - origin for k in ("from", "to"))
        left, right = float(u @ axis), float(v @ axis)
        if left * right >= 0 or min(abs(left), abs(right)) < .04:
            continue
        delta = v - u
        span = np.linalg.norm(delta)
        if span < .05 or abs(float(delta @ axis))/span < .55:
            continue
        start, end = ("a","b") if left < right else ("b","a")
        heading = delta/span
        directions[eid] = {"from_side":start, "to_side":end, "from_node":edge["from"], "to_node":edge["to"],
                           "heading_xz":[round(float(component), 4) for component in heading]}
    if selected not in directions:
        return None
    return {"sides":sides,"directions":directions,"normal_xz":axis.tolist(),
            "geometry_edges":sorted(directions),"anchors":[a,b]}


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
        sem.pop("unbound_portals", None)
        return []
    candidates=crossing_candidates(data)
    frames=data.get("frames",{});refs={f"{k}:{v}" for k,f in frames.items() for v in f.get("views",{})}
    old=sem["portal_reviews"]
    valid={};portals={};unbound={};anchors=set()
    for ident,r in old.items():
        g=candidates.get(ident)
        if (not g or not isinstance(r,dict) or r.get("kind") not in KINDS or not r.get("evidence_refs")
                or not set(r["evidence_refs"])<=refs):
            continue
        if r.get("edge") not in g["edges"] and not (
                r.get("edge") is None and g["scope"]=="within_region" and r["kind"] in {"door","doorway"}):
            continue
        valid[ident]=r
        if r["kind"] not in {"door","doorway"}:
            continue
        record={"kind":r["kind"],"floor":g["floor"],"scope":g["scope"],
                "connections":g["candidates"],"evidence_refs":r["evidence_refs"],
                "motion":r.get("motion","unknown"),"material":r.get("material","unknown")}
        point=g["edges"].get(r.get("edge"))
        bound=_binding(point,r["edge"],g["edges"],data["geometry"]) if point is not None else None
        if bound is None:
            unbound[ident]={**record,"reason":"threshold_not_bound_to_measured_crossing",
                            "selected_edge":r.get("edge")}
            continue
        portals[ident]={**record,**bound,"position":point}
        anchors.update(bound["anchors"])
        for rid in g["candidates"]:
            sem["regions"][rid].setdefault("portals",[]).append(ident)
        if g["scope"]=="between_regions":
            ra,rb=g["candidates"]
            sem["relations"][f"structural:{ident}"]={"subject":ra,"object":rb,
                "type":"connected_by_door","portal":ident,"status":"verified_geometry_and_visual",
                "edges":bound["geometry_edges"],"evidence_refs":r["evidence_refs"]}
    sem["portal_reviews"]=valid;sem["portals"]=portals
    sem["unbound_portals"]=unbound
    return sorted(anchors)


from ..performance import timed

@timed("portal_review")
def run_portal_review(data,capture,config,dest,*,image_paths=None,max_calls=None):
    """Review the whole candidate inventory unless given a shared call budget."""
    from .region_boundary_review import _view_info, _render
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    cfg=config.get("portal_review",{})
    batch_size=cfg.get("batch_size",6)
    attempts=cfg.get("max_attempts",3)
    if (type(batch_size) is not int or not 1 <= batch_size <= 12
            or type(attempts) is not int or attempts < 1):
        raise ValueError("invalid portal review batch size or attempts")
    audit={"protocol":PROTOCOL,"requests":0,"api_attempts":0,"cache_hits":0,"selected":[],
           "errors":[],"updates":{},"eligible":0,"candidate_count":0,"status":"not_needed",
           "without_images":[],"unreviewed":[]}
    def finish():
        write_json(dest/"audit.json",audit)
        return audit
    if not data.get("floor_maps") or not data.get("geometry",{}).get("edges"):
        return finish()
    candidates=crossing_candidates(data)
    previous=data["semantic"].setdefault("portal_reviews",{})
    stored=dest/"verdicts.json"
    if stored.is_file():
        saved=read_json(stored)
        if saved.get("protocol") != PROTOCOL or saved.get("candidates") != candidates:
            raise ValueError("saved portal review differs from the current frozen candidate set")
        previous.update(saved["verdicts"])
    audit["candidate_count"]=len(candidates)
    audit["candidate_scopes"]=dict(Counter(g["scope"] for g in candidates.values()))
    write_json(dest/"candidates.json",candidates)
    pending=[k for k in candidates if k not in previous or not isinstance(previous[k],dict) or
             previous[k].get("kind")=="uncertain" or
             (previous[k].get("kind")=="door" and not {"motion","material"}<=previous[k].keys()) or
             (previous[k].get("edge") not in candidates[k]["edges"] and not (
                 previous[k].get("edge") is None and candidates[k]["scope"]=="within_region"
                 and previous[k].get("kind") in {"door","doorway"}))]
    audit["eligible"]=len(pending)
    audit["unreviewed"]=list(pending)
    if not pending or (max_calls is not None and max_calls<=0):
        if pending:audit["status"]="budget_limited"
        return finish()
    floors={f.id:f for f in map(Floor.load,data["floor_maps"])}
    # Use all actual captured views as candidates, not just sparse room seeds.
    refs={f"{fid}:{v}" for fid,f in data.get("frames",{}).items() for v in f.get("views",{})}
    # In unrestricted mode budget enough requests for even isolated retry items.
    budget=max_calls if max_calls is not None else len(pending)*attempts
    try:
        teacher=MappingTeacher("gpt",{**review_settings(config["review"],capture,region=True),
            "max_calls_total":budget,"image_detail":"high"},dest)
    except TeacherError as error:
        audit["status"]="unavailable";audit["errors"].append(str(error))
        return finish()
    shown_rows={}
    validation_errors={}
    tries=Counter()
    while pending and audit["requests"]<budget:
        ids,pending=pending[:batch_size],pending[batch_size:]
        shown={}
        for ident in ids:
            if ident in shown_rows:
                shown[ident]=shown_rows[ident]
                continue
            g=candidates[ident];f=floors[g["floor"]]
            cells=sorted({tuple(map(int,f.index(p))) for p in g["edges"].values()})
            group={**g,"cells":[list(c) for c in cells],"portal_edges":{
                eid:data["geometry"]["edges"][eid]["path"] for eid in g["edges"]}}
            picked=_view_info(data,group,f,capture,image_paths,4,refs)
            path=dest/f"{ident}.jpg"
            row=_render(data,ident,group,f,picked,path) if picked else None
            if row:
                shown_rows[ident]=shown[ident]={**row,"edges":g["edges"],"scope":g["scope"]}
            else:
                audit["without_images"].append(ident)
        if not shown:
            continue
        images=[dest/f"{ident}.jpg" for ident in shown]
        context={"scene":data["source"].get("scene"),"phase":"structural_portals","crossings":shown}
        corrections={k:validation_errors[k] for k in shown if k in validation_errors}
        if corrections:
            context["validation_feedback"]=corrections
            context["attempt"]={k:tries[k]+1 for k in shown}
        tries.update(shown.keys())
        audit["selected"].extend(k for k in shown if k not in audit["selected"])
        audit["requests"]+=1
        n=audit["requests"]
        write_json(dest/f"request-{n:02d}.json",context)
        errors={}
        updates={}
        try:
            result=teacher.json_request(PROMPT,context,images)
            write_json(dest/f"response-{n:02d}.json",result)
            if (not isinstance(result,dict) or set(result)!={"portals"} or not isinstance(result["portals"],dict)
                    or result["portals"].keys()-shown.keys()):
                raise ValueError("expected exactly one decision per crossing")
            for k,s in shown.items():
                try:
                    updates[k]=_validate(result["portals"].get(k),s)
                except (ValueError,TypeError) as error:
                    errors[k]=str(error)
        except (TeacherError,OSError,ValueError,TypeError,KeyError,IndexError) as error:
            errors={k:str(error) for k in shown}
        if errors:
            teacher.reject_review(PROMPT,context,images)
            validation_errors.update(errors)
            audit["errors"].append({"request":n,"candidates":errors})
            pending.extend(k for k in shown if k in errors and tries[k]<attempts)
        else:
            teacher.accept_review(PROMPT,context,images,result)
        if updates:
            previous.update(updates);audit["updates"].update(updates)
            write_json(stored,{"protocol":PROTOCOL,"candidates":candidates,"verdicts":previous})
    audit["api_attempts"]=teacher.calls if isinstance(teacher.calls,int) else 0
    audit["cache_hits"]=teacher.cache_hits if isinstance(teacher.cache_hits,int) else 0
    audit["unreviewed"]=[k for k in audit["unreviewed"] if k not in audit["updates"]]
    audit["decisions"]=dict(Counter(r["kind"] for r in audit["updates"].values()))
    audit["status"]="partial" if audit["unreviewed"] else "completed"
    return finish()


def portal_names_at(data,node):
    return [portal_label(p) for p in data.get("semantic",{}).get("portals",{}).values() if node in p["anchors"]]


def structural_door_hints(planner,anchor,point,forward,direction_to):
    node=planner.nodes[anchor]
    result=[]
    for ident,p in planner.data.get("semantic",{}).get("portals",{}).items():
        if p["floor"]!=node.get("floor") or not set(node["regions"])&set(p["connections"]):
            continue
        distance=dist(point,p["position"])
        if distance<=3.:
            result.append({"id":ident,"label":portal_label(p),"side":direction_to(point,forward,p["position"]),
                           "m":round(distance,2),"to":[planner.regions[r]["label"] for r in p["connections"]
                           if r not in node["regions"]],"semantic_confidence":"verified_map_crossing"})
    return result

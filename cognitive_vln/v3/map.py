"""Ground a reviewed semantic map in frozen V2 geometry and original sensor evidence."""
import argparse
from collections import defaultdict
from copy import deepcopy
from math import dist
from pathlib import Path

import numpy as np

from ..habitat import camera_points, direction, signed_turn
from ..io import file_digest, read_json, relpath, write_json
from ..pipeline.world import length, vector
from ..v2.build import load_depth, read_traces
from ..v2.geometry import Floor, edge_route, graph_distances
from ..v2.semantic import route_points, decision_graph
from ..v2.coverage import assert_connected_graph
from ..v2.navigation import line_checked
from .review import run_review, validate_review


def horizontal(a, b):
    return dist((a[0],a[2]),(b[0],b[2]))


def nearest(nodes, point, maximum, region=None):
    candidates = [(dist(point, row["position"]), key) for key,row in nodes.items()
                  if region is None or region in row["regions"]]
    distance, key = min(candidates, default=(float("inf"), None))
    return key if distance <= maximum else None


class Observations:
    def __init__(self, frames, root, nodes, floors):
        self.frames, self.root, self.nodes, self.floors = frames,root,nodes,floors
        self.depths={}

    def panel(self, ref):
        frame,view = ref.split(":")
        return self.frames[frame]["views"][view]

    def pose(self, ref):
        return self.frames[ref.split(":")[0]]["pose"]["position"]

    def project(self, mark):
        ref,x,y=mark
        item=self.panel(ref)
        if ref not in self.depths:
            self.depths[ref]=load_depth(relpath(self.root,item["depth"]))
        depth=self.depths[ref]
        height,width=depth.shape
        col,row=int(x*(width-1)),int(y*(height-1))
        window=depth[max(0,row-4):row+5,max(0,col-4):col+5]
        values=window[np.isfinite(window)&(window>.12)&(window<6.)]
        if not len(values)>=24:
            return None
        med=float(np.median(values))
        stable=values[np.abs(values-med)<.20]
        if len(stable)<.62*len(values):
            return None
        return camera_points(np.array([col]),np.array([row]),np.array([med]),item["camera"])[0].tolist()

    def floor_anchor(self, mark, maximum=.50):
        p=self.pose(mark) if isinstance(mark,str) else self.project(mark)
        if p is None or min(abs(p[1]-f.y) for f in self.floors)>.22:
            return None
        if any(f.links is not None for f in self.floors):
            f=min(self.floors,key=lambda f:abs(f.y-p[1]))
            candidates=sorted((dist(p,row["position"]),n) for n,row in self.nodes.items() if row["floor"]==f.id)
            return next((n for d,n in candidates if d<=maximum and line_checked(f,p,self.nodes[n]["position"])),None)
        return nearest(self.nodes,p,maximum)

    def viewpoint(self, ref, location=None):
        p=self.pose(ref)
        anchor=self.floor_anchor(ref,.95)
        if not anchor or ":" not in ref:
            return None
        camera=self.panel(ref)["camera"]
        forward=camera_points(np.array([camera["cx"]]),np.array([camera["cy"]]),np.array([1.]),camera)[0]-camera["position"]
        if location is not None and horizontal(location,p)>.15:
            forward=vector(p,location)
        return {"node":anchor,"frame":ref,"bearing_deg":round(signed_turn([0,0,-1],forward),1)}


def best_position(points):
    if not points:
        return None
    best=max(points,key=lambda p:sum(dist(p,q)<.75 for q in points))
    consistent=[q for q in points if dist(best,q)<.75]
    return np.median(consistent,axis=0).tolist()


def project_on_path(path, point):
    """Measure x/z projection onto the active polyline, with arc lengths in meters."""
    best=None
    offset=0.
    for a,b in zip(path,path[1:]):
        ab=vector(a,b)
        normal=float(ab[0]**2+ab[2]**2)
        segment=dist(a,b)
        if normal>.000001:
            delta=vector(a,point)
            t=float(np.clip((delta[0]*ab[0]+delta[2]*ab[2])/normal,0.,1.))
            projected=(np.asarray(a)+t*ab).tolist()
            gap=horizontal(projected,point)
            candidate=(gap,offset+t*segment,projected,a,b)
            if best is None or candidate[:2]<best[:2]:
                best=candidate
        offset+=segment
    return best


def route_evidence(data,path,node_ids):
    """Recompute events on the exact execution path after smoothing or trimming."""
    if len(path)<2:
        return []
    nodes=data["geometry"]["nodes"]
    entities=data["semantic"]["entities"]
    result=[]
    total=length(path)
    member_regions=None
    for n in node_ids:
        row=nodes[n]
        where=project_on_path(path,row["position"])
        if where is None or where[0]>.39:
            continue
        if member_regions and row["regions"] and member_regions!=row["regions"]:
            result.append({"type":"enter_region","label":data["semantic"]["regions"][row["regions"][0]]["label"],
                           "region":row["regions"][0],"s_m":where[1],"confidence":"map_inferred"})
        if row["regions"]:
            member_regions=row["regions"]
    for eid,obj in entities.items():
        if obj["category"]=="door" and obj.get("threshold"):
            threshold=nodes[obj["threshold"]]["position"]
            where=project_on_path(path,threshold)
            if where and where[0]<=.28 and .10<where[1]<total-.07:
                result.append({"type":"cross_portal","label":obj["name"],"entity":eid,"s_m":where[1],
                               "confidence":"projected_threshold","side":direction(signed_turn(
                               vector(where[3],where[4]),vector(where[2],obj["position"] or threshold)))})
            continue
        if obj["position"] is None:
            viewpoints=[x for x in obj["views"] if x["node"] in node_ids]
            if viewpoints:
                where=project_on_path(path,nodes[viewpoints[0]["node"]]["position"])
                if where and where[0]<.4:
                    result.append({"type":"visible_landmark","label":obj["name"],"entity":eid,"s_m":where[1],
                                   "confidence":"view_only"})
            continue
        where=project_on_path(path,obj["position"])
        if where is None or where[0]>1.10 or abs(where[2][1]-obj["position"][1])>1.62:
            continue
        end=horizontal(path[-1],obj["position"])<=.85 and where[1]>=total-.26
        if where[1]<.13 and not end:
            continue
        side=direction(signed_turn(vector(where[3],where[4]),vector(where[2],obj["position"])))
        result.append({"type":"approach_landmark" if end else "pass_landmark","label":obj["name"],
                       "entity":eid,"s_m":where[1],"side":side,"confidence":"depth_projected"})
    arc=0.
    for a,b,c in zip(path,path[1:],path[2:]):
        arc+=dist(a,b)
        before,after=vector(a,b),vector(b,c)
        turn=signed_turn(before,after)
        if abs(turn)>=34 and min(dist(a,b),dist(b,c))>=.27:
            result.append({"type":"turn","label":direction(turn),"s_m":arc,"confidence":"geometry"})
    selected={}
    for event in sorted(result,key=lambda r:r["s_m"]):
        event["s_m"]=round(float(np.clip(event["s_m"],0,total)),4)
        key=(event["type"],event.get("entity",event["label"]),round(event["s_m"]*3) if event["type"]=="turn" else None)
        selected.setdefault(key,event)
    return list(selected.values())


def build_geometry_evidence(old, review, capture, traces):
    result=deepcopy(old)
    result["schema_version"]=3
    nodes=result["geometry"]["nodes"]
    edges=result["geometry"]["edges"]
    floors=[Floor.load(r) for r in result["floor_maps"]]
    observer=Observations(result["frames"],capture,nodes,floors)
    regions={}
    membership={}
    for rid, row in review["regions"].items():
        anchors=sorted({n for mark in row["seeds"] if (n:=observer.floor_anchor(mark))})
        refs=[mark if isinstance(mark,str) else mark[0] for mark in row["seeds"]]
        regions[rid]={"label":row["label"],"category":row["category"],"anchors":anchors,"nodes":[],
                      "entities":[],"portals":[],"evidence_refs":refs,
                      "status":"inferred_from_visual_anchors" if anchors else "visible_unanchored"}
        for anchor in anchors:
            costs,_=graph_distances(nodes,edges,anchor)
            for node,cost in costs.items():
                if cost<=row["radius_m"] and (cost,rid)<membership.get(node,(float("inf"),"")):
                    membership[node]=(cost,rid)
    for key,row in nodes.items():
        row["regions"]=[membership[key][1]] if key in membership else []
        row["entities"]=[]
        if row["regions"]:
            regions[row["regions"][0]]["nodes"].append(key)
    for row in regions.values():
        if row["nodes"]:
            positions=np.array([nodes[n]["position"] for n in row["nodes"]])
            row["observed_bounds_xz"]=[positions[:,[0,2]].min(axis=0).tolist(),positions[:,[0,2]].max(axis=0).tolist()]

    entities={}
    for eid,row in review["entities"].items():
        pins=[p for mark in row["pins"] if (p:=observer.project(mark)) is not None]
        refs=[r[0] for r in row["pins"]]
        pos=best_position(pins)
        rid=row["region"]
        floor_point=[pos[0],observer.pose(refs[0])[1],pos[2]] if pos else None
        near=nearest(nodes,floor_point,1.1,rid) if floor_point else None
        if not near and floor_point:
            near=nearest(nodes,floor_point,.65)
        viewpoints=[v for ref in refs if (v:=observer.viewpoint(ref,pos))]
        targets=[]
        for label,*mark in row.get("targets",[]):
            ref=mark[0]
            anchor=observer.floor_anchor(ref if len(mark)==1 else mark,.43)
            if anchor:
                targets.append({"kind":label,"node":anchor,"evidence_ref":ref,
                                "status":"observed_pose" if len(mark)==1 else "floor_depth"})
        if near and not any(t["node"]==near for t in targets):
            targets.append({"kind":"near_landmark","node":near,"status":"geometric_proximity"})
        portal=None
        if "threshold" in row:
            portal=observer.floor_anchor(row["threshold"],.52)
            if portal:
                mark=row["threshold"]
                refs.append(mark if isinstance(mark,str) else mark[0])
                targets.append({"kind":"threshold","node":portal,"status":"floor_or_pose_depth"})
        entities[eid]={"name":row["name"],"category":row["category"],"aliases":row["aliases"],"region":rid,
                       "position":pos,"anchor":near,"views":viewpoints,"targets":targets,
                       "evidence_refs":refs,"threshold":portal,"connections":[],"source":"codex_review_and_sensor_depth"}
        regions[rid]["entities"].append(eid)
        if portal:
            near_dist,_=graph_distances(nodes,edges,portal)
            adjoining=[r for r in row["connects"] if any(near_dist.get(n,999.)<2.8 for n in regions[r]["anchors"])]
            if len(adjoining)==2:
                entities[eid]["connections"]=adjoining
                for r in adjoining:
                    regions[r]["portals"].append(eid)
                    options=[(near_dist.get(n,float("inf")),n) for n in regions[r]["nodes"] if n!=portal]
                    distance,endpoint=min(options,default=(float("inf"),None))
                    if distance <= 1.45:
                        targets.append({"kind":"door_side","node":endpoint,"relative_region":r,
                                        "evidence_ref":refs[-1],"status":"verified_geometry_to_inferred_region"})

    for eid,obj in old["semantic"]["entities"].items():
        pos=obj["position"]
        refs=obj["evidence_refs"]
        name=max([obj["category"],*obj["aliases"]],key=len)
        matches=[key for key,t in entities.items() if (name.casefold() in [t["name"].casefold(), *t["aliases"]]
                 or t["category"]==obj["category"]) and t["position"] is not None and pos is not None and dist(t["position"],pos)<.8]
        if len(matches)==1:
            target=entities[matches[0]]
            target["evidence_refs"]=sorted(set(target["evidence_refs"]+refs))
            target["views"].extend(v for ref in refs if (v:=observer.viewpoint(ref,target["position"])) and v not in target["views"])
            continue
        if pos is None:
            continue
        views=[v for ref in refs if (v:=observer.viewpoint(ref,pos))]
        anchor=obj["anchor"]
        rid=nodes[anchor]["regions"][0] if anchor and nodes[anchor]["regions"] else None
        entities[eid]={"name":name,"category":obj["category"],"aliases":obj["aliases"],"region":rid,"position":pos,
                       "anchor":anchor,"views":views,"targets":[{"kind":"near_landmark","node":anchor,
                       "status":"geometric_proximity"}] if anchor and horizontal(nodes[anchor]["position"],pos)<1.1 else [],
                       "evidence_refs":refs,"threshold":None,"connections":[],"source":"v2_depth_detection"}
        if rid:
            regions[rid]["entities"].append(eid)
    for eid,row in entities.items():
        targets={t["node"] for t in row["targets"]}
        for n in set([*targets,*[v["node"] for v in row["views"]]]):
            nodes[n]["entities"].append(eid)
        for n in targets:
            if row["source"].startswith("codex"):
                role="portal" if row["threshold"]==n else "semantic_goal"
                if role not in nodes[n]["roles"]:
                    nodes[n]["roles"].append(role)
                    nodes[n]["importance"]+=.35

    logged={d["frame"]:d for trial in traces for d in trial["decisions"]}
    relations={}
    for i, row in enumerate(review["relations"]):
        d=logged[row["evidence"]]
        motion=d.get("motion",{})
        route=[]
        if row["motion"] and motion.get("moves",0)>0:
            a=nearest(nodes,motion["start"],.55)
            b=nearest(nodes,motion["end"],.55)
            if a and b:
                costs,parents=graph_distances(nodes,edges,a)
                if costs.get(b,999.)<=dist(motion["start"],motion["end"])+.95:
                    route=edge_route(edges,parents,b)
        relations[f"r{i:02}"]={"subject":row["subject"],"type":row["type"],"object":row["object"],
                               "towards":row.get("towards"),"evidence_refs":[row["evidence"]],
                               "edges":route,"status":"visual_and_verified_teacher_motion" if route else "visual_review"}
    for eid,t in entities.items():
        if t["connections"]:
            relations[f"{eid}_connection"]={"subject":t["connections"][0],"type":"connected_by_door",
                                           "object":t["connections"][1],"via":eid,"status":"geometry_and_visual_inferred",
                                           "evidence_refs":t["evidence_refs"],"edges":[]}
    result["semantic"]={"regions":regions,"entities":entities,"relations":relations}
    if result.get("exploration_audit") is not None:
        # Re-rank geometry nodes after the final reviewer supplies portals and semantic approach positions.
        result["decision_graph"]=decision_graph(nodes,edges,entities,lambda route,points: route_evidence(
            result,points,[edges[route[0]]["from"],*[edges[e]["to"] for e in route]]))
    high=result["decision_graph"]
    for key,row in high["edges"].items():
        route=row["geometry_edges"]
        row["events"]=route_evidence(result,route_points(edges,route),[row["from"],*[edges[e]["to"] for e in route]])
        row["from_regions"]=nodes[row["from"]]["regions"]
        row["to_regions"]=nodes[row["to"]]["regions"]
    return result


def summarize(data):
    objects=data["semantic"]["entities"]
    return {"geometry_nodes":len(data["geometry"]["nodes"]),"geometry_edges":len(data["geometry"]["edges"]),
            "decision_nodes":len(data["decision_graph"]["nodes"]),"decision_edges":len(data["decision_graph"]["edges"]),
            "entities":len(objects),"localized_entities":sum(obj["position"] is not None for obj in objects.values()),
            "observed_viewpoints":sum(len(obj["views"]) for obj in objects.values()),
            "approach_positions":sum(len(obj["targets"]) for obj in objects.values()),
            "regions":[{"id":k,"label":v["label"],"navigable_nodes":len(v["nodes"])} for k,v in data["semantic"]["regions"].items()],
            "portal_connections":sum(len(obj["connections"])==2 for obj in objects.values()),
            "relations_by_type":{t:sum(r["type"]==t for r in data["semantic"]["relations"].values())
                                 for t in sorted({r["type"] for r in data["semantic"]["relations"].values()})}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map",required=True)
    p.add_argument("--review",help="evidence-grounded review JSON (legacy default is the original scene-specific review)")
    p.add_argument("--review-mode",choices=["file","gpt"],default="file")
    p.add_argument("--config",default="configs/v3.json")
    p.add_argument("--output",required=True)
    args=p.parse_args()
    old=read_json(args.map)
    capture=Path(old["capture_root"])
    traces=read_traces(capture/"teacher_trajectories.jsonl")
    dest=Path(args.output)
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/"map.json").exists():
        raise FileExistsError(dest/"map.json")
    if old.get("coverage_audit") is not None or old["settings"].get("geometry_mode") in {"observed_verified","oracle_reference"}:
        raise ValueError("reference-assisted maps cannot be promoted to the sensor-only V3 protocol")
    verified=old.get("exploration_audit") is not None
    if old["settings"].get("geometry_mode")=="sensor_connected" and not verified:
        raise ValueError("sensor-connected map is missing the exploration audit")
    if verified:
        if (old["exploration_audit"].get("reference_used") is not False
                or old["source"].get("uses_reference_geometry") is not False
                or old["source"].get("task_mapping_protocol")!="random_task_local_then_global"
                or old["exploration_audit"].get("completion_claim")!="local_then_global_sensor_evidence_only"):
            raise ValueError("expected sensor-only mapping provenance")
        if not old["exploration_audit"]["ready"]:
            raise ValueError("geometry has not passed the task-boundary sensor evidence gate")
        for key, filename in (("frames_sha256","frames.json"),("teacher_trace_sha256","teacher_trajectories.jsonl")):
            if old["source"].get(key)!=file_digest(capture/filename):
                raise ValueError("capture changed after geometry freeze; rebuild geometry before review")
    if args.review_mode=="gpt":
        if args.review:
            p.error("--review-mode gpt cannot be combined with --review")
        review=run_review(old,capture,traces,dest/"gpt_review",read_json(args.config))
        review_path=dest/"gpt_review"/"review.json"
        write_json(review_path,review)
    else:
        if verified and not args.review:
            p.error("verified map needs --review-mode gpt or an explicit evidence review")
        review_path=Path(args.review or "configs/v3-teacher-evidence.json")
        review=read_json(review_path)
        if verified:
            validate_review(review,old,traces)
        elif not args.review:
            assert len(traces)==5 and sum(len(r["views"]) for r in old["frames"].values())==232
    if review["scene"]!=old["source"]["scene"]:
        raise ValueError("review scene differs from capture")
    result=build_geometry_evidence(old,review,capture,traces)
    if verified:
        assert_connected_graph(result["geometry"]["nodes"],result["geometry"]["edges"],result["decision_graph"])
        requests=list(review["revisit_requests"])
        for n,r in result["geometry"]["nodes"].items():
            if not r["regions"]:
                requests.append({"node":n,"reason":"no observed room or passage anchors assigned this node","evidence_refs":[]})
        for r in requests:
            r["position"]=result["geometry"]["nodes"][r["node"]]["position"]
        write_json(dest/"review_status.json",{"ready":not requests,"revisit_requests":requests,
                   "geometry_mode":old["exploration_audit"]["geometry_mode"],
                   "actionable_frontier_groups":old["exploration_audit"]["actionable_frontier_groups"],
                   "true_coverage":None,"reference_used":False})
        if requests:
            raise ValueError("whole-map review unresolved: revisit requested nodes; no final map written")
        if args.review_mode=="gpt":
            for e in result["semantic"]["entities"].values():
                if e["source"]=="codex_review_and_sensor_depth":
                    e["source"]="gpt_review_and_sensor_depth"
    result["source"].update(v2_map_sha256=file_digest(args.map),review_sha256=file_digest(review_path),
                            teacher_trace_sha256=file_digest(capture/"teacher_trajectories.jsonl"),
                            whole_map_review_mode=args.review_mode)
    write_json(dest/"map.json",result)
    write_json(dest/"construction.json",summarize(result))


if __name__=="__main__":
    main()

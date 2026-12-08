"""Bounded group-level visual instance verification for SAM 3.1 maps.

AABBs schedule requests, never authorize merges. GPT partitions measured
existing instances, and cannot invent coordinates, categories or topology.
"""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..io import write_json
from ..pipeline.object_fusion import LARGE_OBJECTS, evidence_policy, summarize_observations
from ..pipeline.surface_voxels import profile, overlap
from ..pipeline.spatial_dedup import _distinct, _observations
from ..pipeline.teacher import TeacherError
from ..v2.landmark_tiers import is_core_review_category
from ..v2.teacher_mapping import MappingTeacher
from .review_cache import review_settings
from .mapping_review_priority import trusted_core_spatial, SpatialReviewQueue

PROTOCOL = "large_instance_surface_and_visual_partition_v2"
DEFAULTS = {"max_calls": 6, "groups_per_call": 2, "max_group_members": 24,
            "max_views_per_group": 24, "extra_views_per_group": 4, "image_resolution": 768}
FAMILIES = ({"sofa", "bed", "bench", "chair", "armchair"},
            {"table", "dining table", "coffee table", "desk"},
            {"shelf", "bookshelf", "cabinet", "counter"})
COMPOSITE_OBJECTS = {"lamp", "mirror"}
INSTANCE_OBJECTS = set(LARGE_OBJECTS) | COMPOSITE_OBJECTS
VERIFIED = {"confirmed", "corrected", "gpt_observed"}
PROMPT = """Resolve physical instance identities using the marked actual images.
Each group lists exact detector IDs and measured 3D evidence; colors/IDs in the
full views mark their masks. Each image header identifies the exact view reference.
Per-view camera position and measured depth bounds are supplied when available. A candidate edge means possible duplication only.
Partition every supplied ID exactly once. MERGE only when the views show
different parts or perspectives of ONE real physical object; furniture can
extend around a corner or beyond a single image. KEEP when it is clearly a
separate real object of its stated category. REJECT only clearly false
detections such as mirror images, wall upholstery or a wrong category.
UNCERTAIN when evidence is insufficient. Do not merge similar objects just
because they touch, have overlapping boxes, or share a room; distinguish
chairs beside sofas and furniture across walls/floors. Distinct masks in one
view can be parts of the same sofa, not proof of distinct physical objects.
A multi-bulb chandelier is ONE fixture, not one lamp per bulb or arm;
independently mounted lights remain separate. Crops of one continuous mirror
including its frame belong to ONE mirror; separate mirrors remain separate.
Do not confuse reflected objects with physical instances.
For a merge, the category must be one of the supplied member categories shown
by the actual images. Never add a new category, ID, position or region.
For every member cite actual references in its individual supplied views.
A merge needs at least two distinct references across the group and must be
connected by the supplied candidate edges. Keep/reject/uncertain have one
member. Respond in JSON only, exactly:
{"groups":{"GROUP_ID":[{"action":"merge","members":["a","b"],
"category":"sofa","evidence_refs":{"a":["frame:view"],"b":["frame:view"]}},
{"action":"keep","members":["c"],"category":"chair",
"evidence_refs":{"c":["frame:view"]}}]}}.
No explanations, coordinates, extra keys or unsupplied IDs."""


def settings(config):
    cfg = {**DEFAULTS, **config.get("large_instance_review", {})}
    for key, value in cfg.items():
        if key in DEFAULTS and (type(value) is not int or value < (0 if key in {"max_calls","extra_views_per_group"} else 1)):
            raise ValueError(f"invalid large_instance_review.{key}")
    return cfg


def _sam(row):
    return str(row.get("source", "")).startswith("sam31")


def _descriptor(row):
    if not _sam(row) or row.get("position") is None or row.get("status") == "rejected":
        return None
    boxes, label_boxes, labels = [], [], set()
    for d in row.get("detections", []):
        v = d.get("values", {})
        b = np.asarray(v.get("bounds_xyz"), dtype=float)
        if (b.shape != (2,3) or not np.isfinite(b).all() or np.any(b[0] > b[1])
                or v.get("depth_supported_pixels", 0) < 5):
            continue
        boxes.append(b)
        if v.get("category") == row["category"]:
            label_boxes.append(b)
        if v.get("category") and v.get("confidence", 0.) >= .45:
            labels.add(v["category"])
    if not boxes:
        return None
    # New VLM candidates and SAM hints may schedule a group review, but are
    # not independent votes and cannot authorize a merge.
    labels.update((row.get("vlm_annotation") or {}).get("candidate_categories", []))
    boxes = np.asarray(label_boxes or boxes)
    extent = np.array([np.quantile(boxes[:,0],.10,axis=0),np.quantile(boxes[:,1],.90,axis=0)])
    return extent, labels


def _discovery_distinct(a, b):
    """Cannot-link from co-visible measured SAM support or legacy discovery IDs."""
    aa = [x for x in a.get("detections", []) if x["values"].get("landmark_proposal")]
    bb = [x for x in b.get("detections", []) if x["values"].get("landmark_proposal")]
    if _distinct(_observations({"attributes": aa})[0], _observations({"attributes": bb})[0]):
        return True
    for x in a.get("detections", []):
        for y in b.get("detections", []):
            u, v = x["values"], y["values"]
            if (x.get("frame") == y.get("frame") and u.get("landmark_proposal")
                    and v.get("landmark_proposal") and u.get("discovery_instance") is not None
                    and v.get("discovery_instance") is not None
                    and u["discovery_instance"] != v["discovery_instance"]):
                return True
    return False


def candidate_groups(data, *, pair_gate=None):
    """Loose spatial candidates; identity decisions remain separate.

    Known different floors cannot join. Room membership is context, not a
    hard veto, because semantic boundaries may cut across a single sofa.
    """
    es = data["semantic"]["entities"]
    regions = data["semantic"].get("regions", {})
    def eligible(r):
        possible = set((r.get("vlm_annotation") or {}).get("candidate_categories", []))
        return (r["category"] in INSTANCE_OBJECTS or any(r["category"] in f for f in FAMILIES)
                or bool(possible & INSTANCE_OBJECTS))
    ds = {k:d for k,r in es.items() if eligible(r) and (d:=_descriptor(r)) is not None}
    ids=sorted(ds)
    profiles={k:profile(es[k].get("detections",[]),es[k]["category"]) for k in ids}
    parent = {k:k for k in ids}
    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k=parent[k]
        return k
    edges=[]
    for a,b in combinations(ids,2):
        ra,rb=es[a],es[b];ca,cb=ra["category"],rb["category"]
        # Predicted optical geometry must never be merged into measured SAM geometry.
        if ra.get("geometry_source") != rb.get("geometry_source"):
            continue
        if _discovery_distinct(ra,rb):
            continue
        aa,la=ds[a];bb,lb=ds[b]
        if not (({ca,cb} | (la & lb)) & INSTANCE_OBJECTS):
            continue
        if ca != cb and not (la & lb):
            continue
        fa=regions.get(ra.get("region"),{}).get("floor")
        fb=regions.get(rb.get("region"),{}).get("floor")
        if fa is not None and fb is not None and fa != fb:
            continue
        gap=np.maximum(np.maximum(aa[0]-bb[1],bb[0]-aa[1]),0.)
        horizontal=float(np.linalg.norm(gap[[0,2]]))
        limit=1.0 if {ca,cb} & {"sofa","bed"} else .60 if ca==cb=="lamp" else .45
        measured_gate = pair_gate(a,b) if pair_gate is not None else None
        if pair_gate is not None and not measured_gate:
            continue
        if pair_gate is None and (gap[1] > .15 or horizontal > limit):
            continue
        if ca != cb and not any({ca,cb} <= f for f in FAMILIES):
            # Cross-family conflicts require both a shared candidate and
            # measured surface overlap. This merely schedules GPT review.
            if not ((ra.get("vlm_annotation") or {}).get("candidate_categories") or
                    (rb.get("vlm_annotation") or {}).get("candidate_categories")):
                continue
            n,small,large,_ = overlap(profiles[a][0],profiles[b][0])
            if n < 12 or small < .65 or large < .25:
                continue
        # If neither member has a large label this is an ordinary object task.
        edges.append((a,b,round(horizontal,3),round(float(gap[1]),3),measured_gate))
        parent[root(b)]=root(a)
    parts=defaultdict(list)
    for k in ids:
        parts[root(k)].append(k)
    groups=[]
    for members in parts.values():
        if len(members)<2:
            continue
        subset=set(members)
        links=[{"a":a,"b":b,"gap_xz_m":x,"gap_y_m":y,
                **({"measured_gate":gate} if gate else {})}
               for a,b,x,y,gate in edges if a in subset and b in subset]
        groups.append({"members":members,"edges":links,"floors":{k:regions.get(es[k].get("region"),{}).get("floor") for k in members}})
    def priority(g):
        cats={es[k]["category"] for k in g["members"]}
        return (0 if cats & {"sofa","bed","lamp","mirror"} else 1 if any(is_core_review_category(c) for c in cats) else 2,
                -sum(es[k].get("detector_evidence",{}).get("tier")=="reliable" for k in g["members"]),
                -len(g["members"]),g["members"][0])
    groups.sort(key=priority)
    first=[]
    for category in ("sofa", "lamp", "mirror", "bed"):
        match=next((g for g in groups if g not in first and
                    any(es[k]["category"]==category for k in g["members"])),None)
        if match is not None:
            first.append(match)
    groups=first+[g for g in groups if g not in first]
    return {f"g{i:03d}":g for i,g in enumerate(groups)}


def mark_pending(data, groups=None):
    groups=candidate_groups(data) if groups is None else groups
    for g in groups.values():
        for eid in g["members"]:
            data["semantic"]["entities"][eid]["requires_instance_review"]=True
    return groups


def _render(gid, group, es, image_for, dest, cfg):
    if len(group["members"]) > cfg["max_group_members"]:
        return None, [], "group_too_large"
    by_ref=defaultdict(dict)
    for eid in group["members"]:
        for d in es[eid].get("detections", []):
            v=d.get("values",{});ref=d.get("frame");poly=v.get("polygon")
            if not ref or ref not in es[eid].get("evidence_refs",[]) or not isinstance(poly,list) or len(poly)<3:
                continue
            score=float(v.get("confidence",0.))*max(1,v.get("mask_pixels",0))
            if ref not in by_ref or eid not in by_ref[ref] or score > by_ref[ref][eid][0]:
                by_ref[ref][eid]=(score,v)
    available={}
    for ref,items in by_ref.items():
        try:
            path,source=image_for(ref)
            if Path(path).is_file():
                available[ref]=(Path(path),source,items)
        except (KeyError,ValueError,OSError,TypeError):
            continue
    unseen=set(group["members"]);chosen=[]
    while unseen and len(chosen)<cfg["max_views_per_group"]:
        options=[r for r in available if r not in chosen]
        if not options:
            break
        ref=max(options,key=lambda r:(len(unseen & available[r][2].keys()),
                    sum(available[r][2][k][0] for k in unseen & available[r][2].keys()),r))
        covers=unseen & available[ref][2].keys()
        if not covers:
            break
        chosen.append(ref);unseen-=covers
    if unseen:
        return None, [], "insufficient_complete_image_coverage"
    # Add complementary evidence rather than sending adjacent near-identical
    # images: prefer individuals not already seen in two selected views.
    count=Counter(k for r in chosen for k in available[r][2])
    extra_limit=min(cfg["max_views_per_group"],len(chosen)+cfg["extra_views_per_group"])
    while len(chosen)<extra_limit:
        options=[r for r in available if r not in chosen and
                 any(count[k]<2 for k in available[r][2])]
        if not options:
            break
        ref=max(options,key=lambda r:(sum(count[k]<2 for k in available[r][2]),
                      sum(v[0] for v in available[r][2].values()),r))
        chosen.append(ref);count.update(available[ref][2].keys())
    palette=["#ff4545","#00ffbf","#ffd600","#70b3ff","#ff66dd","#b7ff52","#ffffff","#ff9b39"]
    members={eid:{"category":es[eid]["category"],"position":es[eid]["position"],
                  "region":es[eid].get("region"),"floor":group.get("floors",{}).get(eid),
                  "views":[], "observation_evidence":{}}
             for eid in group["members"]}
    profiles={k:profile(es[k].get("detections",[]),es[k]["category"]) for k in members}
    edges=[]
    for e in group["edges"]:
        a,b=e["a"],e["b"];pa,pb=profiles[a][0],profiles[b][0]
        n,small,large,iou=overlap(pa,pb)
        edges.append({**e,"actual_surface_available":bool(pa and pb),
                     "shared_voxels":n,"voxel_iou":round(iou,3),"voxel_containment":round(small,3),
                     "co_visible":bool(set(es[a]["evidence_refs"]) & set(es[b]["evidence_refs"]))})
    files=[]
    for index,ref in enumerate(chosen):
        path,source,items=available[ref]
        try:
            with Image.open(path) as original:
                im=original.convert("RGB")
            im.thumbnail((cfg["image_resolution"],cfg["image_resolution"]))
            draw=ImageDraw.Draw(im);w,h=im.size
            for eid,(_,v) in sorted(items.items()):
                pts=[(float(x)*(w-1),float(y)*(h-1)) for x,y in v["polygon"]]
                color=palette[group["members"].index(eid)%len(palette)]
                draw.line(pts+[pts[0]],fill=color,width=max(2,w//240))
                x,y=pts[0];text=f"{eid} {v.get('category',members[eid]['category'])}"
                label_box=draw.textbbox((0,0),text);tw=label_box[2]+6;th=label_box[3]+6
                x=max(0,min(w-tw,x));y=max(0,min(h-th,y))
                draw.rectangle((x,y,x+tw,y+th),fill="black");draw.text((x+3,y+2),text,fill=color)
                members[eid]["views"].append(ref)
                members[eid]["observation_evidence"][ref]={
                    key:v[key] for key in ("category","confidence","center_xyz","bounds_xyz",
                                           "camera_xyz","depth_supported_pixels","possible_reflection","possible_reflection_hint",
                                           "proposal_hint","proposal_alternatives") if key in v}
            # Visible reference header keeps cited IDs grounded in image order.
            canvas=Image.new("RGB",(w,h+22),"black");canvas.paste(im,(0,22))
            ImageDraw.Draw(canvas).text((5,5),f"{gid} | {ref} | {source}",fill="white")
            im=canvas
            out=dest/f"{gid}-{index:02d}.jpg";im.save(out,quality=92);files.append(out)
        except (OSError,ValueError,TypeError):
            return None, [], "image_render_error"
    if any(not m["views"] for m in members.values()):
        return None, [], "unpresented_member"
    cannot_link=[list(pair) for pair in combinations(members,2) if _discovery_distinct(es[pair[0]],es[pair[1]])]
    return {"members":members,"edges":edges,"image_refs":chosen,"cannot_link":cannot_link},files,None


def validate_partition(response, presented):
    """Validate entire batch before any mutation. No inferred or duplicate IDs."""
    if not isinstance(response,dict) or set(response)!={"groups"} or not isinstance(response["groups"],dict) or set(response["groups"])!=set(presented):
        raise ValueError("instance review must return every supplied group exactly once")
    for gid,context in presented.items():
        decisions=response["groups"][gid];members=context["members"];seen=set()
        if not isinstance(decisions,list) or not decisions:
            raise ValueError("empty partition")
        links={frozenset((e["a"],e["b"])) for e in context["edges"]}
        for d in decisions:
            if not isinstance(d,dict) or set(d)!={"action","members","category","evidence_refs"}:
                raise ValueError("invalid instance decision fields")
            action=d["action"];ids=d["members"];refs=d["evidence_refs"]
            if (not isinstance(action,str) or action not in {"merge","keep","reject","uncertain"} or not isinstance(ids,list) or
                not ids or any(not isinstance(k,str) or k not in members for k in ids) or
                len(set(ids))!=len(ids) or seen.intersection(ids)):
                raise ValueError("invalid or repeated member")
            if (action=="merge") != (len(ids)>1) or not isinstance(d["category"],str) or d["category"] not in {members[k]["category"] for k in ids}:
                raise ValueError("invalid action/category")
            if not isinstance(refs,dict) or set(refs)!=set(ids):
                raise ValueError("missing per-member evidence")
            for k,rr in refs.items():
                if not isinstance(rr,list) or not rr or any(not isinstance(r,str) or r not in members[k]["views"] for r in rr):
                    raise ValueError("unsupplied evidence")
            if action=="merge":
                if any(set(pair) <= set(ids) for pair in context.get("cannot_link", [])):
                    raise ValueError("merge joins distinct co-visible measured instances")
                if len({members[k].get("floor") for k in ids if members[k].get("floor") is not None})>1:
                    raise ValueError("merge crosses known floors")
                if context.get("require_all_pair_links") and any(
                        frozenset(pair) not in links for pair in combinations(ids,2)):
                    raise ValueError("experimental merge lacks measured support for every pair")
                if len({r for rr in refs.values() for r in rr})<2:
                    raise ValueError("merge requires multiple observed views")
                reachable={ids[0]}
                while True:
                    more={k for k in ids if any(frozenset((k,x)) in links for x in reachable)}-reachable
                    if not more:break
                    reachable.update(more)
                if reachable!=set(ids):
                    raise ValueError("merge crosses unsupplied spatial links")
            seen.update(ids)
        if seen!=set(members):
            raise ValueError("incomplete partition")
    return response["groups"]


def _merge(es, decision, policy):
    ids=decision["members"];category=decision["category"]
    if len({es[k].get("geometry_source") for k in ids}) != 1:
        raise ValueError("cannot merge predicted optical and measured SAM geometry")
    keep=min(ids,key=lambda k:(es[k].get("status") not in VERIFIED,es[k]["category"]!=category,
                               -len(es[k].get("detections",[])),k))
    rows=[es[k] for k in ids];row=es[keep]
    dets=[];seen=set()
    for r in rows:
        for obs in r["detections"]:
            # The same mask from a reviewed replay is not a new observation.
            from json import dumps
            v=obs["values"];key=(obs["frame"],v.get("category"),dumps(v.get("polygon")),dumps(v.get("bounds_xyz")))
            if key not in seen:
                seen.add(key);dets.append(obs)
    refs=sorted({ref for r in rows for ref in r.get("evidence_refs",[])})
    centers=[d["values"]["center_xyz"] for d in dets if d["values"].get("center_xyz") is not None
             and not d["values"].get("possible_reflection")]
    # Keep a measured representative observation rather than inventing a
    # location in the empty corner of a long L/U-shaped sofa.
    points=np.asarray(centers or [r["position"] for r in rows],dtype=float)
    median=np.median(points,axis=0)
    row["position"]=points[np.argmin(np.linalg.norm(points-median,axis=1))].tolist()
    row["detections"]=dets;row["evidence_refs"]=refs
    row["views"]=list({(v["frame"],v.get("view")):v for r in rows for v in r.get("views",[])}.values())
    # Keep measured approach evidence; downstream refinement recalculates
    # distances and region ownership at the updated measured position.
    row["targets"]=list({v["node"]:v for r in rows for v in r.get("targets",[])}.values())
    row["representative_views"]=sorted({ref for rr in decision["evidence_refs"].values() for ref in rr})
    row["instance_observations"]=len({d["frame"] for d in dets})
    row["merged_entity_ids"]=sorted({i for k,r in zip(ids,rows) for i in [k,*r.get("merged_entity_ids",[])]})
    if any(d["values"].get("category") for d in dets):
        _,confidence,evidence=summarize_observations(dets,policy)
        row["detector_evidence"]=evidence;row["confidence"]=confidence
    row.update(category=category,name=category,aliases=[],status="confirmed",
               gpt_instance_review="merged",requires_instance_review=False,
               requires_gpt_confirmation=False,instance_review_evidence=decision["evidence_refs"],
               semantic_source="gpt_large_instance_review")
    row.pop("region_binding",None)
    for k in ids:
        if k!=keep:del es[k]
    return keep


def apply_partition(data, partitions, policy, audit):
    es=data["semantic"]["entities"]
    for gid,decisions in partitions.items():
        for d in decisions:
            action=d["action"];ids=d["members"]
            if action=="merge":
                keep=_merge(es,d,policy)
                audit["merged"].append({"group":gid,"retained_id":keep,"member_ids":ids,"category":d["category"],
                                        "evidence_refs":d["evidence_refs"]})
            else:
                eid=ids[0];row=es[eid]
                if action=="reject":
                    audit["rejected"].append({"group":gid,"entity_id":eid,"category":row["category"],
                                              "evidence_refs":d["evidence_refs"][eid]})
                    audit["rejected_rows"][eid]=es.pop(eid)
                elif action=="keep":
                    row.update(status="confirmed",gpt_instance_review="kept",requires_instance_review=False,
                               requires_gpt_confirmation=False,instance_review_evidence=d["evidence_refs"],
                               semantic_source="gpt_large_instance_review")
                else:
                    row.update(gpt_instance_review="uncertain",requires_instance_review=True)
                    audit["uncertain"].append(eid)


from ..performance import timed

@timed("large_instance_review")
def run_large_instance_review(data,capture,config,dest,image_for,*,max_calls,apply_updates=True,ensure_core=False,pair_gate=None):
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True);cfg=settings(config)
    groups=candidate_groups(data,pair_gate=pair_gate)
    if apply_updates: mark_pending(data,groups)
    es=data["semantic"]["entities"]
    base=min(max_calls,cfg["max_calls"])
    required={gid for gid,g in groups.items() if ensure_core and
              any(trusted_core_spatial(es[eid]) for eid in g["members"])}
    queue=SpatialReviewQueue(groups,required,base,cfg["groups_per_call"])
    cap=queue.limit
    presented_groups=set()
    audit={"protocol":PROTOCOL,"groups":groups,"eligible_groups":len(groups),"budget":cap,
           "requests":0,"api_attempts":0,"cache_hits":0,"reviewed_groups":[],
           "merged":[],"rejected":[],"rejected_rows":{},"uncertain":[],"errors":[],"deferred":{},
           "presented_refs":[],"image_manifest":[],"status":"not_needed","before":len(es)}
    def finish():
        audit.update(queue.metrics(audit["reviewed_groups"],presented_groups,
                                  audit["requests"],audit["api_attempts"]))
        audit["mandatory_pending_entities"]=sorted({eid for gid in required
             for eid in groups[gid]["members"] if eid in es and es[eid].get("requires_instance_review")})
        audit["after"]=len(es)
        audit["pending_groups"]=[g for g in groups if g not in audit["reviewed_groups"]]
        audit["pending_entities"]=sorted(k for k,v in es.items() if v.get("requires_instance_review"))
        if audit["rejected_rows"]:
            write_json(dest/"rejected-evidence.json",audit["rejected_rows"])
        audit.pop("rejected_rows")
        if audit["status"]!="unavailable" and groups:
            audit["status"]="completed" if not audit["pending_groups"] and not audit["pending_entities"] else "partial"
        write_json(dest/"audit.json",audit)
        return audit
    if not groups or not cap:
        return finish()
    try:
        teacher_cfg={**review_settings(config["review"],capture),"max_calls_total":cap,
                     "max_output_tokens":min(config["review"]["max_output_tokens"],6000),"image_detail":"high"}
        teacher=MappingTeacher("gpt",teacher_cfg,dest)
    except (TeacherError,KeyError,ValueError) as error:
        audit["status"]="unavailable";audit["errors"].append(str(error));return finish()
    policy=evidence_policy(config.get("mapping",{}))
    for number in range(1,cap+1):
        presented={};files=[]
        while len(presented)<cfg["groups_per_call"]:
            gid=queue.pop(number)
            if gid is None:break
            g=groups[gid]
            context,images,error=_render(gid,g,es,image_for,dest,cfg)
            if error:
                audit["deferred"][gid]=error;continue
            if pair_gate is not None:
                context["require_all_pair_links"]=True
                # These original photos show the measured bridge views. The
                # group members' own marked views remain the valid citations.
                witness_refs=sorted({r for e in context["edges"] for r in
                       e.get("measured_gate",{}).get("witness_refs",[])})
                for ref in witness_refs:
                    if ref in context["image_refs"] or len(images)>=cfg["max_views_per_group"]:
                        continue
                    try:
                        path,source=image_for(ref)
                        with Image.open(path) as im:
                            im=im.convert("RGB")
                        im.thumbnail((cfg["image_resolution"],cfg["image_resolution"]))
                        canvas=Image.new("RGB",(im.width,im.height+22),"black")
                        canvas.paste(im,(0,22))
                        ImageDraw.Draw(canvas).text((5,5),f"{gid} | {ref} | measured bridge context",fill="white")
                        dst=dest/f"{gid}-bridge-{len(images):02d}.jpg"
                        canvas.save(dst,quality=92)
                        images.append(dst)
                        context["image_refs"].append(ref)
                    except (OSError,KeyError,ValueError):
                        continue
            presented[gid]=context;files.extend(images)
        if not presented:break
        presented_groups.update(presented)
        context={"scene":data["source"]["scene"],"groups":presented}
        if any(gid in queue.retried for gid in presented):
            context["mandatory_retry"]=True
        write_json(dest/f"request-{number:02d}.json",context)
        audit["presented_refs"].extend(r for g in presented.values() for r in g["image_refs"])
        audit["image_manifest"].extend(str(p) for p in files)
        try:
            audit["requests"]+=1
            response=teacher.json_request(PROMPT,context,files)
            write_json(dest/f"response-{number:02d}.json",response)
            try: partitions=validate_partition(response,presented)
            except ValueError:
                teacher.reject_review(PROMPT,context,files);raise
            teacher.accept_review(PROMPT,context,files,response)
        except (TeacherError,OSError,ValueError,TypeError,KeyError,IndexError) as error:
            audit["errors"].append(f"batch {number}: {error}");queue.retry(presented);continue
        audit["reviewed_groups"].extend(partitions)
        if apply_updates:
            apply_partition(data,partitions,policy,audit)
    audit["api_attempts"]=teacher.calls if isinstance(teacher.calls,int) else 0
    audit["cache_hits"]=teacher.cache_hits if isinstance(teacher.cache_hits,int) else 0
    return finish()


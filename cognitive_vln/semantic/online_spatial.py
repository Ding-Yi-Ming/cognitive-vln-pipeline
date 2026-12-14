"""Consolidate measured online spatial assessments; ask only for unlabelled scopes.

The original geodesic partition and RGB-D portal validation remain authoritative.
No semantic classification is inferred from distances. Invalid seed conflicts fail
explicitly instead of silently starting another full-scene GPT interpretation.
"""
from collections import defaultdict
from pathlib import Path
from ..io import write_json,relpath,digest
from ..mapping.geometry import Floor
from ..mapping.teacher_mapping import MappingTeacher
from .camera_region_binding import CameraViewIndex
from .global_regions import scope_map,_repair_request,SCHEMA,REPAIR_PROMPT
from .review_cache import review_settings
from .spatial_understanding import validate_spatial_response,SpatialRepairRequired

def online_region_plan(state,rows,scopes):
    grouped=defaultdict(list)
    unresolved={}
    for rid,record in sorted(state["working_regions"].items()):
        refs=sorted(r for r in record["inside_evidence_refs"] if rows.get(r,{}).get("binding_status")=="bound")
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

def consolidate_online_spatial(data,capture,traces,config,dest,state):
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    scoped=scope_map(data,capture,camera_pose_evidence=True)
    rows=scoped["_camera_evidence"]
    index=CameraViewIndex(rows)
    scopes=scoped["semantic"]["regions"]
    nodes=scoped["geometry"]["nodes"]
    patches,stable,selected,unresolved=online_region_plan(state,rows,scopes)
    represented={sid for sid,v in scopes.items() if v["nodes"]}
    missing=sorted(represented-patches.keys())
    audit={"protocol":"online_spatial_consolidation_v1","status":"started",
           "reused_online_region_ids":sorted(stable.values()),"unresolved_online_regions":unresolved,
           "targeted_scope_requests":[],"unreviewed_scopes":missing,"offline_reanalysis_calls":0}
    def save():write_json(dest/"online-spatial-audit.json",audit)
    save()
    # Scope without any usable online seed: targeted review of that physical
    # scope only, not the already assessed scopes. Keep old IDs untouched.
    teacher=None
    budget=config["review"]["max_calls_total"]
    context={"scene":data["source"]["scene"],"scopes":{sid:{"floor":s["floor"],"area_m2":s["area_m2"]}
                                                       for sid,s in scopes.items()}}
    for sid in missing:
        if budget<=0 or not (set(scopes[sid]["evidence_refs"])&set(index)):
            audit["status"]="blocked_missing_scope";save()
            raise SpatialRepairRequired("missing independent inside evidence or review budget for "+sid)
        request,images,actual=_repair_request(scoped,capture,dest,context,index,sid,None,
            "This physical scope has no usable online region assessment. Review only this scope.",[],set(),
            min(24,config["review"].get("max_visual_review_views",72)),len(audit["targeted_scope_requests"])+1)
        if not images or not actual:raise SpatialRepairRequired("no readable targeted scope evidence")
        request["phase"]="targeted_missing_region_scope"
        request["schema"]=SCHEMA
        if teacher is None:teacher=MappingTeacher("gpt",review_settings(config["review"],capture,region=True),dest)
        raw=teacher.json_request(REPAIR_PROMPT,request,images)
        budget-=1
        audit["targeted_scope_requests"].append({"scope":sid,"refs":actual})
        if raw.get("scene")!=context["scene"] or set(raw.get("scopes",{}))!={sid}:
            teacher.reject_review(REPAIR_PROMPT,request,images)
            audit["status"]="blocked_invalid_targeted_response";save()
            raise SpatialRepairRequired("invalid targeted region response")
        # Validate the supplied scope before publishing its review.
        from .global_regions import _partition_scope
        floors={f.id:f for f in map(Floor.load,scoped["floor_maps"])}
        try:_partition_scope(sid,scopes[sid],raw["scopes"][sid],nodes,scoped["geometry"]["edges"],floors,set(actual),index)
        except (ValueError,TypeError,KeyError,IndexError) as error:
            teacher.reject_review(REPAIR_PROMPT,request,images);audit["status"]="blocked_invalid_targeted_seeds";save()
            raise SpatialRepairRequired(str(error)) from error
        teacher.accept_review(REPAIR_PROMPT,request,images,raw)
        patches[sid]=raw["scopes"][sid];selected.update(actual)
        audit["unreviewed_scopes"].remove(sid);save()
    # Build portal input from archived measured views already interpreted online.
    # No images are rendered or sent to GPT for these portals.
    picked=[];portals=[];portal_ids=[];pending={}
    eligible={ref for ref,v in rows.items() if v["binding_status"] in {"bound","no_safe_anchor"}}
    for ref in sorted(eligible):
        fid,view=ref.split(":",1);item=scoped["frames"][fid]["views"][view]
        path=relpath(capture,item["rgb"])
        if path.is_file():picked.append((0.,ref,path,item["camera"],[rows[ref]["camera_region"]]))
    refs_available={r[1] for r in picked}
    for pid,row in sorted(state["working_portals"].items()):
        refs=sorted(set(row["evidence_refs"])&refs_available)
        pixels={ref:uv for ref,uv in row["threshold_pixels"].items() if ref in refs}
        sides=row["candidate_region_ids"]
        floor_ids={rows[ref]["camera_floor_id"] for ref in pixels}
        if not sides or not set(sides)<=set(stable.values()) or len(floor_ids)!=1:
            pending[pid]={**row,"binding_status":"needs_review","photo_confirmation":"insufficient",
                          "position":None,"connections":sides,"evidence_gap":"missing measured side or threshold evidence"}
            continue
        portals.append({"floor":next(iter(floor_ids)),"connects":sides,"context_regions":[],
                        "description":row["description"],"evidence_refs":refs,"threshold_pixels":pixels,
                        "status":"confirmed" if row["semantic_status"]=="gpt_assessed" else "insufficient",
                        "evidence_gap":"" if pixels else "missing threshold"})
        portal_ids.append(pid)
    revision=digest({"patches":patches,"stable_ids":stable,"portals":portals})
    ctx={"scene":context["scene"],"spatial_revision":revision,"selected_view_refs":sorted(selected)}
    raw={**ctx,"scopes":patches,"portals":portals,"unresolved":sorted(unresolved)}
    raw.pop("selected_view_refs")
    from ..mapping.build import load_depth
    def depth_for(ref):
        fid,view=ref.split(":",1)
        try:return load_depth(relpath(capture,scoped["frames"][fid]["views"][view]["depth"])).squeeze()
        except (OSError,ValueError,KeyError):return None
    try:
        result,bindings,confirmed,unverified=validate_spatial_response(data,scoped,index,picked,refs_available,ctx,raw,config,depth_for,stable_ids=stable,portal_ids=portal_ids)
    except (ValueError,TypeError,KeyError,IndexError) as error:
        audit.update(status="blocked_geometry_conflict",reason=str(error));save()
        raise SpatialRepairRequired(str(error)) from error
    # Unbound proposals stay in the audit; never insert missing coordinates into
    # the executable portal graph. Known portal IDs remain stable.
    audit.update(status="completed_with_pending_evidence" if pending or unverified or unresolved else "completed",
                 requests=len(audit["targeted_scope_requests"]),updates=confirmed,
                 reused_portal_ids=portal_ids,pending_online_portals=pending,
                 unresolved_portal_ids=sorted(set(unverified)|set(pending)),
                 photo_confirmation={"mode":"online_spatial_consolidation","confirmed":len(confirmed),"pending":len(unverified)+len(pending)})
    for rid in stable.values():
        record=state["working_regions"][rid]
        result["semantic"]["regions"][rid].update(semantic_status="gpt_assessed",geometry_status="geometry_supported",
            semantic_record_revision=record["last_assessed_revision"],geometry_membership_revision=revision)
    result["source"]["joint_spatial_portal_audit"]={k:v for k,v in audit.items() if k not in {"updates","pending_online_portals"}}
    result["source"]["online_region_lineage"]={rid:{"canonical_id":rid,"geometry_membership_revision":revision} for rid in stable.values()}
    write_json(dest/"region_lineage.json",result["source"]["online_region_lineage"])
    write_json(dest/"region_evidence_audit.json",{"physical_scopes":rows,"final_regions":bindings})
    write_json(dest/"portal_consistency_audit.json",{k:v.get("portal_consistency",{"binding_status":"needs_review"}) for k,v in {**confirmed,**unverified,**pending,**result["semantic"].get("portals",{})}.items()})
    write_json(dest/"joint-audit.json",audit);save()
    return result,audit

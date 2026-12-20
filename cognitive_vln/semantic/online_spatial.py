"""Freeze reviewed station groups before offline object processing."""
from pathlib import Path
from ..io import write_json,relpath,digest
from .camera_region_binding import CameraViewIndex
from .global_regions import scope_map
from .station_review import review_stations, PROTOCOL
from .spatial_understanding import validate_spatial_response,SpatialRepairRequired

from .online_spatial_plan import online_region_plan
from .candidate_resolver import evidence_matches

def consolidate_online_spatial(data,capture,traces,config,dest,state):
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    scoped=scope_map(data,capture,camera_pose_evidence=True)
    rows=scoped["_camera_evidence"]
    index=CameraViewIndex(rows)
    scopes=scoped["semantic"]["regions"]
    _,_,_,unresolved=online_region_plan(state,rows,scopes)
    context={"scene":data["source"]["scene"]}
    audit={"protocol":PROTOCOL,"status":"started","offline_reanalysis_calls":1,
           "unreviewed_scopes":[],"unresolved_online_regions":unresolved}
    def save():write_json(dest/"online-spatial-audit.json",audit)
    save()
    try:
        patches,stable,selected,cuts,calls=review_stations(scoped,capture,state,config,dest,rows,index)
    except (ValueError,TypeError,KeyError,IndexError) as error:
        audit.update(status="blocked_station_review",reason=str(error))
        save()
        raise
    audit["offline_reanalysis_calls"]=calls
    audit["unreviewed_scopes"]=sorted(s for s,v in scopes.items() if v["nodes"] and s not in patches)
    audit["reused_online_region_ids"]=sorted(set(stable.values()) & set(state["working_regions"]))
    unresolved={k:v for k,v in unresolved.items() if k not in stable.values()}
    audit["unresolved_online_regions"]=unresolved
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
        refs=sorted(ref for ref in set(row["evidence_refs"])&refs_available if evidence_matches(row,ref,rows[ref]))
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
        result,bindings,confirmed,unverified=validate_spatial_response(data,scoped,index,picked,refs_available,ctx,raw,config,depth_for,stable_ids=stable,portal_ids=portal_ids,unresolved_scopes=audit["unreviewed_scopes"])
    except (ValueError,TypeError,KeyError,IndexError) as error:
        audit.update(status="blocked_geometry_conflict",reason=str(error));save()
        raise SpatialRepairRequired(str(error)) from error
    # Unbound proposals stay in the audit; never insert missing coordinates into
    # the executable portal graph. Known portal IDs remain stable.
    audit.update(status="completed_with_pending_evidence" if pending or unverified or unresolved or audit["unreviewed_scopes"] else "completed",
                 requests=calls,updates=confirmed,
                 reused_portal_ids=portal_ids,pending_online_portals=pending,
                 unresolved_portal_ids=sorted(set(unverified)|set(pending)),
                 photo_confirmation={"mode":"online_spatial_consolidation","confirmed":len(confirmed),"pending":len(unverified)+len(pending)})
    for rid in stable.values():
        record=state["working_regions"].get(rid,{})
        room=result["semantic"]["regions"][rid]
        room.update(semantic_status="gpt_assessed" if room["status"]=="confirmed" else "needs_review",
            geometry_status="geometry_supported",
            semantic_record_revision=record.get("last_assessed_revision",state["revision"]),geometry_membership_revision=revision)
    result["source"]["station_review_protocol"]=PROTOCOL
    audit["uncertain_rooms"]=[rid for rid in stable.values() if result["semantic"]["regions"][rid]["status"]=="uncertain"]
    if audit["uncertain_rooms"]:
        audit["status"]="completed_with_pending_evidence"
    result["source"]["joint_spatial_portal_audit"]={k:v for k,v in audit.items() if k not in {"updates","pending_online_portals"}}
    result["source"]["online_region_lineage"]={rid:{"canonical_id":rid if rid in stable.values() else None,"geometry_membership_revision":revision,"status":"exact_reuse" if rid in stable.values() else "unresolved"} for rid in state["working_regions"]}
    result["semantic"]["semantic_cuts"]=cuts
    result["semantic"]["unresolved_online_portals"]=pending
    result["source"]["unresolved_spatial_scopes"]=list(audit["unreviewed_scopes"])
    write_json(dest/"region_lineage.json",result["source"]["online_region_lineage"])
    write_json(dest/"region_evidence_audit.json",{"physical_scopes":rows,"final_regions":bindings})
    write_json(dest/"portal_consistency_audit.json",{k:v.get("portal_consistency",{"binding_status":"needs_review"}) for k,v in {**confirmed,**unverified,**pending,**result["semantic"].get("portals",{})}.items()})
    write_json(dest/"joint-audit.json",audit);save()
    return result,audit

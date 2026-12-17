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

from .online_spatial_plan import online_region_plan
from .candidate_resolver import evidence_matches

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
    # Validate independently, and repair only missing or conflicting scopes.
    # Do not overwrite a valid scope when a different scope fails.
    from .global_regions import _partition_scope
    floors={f.id:f for f in map(Floor.load,scoped["floor_maps"])}
    conflicts={}
    for rid,v in unresolved.items():
        if v["refs"]:
            for sid in v["candidate_scopes"]:
                if sid in represented:conflicts.setdefault(sid,[]).extend(v["refs"])
    failures={}
    for sid in sorted(represented):
        if sid not in patches:
            failures[sid]="missing online region assessment"
        else:
            try:_partition_scope(sid,scopes[sid],patches[sid],nodes,scoped["geometry"]["edges"],floors,selected,index,stable_ids=stable)
            except (ValueError,TypeError,KeyError,IndexError) as error:
                failures[sid]=str(error);conflicts.setdefault(sid,[]).extend(getattr(error,"refs",[]))
        if sid in conflicts:failures.setdefault(sid,"conflicting online region evidence")
    teacher=None
    # In normal Agent mapping the semantic interpretation belongs to the
    # online phase. Native partitioning and validation may still leave an
    # explicitly unknown physical scope; only an explicit experiment opts
    # into a paid offline spatial re-interpretation.
    allow_repair=config.get("offline_finalization",{}).get("allow_spatial_gpt_repair",True)
    budget=config["review"]["max_calls_total"] if allow_repair else 0
    audit["allow_spatial_gpt_repair"]=allow_repair
    context={"scene":data["source"]["scene"],"scopes":{sid:{"floor":s["floor"],"area_m2":s["area_m2"]}
                                                       for sid,s in scopes.items()}}
    audit["unreviewed_scopes"]=sorted(failures)
    for sid,error in sorted(failures.items()):
        if budget<=0 or not (set(scopes[sid]["evidence_refs"])&set(index)):
            audit.setdefault("blocked_scopes",{})[sid]=error
            continue
        previous=patches.get(sid)
        request,images,actual=_repair_request(scoped,capture,dest,context,index,sid,previous,
            error,conflicts.get(sid,[]),set(),min(24,config["review"].get("max_visual_review_views",72)),
            len(audit["targeted_scope_requests"])+1)
        if not images or not actual:
            audit.setdefault("blocked_scopes",{})[sid]="no readable targeted scope evidence";continue
        request["phase"]="targeted_missing_or_conflicting_region_scope"
        request["schema"]=SCHEMA
        if teacher is None:teacher=MappingTeacher("gpt",review_settings(config["review"],capture,region=True),dest)
        budget-=1
        audit["targeted_scope_requests"].append({"scope":sid,"refs":actual,"reason":error})
        audit["offline_reanalysis_calls"]+=1
        try:
            raw=teacher.json_request(REPAIR_PROMPT,request,images)
            if raw.get("scene")!=context["scene"] or set(raw.get("scopes",{}))!={sid}:
                raise ValueError("invalid targeted region response")
            replacement=raw["scopes"][sid]
            # Changed identities are unresolved, not guessed from proximity.
            # Retain IDs only for a unique identical category and seed set.
            proposed_stable={k:v for k,v in stable.items() if not k.startswith(sid+".")}
            old=previous.get("regions",[]) if previous else []
            for i,new in enumerate(replacement.get("regions",[]),1):
                matches=[j for j,item in enumerate(old,1) if item==new]
                if len(matches)==1 and replacement["regions"].count(new)==1:
                    old_key=f"{sid}.r{matches[0]:03d}"
                    if old_key in stable:proposed_stable[f"{sid}.r{i:03d}"]=stable[old_key]
            _partition_scope(sid,scopes[sid],replacement,nodes,scoped["geometry"]["edges"],floors,
                             set(actual),index,stable_ids=proposed_stable)
        except (ValueError,TypeError,KeyError,IndexError,RuntimeError) as exc:
            teacher.reject_review(REPAIR_PROMPT,request,images)
            audit.setdefault("blocked_scopes",{})[sid]=str(exc);save();continue
        teacher.accept_review(REPAIR_PROMPT,request,images,raw)
        patches[sid]=replacement;stable=proposed_stable;selected.update(actual)
        audit["unreviewed_scopes"].remove(sid);save()
    if audit["unreviewed_scopes"]:
        audit["status"]="partial_blocked";save()
        write_json(dest/"partial-spatial.json",{"status":"partial","scene":context["scene"],
            "validated_scopes":{sid:p for sid,p in patches.items() if sid not in audit["unreviewed_scopes"]},
            "stable_ids":{k:v for k,v in stable.items() if k.rsplit(".",1)[0] not in audit["unreviewed_scopes"]},
            "unresolved_scopes":audit["unreviewed_scopes"],"unresolved_regions":unresolved})
        # Do not discard validated spatial scopes due to a local semantic
        # failure. Preserve unresolved physical domains as geometry-only,
        # not as verified rooms or traversable semantic portals.
        blocked=set(audit["unreviewed_scopes"])
        patches={sid:p for sid,p in patches.items() if sid not in blocked}
        stable={k:v for k,v in stable.items() if k.rsplit(".",1)[0] not in blocked}
    audit["reused_online_region_ids"]=sorted(stable.values())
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
                 requests=len(audit["targeted_scope_requests"]),updates=confirmed,
                 reused_portal_ids=portal_ids,pending_online_portals=pending,
                 unresolved_portal_ids=sorted(set(unverified)|set(pending)),
                 photo_confirmation={"mode":"online_spatial_consolidation","confirmed":len(confirmed),"pending":len(unverified)+len(pending)})
    for rid in stable.values():
        record=state["working_regions"][rid]
        result["semantic"]["regions"][rid].update(semantic_status="gpt_assessed",geometry_status="geometry_supported",
            semantic_record_revision=record["last_assessed_revision"],geometry_membership_revision=revision)
    result["source"]["joint_spatial_portal_audit"]={k:v for k,v in audit.items() if k not in {"updates","pending_online_portals"}}
    result["source"]["online_region_lineage"]={rid:{"canonical_id":rid if rid in stable.values() else None,"geometry_membership_revision":revision,"status":"exact_reuse" if rid in stable.values() else "unresolved"} for rid in state["working_regions"]}
    result["semantic"]["unresolved_online_portals"]=pending
    result["source"]["unresolved_spatial_scopes"]=list(audit["unreviewed_scopes"])
    write_json(dest/"region_lineage.json",result["source"]["online_region_lineage"])
    write_json(dest/"region_evidence_audit.json",{"physical_scopes":rows,"final_regions":bindings})
    write_json(dest/"portal_consistency_audit.json",{k:v.get("portal_consistency",{"binding_status":"needs_review"}) for k,v in {**confirmed,**unverified,**pending,**result["semantic"].get("portals",{})}.items()})
    write_json(dest/"joint-audit.json",audit);save()
    return result,audit

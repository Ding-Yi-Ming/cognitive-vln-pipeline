"""Joint semantic region/portal review with independent existing validators.

The first request sees physical scopes, measured per-view poses and a shared
photo inventory. Region partitioning remains the existing geodesic algorithm.
If a region tree needs correction, its portal proposal is stale; the original
single-call portal backend remains available without adding a new call budget.
"""
from hashlib import sha256
from pathlib import Path
from ..io import read_json,write_json,relpath
from ..mapping.geometry import Floor
from ..mapping.original_photos import is_original
from .global_regions import run_global_review,PROMPT as REGION_PROMPT
from .portal_discovery import (fixed_photo_refs,render_global_map,render_numbered_photos,
                              validate_joint_discoveries,PROTOCOL as PORTAL_PROTOCOL)
from .camera_region_binding import bind_camera_views
from .portal_consistency import threshold_check

PROTOCOL="joint_region_portal_semantics_v1"
PROMPT=REGION_PROMPT+"""
JOINT SPATIAL TASK (overrides the region-only output restriction above).
Return exactly one object with scene, scopes, portals and unresolved.
First discover the region tree following the region rules above. For connections,
refer only to the leaf IDs assigned by deterministic depth-first leaf order
inside each scope: first leaf scope_0000.r001, second leaf scope_0000.r002, etc.
Parent groups are not direct portal sides. The program will independently
assign each leaf's cells, and may reject the tree. Mark each real door, open
entrance or functional transition on the integer [x,z] grid of its floor.
Do not confuse a view of a room with a view FROM that room. Do not guess hidden
openings or treat a door handle or leaf as the floor threshold. Each confirmed
opening must cite at least two different camera poses showing the same opening.
For each cited photograph provide threshold_pixels[ref]=[x,y] normalized 0..1
within the actual photo (excluding the caption and padding), indicating the
same visible floor-level passage center; omit if not visible. Use only
portal_allowed_refs for portal evidence, and only the scope's listed inside
views for region seeds. Distinct same-room enclosures can cite a single region;
for transitions use the direct leaf IDs on the sides, never invent edges.
A portal row is {floor,cell,connects,context_regions,description,evidence_refs,
threshold_pixels,status,evidence_gap}; status is confirmed or insufficient.
Do not assert traversability or motion. unresolved is a list of short descriptions
of genuinely missing evidence. No official geometry, goals or reference paths.
"""

def portal_inventory(scoped,capture,region_refs,config):
    rows=scoped["_camera_evidence"];frames=scoped["frames"]
    selected=fixed_photo_refs(scoped)
    refs=set()
    for ref in selected:
        fid,_,view=ref.partition(":")
        item=frames.get(fid,{}).get("views",{}).get(view,{})
        if is_original(item):
            view=item.get("matched_simulator_view","")
            ref=f"{fid}:{view}"
        if ref in selected and rows.get(ref,{}).get("binding_status") in {"bound","no_safe_anchor"}:
            refs.add(ref)
    max_views=config.get("portal_review",{}).get("max_views_per_floor")
    if max_views is not None and (type(max_views) is not int or max_views<=0):
        raise ValueError("joint spatial mode requires a positive or unlimited portal photo budget")
    if max_views is not None:
        counts={};limited=set()
        for ref in sorted(refs,key=lambda r:(r not in region_refs,r)):
            f=rows[ref]["camera_floor_id"]
            if counts.get(f,0)<max_views:
                limited.add(ref);counts[f]=counts.get(f,0)+1
        refs=limited
    picked=[];portal_refs=set()
    for ref in sorted(refs|set(region_refs)):
        fid,view=ref.split(":",1);item=frames[fid]["views"][view]
        row=rows[ref]
        if is_original(item):continue
        path=relpath(capture,item["rgb"])
        if not path.is_file():continue
        picked.append((0.,ref,path,item["camera"],[row["camera_region"]]))
        if ref in refs:portal_refs.add(ref)
    if not set(region_refs)<={r[1] for r in picked}:
        raise ValueError("joint region input has missing archived photos")
    return picked,portal_refs

def run_spatial_understanding(data,capture,traces,config,output_dir):
    dest=Path(output_dir);dest.mkdir(parents=True,exist_ok=True)
    joint={}
    def initial_request(scoped,context,images):
        picked,portal_refs=portal_inventory(scoped,capture,context["selected_view_refs"],config)
        floors={f.id:f for f in map(Floor.load,scoped["floor_maps"])}
        numbers={row[1]:i for i,row in enumerate(picked,1)}
        maps=[];files=[]
        for fid,floor in sorted(floors.items()):
            rows=[r for r in picked if scoped["_camera_evidence"][r[1]]["camera_floor_id"]==fid]
            path=dest/f"joint-floor-{fid}.jpg"
            maps.append(render_global_map(scoped,floor,rows,path,view_numbers=numbers))
            files.append(path)
        files.extend(render_numbered_photos(picked,dest,"joint"))
        request={**context,"phase":"joint_region_portal","maps":maps,
                 "portal_allowed_refs":sorted(portal_refs),
                 "numbered_views":[{"number":numbers[row[1]],"ref":row[1],
                    "camera_pose":scoped["_camera_evidence"][row[1]]["camera_pose_world"],
                    "camera_grid_cell":scoped["_camera_evidence"][row[1]]["camera_grid_cell"],
                    "physical_scope":row[4][0]} for row in picked],
                 "image_manifest":[p.name for p in files]}
        joint.update(picked=picked,portal_refs=portal_refs,maps=maps)
        write_json(dest/"joint-request.json",{"system":PROMPT,"input":request})
        return PROMPT,request,files
    def initial_response(raw,teacher,prompt,request,files):
        joint.update(raw=raw,teacher=teacher,prompt=prompt,request=request,files=files)
    result=run_global_review(data,capture,traces,dest/"regions",
        {**config["review"],"camera_pose_evidence":True},
        initial_request=initial_request,initial_response=initial_response)
    raw=joint.get("raw",{})
    accepted=read_json(dest/"regions"/"region_review.json")
    audit={"protocol":PROTOCOL,"requests":0,"joint_request_count":1,
           "api_attempts":0,"cache_hits":0,"selected":[],"updates":{},"errors":[],
           "eligible":1,"candidate_count":1,"candidate_scopes":{"joint_scene":1},
           "without_images":[],"unreviewed":["scene"],"regions_without_images":[],
           "status":"fallback_required"}
    def fallback(reason):
        audit["errors"].append(reason)
        if "teacher" in joint:
            joint["teacher"].reject_review(joint["prompt"],joint["request"],joint["files"])
        write_json(dest/"joint-audit.json",audit)
        return result,audit
    if not isinstance(raw,dict) or raw.get("scopes")!=accepted["scopes"]:
        return fallback("initial region tree repaired or absent; portal proposals stale")
    if not isinstance(raw.get("portals"),list) or not isinstance(raw.get("unresolved"),list):
        return fallback("joint response lacks portal list or unresolved list")
    floors={f.id:f for f in map(Floor.load,result["floor_maps"])}
    regions=result["semantic"]["regions"]
    bindings=bind_camera_views(result["frames"],list(floors.values()),regions,result["geometry"]["nodes"])
    # Reassign camera sides from final geometry, never GPT's proposed memberships.
    picked=[]
    for row in joint["picked"]:
        ref=row[1];binding=bindings[ref]
        if ref in joint["portal_refs"]:
            sides=[binding["camera_region"]] if binding["binding_status"] in {"bound","no_safe_anchor"} else []
            picked.append((*row[:4],sides))
    by_ref={p[1]:p for p in picked}
    maps=[{**m,"candidate_categories":{k:v["category"] for k,v in regions.items() if v["floor"]==m["floor"]}}
          for m in joint["maps"]]
    errors=[]
    try:
        confirmed,pending=validate_joint_discoveries({"portals":raw["portals"]},maps,picked,floors,row_errors=errors)
    except (ValueError,KeyError,TypeError,IndexError) as error:
        return fallback(str(error))
    if errors:return fallback("invalid portal rows: "+str(errors))
    from ..mapping.build import load_depth
    def depth_for(ref):
        fid,view=ref.split(":",1)
        try:return load_depth(relpath(capture,result["frames"][fid]["views"][view]["depth"])).squeeze()
        except (OSError,ValueError,KeyError):return None
    all_records={**confirmed,**pending}
    for i,row in enumerate(raw["portals"]):
        ident="portal_"+sha256(f"scene:{i}".encode()).hexdigest()[:20]
        record=all_records[ident]
        record["portal_consistency"]=threshold_check(record,row.get("threshold_pixels",{}),by_ref,depth_for,
            config.get("map_agent",{}).get("portal_position_tolerance_m",.35))
    sem=result["semantic"]
    sem.update(portal_discovery_protocol=PORTAL_PROTOCOL,portal_discoveries=all_records,
               portal_reviews=confirmed,portal_pending_reviews=pending,portal_invalid_rows=[])
    from .map import rebuild_semantics
    rebuild_semantics(result,list(floors.values()))
    audit.update(status="completed_with_pending_evidence" if pending or any(
        p.get("portal_consistency",{}).get("binding_status")=="needs_review" for p in sem.get("portals",{}).values()) else "completed",
        selected=["scene"],updates=confirmed,unreviewed=[],unresolved=raw["unresolved"],
        discovered_portals=len(all_records),reviewed_view_count=len(picked),
        decisions={"portal":len(confirmed)},photo_confirmation={"mode":"joint_region_portal","confirmed":len(confirmed),"pending":len(pending)})
    joint["teacher"].accept_review(joint["prompt"],joint["request"],joint["files"],raw)
    write_json(dest/"joint-audit.json",audit)
    write_json(dest/"portal_consistency_audit.json",{k:v["portal_consistency"] for k,v in {**all_records,**sem.get("portals",{})}.items()})
    result["source"]["joint_spatial_portal_audit"]={k:v for k,v in audit.items() if k not in {"updates","errors"}}
    return result,audit

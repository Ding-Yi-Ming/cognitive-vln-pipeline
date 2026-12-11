"""Conservative late cross-source identity review; no invented or unioned geometry."""
from collections import defaultdict
from math import ceil
from time import perf_counter
import numpy as np
from scipy.spatial import cKDTree
from ..pipeline.point_landmarks import point_only
from ..pipeline.surface_voxels import GRAPH_FIELD, GRAPH_VOXEL_M, decode_surface, voxel_centers
from ..pipeline.teacher import TeacherError
from ..v2.original_photos import is_original_ref
from .cross_category_review import PROMPT, validate_pair_verdicts, pair_identity_category_conflict
from .observation_repair import observation_key
from .identity_containment import IDENTITY_CONTAINMENT
from .local_category_agreement import same_carrier_names, REVIEW_VOCABULARY_PROMPT
from .group_identity_review import (PROTOCOL as GROUP_PROTOCOL, PROMPT as GROUP_PROMPT,
    plan_groups, pack_groups, partition_verdicts, deduplicate_images)

PROTOCOL="cross_source_confirmed_identity_v1"
PAIR_PROMPT=PROMPT+"""
Both endpoints have complete mask outlines, drawn on different image sources.
Texture, lighting, holes and scan displacement can differ. Identify the same
physical carrier by its distinctive structure and placement relative to fixed
surroundings. Near-surface fractions are proposal cues only, not exact overlap
or identity proof. Do not conflate adjacent same-category objects. For point
landmarks, XYZ is approximate. Use uncertain if any outline or identity is unclear.
"""

def propose_pairs(rows,result,distinct=(),protected=(), *, render_primary=False, expanded=None):
    """Bidirectional near-surface retrieval; spatial similarity never deletes."""
    expanded=render_primary if expanded is None else expanded
    groups=defaultdict(list)
    for eid,row in rows.items():
        verdict=result.get(eid,{})
        if (eid in protected or verdict.get("status")!="confirmed"
                or verdict.get("requires_external_review")
                or not verdict.get("category") or verdict.get("issues") or verdict.get("suspect_refs")
                or row.get("experimental_geometry_pending")):
            continue
        obs=row.get("attributes",[])
        if not obs or any(o["values"].get("possible_reflection") for o in obs):
            continue
        sources={is_original_ref(o["frame"]) for o in obs}
        pos=np.asarray(row.get("position"),dtype=float)
        if len(sources)!=1 or pos.shape!=(3,) or not np.isfinite(pos).all():
            continue
        point=point_only(row)
        cells=set().union(*(decode_surface(o["values"].get(GRAPH_FIELD) or "") for o in obs))
        if not point and len(cells)<12:
            continue
        xyz=pos[None,:] if point else voxel_centers(cells,GRAPH_VOXEL_M)
        groups[verdict["category"]].append((eid,next(iter(sources)),pos,point,xyz,len(obs),cKDTree(xyz),xyz.min(axis=0),xyz.max(axis=0)))
    pairs={}
    # The old joint-source profile keeps its exact-category behavior.
    # Separate-source review also retrieves compatible carrier names.
    candidates = [(cat, entry) for cat, group in groups.items() for entry in group]
    for i,(category_a,a) in enumerate(candidates):
        for category_b,b in candidates[i+1:]:
                cross = a[1]!=b[1]
                compatible = same_carrier_names(category_a,category_b)
                if not compatible and not (expanded and cross and not (a[3] or b[3])):
                    continue
                if not expanded and category_a!=category_b:
                    continue
                if (a[1]==b[1] and not render_primary) or frozenset((a[0],b[0])) in distinct:
                    continue
                distance=float(np.linalg.norm(a[2]-b[2]))
                # A large carrier and a fragment can have distant centroids.
                # Use a cheap observed-surface box gap before querying the
                # existing metric near-surface evidence. Never infer identity
                # from box overlap or a relaxed distance alone.
                if not (expanded and cross) and distance>1.5:
                    continue
                if a[3] or b[3]:
                    if distance>(.75 if expanded and cross else .35):
                        continue
                elif np.linalg.norm(np.maximum(0.,np.maximum(
                        a[7]-b[8], b[7]-a[8])))>.07500001:
                    continue
                da=b[6].query(a[4],k=1)[0];db=a[6].query(b[4],k=1)[0]
                fa=float(np.mean(da<=.075));fb=float(np.mean(db<=.075))
                if a[3] or b[3]:
                    if not compatible or (not(a[3] and b[3]) and min(float(da.min()),float(db.min()))>.20):
                        continue
                else:
                    # At least 12 measured near-surface cells on one side;
                    # no requirement on the carrier's covered cell count.
                    if max(np.count_nonzero(da<=.075),np.count_nonzero(db<=.075))<12:
                        continue
                    # One-direction near-surface evidence proposes a review,
                    # never automatic identity. Preserve previously eligible
                    # compatible weaker visual candidates (65%) without a
                    # reverse coverage gate. Cross-label candidates use 80%.
                    near=max(fa,fb)
                    if near < (0.65 if compatible else IDENTITY_CONTAINMENT):
                        continue
                # Retain measured surface over a point, then stronger evidence.
                rank=lambda x:(not x[3],x[5],len(x[4]),x[0])
                if render_primary and a[1]!=b[1]:
                    target,reference=(a,b) if a[1] else (b,a)
                else:
                    target,reference=(a,b) if rank(a)<rank(b) else (b,a)
                pairs[f"x{len(pairs)+1:05d}"]={"target":target[0],"reference":reference[0],
                    "distance_m":distance,"point_candidate":bool(a[3] or b[3]),
                    "cross_source":a[1]!=b[1],"native_target":target[1],
                    "compatible_category":compatible,
                    "target_near_surface_fraction":fa if target is a else fb,
                    "reference_near_surface_fraction":fb if target is a else fa}
    return pairs

def apply_verdicts(result,pairs,verdicts,coverage,distinct=(), *, render_primary=False):
    """Only explicit same-object verdicts may suppress; no transitive chaining."""
    merges={};used=set();references=set();members=defaultdict(set)
    distinct=set(distinct) | {frozenset((p["target"],p["reference"])) for pid,p in pairs.items()
                              if coverage.get(pid) and verdicts.get(pid,{}).get("relation")=="distinct"}
    order=sorted(pairs,key=lambda k:(not pairs[k].get("cross_source",True),
                 pairs[k]["point_candidate"],pairs[k]["distance_m"],k))
    for pid in order:
        p=pairs[pid];v=verdicts.get(pid,{});t,r=p["target"],p["reference"]
        if (t in used or t in references or r in used or
                (not render_primary and r in references)
                or any(frozenset((t,x)) in distinct for x in {r}|members[r])
                or not coverage.get(pid,False) or v.get("relation")!="same_object"
                or v.get("target_category_correct") is not True or v.get("reference_category_correct") is not True
                or pair_identity_category_conflict(v)
                or result[t]["status"]!="confirmed" or result[r]["status"]!="confirmed"):
            continue
        # No chaining or combining explicitly distinct fragments. Each donor
        # must independently identify the same retained physical reference.
        merges[t]={"reference":r,"reference_category":result[r]["category"],
                   "pair_id":pid,"relation":"identity","preserve_reference":True,
                   "observation_keys":[],"cross_source":p.get("cross_source",True),
                   "visual_identity_review":True}
        result[t].update(status="rejected",category=None,duplicate_of=r,
                         requires_external_review=False,review_stage="gpt",
                         issues=[],suspect_refs=[])
        used.add(t);references.add(r);members[r].add(t)
        if not render_primary:
            used.add(r)
    return merges

def review_cross_source(frozen,path,result,cfg,config,output,distinct,protected,factory):
    from .landmark_mapping import _batch_evidence, compact_validation_context
    start=perf_counter()
    render_primary=config.get("mapping",{}).get("render_primary_instances",False)
    prompt=(PAIR_PROMPT.replace("drawn on different image sources","drawn on the same or different image sources")
            if render_primary else PAIR_PROMPT)
    grouped=render_primary and cfg.get("identity_group_review",True)
    if render_primary and cfg.get("near_visual_premerge",True):
        from .near_identity_premerge import native_glass_protected
        protected=set(protected)|{eid for eid,row in frozen["instances"].items()
            if native_glass_protected(row,result.get(eid,{}).get("category"))}
    pairs=propose_pairs(frozen["instances"],result,distinct,protected,render_primary=render_primary,expanded=grouped)
    if grouped:
        return review_identity_groups(frozen,path,result,cfg,config,output,distinct,pairs,factory,start)
    verdicts={};coverage={};errors={};calls=0;cache_hits=0
    proposals={eid:{"proposed_category":v["category"]} for eid,v in result.items() if v.get("category")}
    size=min(4,cfg["batch_size"])
    if pairs:
        dest=output/"gpt_cross_source_identity";dest.mkdir(exist_ok=True)
        teacher_cfg={**config.get("review",{}),"model":cfg["landmark_gpt_model"],
            "max_calls_total":ceil(len(pairs)/size),
            "max_output_tokens":cfg["landmark_gpt_max_new_tokens"] or cfg["landmark_audit_max_new_tokens"],
            "timeout_s":cfg["landmark_gpt_timeout_s"],"retries":0,"image_detail":"high"}
        try:
            teacher=factory("gpt",teacher_cfg,dest)
            ids=list(pairs)
            for offset in range(0,len(ids),size):
                images=[];payload={};batch={}
                for pid in ids[offset:offset+size]:
                    p=pairs[pid];ctx={};pair_images=[]
                    try:
                        for side in ("target","reference"):
                            eid=p[side]
                            _,paths,info_map=_batch_evidence(frozen,path,[eid],cfg["arbitration_views"],survey=True)
                            info=info_map[eid];rec=frozen["evidence"][eid];obs=frozen["instances"][eid]["attributes"]
                            entries={**rec.get("survey_views",{}),**rec.get("view_images",{})}
                            indices=set()
                            for ref in info["allowed_refs"]:
                                e=entries.get(ref,{});i=e.get("observation_index")
                                if type(i) is int and 0<=i<len(obs) and obs[i]["frame"]==ref and e.get("observation_key")==observation_key(obs[i]):
                                    indices.add(i)
                            if len(indices)!=len(obs) or not any(x["role"]=="outlined_crop" for x in info["image_layout"]):
                                raise ValueError("incomplete exact mask evidence")
                            for entry in info["image_layout"]:
                                entry["image"]+=len(images)+len(pair_images)
                            pair_images.extend(paths);ctx[eid]=info
                        compact=compact_validation_context(ctx)
                        payload[pid]={**p,"target_id":p["target"],"reference_id":p["reference"],
                                      "target":compact[p["target"]],"reference":compact[p["reference"]]}
                        images.extend(pair_images);batch[pid]=p;coverage[pid]=True
                    except (OSError,ValueError,KeyError,TypeError) as e:
                        coverage[pid]=False;errors[pid]=str(e)
                if not batch:
                    continue
                request={"phase":"landmark_cross_source_identity","pairs":payload}
                try:
                    value=teacher.json_request(prompt,request,images)
                    valid,bad=validate_pair_verdicts(value,batch,proposals)
                    verdicts.update(valid);errors.update(bad)
                    if bad: teacher.reject_review(prompt,request,images)
                    else: teacher.accept_review(prompt,request,images,value)
                except (TeacherError,OSError,ValueError,KeyError,TypeError) as e:
                    errors.update({pid:str(e) for pid in batch})
            calls=getattr(teacher,"calls",0);cache_hits=getattr(teacher,"cache_hits",0)
            if not isinstance(calls,int): calls=0
            if not isinstance(cache_hits,int): cache_hits=0
        except (TeacherError,OSError,ValueError,KeyError,TypeError) as e:
            errors["_teacher"]=str(e)
    merges=apply_verdicts(result,pairs,verdicts,coverage,distinct,render_primary=render_primary)
    return merges,{"protocol":"render_primary_identity_v1" if render_primary else PROTOCOL,"pairs":pairs,"verdicts":verdicts,"coverage":coverage,
        "errors":errors,"suppressed_duplicates":{eid:m["reference"] for eid,m in merges.items()},
        "gpt_calls":calls,"gpt_cache_hits":cache_hits,"seconds":perf_counter()-start}


def review_identity_groups(frozen,path,result,cfg,config,output,distinct,pairs,factory,start):
    """Review packed physical-object partitions with each endpoint shown once."""
    from .landmark_mapping import _batch_evidence, compact_validation_context
    from copy import deepcopy
    groups=plan_groups(pairs)
    packs=pack_groups(groups)
    verdicts,coverage,errors,group_audit={},{},{},{}
    veto=set(distinct)
    proposals={eid:{"proposed_category":v["category"]} for eid,v in result.items() if v.get("category")}
    calls=cache_hits=0
    supplied_images=unique_images=0
    if packs:
        dest=output/"gpt_cross_source_identity";dest.mkdir(exist_ok=True)
        teacher_cfg={**config.get("review",{}),"model":cfg["landmark_gpt_model"],
                     "max_calls_total":len(packs),
                     "max_output_tokens":cfg["landmark_gpt_max_new_tokens"] or cfg["landmark_audit_max_new_tokens"],
                     "timeout_s":cfg["landmark_gpt_timeout_s"],"retries":0,"image_detail":"high"}
        prompt=GROUP_PROMPT+"\n"+REVIEW_VOCABULARY_PROMPT
        try:
            teacher=factory("gpt",teacher_cfg,dest)
            prepared={}
            for i,pack in enumerate(packs,1):
                rid=f"request{i:05d}"
                ctx={};images=[];active={}
                for gid,group in pack:
                    batch={pid:pairs[pid] for pid in group["pairs"]}
                    missing=set()
                    for eid in group["members"]:
                        try:
                            if eid not in prepared:
                                _,paths,info_map=_batch_evidence(frozen,path,[eid],cfg["arbitration_views"],survey=True)
                                info=info_map[eid];rec=frozen["evidence"][eid];obs=frozen["instances"][eid]["attributes"]
                                entries={**rec.get("survey_views",{}),**rec.get("view_images",{})}
                                indices=set()
                                for ref in info["allowed_refs"]:
                                    e=entries.get(ref,{});j=e.get("observation_index")
                                    if type(j) is int and 0<=j<len(obs) and obs[j]["frame"]==ref and e.get("observation_key")==observation_key(obs[j]):
                                        indices.add(j)
                                if len(indices)!=len(obs) or not any(x["role"]=="outlined_crop" for x in info["image_layout"]):
                                    raise ValueError("incomplete exact mask evidence")
                                prepared[eid]=(paths,info)
                            paths,info=prepared[eid]
                            info=deepcopy(info)
                            for entry in info["image_layout"]:
                                entry["image"]+=len(images)
                            images.extend(paths);ctx[eid]=info
                        except (OSError,ValueError,KeyError,TypeError) as e:
                            missing.add(eid);errors[f"{gid}:{eid}"]=str(e)
                    batch={pid:p for pid,p in batch.items() if not ({p["target"],p["reference"]}&missing)}
                    for pid in group["pairs"]:
                        coverage[pid]=False
                    if batch:
                        active[gid]={"members":[eid for eid in group["members"] if eid not in missing],
                                     "candidate_edges":batch}
                if not active:
                    continue
                supplied_images+=len(images)
                images=deduplicate_images(images,ctx)
                unique_images+=len(images)
                compact=compact_validation_context(ctx)
                for eid in compact:
                    obs=frozen["instances"][eid]["attributes"]
                    compact[eid]["source"]="original" if is_original_ref(obs[0]["frame"]) else "simulator"
                payload={"phase":"landmark_identity_group","groups":active,"entities":compact}
                try:
                    value=teacher.json_request(prompt,payload,images)
                except (TeacherError,OSError,ValueError,KeyError,TypeError) as e:
                    errors[rid]=str(e)
                    continue
                if not isinstance(value,dict) or set(value)!=set(active):
                    errors[rid]="missing or unexpected group IDs"
                    teacher.reject_review(prompt,payload,images)
                    continue
                valid_request=True
                for gid,g in active.items():
                    batch=g["candidate_edges"]
                    try:
                        raw,separate=partition_verdicts(value[gid],g["members"],batch)
                        valid,bad=validate_pair_verdicts(raw,batch,proposals)
                        if bad or set(valid)!=set(batch):
                            raise ValueError("invalid group category or pair verdicts: "+str(bad))
                        veto.update(separate)
                        verdicts.update(valid)
                        coverage.update({pid:True for pid in batch})
                        group_audit[gid]={"members":g["members"],"partition":value[gid],
                                          "reviewed_pairs":list(batch),"request":rid}
                    except (ValueError,KeyError,TypeError) as e:
                        errors[gid]=str(e)
                        valid_request=False
                if valid_request:
                    teacher.accept_review(prompt,payload,images,value)
                else:
                    teacher.reject_review(prompt,payload,images)
            calls=getattr(teacher,"calls",0);cache_hits=getattr(teacher,"cache_hits",0)
            if not isinstance(calls,int):calls=0
            if not isinstance(cache_hits,int):cache_hits=0
        except (TeacherError,OSError,ValueError,KeyError,TypeError) as e:
            errors["_teacher"]=str(e)
    merges=apply_verdicts(result,pairs,verdicts,coverage,veto,render_primary=True)
    return merges,{"protocol":GROUP_PROTOCOL,"pairs":pairs,"verdicts":verdicts,"coverage":coverage,
        "errors":errors,"groups":group_audit,"planned_groups":len(groups),
        "planned_requests":len(packs),"reviewed_groups":len(group_audit),
        "images_before_dedup":supplied_images,"images_after_dedup":unique_images,
        "distinct_veto_count":len(veto),
        "suppressed_duplicates":{eid:m["reference"] for eid,m in merges.items()},
        "gpt_calls":calls,"gpt_cache_hits":cache_hits,"seconds":perf_counter()-start}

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

PROTOCOL="cross_source_confirmed_identity_v1"
PAIR_PROMPT=PROMPT+"""
Both endpoints have complete mask outlines, drawn on different image sources.
Texture, lighting, holes and scan displacement can differ. Identify the same
physical carrier by its distinctive structure and placement relative to fixed
surroundings. Near-surface fractions are proposal cues only, not exact overlap
or identity proof. Do not conflate adjacent same-category objects. For point
landmarks, XYZ is approximate. Use uncertain if any outline or identity is unclear.
"""

def propose_pairs(rows,result,distinct=(),protected=(), *, render_primary=False):
    """Bidirectional near-surface retrieval; spatial similarity never deletes."""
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
        groups[verdict["category"]].append((eid,next(iter(sources)),pos,point,xyz,len(obs),cKDTree(xyz)))
    pairs={}
    for group in groups.values():
        for i,a in enumerate(group):
            for b in group[i+1:]:
                if (a[1]==b[1] and not render_primary) or frozenset((a[0],b[0])) in distinct:
                    continue
                distance=float(np.linalg.norm(a[2]-b[2]))
                if distance>1.5:
                    continue
                da=b[6].query(a[4],k=1)[0];db=a[6].query(b[4],k=1)[0]
                fa=float(np.mean(da<=.075));fb=float(np.mean(db<=.075))
                if a[3] or b[3]:
                    if distance>.35 or (not(a[3] and b[3]) and min(float(da.min()),float(db.min()))>.20):
                        continue
                elif min(np.count_nonzero(da<=.075),np.count_nonzero(db<=.075))<12 or min(fa,fb)<.25 or max(fa,fb)<.65:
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
        if render_primary and any(frozenset((t,x)) in distinct for x in members[r]):
            continue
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
    pairs=propose_pairs(frozen["instances"],result,distinct,protected,render_primary=render_primary)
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

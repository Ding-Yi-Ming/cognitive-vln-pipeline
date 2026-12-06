"""Discovery-first RGB-D landmark mapping; SAM masks are temporary localization evidence.

The only metric authority is the acquired RGB-D geometry. Local and external
VLMs can propose labels and flag identity/extent problems, never fabricate XYZ.
"""
from collections import Counter
from math import isfinite, ceil
from pathlib import Path
from time import perf_counter
import json

import numpy as np

from ..io import digest, file_digest, read_json, write_json
from ..performance import record_details
from ..worker import ModelWorker
from ..v2.object_vocabulary import object_category_relation
from ..v2.landmark_tiers import CORE_OBJECTS
from ..pipeline.teacher import TeacherError
from .semantic_keyframes import SemanticKeyframes, pose_signature, rgb_profile
from .verified_instance_labeling import _category, validate_verdict, sam_evidence
from .instance_labeler import settings, load_frozen, annotation_settings_sha256, PROTOCOL

LANDMARK_PROTOCOL = "vlm_discovery_metric_landmarks_v1"
DISCOVERY_PROMPT = """Inventory the independent physical objects actually visible in this
indoor RGB image, emphasizing navigation landmarks and nearby furniture/fixtures.
Return one record for EACH distinct instance, including identical chairs. Ignore
walls, floor, ceiling, furniture parts and reflected/printed objects (a physical
mirror or picture itself is valid). Do not infer hidden objects. Use short
ordinary English category nouns. Give an approximate visible bounding box in
integer or numeric coordinates normalized to 0..1000, xyxy. Do not guess.
Return JSON only: {"objects":[{"category":"chair","bbox":[100,200,300,800]}]}.
An empty list is valid if no objects are visible."""

AUDIT_PROMPT = """Audit an indoor navigation LANDMARK map after metric association,
not a segmentation benchmark. Each candidate ID has measured XYZ and coarse observed
bounds, plus marked context and crops from actual observations. Inspect the visible
physical object and independently name it. A partial view is sufficient when the
whole object's identity is clear. Ignore imperfect mask edges unless they move the
landmark onto another object. Do not invent objects, coordinates or complete hidden
geometry. Check for radically wrong categories, reflections, parts, mixed distinct
objects, implausible extent and duplicate IDs. Look at neighboring candidates too.
A wrong proposed category is NOT grounds for rejecting a real object: correct it.
If identity/geometry is ambiguous report uncertain, not rejected; reject only
clear component, structure or reflection. Use short ordinary English nouns.
Return JSON only, one record per requested ID:
{"objects":{"ID":{"status":"confirmed|uncertain|rejected","category":null,
"object_type":"independent_object|partial_object|component|structure|reflection|mixed|unclear",
"alternative_categories":[],"evidence_refs":["frame:view"],
"visual_cues":{"frame:view":"short visible evidence"},"issues":[]}}}.
Confirmed requires a category; other statuses require null. Each cited ref must
belong to that ID. Issues may be any of wrong_label, mixed_instances, duplicate,
wrong_position, wrong_extent, weak_evidence, possible_missing. Use issues for
suspected problems; never perform a merge/split or modify geometry yourself.
A suspected missing landmark must not be returned as an invented ID."""

ISSUES = {"wrong_label", "mixed_instances", "duplicate", "wrong_position",
          "wrong_extent", "weak_evidence", "possible_missing"}
GEOMETRY_ISSUES = {"mixed_instances", "duplicate", "wrong_position", "wrong_extent"}


def enabled(config):
    return (settings(config)["strategy"] == "landmark" and
            config["mapping"].get("sam31_mode", "text") == "hybrid")


def decode_json(text):
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.partition("\n")[2].removesuffix("```").strip()
    return json.loads(text)


def validate_discovery(value):
    if not isinstance(value, dict) or set(value) != {"objects"} or not isinstance(value["objects"], list):
        raise ValueError("invalid discovery response")
    rows = []
    for i, row in enumerate(value["objects"]):
        if not isinstance(row, dict) or set(row) != {"category","bbox"}:
            raise ValueError("invalid discovery record")
        category, box = _category(row["category"]), row["bbox"]
        if not category:
            continue
        if (not isinstance(box,list) or len(box)!=4 or any(type(v) not in (int,float)
                or not isfinite(v) or not 0<=v<=1000 for v in box)
                or box[0]>=box[2] or box[1]>=box[3]):
            raise ValueError("invalid discovery bbox")
        rows.append({"id": i, "category": category, "bbox": [v/1000 for v in box]})
    return rows


def cached_call(worker, request, cache, stats):
    key = digest({"protocol":LANDMARK_PROTOCOL,"model":worker.meta,"request":{k:v for k,v in request.items() if k!="images"},
                  "image_digests":[file_digest(p) for p in request["images"]]})
    path = cache / f"{key}.json"
    try:
        value = read_json(path)
        if value["key"] == key and digest(value["response"]) == value["sha256"]:
            stats["cache_hits"] += 1
            return value["response"]
    except (OSError, ValueError, TypeError, KeyError):
        pass
    response = worker.call(request)
    for field in ("input_tokens","output_tokens","seconds"):
        stats[field] += response.get(field,0)
    stats["calls"] += 1
    write_json(path,{"key":key,"sha256":digest(response),"response":response})
    return response


def prepare_discovery(config, frames, images, capture, output, *, dense, depth_loader,
                      worker_factory=ModelWorker):
    """Render only the same mapping keyframes as SAM, then close renderer before Qwen.
    Never co-load Qwen and SAM; cache valid per-image requests for resume.
    """
    from ..io import relpath
    cfg = settings(config)
    keyframes = None if dense else SemanticKeyframes.from_mapping(config["mapping"])
    seen, paths = set(), {}
    for frame in frames.values():
        priority = frame.get("event") in {"decision","decision_after_survey","task_end","post_task_end"}
        for view, record in frame["views"].items():
            camera = record["camera"]
            sig = pose_signature(camera) if dense else None
            if frame.get("geometry_reused_from") or (dense and sig in seen):
                continue
            if keyframes is not None and not keyframes.keep(camera,
                    depth_loader(relpath(capture,record["depth"])),
                    rgb_profile(relpath(capture,record["rgb"])),priority):
                continue
            paths[f"{frame['id']}:{view}"] = str(images.path(frame, view, record))
            if dense:
                seen.add(sig)
    images.__exit__(None,None,None)
    cache = output.parent/"vlm-discovery-cache"
    cache.mkdir(parents=True,exist_ok=True)
    stats, records, errors = Counter(), {}, {}
    started = perf_counter()
    if paths:
        with worker_factory(cfg["model_python"],"instance-label",Path(cfg["model_root"])/cfg["model"],
                            output/"discovery-model.log",timeout=cfg["timeout_s"]) as worker:
            for index,(ref,path) in enumerate(paths.items(),1):
                for attempt in range(2):
                    request = {"images":[path],"prompt":DISCOVERY_PROMPT+("\nUse exact JSON schema." if attempt else ""),
                               "max_new_tokens":cfg["discovery_max_new_tokens"],"enable_thinking":False}
                    try:
                        records[ref] = validate_discovery(decode_json(cached_call(worker,request,cache,stats)["text"]))
                    except (ValueError,TypeError,KeyError) as error:
                        errors[ref] = str(error)
                        continue
                    errors.pop(ref,None)
                    break
                if index%25==0 or index==len(paths):
                    print(f"Qwen discovery: {index}/{len(paths)} views; {len(errors)} invalid; {stats['cache_hits']} cached",flush=True)
    audit = {"protocol":LANDMARK_PROTOCOL,"model":cfg["model"],"selected_views":len(paths),
             "valid_views":len(records),"errors":errors,"objects":records,"stats":dict(stats),
             "wall_seconds":perf_counter()-started}
    write_json(output/"vlm_discovery.json",audit)
    record_details("vlm_discovery",{k:v for k,v in audit.items() if k not in {"objects","errors"}})
    if paths and not records:
        raise RuntimeError("Qwen discovery produced no valid inventories; inspect vlm_discovery.json")
    return paths, records


def prompts_for_view(base, discovery):
    # Preserve the existing core recall branch, plus discovered open-vocabulary classes.
    return list(dict.fromkeys([*(r["category"] for r in discovery), *base]))


def _iou(a,b):
    ax,ay,bx,by = a
    cx,cy,dx,dy = b
    inter = max(0,min(bx,dx)-max(ax,cx))*max(0,min(by,dy)-max(ay,cy))
    return inter/max(1e-9,(bx-ax)*(by-ay)+(dx-cx)*(dy-cy)-inter)


def attach_discovery(response, rows):
    """Match SAM localizations to observed Qwen instances, not a category count.
    An unmatched Qwen box remains an audit item, never a fabricated metric object.
    """
    result = {**response,"detections":[]}
    matched=set()
    for original in response["detections"]:
        item = {**original,"landmark_proposal":True}
        poly = np.asarray(item["polygon"])
        if poly.ndim==2 and len(poly)>=3:
            box = [*poly.min(axis=0),*poly.max(axis=0)]
            hint = item.get("proposal_hint")
            candidates = sorted([(_iou(box,r["bbox"]),r["id"],r) for r in rows
                if not hint or object_category_relation(hint,r["category"])],key=lambda x:(-x[0],x[1]))
            if candidates and candidates[0][0]>=.35 and (len(candidates)==1 or
                   candidates[0][0]-candidates[1][0]>=.10):
                _,ident,row = candidates[0]
                item.update(discovery_category=row["category"],discovery_instance=ident)
                matched.add(ident)
        result["detections"].append(item)
    return result,[r for r in rows if r["id"] not in matched]


def validate_batch(value, presented):
    if not isinstance(value,dict) or set(value)!={"objects"} or not isinstance(value["objects"],dict):
        raise ValueError("invalid landmark audit batch")
    records, errors = {}, {}
    for eid, refs in presented.items():
        try:
            row = dict(value["objects"][eid])
            issues = row.pop("issues")
            if not isinstance(issues,list) or any(not isinstance(x,str) or x not in ISSUES for x in issues):
                raise ValueError("invalid landmark issues")
            records[eid] = {**validate_verdict(row,refs),"issues":sorted(set(issues))}
        except (ValueError,TypeError,KeyError) as error:
            errors[eid]=str(error)
    if set(value["objects"])-set(presented):
        errors["_unexpected_ids"]="unexpected landmark IDs ignored"
    return records,errors


def landmark_extent(row):
    """Observed robust AABB, not a collision polygon; y is vertical."""
    boxes=[]
    for obs in row.get("attributes",row.get("detections",[])):
        try:
            b=np.asarray(obs["values"].get("bounds_xyz"),dtype=float)
            if b.shape==(2,3) and np.isfinite(b).all() and (b[1]>=b[0]).all():
                boxes.append(b)
        except (TypeError,ValueError,KeyError):
            continue
    if not boxes:
        return None
    lo=np.quantile([b[0] for b in boxes],.10,axis=0)
    hi=np.quantile([b[1] for b in boxes],.90,axis=0)
    return {"bounds_xyz":[lo.tolist(),hi.tolist()],"size_xyz_m":(hi-lo).tolist(),
            "footprint_xz":[lo[[0,2]].tolist(),hi[[0,2]].tolist()],
            "source":"observed_rgbd_robust_aabb","is_observed_extent":True}


def _batch_evidence(frozen,path,ids,views):
    refs,images,context = {},[],{}
    for eid in ids:
        rec=frozen["evidence"][eid]
        refs[eid]=rec["views"][:views]
        layout=[]
        if rec.get("view_images"):
            for ref in refs[eid]:
                for role in ("context","outlined_crop"):
                    images.append(str(path.parent/rec["view_images"][ref]["images"][role]["path"]))
                    layout.append({"image":len(images),"ref":ref,"role":role})
        elif rec["views"]:
            refs[eid]=rec["views"]
            images.append(str(path.parent/rec["image"]))
            layout.append({"image":len(images),"refs":refs[eid],"role":"legacy_sheet"})
        row=frozen["instances"][eid]
        context[eid]={"position":row["position"],"extent":landmark_extent(row),"image_layout":layout,
                      "allowed_refs":refs[eid]}
    return refs,images,context


def _hint_categories(row):
    return sorted({c["category"] for hint in sam_evidence(row) for c in hint["candidates"]} |
                  {v["discovery_category"] for o in row["attributes"] if
                   (v:=o["values"]).get("discovery_category")})


def needs_gpt(row, verdict, cfg):
    hints=_hint_categories(row)
    # Clear unlabelled automatic fragments need no expensive second opinion.
    # A named discovery/SAM proposal, however, is a recall risk if rejected.
    if verdict and verdict["status"]=="rejected" and not hints and not verdict["issues"]:
        return False
    if verdict is None or verdict["status"]!="confirmed" or verdict["issues"]:
        return True
    return (len(verdict["evidence_refs"])<2 or
            any(not object_category_relation(verdict["category"],h) for h in hints) or
            any(o["values"].get("possible_reflection_hint") for o in row["attributes"]) or
            (cfg["require_gpt_core_review"] and verdict["category"] in CORE_OBJECTS))


def annotate_landmarks(path,output,config,*,worker_factory=ModelWorker,teacher_factory=None):
    from ..v2.teacher_mapping import MappingTeacher
    path,output=Path(path).resolve(),Path(output)
    output.mkdir(parents=True,exist_ok=True)
    cache=output/"landmark-audit-cache";cache.mkdir(exist_ok=True)
    frozen,cfg=load_frozen(path),settings(config)
    rows=frozen["instances"]
    ids=sorted(rows,key=lambda eid:(tuple(int(x//3) for x in rows[eid]["position"]),eid))
    pending=[eid for eid in ids if frozen["evidence"][eid]["views"]]
    local,external,errors={}, {}, {}
    stats=Counter()
    started=perf_counter()
    audit={"protocol":PROTOCOL,"annotation_protocol":LANDMARK_PROTOCOL,
           "settings_sha256":annotation_settings_sha256(config),"input_sha256":file_digest(path),
           "model":cfg["model"],"review_model":cfg["review_model"] or cfg["model"],
           "gpt_model_requested":cfg["landmark_gpt_model"],"local_verdicts":local,"gpt_verdicts":external,"errors":errors,
           "missing_images":sorted(set(ids)-set(pending))}
    if pending:
        with worker_factory(cfg["model_python"],"instance-label",Path(cfg["model_root"])/audit["review_model"],
                            output/"landmark-review-model.log",timeout=cfg["timeout_s"]) as worker:
            audit["model_meta"]=worker.meta
            audit["review_model_meta"]=worker.meta
            for i in range(0,len(pending),cfg["batch_size"]):
                batch=pending[i:i+cfg["batch_size"]]
                refs,images,context=_batch_evidence(frozen,path,batch,cfg["review_views"])
                request={"images":images,"prompt":AUDIT_PROMPT+"\n"+json.dumps(context),
                         "enable_thinking":False,"max_new_tokens":cfg["landmark_audit_max_new_tokens"]}
                # Retry incomplete batches once. Invalid records are never silently confirmed.
                for attempt in range(2):
                    try:
                        value=decode_json(cached_call(worker,{**request,"prompt":request["prompt"]+
                            ("\nReturn every requested ID with valid evidence." if attempt else "")},cache,stats)["text"])
                        valid,bad=validate_batch(value,refs)
                        local.update(valid)
                        errors.update(bad)
                        for eid in valid: errors.pop(eid,None)
                        if all(eid in local for eid in batch): break
                    except (ValueError,TypeError,KeyError) as error:
                        for eid in batch:
                            if eid not in local: errors[eid]=str(error)
                write_json(output/"landmark_review_progress.json",{"reviewed":list(local),"errors":errors})
    queue=[eid for eid in pending if needs_gpt(rows[eid],local.get(eid),cfg)]
    audit["gpt_required_ids"]=queue
    audit["gpt_required_count"]=len(queue)
    audit["gpt_status"]="disabled" if not cfg["landmark_gpt_review"] else "not_needed"
    if queue and cfg["landmark_gpt_review"]:
        dest=output/"gpt_landmark_review";dest.mkdir(exist_ok=True)
        factory=teacher_factory or MappingTeacher
        # No fixed global quota can silently drop required reviews. Allow one
        # request per batch plus one retry for malformed/missing verdicts.
        teacher_cfg={**config.get("review",{}),"model":cfg["landmark_gpt_model"],
                     "max_calls_total":2*ceil(len(queue)/cfg["batch_size"]),
                     "max_output_tokens":cfg["landmark_audit_max_new_tokens"],"timeout_s":180,
                     "retries":0,"image_detail":"high"}
        try:
            teacher=factory("gpt",teacher_cfg,dest)
            audit["gpt_model_actual"]=getattr(teacher,"model",cfg["landmark_gpt_model"])
            audit["gpt_status"]="completed"
            for i in range(0,len(queue),cfg["batch_size"]):
                batch=queue[i:i+cfg["batch_size"]]
                refs,images,context=_batch_evidence(frozen,path,batch,cfg["arbitration_views"])
                for attempt in range(2):
                    try:
                        payload={"phase":"landmark_final_review","entities":context,"attempt":attempt}
                        value=teacher.json_request(AUDIT_PROMPT,payload,images)
                        valid,bad=validate_batch(value,refs)
                        external.update(valid)
                        if bad:
                            teacher.reject_review(AUDIT_PROMPT,payload,images)
                        else:
                            teacher.accept_review(AUDIT_PROMPT,payload,images,value)
                        if all(eid in external for eid in batch): break
                    except (TeacherError,OSError,ValueError,TypeError,KeyError) as error:
                        audit.setdefault("gpt_errors",[]).append(str(error))
            audit["gpt_calls"]=teacher.calls
            audit["gpt_cache_hits"]=teacher.cache_hits
            if set(queue)-set(external): audit["gpt_status"]="partial"
        except TeacherError as error:
            audit["gpt_status"]="unavailable";audit["gpt_errors"]=[str(error)]
    result={}
    for eid in ids:
        verdict=external.get(eid) or local.get(eid)
        if verdict is None:
            continue
        v=dict(verdict)
        v["candidate_categories"]=sorted(set(_hint_categories(rows[eid])) |
                     set(v["alternative_categories"]) | ({v["category"]} if v["category"] else set()))
        v["review_stage"]="gpt" if eid in external else "qwen"
        v["requires_external_review"]=eid in queue and eid not in external
        # Geometry doubts are not resolvable by a text-only label correction.
        # Preserve the original measured instance for replay; do not activate it.
        if set(v["issues"]) & (GEOMETRY_ISSUES | {"weak_evidence"}):
            v.update(status="uncertain",category=None,requires_external_review=True)
        result[eid]=v
    audit["gpt_reviewed_count"]=len(external)
    audit["local_reviewed_count"]=len(local)
    audit["total_instances"]=len(ids)
    audit.update(objects=result,counts=dict(Counter(v["status"] for v in result.values())),
                 unresolved=sorted(eid for eid in ids if result.get(eid,{}).get("status")!="confirmed" or
                                   result.get(eid,{}).get("requires_external_review")),
                 seconds=perf_counter()-started,**{k:stats[k] for k in ("calls","cache_hits","input_tokens","output_tokens")})
    write_json(output/"annotation_audit.json",audit)
    write_json(output/"pending_landmarks.json",{"protocol":LANDMARK_PROTOCOL,
        "instances":{eid:rows[eid] for eid in audit["unresolved"]},
        "verdicts":{eid:result.get(eid) for eid in audit["unresolved"]}})
    record_details("landmark_audit",{k:audit[k] for k in ("counts","gpt_status","calls","cache_hits","input_tokens","output_tokens","seconds")})
    return audit

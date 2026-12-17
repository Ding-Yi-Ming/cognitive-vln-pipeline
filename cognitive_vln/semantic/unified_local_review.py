"""One local visual review stage: classify each candidate and assess retrieved identity edges.

The edge graph is scheduling evidence, not an identity partition. Complete
target-mask coverage and the existing downstream geometry gates remain mandatory.
"""
from collections import defaultdict
from time import perf_counter
import json

from ..io import write_json
from .group_identity_review import plan_groups, pack_groups, deduplicate_images
from .local_category_agreement import REVIEW_CLASSES, review_category

PROTOCOL = "unified_local_category_identity_v1"
RELATION_PROMPT = """In the same request, also compare ONLY the listed candidate pairs.
Use each ID's already indexed images; do not classify an ID twice.
review_ids specifies which IDs need an object verdict; other IDs are visual references.
For each pair choose same_object, component (target is integral part of reference),
distinct, or uncertain. Two adjacent or touching items may be independent.
Loose pillows and separate lamps are distinct from their carriers; partial
visibility is not proof of a component. Do not infer identity from overlap.
If any target outline disagrees, return uncertain. For same_object choose one
common physical category (or null if unresolved); for other relations use null.
Use a short visible reason. Never infer identity transitively or alter geometry.
Return exactly {"objects":{ID:object_verdict},"pairs":{PAIR_ID:
{"relation":"distinct","category":null,"evidence":"separate seats"}}}.
Return only the requested object and pair IDs; either map can be empty.
This wrapper replaces the object-only output format above.
"""


def evidence_for_pairs(frozen, path, pairs, requested, cfg):
    from .landmark_mapping import _batch_evidence, compact_validation_context
    from .observation_repair import observation_key
    endpoints = sorted({eid for p in pairs.values() for eid in (p["target"], p["reference"])} | set(requested))
    targets = {p["target"] for p in pairs.values()}
    shared = defaultdict(list)
    for pair in pairs.values():
        if pair.get("shared_view_ref"):
            for eid in (pair["target"],pair["reference"]):
                shared[eid].append(pair["shared_view_ref"])
    images, refs, context = [], {}, {}
    def append(info, paths):
        for entry in info["image_layout"]:
            entry["image"] += len(images)
        images.extend(paths)
    for eid in endpoints:
        full = eid in requested or eid in targets
        _,paths,ctx = _batch_evidence(frozen,path,[eid],cfg["review_views"] if full else 1,
            survey=full,preferred_refs={eid:shared[eid]},include_projected_context="risk")
        info=ctx[eid]
        append(info,paths)
        # Every available shared high-resolution view must appear in both masks,
        # even if the endpoint participates in several different pairs.
        outlined={x.get("ref") for x in info["image_layout"] if x["role"]=="outlined_crop"}
        for ref in dict.fromkeys(shared[eid]):
            if ref in outlined or ref not in frozen["evidence"][eid].get("view_images",{}):
                continue
            _,extra,extra_ctx=_batch_evidence(frozen,path,[eid],1,
                preferred_refs={eid:[ref]},include_projected_context=False)
            extra_info=extra_ctx[eid]
            if ref not in extra_info["primary_refs"]:
                continue
            append(extra_info,extra)
            info["image_layout"].extend(extra_info["image_layout"])
            info["allowed_refs"]=list(dict.fromkeys([*info["allowed_refs"],*extra_info["allowed_refs"]]))
        refs[eid]=info["allowed_refs"]
        context[eid]=info
    images=deduplicate_images(images,context)
    coverage, links = {}, {}
    for pid,p in pairs.items():
        a,b=p["target"],p["reference"]
        rec=frozen["evidence"][a]
        entries={**rec.get("survey_views",{}),**rec.get("view_images",{})}
        obs=frozen["instances"][a]["attributes"]
        indices=set()
        for ref in refs[a]:
            entry=entries.get(ref,{})
            i=entry.get("observation_index")
            if type(i) is int and 0<=i<len(obs) and obs[i]["frame"]==ref and entry.get("observation_key")==observation_key(obs[i]):
                indices.add(i)
        shared_ref=p.get("shared_view_ref")
        paired=bool(shared_ref and all(any(x.get("ref")==shared_ref and x["role"]=="outlined_crop"
                    for x in context[eid]["image_layout"]) for eid in (a,b)))
        coverage[pid]={"complete_target_evidence":bool(obs) and len(indices)==len(obs),
                       "paired_high_resolution":paired}
        links[pid]={"target_id":a,"reference_id":b,"shared_view_ref":shared_ref if paired else None}
    return images,refs,context,coverage,links


def response_schema(refs, pairs):
    from .landmark_mapping import validation_response_schema
    pair_fields={"relation":{"enum":["same_object","component","distinct","uncertain"]},
                 "category":{"enum":[*REVIEW_CLASSES,None]},
                 "evidence":{"type":"string","minLength":1,"maxLength":96}}
    pair_schema={"type":"object","properties":{pid:{"type":"object","properties":pair_fields,
        "required":list(pair_fields),"additionalProperties":False} for pid in pairs},
        "required":list(pairs),"additionalProperties":False}
    return {"type":"object","properties":{"objects":validation_response_schema(refs),"pairs":pair_schema},
            "required":["objects","pairs"],"additionalProperties":False}


def parse_relations(value, pairs):
    good,bad={},{}
    if not isinstance(value,dict):
        return {},{pid:"missing relation map" for pid in pairs}
    for pid in pairs:
        row=value.get(pid)
        try:
            if (not isinstance(row,dict) or set(row)!={"relation","category","evidence"} or
                row["relation"] not in {"same_object","component","distinct","uncertain"} or
                not isinstance(row["evidence"],str) or not row["evidence"].strip() or len(row["evidence"])>96):
                raise ValueError("invalid relation")
            category=review_category(row["category"])
            if row["relation"]!="same_object" and category is not None:
                raise ValueError("category is only required for same-object relation")
            good[pid]={**row,"category":category}
        except (ValueError,TypeError,KeyError) as error:
            bad[pid]=str(error)
    if set(value)-set(pairs):
        bad["_unexpected_pairs"]="unexpected pair IDs ignored"
    return good,bad


def legacy_pair_rows(raw, pairs, local):
    """Adapt one common identity name to existing conservative merge gates."""
    adapted={}
    for pid,v in raw.items():
        if pid not in pairs:
            continue
        p=pairs[pid]
        a,b=p["target"],p["reference"]
        if a not in local or b not in local:
            continue
        ca,cb=local[a].get("qwen_category"),local[b].get("qwen_category")
        relation=v["relation"]
        if relation=="same_object":
            ca=cb=v["category"]
            if ca is None:
                relation="uncertain"
        elif relation=="component":
            ca=None
        adapted[pid]={"relation":relation,"target_category":ca,"reference_category":cb,
                      "evidence":v["evidence"]}
    return adapted


def review_unified(worker,path,frozen,pending,pairs,cfg,proposals,local,cache,stats,output,errors):
    from .landmark_mapping import (VALIDATION_PROMPT, VALIDATION_REASON_MAX_CHARS,
        compact_validation_context, cached_call, decode_json, validate_visual_batch,
        validation_image_refs, review_landmark_batches)
    from .cross_category_review import validate_pair_verdicts
    started=perf_counter()
    pending_order=list(dict.fromkeys(pending))
    pending=set(pending_order)
    pairs={pid:p for pid,p in pairs.items() if
           {p["target"],p["reference"]} <= pending | set(local)}
    raw,coverage,pair_errors={}, {}, {}
    batch_size=max(2,cfg.get("landmark_local_batch_size") or cfg["batch_size"])
    budget=cfg.get("landmark_local_max_images")
    prompt=VALIDATION_PROMPT+"\n"+RELATION_PROMPT

    def execute(batch, retry=False):
        requested=sorted({eid for p in batch.values() for eid in (p["target"],p["reference"])}
                         & pending - set(local))
        active={pid:p for pid,p in batch.items() if pid not in raw}
        if not requested and not active:
            return
        try:
            images,refs,context,seen,links=evidence_for_pairs(frozen,path,batch,requested,cfg)
            if budget and len(images)>budget and len(batch)>1:
                items=list(batch.items());mid=len(items)//2
                execute(dict(items[:mid]),retry)
                execute(dict(items[mid:]),retry)
                return
            compact=compact_validation_context(context,include_metric=False)
            request_refs={eid:refs[eid] for eid in requested}
            payload={"review_ids":requested,"candidates":compact,
                     "pairs":{pid:links[pid] for pid in active}}
            cap=48+(80+VALIDATION_REASON_MAX_CHARS)*len(requested)+12*sum(map(len,request_refs.values()))+128*len(active)
            req={"images":images,"prompt":prompt+"\n"+json.dumps(payload,separators=(",",":")),
                 "enable_thinking":False,"max_new_tokens":min(cfg["landmark_audit_max_new_tokens"],cap*(2 if retry else 1)),
                 "json_schema":response_schema(request_refs,active)}
            stats["unified_requests_planned"]+=1
            stats["unified_images_total"]+=len(images)
            stats["unified_images_max"]=max(stats["unified_images_max"],len(images))
            stats["unified_object_rows_requested"]+=len(requested)
            stats["unified_pair_rows_requested"]+=len(active)
            if budget and len(images)>budget:
                stats["unified_oversized_single"]+=1
            decoded=decode_json(cached_call(worker,req,cache,stats)["text"])
            if not isinstance(decoded,dict) or set(decoded)-{"objects","pairs"}:
                raise ValueError("invalid unified response wrapper")
            if requested:
                try:
                    valid,bad=validate_visual_batch(decoded.get("objects",{}),request_refs,
                        {eid:proposals[eid]["proposed_category"] for eid in requested},
                        image_refs=validation_image_refs(compact),require_reason=True)
                    errors.update(bad)
                    for eid,v in valid.items():
                        v["judged_refs"]=list(refs[eid])
                        v["evidence_refs"]=[ref for ref in context[eid]["primary_refs"] if ref not in v["suspect_refs"]]
                        local[eid]=v;errors.pop(eid,None)
                except (ValueError,TypeError,KeyError) as error:
                    for eid in requested:errors[eid]=str(error)
            good,bad=parse_relations(decoded.get("pairs",{}),active)
            raw.update(good);pair_errors.update(bad)
            for pid in good:
                coverage[pid]=seen[pid]
                pair_errors.pop(pid,None)
        except (OSError,ValueError,TypeError,KeyError) as error:
            for eid in requested:errors[eid]=str(error)
            for pid in active:pair_errors[pid]=str(error)

    # Bounded stars share reference images; every candidate edge is assigned
    # once. Packed disjoint stars share the same request without mixing IDs.
    groups=plan_groups(pairs,batch_size)
    for pack in pack_groups(groups,batch_size):
        batch={pid:pairs[pid] for _,group in pack for pid in group["pairs"]}
        execute(batch)
        # Retry only failed outputs, never request a successful object row again.
        retry_batch={pid:p for pid,p in batch.items() if pid not in raw or
                     any(eid in pending and eid not in local for eid in (p["target"],p["reference"]))}
        if retry_batch:
            execute(retry_batch,True)
        write_json(output/"landmark_review_progress.json",{"reviewed":list(local),"errors":errors})

    # Ordinary objects use the same stage's compact object protocol; they
    # never receive a separate identity call. Failed edge object rows retain
    # their error and are routed to GPT, not given a third normal review.
    incident={eid for p in pairs.values() for eid in (p["target"],p["reference"])}
    isolated=[eid for eid in pending_order if eid not in incident and eid not in local]
    if isolated:
        review_landmark_batches(worker,path,frozen,isolated,cfg,cache,stats,output,local,errors,proposals)

    # Retain missing verdicts as unresolved wherever a target row exists.
    # Existing downstream apply_pair_verdicts assumes a target row is present.
    eligible={pid:p for pid,p in pairs.items() if p["target"] in local}
    adapted=legacy_pair_rows(raw,eligible,local)
    verdicts,bad=validate_pair_verdicts(adapted,eligible,proposals,local) if eligible else ({},{})
    pair_errors.update(bad)
    for pid in verdicts:pair_errors.pop(pid,None)
    print(f"Qwen unified review: {len(pending & set(local))}/{len(pending)} objects; "
          f"{len(verdicts)}/{len(pairs)} identity edges",flush=True)
    return {"protocol":PROTOCOL,"pairs":eligible,"verdicts":verdicts,"coverage":coverage,
            "errors":pair_errors,"seconds":perf_counter()-started}

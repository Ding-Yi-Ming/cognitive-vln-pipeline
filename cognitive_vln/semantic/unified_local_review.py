"""One local visual review stage: classify each candidate and assess retrieved identity edges.

The edge graph is scheduling evidence, not an identity partition. Complete
target-mask coverage and the existing downstream geometry gates remain mandatory.
"""
from collections import defaultdict
from time import perf_counter
import json

from ..io import write_json
from .group_identity_review import plan_groups, pack_groups, deduplicate_images
from .local_category_agreement import gpt_category

PROTOCOL = "unified_local_category_identity_v2"
OBJECT_PROMPT = """Judge only the red outline in each view, never nearby objects.
view_pairs=[ref,context,crop], survey_pages and legacy_sheets=[image,refs].
Images start at 1. Cyan projections give context only. Inspect every outline.
valid: one recognizable physical item, even partly visible. Name it with a short
English noun phrase. List only clearly wrong view IDs in invalid_views.
invalid: all views clearly show background, reflection, depiction or noise.
uncertain: unclear identity, mixed objects or no reliable remaining view.
Use null category unless valid. Return only JSON keyed by requested ID:
{"ID":{"category":"sofa","status":"valid","invalid_views":[]}}
"""
RELATION_PROMPT = """For objects return only review_ids. Other IDs are references.
For each listed pair choose same_object, distinct, component (target is integral
to reference), or uncertain. Loose items are distinct. Overlap alone proves
nothing. Use uncertain if views conflict. Return the two maps as
{"objects":{ID:object_verdict},"pairs":{PAIR_ID:"distinct"}}.
"""


def object_schema(refs):
    properties={}
    for eid,views in refs.items():
        fields={"category":{"type":["string","null"],"maxLength":64},
                "status":{"enum":["valid","invalid","uncertain"]},
                "invalid_views":{"type":"array","items":{"type":"string","enum":list(dict.fromkeys(views))},
                                 "maxItems":len(views)}}
        properties[eid]={"type":"object","properties":fields,"required":list(fields),"additionalProperties":False}
    return {"type":"object","properties":properties,"required":list(properties),"additionalProperties":False}


def parse_objects(value, refs, proposed):
    """Translate one visual decision into the map's existing audit fields."""
    good,bad={},{}
    for eid,views in refs.items():
        try:
            row=value[eid]
            if not isinstance(row,dict) or set(row)!={"status","category","invalid_views"}:
                raise ValueError("invalid object fields")
            status={"valid":"confirmed","invalid":"rejected","uncertain":"uncertain"}[row["status"]]
            label=gpt_category(row["category"])
            if (status=="confirmed") != bool(label) or (label and len(label)>64):
                raise ValueError("inconsistent status and name")
            excluded=row["invalid_views"]
            if not isinstance(excluded,list) or len(set(excluded))!=len(excluded) or set(excluded)-set(views):
                raise ValueError("invalid view references")
            if status=="confirmed" and not set(views)-set(excluded):
                raise ValueError("no supporting view")
            passed=True if status=="confirmed" else False if status=="rejected" else None
            good[eid]={"status":status,"category":label,"qwen_category":label,
                "proposed_category":proposed[eid],"validation_protocol":PROTOCOL,
                "category_agreement":("exact" if label==proposed[eid] else "renamed") if label else None,
                "checks":dict.fromkeys(("category_correct","mask_correct","instance_consistent"),passed),
                "object_type":"independent_object" if passed else "unclear",
                "alternative_categories":[],"issues":["weak_evidence"] if passed is None else [],
                "suspect_refs":excluded if passed is None else [],"invalid_views":excluded,
                "remove_refs":{ref:"incorrect outline" for ref in excluded} if passed else {},
                "evidence_refs":[ref for ref in views if ref not in excluded],
                "evidence_ref_source":"provided_views","visual_cues":{}}
        except (ValueError,KeyError,TypeError) as error:
            bad[eid]=str(error)
    return good,bad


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


RELATIONS=("same_object","component","distinct","uncertain")


def response_schema(refs, pairs):
    pair_schema={"type":"object","properties":{pid:{"enum":list(RELATIONS)} for pid in pairs},
                 "required":list(pairs),"additionalProperties":False}
    return {"type":"object","properties":{"objects":object_schema(refs),"pairs":pair_schema},
            "required":["objects","pairs"],"additionalProperties":False}


def parse_relations(value,pairs):
    good,bad={},{}
    for pid in pairs:
        relation=value.get(pid) if isinstance(value,dict) else None
        if relation in RELATIONS:
            good[pid]=relation
        else:
            bad[pid]="invalid or missing relation"
    return good,bad


def pair_rows(raw,pairs,local):
    result={}
    for pid,relation in raw.items():
        if pid not in pairs:
            continue
        p=pairs[pid]
        a,b=p["target"],p["reference"]
        if a not in local or b not in local:
            continue
        ca,cb=local[a].get("category"),local[b].get("category")
        result[pid]={"relation":relation,"target_category":ca,"reference_category":cb,
                     "target_category_correct":bool(ca),"reference_category_correct":bool(cb)}
    return result


def review_unified(worker,path,frozen,pending,pairs,cfg,proposals,local,cache,stats,output,errors):
    from .landmark_mapping import (VALIDATION_REASON_MAX_CHARS,
        compact_validation_context, cached_call, decode_json,
        review_landmark_batches)
    started=perf_counter()
    pending_order=list(dict.fromkeys(pending))
    pending=set(pending_order)
    pairs={pid:p for pid,p in pairs.items() if
           {p["target"],p["reference"]} <= pending | set(local)}
    raw,coverage,pair_errors={}, {}, {}
    batch_size=max(2,cfg.get("landmark_local_batch_size") or cfg["batch_size"])
    budget=cfg.get("landmark_local_max_images")
    prompt=OBJECT_PROMPT+"\n"+RELATION_PROMPT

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
                    valid,bad=parse_objects(decoded.get("objects",{}),request_refs,
                        {eid:proposals[eid]["proposed_category"] for eid in requested})
                    errors.update(bad)
                    for eid,v in valid.items():
                        v["judged_refs"]=list(refs[eid])
                        v["evidence_refs"]=[ref for ref in context[eid]["primary_refs"] if ref not in v["invalid_views"]]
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
    verdicts=pair_rows(raw,eligible,local)
    for pid in verdicts:pair_errors.pop(pid,None)
    print(f"Qwen unified review: {len(pending & set(local))}/{len(pending)} objects; "
          f"{len(verdicts)}/{len(pairs)} identity edges",flush=True)
    return {"protocol":PROTOCOL,"pairs":eligible,"verdicts":verdicts,"coverage":coverage,
            "errors":pair_errors,"seconds":perf_counter()-started}


def resolve_decisions(frozen, local, ids, review, repairs):
    """Apply visual decisions once. Keep unresolvable identities for GPT."""
    from .observation_repair import repair_plan
    from .cross_category_review import confirmed_visual_pair_merges
    rows=frozen["instances"]
    reasons={eid:[] for eid in ids}
    components={}
    def defer(eid,reason):
        if eid not in reasons or reasons[eid]:
            return
        reasons[eid]=[reason]
        if eid in local:
            local[eid].update(status="uncertain",category=None,issues=["weak_evidence"])
    for eid in ids:
        v=local.get(eid)
        if not v:
            defer(eid,"missing_or_invalid_qwen_verdict")
        elif v["status"]=="uncertain":
            defer(eid,"qwen_uncertain")
        elif v["status"]=="confirmed" and v.get("remove_refs"):
            try:
                if not v["evidence_refs"]:
                    raise ValueError("no surviving primary view")
                repairs[eid]=repair_plan(rows[eid],frozen["evidence"][eid],v,v["judged_refs"])
            except (KeyError,ValueError,TypeError):
                defer(eid,"unresolved_observation_repair")

    links=defaultdict(list)
    for pid,pair in review["pairs"].items():
        a,b=pair["target"],pair["reference"]
        relation=review["verdicts"].get(pid,{}).get("relation","uncertain")
        if relation=="distinct" or any(local.get(k,{}).get("status")=="rejected" for k in (a,b)):
            continue
        links[a].append((pid,b,relation))
    # A part may attach to one surviving body, never a chain or cycle.
    for a,edges in links.items():
        if a not in reasons or reasons[a]:
            continue
        pid,b,relation=edges[0]
        if len(edges)!=1 or relation=="uncertain" or b in links or b in repairs or a in repairs or (
                local.get(b,{}).get("status")!="confirmed" or
                not review["coverage"].get(pid,{}).get("complete_target_evidence")):
            defer(a,"unresolved_identity")
        elif relation=="component":
            if rows[b].get("experimental_geometry_pending"):
                defer(a,"unresolved_identity")
            else:
                components[a]=b
                local[a].update(status="rejected",category=None,component_of=b,object_type="partial_object")
    # Use existing containment checks for donor observations. Never import
    # geometry from an invalid view or infer a third object's identity.
    after,merges=confirmed_visual_pair_merges(rows,local,review,reasons,
                                             protected=set(components.values())|set(repairs))
    local.update(after)
    for a in links:
        if a not in merges and a not in components:
            defer(a,"unresolved_identity")
    for eid in reasons:
        if reasons[eid]:
            repairs.pop(eid,None)
    return reasons,components,merges

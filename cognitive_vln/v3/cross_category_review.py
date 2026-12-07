"""Review same- and cross-category RGB-D surface conflicts without merging geometry.

An overlap is only a candidate for visual comparison; separate touching objects
can share measured surfaces. Preserve the frozen rows and the first verdicts.
"""
from collections import Counter, defaultdict
from time import perf_counter
import json

from ..io import file_digest
from ..pipeline.surface_voxels import GRAPH_FIELD, decode_surface, strong_surface_match
from ..v2.object_vocabulary import object_category_relation

PROTOCOL = "surface_identity_and_carrier_review_v2"
PROMPT = """Compare two measured indoor candidates in each pair, separately from other pairs.
Target and reference may have identical or different proposed categories; neither is ground truth.
Inspect their red-marked contexts/crops and all target survey outlines using the
1-based image indices. Cyan projected context is not a mask; use it only to
recognize the whole physical item. XYZ, measured box size and shared 3D surface fractions
are observations, NOT proof of identity. A shared_view_ref means the same
camera image; inspect the two distinct red outlines, not the whole photograph.
Is the target a non-independent integral part of the reference, the same whole
object, a distinct physical object, or unclear? A TV display fragment is part of
the TV, a table base part of the table, and an integrated glowing mirror border
part of the mirror. A loose pillow on a sofa, a cup on a table, a separate lamp
beside a mirror, and two adjacent chairs are distinct even if surfaces overlap.
Do not dismiss partly visible whole objects, or infer components from overlap,
size, room type or category alone. If any target views disagree or identity is
unclear, use uncertain. Check whether each proposed category fits the actual
marked physical item. Do not rename, merge or alter geometry.
Output one compact JSON object keyed directly by the actual input pair IDs.
Example: {"ID":{"relation":"distinct","target_category_correct":true,
"reference_category_correct":true,"evidence":"separate visible objects"}}
Replace ID with the real input key. Use one relation: component, same_object,
distinct, uncertain. Use true/false/null for category checks. Include each ID
once. Keep evidence to one short visible feature. No wrapper, Markdown or prose.
Start with { and end with }. Do NOT explain before or after the JSON.
For component, reference must be the identifiable physical carrier, and all
shown target outlines must be its integral part, not a separate object.
"""

def find_conflicts(frozen, proposals, pending, *, post_label=False):
    """Re-use conservative bilateral containment or exact nested co-view surface.

    No center-distance filter, taxonomy blacklist, filled-box overlap or automatic
    identity decision. Orient smaller -> larger (stable tie-break).
    After GPT labeling, include asymmetric containment even without a shared
    camera view: a newly named fragment must not become a second landmark.
    This only proposes a pair; the final visual review decides identity.
    """
    rows, cells, index = frozen["instances"], {}, defaultdict(list)
    for eid in sorted(pending):
        if not proposals[eid]["proposed_category"]:
            continue
        ps=set().union(*(decode_surface(o["values"].get(GRAPH_FIELD) or "")
                         for o in rows[eid]["attributes"] if not o["values"].get("possible_reflection")))
        if len(ps)<12:
            continue
        cells[eid]=ps
        for c in ps:
            index[c].append(eid)
    pairs=[]
    for target in sorted(cells,key=lambda k:(len(cells[k]),k)):
        ps=cells[target]
        counts=Counter(other for c in ps for other in index[c]
                       if (len(cells[other]),other)>(len(ps),target))
        for other,n in sorted(counts.items()):
            if n<12:
                continue
            common=set(rows[target]["views"]) & set(rows[other]["views"])
            same_category=object_category_relation(proposals[target]["proposed_category"],
                                                  proposals[other]["proposed_category"])=="exact"
            if same_category:
                # Same-category duplicates need bilateral support or exact
                # containment with co-view; don't send every nearby chair.
                if not (n/len(ps)>=.65 and n/len(cells[other])>=.65 or n==len(ps) and common
                        or post_label and (strong_surface_match(ps,cells[other]) or n/len(ps)>=.95)):
                    continue
            elif not (strong_surface_match(ps,cells[other]) or (n==len(ps) and common)):
                continue
            t=frozen["evidence"][target];r=frozen["evidence"][other]
            direct=set(t.get("view_images",{})) & set(r.get("view_images",{}))
            shared=next((ref for ref in t["views"] if ref in direct and ref in common),None)
            pairs.append({"target":target,"reference":other,
                          "shared_voxels":n,"target_surface_fraction":round(n/len(ps),4),
                          "reference_surface_fraction":round(n/len(cells[other]),4),
                          "target_voxels":len(ps),"reference_voxels":len(cells[other]),"same_category":same_category,
                          "common_acquired_views":len(common),"shared_view_ref":shared})
    return {f"p{i:05d}":pair for i,pair in enumerate(pairs,1)}


def validate_pair_verdicts(value, expected):
    keys={"relation","target_category_correct","reference_category_correct","evidence"}
    from .landmark_mapping import normalize_id_map
    value = {"pairs": normalize_id_map(value, "pairs", expected)}
    valid,errors={},{}
    for key in expected:
        v=value["pairs"].get(key)
        if (not isinstance(v,dict) or set(v)!=keys or
                v["relation"] not in ("component","same_object","distinct","uncertain") or
                any(v[k] is not None and type(v[k]) is not bool for k in
                    ("target_category_correct","reference_category_correct")) or
                not isinstance(v["evidence"],str) or not v["evidence"].strip() or len(v["evidence"])>240):
            errors[key]="invalid or missing pair verdict"
        else:
            valid[key]=v
    if set(value["pairs"])-set(expected):
        errors["_unexpected_pairs"]="unexpected pair IDs ignored"
    return valid,errors


def pair_request(frozen,path,pairs,cfg,proposals, *, final_rows=None):
    """Target gets its usual complete view evidence, plus an exact paired view.

    Reference evidence is read-only. Preserve explicit per-mask image indices,
    even when byte-identical images are reused.
    """
    from .landmark_mapping import _batch_evidence, compact_validation_context
    images,by_hash,payload,coverage=[],{},{},{}
    def add(info,paths):
        numbers={}
        for i,p in enumerate(paths,1):
            sha=file_digest(p)
            if sha not in by_hash:
                images.append(p);by_hash[sha]=len(images)
            numbers[i]=by_hash[sha]
        for entry in info["image_layout"]:
            entry["image"]=numbers[entry["image"]]
    for pid,pair in pairs.items():
        target,reference=pair["target"],pair["reference"]
        shared=pair["shared_view_ref"]
        refs,paths,ctx=_batch_evidence(frozen,path,[target],cfg["review_views"],survey=True)
        info=ctx[target];add(info,paths)
        if shared and shared not in info["primary_refs"]:
            _,extra,extra_ctx=_batch_evidence(frozen,path,[target],1,preferred_refs={target:[shared]},include_projected_context=False)
            extra_info=extra_ctx[target];add(extra_info,extra)
            info["image_layout"].extend(extra_info["image_layout"])
            info["allowed_refs"]=list(dict.fromkeys([*info["allowed_refs"],shared]))
        preferred=[shared] if shared else []
        if final_rows is not None:
            # Prefer a surviving, real outlined reference view after repair.
            retained=set(final_rows[reference]["views"])
            preferred=[r for r in [*preferred,*frozen["evidence"][reference]["views"]]
                       if r in retained and r in frozen["evidence"][reference].get("view_images",{})]
        _,paths,ctx=_batch_evidence(frozen,path,[reference],1,preferred_refs={reference:preferred})
        reference_info=ctx[reference];add(reference_info,paths)
        # Suppression requires every frozen target observation to have a
        # uniquely identified displayed outline. Older/incomplete evidence
        # can still identify uncertainty but cannot authorize suppression.
        rec=frozen["evidence"][target]
        entries={**rec.get("survey_views",{}),**rec.get("view_images",{})}
        from .observation_repair import observation_key
        obs=frozen["instances"][target]["attributes"]
        indices=set()
        for ref in info["allowed_refs"]:
            e=entries.get(ref,{});i=e.get("observation_index")
            if type(i) is int and 0<=i<len(obs) and obs[i]["frame"]==ref and e.get("observation_key")==observation_key(obs[i]):
                indices.add(i)
        complete=len(indices)==len(obs) and bool(obs)
        paired=bool(shared and shared in reference_info["primary_refs"] and
                    any(x.get("ref")==shared and x["role"]=="outlined_crop" for x in info["image_layout"]))
        coverage[pid]={"complete_target_evidence":complete,"paired_high_resolution":paired}
        if final_rows is not None:
            from .landmark_mapping import landmark_extent
            # The evidence indices still refer to immutable frozen observations.
            # Removed outlines are shown only as excluded evidence, never as
            # geometric support for the post-repair identity decision.
            for eid,side in ((target,info),(reference,reference_info)):
                side["position"]=final_rows[eid]["position"]
                side["extent"]=landmark_extent(final_rows[eid])
            coverage[pid]["reference_outline"]=any(
                x.get("role")=="outlined_crop" and x.get("ref") in final_rows[reference]["views"]
                for x in reference_info["image_layout"])
        compact=compact_validation_context({target:info,reference:reference_info},proposals)
        payload[pid]={"target_id":target,"reference_id":reference,
                      "target":compact[target],"reference":compact[reference],
                      "target_surface_fraction":pair["target_surface_fraction"],
                      "reference_surface_fraction":pair["reference_surface_fraction"],
                      "shared_view_ref":shared if paired else None}
        if final_rows is not None:
            for key,eid in (("target",target),("reference",reference)):
                payload[pid][key+"_removed_refs"]=sorted(
                    set(frozen["instances"][eid]["views"])-set(final_rows[eid]["views"]))
    return images,payload,coverage


def review_pairs(worker,path,frozen,pairs,cfg,proposals,local,cache,stats):
    from .landmark_mapping import cached_call, decode_json
    # Only candidates that would otherwise pass are reconsidered. A failed
    # single-instance review is never turned into a positive by this pass.
    pairs={pid:p for pid,p in pairs.items() if local.get(p["target"],{}).get("status")=="confirmed"}
    started=perf_counter()
    verdicts,errors,coverage={}, {}, {}
    ids=list(pairs)
    def attempt(remaining, retry=False):
        try:
            images,context,seen=pair_request(frozen,path,remaining,cfg,proposals)
            coverage.update(seen)
            req={"images":images,"prompt":PROMPT+"\n"+json.dumps(context,separators=(",",":"))+
                 ("\nReturn the requested pair ID as compact JSON only." if retry else ""),
                 "enable_thinking":False,
                 "max_new_tokens":min(cfg["landmark_audit_max_new_tokens"],64+128*len(remaining))}
            valid,bad=validate_pair_verdicts(decode_json(cached_call(worker,req,cache,stats)["text"]),remaining)
            verdicts.update(valid);errors.update(bad)
            for pid in valid:errors.pop(pid,None)
        except (OSError,ValueError,TypeError,KeyError) as e:
            for pid in remaining:errors[pid]=str(e)

    for i in range(0,len(ids),cfg["batch_size"]):
        batch=ids[i:i+cfg["batch_size"]]
        attempt({pid:pairs[pid] for pid in batch})
        # Preserve valid rows. A malformed multi-pair response no longer forces
        # all pairs to repeat together; retry only missing/invalid rows once.
        for pid in batch:
            if pid not in verdicts:
                attempt({pid:pairs[pid]},retry=True)
    if pairs:
        print(f"Qwen cross-category review: {len(verdicts)}/{len(pairs)} pairs; {len(errors)} invalid",flush=True)
    return {"protocol":PROTOCOL,"pairs":pairs,"verdicts":verdicts,"coverage":coverage,"errors":errors,
            "seconds":perf_counter()-started}


def apply_pair_verdicts(local,review):
    """Only positive carrier/component evidence suppresses a duplicate part.

    The carrier must itself remain locally confirmed. Resolve bigger targets
    first, so no part is suppressed in favor of a rejected carrier.
    All failures/ambiguity remain pending, never merge observations.
    """
    effective={k:dict(v) for k,v in local.items()}
    by_target=defaultdict(list)
    for pid,p in review["pairs"].items():by_target[p["target"]].append(pid)
    suppressed={}
    for target,pids in sorted(by_target.items(),key=lambda x:(review["pairs"][x[1][0]]["target_voxels"],x[0]),reverse=True):
        if effective[target]["status"]!="confirmed":continue
        component_parents=set();duplicate_parents=set();possible=[]
        for pid in pids:
            pair=review["pairs"][pid];ref=pair["reference"]
            v=review["verdicts"].get(pid);c=review["coverage"].get(pid,{})
            if not v:
                possible.append("weak_evidence");continue
            if v["relation"]=="component" and v["target_category_correct"] is False and v["reference_category_correct"] is True and (
                c.get("complete_target_evidence") and c.get("paired_high_resolution") and
                effective.get(ref,{}).get("status")=="confirmed"):
                component_parents.add(ref)
            elif (v["relation"]=="same_object" and pair.get("same_category") and
                  pair.get("shared_voxels")==pair["target_voxels"] and
                  v["target_category_correct"] is True and v["reference_category_correct"] is True and
                  c.get("complete_target_evidence") and c.get("paired_high_resolution") and
                  effective.get(ref,{}).get("status")=="confirmed"):
                duplicate_parents.add(ref)
            elif v["relation"]=="distinct" and v["target_category_correct"] is True:
                continue
            else:
                possible.append("duplicate" if v["relation"] in ("same_object","component")
                                else "wrong_label" if v["target_category_correct"] is False else "weak_evidence")
        if len(component_parents)==1 and not duplicate_parents and not possible:
            ref=next(iter(component_parents))
            effective[target].update(status="rejected",category=None,object_type="component",
                                     component_of=ref,issues=[],suspect_refs=[])
            suppressed[target]=ref
        elif len(duplicate_parents)==1 and not component_parents and not possible:
            ref=next(iter(duplicate_parents))
            effective[target].update(status="rejected",category=None,object_type="independent_object",
                                     duplicate_of=ref,issues=[],suspect_refs=[])
            suppressed[target]=ref
        elif component_parents or duplicate_parents or possible:
            effective[target].update(status="uncertain",category=None,object_type="unclear",
                                     issues=sorted(set(possible or ["duplicate"])))
    return effective,suppressed


FINAL_IDENTITY_PROTOCOL = "post_gpt_measured_identity_review_v1"
FINAL_IDENTITY_PROMPT = PROMPT + """
This is the final identity gate after independent category review and any
mask repairs. Compare the two physical identities, not just their names.
A smaller outline of an already mapped screen or furniture item is the SAME
object, even when observed from different cameras and when its original label
differed. Same-object fragments must not be published as additional landmarks.
Conversely nearby or back-to-back screens and adjacent chairs may be distinct;
overlap or center proximity alone never proves identity. Disregard any
target_removed_refs or reference_removed_refs when deciding identity.
If the evidence cannot establish whether they are distinct, use uncertain.
The program alone will suppress duplicate IDs; do not change measured geometry.
"""


def final_identity_candidates(frozen, result, repairs, external_ids):
    """Recompute candidate overlaps on surviving measured observations and labels."""
    from .observation_repair import repaired_rows
    rows=repaired_rows(frozen,{"observation_repairs":repairs})
    if not external_ids:
        return rows,{},{}
    active=[eid for eid,v in result.items() if v["status"]=="confirmed"
            and not v.get("requires_external_review") and v.get("category")]
    proposals={eid:{"proposed_category":result[eid]["category"]} for eid in active}
    pairs=find_conflicts({**frozen,"instances":rows},proposals,active,post_label=True)
    # Only pairs touched by newly GPT-confirmed objects need this second pass.
    # Unrelated locally resolved pairs retain their existing decisions.
    pairs={pid:p for pid,p in pairs.items() if
           p["target"] in external_ids or p["reference"] in external_ids}
    return rows,proposals,pairs


def review_final_identity(teacher, frozen, path, pairs, cfg, proposals, rows):
    """Require explicit, per-pair GPT decisions, with bounded retry and audit."""
    from ..pipeline.teacher import TeacherError
    review={"protocol":FINAL_IDENTITY_PROTOCOL,"pairs":pairs,"verdicts":{},"coverage":{},"errors":{}}
    verdicts,errors,coverage=(review[k] for k in ("verdicts","errors","coverage"))
    for start in range(0,len(pairs),cfg["batch_size"]):
        batch=list(pairs)[start:start+cfg["batch_size"]]
        for attempt in range(2):
            remaining={pid:pairs[pid] for pid in batch if pid not in verdicts}
            if not remaining:
                break
            try:
                images,context,seen=pair_request(frozen,path,remaining,cfg,proposals,final_rows=rows)
                coverage.update(seen)
                payload={"phase":"landmark_final_identity_review","pairs":context,"attempt":attempt}
                value=teacher.json_request(FINAL_IDENTITY_PROMPT,payload,images)
                valid,bad=validate_pair_verdicts(value,remaining)
                verdicts.update(valid);errors.update(bad)
                for pid in valid:
                    errors.pop(pid,None)
                if bad:
                    teacher.reject_review(FINAL_IDENTITY_PROMPT,payload,images)
                else:
                    teacher.accept_review(FINAL_IDENTITY_PROMPT,payload,images,value)
            except (TeacherError,OSError,ValueError,TypeError,KeyError) as error:
                for pid in remaining:
                    errors[pid]=str(error)
    return review


def apply_final_identity(result, review, external_ids):
    """Prevent unresolved conflicts from activating new IDs.

    Suppress a smaller duplicate only with explicit same-object visual proof,
    matching final categories and high target surface containment. Missing or
    ambiguous evidence holds the newly certified candidate, preserving the
    already trusted reference. Never merge or fabricate measured observations.
    """
    effective={eid:dict(v) for eid,v in result.items()}
    suppressed,held={},{}
    def active(eid):
        v=effective[eid]
        return v["status"]=="confirmed" and not v.get("requires_external_review")
    def hold(eid,pid):
        effective[eid].update(status="uncertain",category=None,object_type="unclear",
                              issues=sorted(set(effective[eid].get("issues",[]))|{"duplicate"}),
                              requires_external_review=True,local_validation_passed=False)
        held.setdefault(eid,[]).append(pid)
    duplicates=[]
    # Block ambiguous new IDs first, so suppression never selects a held carrier.
    for pid,p in review["pairs"].items():
        target,reference=p["target"],p["reference"]
        if not active(target) or not active(reference):
            continue
        v=review["verdicts"].get(pid,{})
        c=review["coverage"].get(pid,{})
        both_correct=v.get("target_category_correct") is True and v.get("reference_category_correct") is True
        complete=bool(c.get("complete_target_evidence") and c.get("reference_outline"))
        if v.get("relation")=="distinct" and both_correct and complete:
            continue
        if (v.get("relation")=="same_object" and both_correct and p["same_category"]
                and p["target_surface_fraction"]>=.95 and complete):
            duplicates.append((pid,p))
            continue
        # At least one endpoint was newly approved by GPT (candidate generation
        # enforces this); never invalidate an existing Qwen-only carrier solely
        # because a new candidate is uncertain.
        eid=target if target in external_ids else reference
        if eid in external_ids:
            hold(eid,pid)
    # Larger carriers first; a carrier already held or suppressed cannot be
    # used to discard a second candidate. Keep the original raw evidence.
    for pid,p in sorted(duplicates,key=lambda x:x[1]["target_voxels"],reverse=True):
        target,reference=p["target"],p["reference"]
        if not active(target) or not active(reference):
            continue
        effective[target].update(status="rejected",category=None,object_type="partial_object",
                                 duplicate_of=reference,issues=[],suspect_refs=[],
                                 requires_external_review=False,local_validation_passed=False,
                                 review_stage="gpt")
        suppressed[target]=reference
    return effective,suppressed,held

"""Review RGB-D surface conflicts and consolidate near-identical measured evidence.

An overlap is only a candidate for visual comparison; separate touching objects
can share measured surfaces. Preserve the frozen rows and the first verdicts.
"""
from collections import Counter, defaultdict
from time import perf_counter
import json

from ..io import file_digest
from ..pipeline.surface_voxels import GRAPH_FIELD, decode_surface, strong_surface_match
from ..mapping.object_vocabulary import object_category_relation
from ..mapping.landmark_tiers import is_core_review_category
from .identity_containment import (IDENTITY_CONTAINMENT, MIN_SHARED_CELLS,
    OBSERVATION_INHERITANCE_CONTAINMENT, contained)
from .local_category_agreement import (REVIEW_CLASSES, REVIEW_VOCABULARY_PROMPT,
    review_category, gpt_category, category_check, same_carrier_names)

PROTOCOL = "surface_identity_and_blind_carrier_review_v5_one_name_per_object"
PROMPT = """Compare two measured indoor candidates in each pair, separately from other pairs.
No detector categories are provided. Independently identify each actual physical item.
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
unclear, use uncertain. First decide physical identity. If same_object, choose exactly ONE final physical name from the allowed vocabulary, and copy that identical name into target_category and reference_category. The initial labels are not authoritative. For distinct objects choose each name separately; do not force agreement. Use null when evidence is insufficient.
For an integral target part with no independent physical identity, target_category must be null.
Do not merge or alter geometry.
Output one compact JSON object keyed directly by the actual input pair IDs.
Example: {"ID":{"relation":"distinct","target_category":"chair",
"reference_category":"chair","evidence":"separate visible objects"}}
Replace ID with the real input key. Use one relation: component, same_object,
distinct, uncertain. Use only allowed categories or null. Include each ID
once. Keep evidence to one short visible feature. No wrapper, Markdown or prose.
Start with { and end with }. Do NOT explain before or after the JSON.
For component, reference must be the identifiable physical carrier, and all
shown target outlines must be its integral part, not a separate object.
""" + "\n" + REVIEW_VOCABULARY_PROMPT

def find_conflicts(frozen, proposals, pending, *, post_label=False):
    """Separate initial visual conflict retrieval from measured identity retrieval.

    Initial pair review keeps its historical co-view/bilateral evidence gates.
    The pre-review and post-label geometry callers set post_label=True to
    retrieve every 80% directed containment pair, regardless of carrier coverage.
    This is candidate retrieval only; no automatic identity decision here.
    Orient smaller -> larger (stable tie-break).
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
            # 80% one-way containment is for geometry candidate retrieval,
            # not a reason to schedule another visual pair request. The
            # deterministic nested-core path handles compatible fragments
            # after independent labels; genuine co-view conflicts keep the
            # visual review and its distinct veto.
            if post_label and contained(n,len(ps)):
                pass
            elif same_category:
                if not (n/len(ps)>=.65 and n/len(cells[other])>=.65
                        or n==len(ps) and common
                        or post_label and strong_surface_match(ps,cells[other])):
                    continue
            elif not (strong_surface_match(ps,cells[other]) or n==len(ps) and common):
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


def pair_response_schema(pairs):
    fields = {"relation":{"enum":["component","same_object","distinct","uncertain"]},
              "target_category":{"enum":[*REVIEW_CLASSES,None]},
              "reference_category":{"enum":[*REVIEW_CLASSES,None]},
              "evidence":{"type":"string","minLength":1,"maxLength":240}}
    return {"type":"object","properties":{pid:{"type":"object","properties":fields,
                     "required":list(fields),"additionalProperties":False} for pid in pairs},
            "required":list(pairs),"additionalProperties":False}


def validate_pair_verdicts(value, expected, proposals, local=None, *, open_gpt=False):
    keys={"relation","target_category","reference_category","evidence"}
    from .landmark_mapping import normalize_id_map
    value = {"pairs": normalize_id_map(value, "pairs", expected)}
    valid,errors={},{}
    for key, pair in expected.items():
        v=value["pairs"].get(key)
        try:
            if (not isinstance(v,dict) or set(v)!=keys or
                    v["relation"] not in ("component","same_object","distinct","uncertain") or
                    not isinstance(v["evidence"],str) or not v["evidence"].strip() or len(v["evidence"])>240):
                raise ValueError("invalid pair")
            parse_category=gpt_category if open_gpt else review_category
            categories={side:parse_category(v[side+"_category"]) for side in ("target","reference")}
            def agrees(side):
                eid=pair[side]
                observed=categories[side]
                result=category_check(proposals[eid]["proposed_category"],observed)
                prior=(local or {}).get(eid,{}).get("qwen_category")
                if prior and category_check(prior,observed) is False:
                    return False
                return result
            target_ok=agrees("target")
            if v["relation"]=="component" and categories["target"] is None:
                target_ok=False
            valid[key]={**v,"target_category":categories["target"],
                        "reference_category":categories["reference"],
                        "target_category_correct":target_ok,
                        "reference_category_correct":agrees("reference")}
        except (ValueError,TypeError,KeyError):
            errors[key]="invalid or missing independent pair verdict"
    if set(value["pairs"])-set(expected):
        errors["_unexpected_pairs"]="unexpected pair IDs ignored"
    return valid,errors


def pair_request(frozen,path,pairs,cfg,proposals):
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
        compact=compact_validation_context({target:info,reference:reference_info})
        payload[pid]={"target_id":target,"reference_id":reference,
                      "target":compact[target],"reference":compact[reference],
                      "target_surface_fraction":pair["target_surface_fraction"],
                      "reference_surface_fraction":pair["reference_surface_fraction"],
                      "shared_view_ref":shared if paired else None}
    return images,payload,coverage


def review_pairs(worker,path,frozen,pairs,cfg,proposals,local,cache,stats):
    from .landmark_mapping import cached_call, decode_json
    # Identity review can correct a wrong single-instance name. Do not
    # require the old SAM or Qwen category to have been accepted first.
    if cfg.get("risk_based_gpt_review",False):
        pairs={pid:p for pid,p in pairs.items() if all(
            e in local for e in (p["target"],p["reference"]))}
    else:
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
                 "max_new_tokens":min(cfg["landmark_audit_max_new_tokens"],64+160*len(remaining)),
                 "json_schema":pair_response_schema(remaining)}
            valid,bad=validate_pair_verdicts(decode_json(cached_call(worker,req,cache,stats)["text"]),remaining,proposals,local)
            verdicts.update(valid);errors.update(bad)
            for pid in valid:errors.pop(pid,None)
        except (OSError,ValueError,TypeError,KeyError) as e:
            for pid in remaining:errors[pid]=str(e)

    batch_size=cfg.get("landmark_local_batch_size") or cfg["batch_size"]
    for i in range(0,len(ids),batch_size):
        batch=ids[i:i+batch_size]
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


PAIR_CORRECTION_PROTOCOL="independent_pair_supported_category_v1"

def reconcile_pair_categories(local,review):
    """Use two independent local names plus a measured visual identity pair.

    Do not use the original SAM label as a veto when both local visual
    classifications and the explicit same-object verdict agree. Do not
    erase any mask/instance failure or competing identity observation.
    The existing geometry merge still decides whether to consolidate.
    """
    from copy import deepcopy
    effective=deepcopy(review)
    incident=defaultdict(list)
    for pid,p in review["pairs"].items():
        for eid in (p["target"],p["reference"]):incident[eid].append(pid)
    corrected={}
    for pid,p in review["pairs"].items():
        a,b=p["target"],p["reference"]
        va,vb=local.get(a,{}),local.get(b,{})
        v=review["verdicts"].get(pid,{})
        c=review["coverage"].get(pid,{})
        label=v.get("target_category")
        if not (v.get("relation")=="same_object" and label
                and v.get("reference_category")==label
                and c.get("complete_target_evidence")):
            continue
        if not all(x.get("validation_protocol")=="independent_category_visual_validation_v3"
                   and x.get("checks",{}).get("mask_correct") is True
                   and x.get("checks",{}).get("instance_consistent") is True
                   and not x.get("suspect_refs") and not set(x.get("issues",[]))-{"wrong_label","weak_evidence"}
                   for x in (va,vb)):continue
        # Any other recorded identity dispute is a veto. Other same-object
        # pairs must explicitly agree on the carrier label; distinct
        # relationships to third objects remain valid.
        if any((w:=review["verdicts"].get(other,{})).get("relation") not in {"same_object","distinct"}
               or (w.get("relation")=="same_object" and
                   (w.get("target_category")!=label or w.get("reference_category")!=label))
               for eid in (a,b) for other in incident[eid] if other!=pid):continue
        if not c.get("paired_high_resolution"):
            # Without a co-view, accept the correction only when both
            # independent single-candidate reviews cite actual images.
            if not all(x.get("evidence_refs") for x in (va,vb)):continue
        for eid in (a,b):
            x=local[eid]
            if x.get("status")!="confirmed" or x.get("category")!=label:
                x.update(status="confirmed",category=label,qwen_category=label,category_agreement="pair_supported",
                         checks={**x["checks"],"category_correct":True},issues=[],
                         object_type="independent_object",alternative_categories=[],
                         pair_category_correction=PAIR_CORRECTION_PROTOCOL)
                corrected[eid]={"pair_id":pid,"category":label}
        # Keep raw verdicts intact in the original audit. Effective flags
        # reflect the independent confirmation, not the initial SAM hint.
        effective["pairs"][pid]["same_category"]=True
        effective["verdicts"][pid].update(target_category_correct=True,reference_category_correct=True)
    return effective,corrected

def confirmed_visual_pair_merges(rows, local, review, reasons, protected=()):
    """A complete, consistent visual same-object verdict decides identity.

    The candidate overlap is used to retrieve pairs, not to overrule Qwen.
    Retain one active carrier and all original evidence in the archive.
    Only contained donor masks may change the carrier's measured geometry;
    other views remain supplemental visual evidence. Never chain uncertain
    links or suppress into an unresolved/reflected carrier.
    """
    from .observation_repair import observation_key
    from copy import deepcopy
    out=deepcopy(local)
    merges={}
    protected=set(protected)
    distinct=distinct_endpoints(review)
    incident=defaultdict(list)
    for pid,p in review["pairs"].items():
        for e in (p["target"],p["reference"]):incident[e].append(pid)
    def safe(e):
        return (not rows[e].get("experimental_geometry_pending") and
                not any(o["values"].get("possible_reflection") or
                        o["values"].get("possible_reflection_hint")
                        for o in rows[e]["attributes"]))
    def active(e):
        return out.get(e,{}).get("status")=="confirmed" and not reasons.get(e) and safe(e)
    members=defaultdict(set)
    for pid,p in sorted(review["pairs"].items(),key=lambda item:
                       (-item[1]["reference_voxels"],item[0])):
        a,b=p["target"],p["reference"]
        v=review["verdicts"].get(pid,{})
        c=review["coverage"].get(pid,{})
        label=v.get("target_category")
        if (v.get("relation")!="same_object" or not label or label!=v.get("reference_category")
                or not c.get("complete_target_evidence") or
                v.get("target_category_correct") is not True or v.get("reference_category_correct") is not True
                or not active(a) or not active(b) or a in protected or a in merges or b in merges
                or a in members or out[a].get("category")!=label or out[b].get("category")!=label):
            continue
        if any(frozenset((a,x)) in distinct for x in {b}|members[b]):
            continue
        # Other contradictory identity evidence blocks removal. An explicit
        # distinct relation to a third independent object is not a veto.
        if any((w:=review["verdicts"].get(q,{})).get("relation") not in {"same_object","distinct"}
               or (w.get("relation")=="same_object" and
                   (w.get("target_category")!=label or w.get("reference_category")!=label))
               for e in (a,b) for q in incident[e] if q!=pid):
            continue
        base=set().union(*(decode_surface(o["values"].get(GRAPH_FIELD) or "") for o in rows[b]["attributes"]))
        keys=[]
        for o in rows[a]["attributes"]:
            cells=decode_surface(o["values"].get(GRAPH_FIELD) or "")
            if cells and len(cells & base)>=OBSERVATION_INHERITANCE_CONTAINMENT*len(cells):
                keys.append(observation_key(o))
        merges[a]={"reference":b,"reference_category":label,"pair_id":pid,
                   "visual_identity_review":True,"observation_keys":keys,
                   "shared_voxels":p["shared_voxels"],
                   "target_surface_fraction":p["target_surface_fraction"],
                   "reference_surface_fraction":p["reference_surface_fraction"]}
        members[b].add(a)
        out[a].update(status="rejected",category=None,duplicate_of=b,
                      object_type="partial_object",issues=[],suspect_refs=[],
                      requires_external_review=False,local_validation_passed=False,
                      review_stage="geometry")
    return out,merges

def pair_identity_category_conflict(verdict):
    """One physical object cannot have incompatible independent identities."""
    return (verdict.get("relation") == "same_object"
            and "target_category" in verdict and "reference_category" in verdict
            and category_check(verdict["target_category"], verdict["reference_category"]) is not True)


def apply_pair_verdicts(local,review):
    """Only unequivocally correct same-category duplicates can be suppressed.

    A component verdict contradicts a previously proposed independent object:
    keep it pending for GPT, even with complete paired evidence.
    """
    effective={k:dict(v) for k,v in local.items()}
    by_target=defaultdict(list)
    for pid,p in review["pairs"].items():by_target[p["target"]].append(pid)
    suppressed={}
    for target,pids in sorted(by_target.items(),key=lambda x:(review["pairs"][x[1][0]]["target_voxels"],x[0]),reverse=True):
        if effective[target]["status"]!="confirmed":continue
        duplicate_parents=set();possible=[]
        for pid in pids:
            pair=review["pairs"][pid];ref=pair["reference"]
            v=review["verdicts"].get(pid);c=review["coverage"].get(pid,{})
            if not v:
                possible.append("weak_evidence");continue
            if (v["relation"]=="same_object" and pair.get("same_category") and
                  not pair_identity_category_conflict(v) and
                  pair.get("shared_voxels")==pair["target_voxels"] and
                  v["target_category_correct"] is True and v["reference_category_correct"] is True and
                  c.get("complete_target_evidence") and c.get("paired_high_resolution") and
                  effective.get(ref,{}).get("status")=="confirmed"):
                duplicate_parents.add(ref)
            elif v["relation"]=="distinct" and v["target_category_correct"] is True and v["reference_category_correct"] is True:
                continue
            else:
                possible.append("duplicate" if v["relation"] in ("same_object","component")
                                else "wrong_label" if v["target_category_correct"] is False else "weak_evidence")
        if len(duplicate_parents)==1 and not possible:
            ref=next(iter(duplicate_parents))
            effective[target].update(status="rejected",category=None,object_type="independent_object",
                                     duplicate_of=ref,issues=[],suspect_refs=[])
            suppressed[target]=ref
        elif duplicate_parents or possible:
            effective[target].update(status="uncertain",category=None,object_type="unclear",
                                     issues=sorted(set(possible or ["duplicate"])))
    return effective,suppressed


def unresolved_category_conflicts(review, pending, suppressed):
    """Identify every unresolved visual pair check before geometric suppression.

    A clear component diagnosis needs review of its target, not a redundant
    review of a positively verified carrier. Conflicting independent labels
    or a cross-label same-object verdict require both endpoints. A missing
    verdict or uncertain relation needs at least the target reviewed.
    """
    pending = set(pending)
    by_id = defaultdict(list)
    for pid, pair in review["pairs"].items():
        target, ref = pair["target"], pair["reference"]
        v = review["verdicts"].get(pid, {})
        relation = v.get("relation")
        target_ok = v.get("target_category_correct")
        ref_ok = v.get("reference_category_correct")
        affected = set()
        if relation not in ("same_object", "distinct") or target_ok is not True or ref_ok is not True:
            affected.add(target)
        if v and ref_ok is not True:
            affected.add(ref)
        if (relation != "component" and (target_ok is False or ref_ok is False)) or (
                relation == "same_object" and not pair.get("same_category")) or pair_identity_category_conflict(v):
            affected.update((target, ref))
        for eid in affected & pending:
            if eid not in suppressed:
                by_id[eid].append(pid)
    return dict(by_id)


GEOMETRY_IDENTITY_PROTOCOL = "measured_identity_merge_v8_one_way_80"

def surface_contained(pair, *, same_category=None, strict=False):
    """Measured one-way containment. Semantic eligibility is checked by callers.

    Retain the keyword for call compatibility; it does not change the
    geometric threshold. Strict is exclusively for observation inheritance.
    """
    return contained(pair["shared_voxels"], pair["target_voxels"],
                     fraction=OBSERVATION_INHERITANCE_CONTAINMENT if strict else IDENTITY_CONTAINMENT)


def distinct_endpoints(review, *, verified=False):
    endpoints = set()
    for pid,p in review["pairs"].items():
        v = review["verdicts"].get(pid,{})
        c = review["coverage"].get(pid,{})
        if v.get("relation") != "distinct":
            continue
        # Any explicit distinct verdict vetoes both automatic merging and
        # withholding an independently confirmed ID. Full coverage is useful
        # only for auditing the strength of the identity evidence.
        if verified and not (c.get("complete_target_evidence") and c.get("paired_high_resolution")
                             and v.get("target_category_correct") is True
                             and v.get("reference_category_correct") is True):
            continue
        endpoints.add(frozenset((p["target"],p["reference"])))
    return endpoints


def geometry_identity_merges(rows, result, pairs, trusted, distinct, *,
                             primary=None, protected=()):
    """Resolve unambiguous, strongly contained duplicates without another VLM call.

    Pre-GPT: the carrier must have passed local review and all routing gates.
    Both endpoints must have passed review. A failed or uncertain local
    category/mask/identity must first be arbitrated by GPT. Post-GPT: both
    final categories must agree. Never merge distinct, reflected or pending
    identities. Any surviving eligible carrier is sufficient.
    """
    from .observation_repair import observation_key
    effective = {eid:dict(v) for eid,v in result.items()}
    merges = {}
    candidates = defaultdict(list)
    def safe(eid):
        return (not rows[eid].get("experimental_geometry_pending") and
                not any(o["values"].get("possible_reflection") or
                        o["values"].get("possible_reflection_hint")
                        for o in rows[eid]["attributes"]))
    def active(eid):
        v = effective.get(eid,{})
        return v.get("status") == "confirmed" and not v.get("requires_external_review")
    for pid,p in pairs.items():
        target,ref = p["target"],p["reference"]
        if (not safe(target) or not safe(ref) or not surface_contained(p) or
                frozenset((target,ref)) in distinct):
            continue
        if target in protected or ref not in trusted or not active(ref):
            continue
        v = effective.get(target,{})
        if v.get("status") == "rejected":
            continue
        original = primary.get(target,{}) if primary is not None else v
        checks = original.get("checks",{})
        same = (original.get("category") and
                object_category_relation(original["category"],effective[ref]["category"]) == "exact")
        if not (same and original.get("status") == "confirmed" and active(target)):
            continue
        if primary is not None and any(checks.get(key) is not True for key in
                ("category_correct", "mask_correct", "instance_consistent")):
            continue
        if original.get("issues") or original.get("suspect_refs"):
            continue
        if not surface_contained(p, same_category=True):
            continue
        candidates[target].append((pid,p))
    # Resolve larger fragments first; don't suppress into an inactive carrier.
    # Keep a carrier of a previous merge stable, even if it overlaps another.
    for target,options in sorted(candidates.items(),key=lambda item:
                                   (item[1][0][1]["target_voxels"],item[0]),reverse=True):
        if not active(target) or target in {m["reference"] for m in merges.values()}:
            continue
        selected = min((link for link in options if active(link[1]["reference"])),
                       key=lambda link: (-link[1]["shared_voxels"], -link[1]["reference_voxels"],
                                         link[1]["reference"], link[0]), default=None)
        if selected is None:
            continue
        pid,p = selected
        ref = p["reference"]
        original = primary.get(target,{}) if primary is not None else effective[target]
        checks = original.get("checks",{})
        # Only independently supported retained masks can contribute evidence.
        # A failed extent is redundant identity evidence, not usable geometry.
        keys = []
        if ((primary is None or (checks.get("mask_correct") is True and
                                 checks.get("instance_consistent") is True))
                and not original.get("suspect_refs")):
            reference_cells = set().union(*(decode_surface(o["values"].get(GRAPH_FIELD) or "")
                                          for o in rows[ref]["attributes"]))
            for o in rows[target]["attributes"]:
                cells = decode_surface(o["values"].get(GRAPH_FIELD) or "")
                if cells and len(cells & reference_cells) >= OBSERVATION_INHERITANCE_CONTAINMENT*len(cells):
                    keys.append(observation_key(o))
        merges[target] = {"reference":ref,"reference_category":effective[ref]["category"],
                          "pair_id":pid,"shared_voxels":p["shared_voxels"],
                          "target_surface_fraction":p["target_surface_fraction"],
                          "reference_surface_fraction":p["reference_surface_fraction"],
                          "observation_keys":keys}
        effective[target].update(status="rejected",category=None,object_type="partial_object",
                                 duplicate_of=ref,issues=[],suspect_refs=[],
                                 requires_external_review=False,local_validation_passed=False,
                                 review_stage="geometry")
    return effective,merges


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
    pairs={pid:p for pid,p in pairs.items() if
           p["target"] in external_ids or p["reference"] in external_ids}
    return rows,proposals,pairs


def hold_unresolved_identity(result, pairs, external_ids, distinct, protected=()):
    """Keep confirmed core objects when only duplicate identity is undecided."""
    held = {}
    for pid,p in pairs.items():
        target,ref = p["target"],p["reference"]
        if (not p["same_category"] or frozenset((target,ref)) in distinct or
                any(result[eid]["status"] != "confirmed" for eid in (target,ref))):
            continue
        if all(is_core_review_category(result[eid].get("category")) and
               not result[eid].get("requires_external_review") and
               not result[eid].get("issues") and not result[eid].get("suspect_refs")
               for eid in (target,ref)):
            continue
        eid = next((e for e in (target,ref) if e in external_ids and e not in protected),None)
        if eid is None:
            continue
        result[eid].update(status="uncertain",category=None,object_type="unclear",
                           issues=sorted(set(result[eid].get("issues",[]))|{"duplicate"}),
                           requires_external_review=True,local_validation_passed=False)
        held.setdefault(eid,[]).append(pid)
    return held


def _measured_cells(row):
    return set().union(*(decode_surface(o["values"].get(GRAPH_FIELD) or "")
                        for o in row["attributes"] if not o["values"].get("possible_reflection")
                        and not o["values"].get("possible_reflection_hint")))


def covered_recovery(eid, recovered, trusted, hypotheses, distinct):
    """Skip another GPT call if an existing trustworthy object covers the proposal.

    This is abstention, NOT automatic semantic relabeling or a claim of identity.
    Mere proximity, category agreement or partial overlap is insufficient.
    """
    cells = _measured_cells(recovered)
    if len(cells)<12:
        return []
    covered=[]
    for other,(row,category) in trusted.items():
        if (other==eid or frozenset((eid,other)) in distinct or
                not any(object_category_relation(h,category)=="exact" for h in hypotheses)):
            continue
        old=_measured_cells(row)
        shared=len(cells&old)
        # The recovery proposal, not the existing object, must be covered.
        if contained(shared,len(cells)):
            covered.append(other)
    return sorted(covered)


def protect_existing_from_recovery(rows, result, pairs, recovered, distinct):
    """Incremental identity resolution: only a newly recovered ID may change.

    Existing objects run through the ordinary pre-recovery policy separately.
    No recovered observations are imported into an established carrier. A
    previous distinct verdict is not discarded or interpreted as approval
    of a different, trimmed geometry: hold the new conflicting ID instead.
    """
    merges, held = {}, {}
    def active(eid):
        v=result.get(eid,{})
        return v.get("status")=="confirmed" and not v.get("requires_external_review")
    def hold(eid, pids):
        result[eid].update(status="uncertain",category=None,object_type="unclear",
                           issues=sorted(set(result[eid]["issues"])|{"duplicate"}),
                           requires_external_review=True,local_validation_passed=False)
        held[eid]=pids
    def preserve_confirmed(a,b):
        return (frozenset((a,b)) in distinct or
                (all(is_core_review_category(result[e].get("category")) and
                     not result[e].get("issues") and not result[e].get("suspect_refs") for e in (a,b)) and
                 same_carrier_names(result[a].get("category"),result[b].get("category"))))
    options=defaultdict(list)
    for pid,p in pairs.items():
        a,b=p["target"],p["reference"]
        if (a in recovered)==(b in recovered):
            continue
        new,old=(a,b) if a in recovered else (b,a)
        if active(new) and active(old):
            options[new].append((pid,p,old))
    for new,links in sorted(options.items()):
        if not active(new):
            continue
        selected=min(((pid,p,old) for pid,p,old in links
                      if active(old) and p["same_category"] and contained(
                          p["shared_voxels"],p["target_voxels"] if new==p["target"] else p["reference_voxels"])
                      and frozenset((new,old)) not in distinct
                      and all(not o["values"].get("possible_reflection") and
                              not o["values"].get("possible_reflection_hint")
                              for eid in (new,old) for o in rows[eid]["attributes"])),
                     key=lambda link:(-link[1]["shared_voxels"],link[2],link[0]),default=None)
        if selected is not None:
            pid,p,old=selected
            # The original pair points from smaller to larger; preserve the old
            # regardless of size. Replay must not alter the existing carrier.
            target_fraction,ref_fraction=(p["target_surface_fraction"],p["reference_surface_fraction"])
            if new!=p["target"]:
                target_fraction,ref_fraction=ref_fraction,target_fraction
            merges[new]={"reference":old,"reference_category":result[old]["category"],
                         "pair_id":pid,"shared_voxels":p["shared_voxels"],
                         "target_surface_fraction":target_fraction,"reference_surface_fraction":ref_fraction,
                         "observation_keys":[],"preserve_reference":True}
            result[new].update(status="rejected",category=None,object_type="partial_object",
                               duplicate_of=old,issues=[],suspect_refs=[],requires_external_review=False,
                               local_validation_passed=False,review_stage="geometry")
        else:
            unresolved=[pid for pid,_,old in links if not preserve_confirmed(new,old)]
            if unresolved:
                hold(new,unresolved)
    # Conflicts between two newly recovered IDs still cannot change old IDs.
    new_pairs={pid:p for pid,p in pairs.items()
               if p["target"] in recovered and p["reference"] in recovered}
    updated,new_merges=geometry_identity_merges(rows,result,new_pairs,recovered,distinct)
    result.update(updated)
    for eid,plan in new_merges.items():
        plan.update(observation_keys=[],preserve_reference=True)
    merges.update(new_merges)
    # Any still-overlapping new pair with an undecided identity is held.
    for pid,p in new_pairs.items():
        a,b=p["target"],p["reference"]
        if active(a) and active(b) and not preserve_confirmed(a,b):
            hold(a,[pid])
    return merges,held


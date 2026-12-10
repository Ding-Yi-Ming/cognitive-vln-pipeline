"""A final visual identity review with measured association gates.

Reuses large_instance_review's actual marked original views, partition validator
and GPT interface. AABB proximity may schedule production reviews; in this
experiment it cannot authorize a pair, and transitive chains are disallowed.
"""
from collections import defaultdict
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

from ..io import write_json

from ..pipeline.surface_voxels import GRAPH_FIELD, decode_surface, strong_surface_match, voxel_centers, GRAPH_VOXEL_M
from ..pipeline.teacher import DEFAULT_GPT_MODEL
from ..v2.object_vocabulary import object_category_relation
from .large_instance_review import run_large_instance_review
import numpy as np


def surface(row):
    return set().union(*(decode_surface(o["values"].get(GRAPH_FIELD,""))
               for o in row["attributes"] if not o["values"].get("possible_reflection")
               and not o["values"].get("possible_reflection_hint")))


def pair_gate_factory(rows, raw):
    pts={k:surface(r) for k,r in rows.items()}
    observations=[]
    by_hint=defaultdict(list)
    for r in raw.values():
        for o in r["attributes"]:
            v=o["values"]
            if v.get("possible_reflection") or v.get("possible_reflection_hint"):
                continue
            mask=decode_surface(v.get(GRAPH_FIELD,""))
            hint=v.get("discovery_category") or v.get("proposal_hint")
            if mask and hint:
                by_hint[hint].append(len(observations))
                observations.append((o["frame"],mask))
    @lru_cache(maxsize=None)
    def compatible_observations(category):
        return tuple(i for hint,ids in by_hint.items()
                     if object_category_relation(category,hint) for i in ids)
    @lru_cache(maxsize=None)
    def supporting_masks(eid):
        cells=pts[eid]
        if not cells:
            return frozenset()
        # The original two tests are equivalent to a minimum integer count;
        # a mask smaller than that cannot qualify. Retain exact observation
        # IDs (not just view IDs) so two different masks in one view cannot
        # become a false shared whole-mask witness.
        result=set()
        for i in compatible_observations(rows[eid]["category"]):
            _,mask=observations[i]
            if len(mask)<min(12,len(cells)) or len(mask)/len(cells)<.30:
                continue
            n=len(cells&mask)
            if n>=min(12,len(cells)) and n/len(cells)>=.30:
                result.add(i)
        return frozenset(result)
    def gate(a,b):
        pa,pb=pts[a],pts[b]
        if not pa or not pb:
            return None
        if len(set(rows[a]["views"])|set(rows[b]["views"]))<2:
            return None
        if strong_surface_match(pa,pb):
            return {"kind":"bilateral_measured_surface_overlap","shared_voxels":len(pa&pb)}
        # Different local visible pieces may have no literal overlap. A whole
        # observed SAM mask can connect them, but require TWO distinct acquired
        # views and substantial support on both, not a single composite mask.
        witnesses={observations[i][0] for i in supporting_masks(a)&supporting_masks(b)}
        if len(witnesses)>=2:
            return {"kind":"repeated_whole_mask_witness","witness_refs":sorted(witnesses)}
        return None
    return gate


def review_groups(frozen, raw, audit, capture, config, dest, images, scene):
    """Return measured rows, including a pending list, never invent geometry."""
    es={};working={};verdicts=deepcopy(audit["objects"])
    from .observation_repair import repaired_rows, observation_key
    originals=repaired_rows(frozen,audit)
    removed={r["key"] for plan in audit.get("observation_repairs",{}).values() for r in plan["removed"]}
    # Do not let a subsequent group-level review revive rejected mixed
    # candidates or use their original contaminated masks as merge witnesses.
    mixed_ids=set(audit.get("mixed_instance_recovery",{})) | {
        eid for eid,p in audit.get("observation_repairs",{}).items() if "retained_surfaces" in p}
    removed.update(observation_key(obs) for eid in mixed_ids
                   for obs in frozen["instances"][audit.get("mixed_recovery_parents",{}).get(eid,eid)]["attributes"])
    if removed:
        raw={eid:{**row,"attributes":[obs for obs in row["attributes"] if observation_key(obs) not in removed]}
             for eid,row in raw.items()}
        raw={eid:row for eid,row in raw.items() if row["attributes"]}
    for eid,row in originals.items():
        if eid in mixed_ids:
            continue
        final=verdicts.get(eid,{})
        if final.get("status")=="rejected":
            continue
        physical=(audit.get("gpt_verdicts",{}).get(eid) or
                  audit.get("local_verdicts",{}).get(eid) or final)
        if physical.get("status")!="confirmed" or not physical.get("category"):
            continue
        cat=physical["category"]
        status="confirmed" if final.get("status")=="confirmed" and not final.get("requires_external_review") else "uncertain"
        candidate=deepcopy(row)
        candidate["category"]=cat
        candidate["status"]=status
        candidate["vlm_annotation"]={**physical,"candidate_categories":[cat]}
        # Use measured views only; adapt existing map-level review schema
        # without importing the old map, topology, or prior object labels.
        working[eid]=candidate
        detections=deepcopy(row["attributes"])
        for obs in detections:
            obs["values"].update(category=cat,category_source="inherited_instance_vlm")
        es[eid]={**candidate,"name":cat,"source":"sam31_experiment","detections":detections,
                 "views":[{"frame":ref} for ref in row["views"]],"targets":[]}
    data={"source":{"scene":scene},"semantic":{"entities":es,"regions":{}}}
    cfg=deepcopy(config)
    cfg.setdefault("review",{})["model"]=cfg.get("instance_labeling", {}).get("landmark_gpt_model", DEFAULT_GPT_MODEL)
    cfg.setdefault("large_instance_review",{})["max_calls"]=max(6,len(es))
    from .cross_category_review import distinct_endpoints
    distinct=distinct_endpoints(audit.get("cross_category_review",{"pairs":{},"verdicts":{},"coverage":{}}))
    geometric_gate=pair_gate_factory(working,raw)
    def gate(a,b):
        return None if frozenset((a,b)) in distinct else geometric_gate(a,b)
    group_audit=run_large_instance_review(data,capture,cfg,dest,lambda ref:(images[ref],"original_rgbd"),
                 max_calls=max(6,len(es)),ensure_core=True,pair_gate=gate)
    from .instance_labeler import apply_labels
    final=({eid:row for eid,row in apply_labels(frozen,audit).items()
            if eid in mixed_ids and not verdicts[eid].get("requires_external_review")}
           if mixed_ids else {})
    group_audit["mixed_recovery_excluded_ids"]=sorted(mixed_ids)
    for eid,row in es.items():
        # A group-level keep cannot clear a known geometry quarantine. Only
        # a measured, validated merge can recover it; all rejected/pending
        # evidence is still present in frozen/annotation/group audits.
        merged=row.get("gpt_instance_review")=="merged"
        if (row.get("status")!="confirmed" or row.get("requires_instance_review")
                or (row.get("experimental_geometry_pending") and not merged)):
            continue
        row["attributes"]=row["detections"]
        row["views"]=[v["frame"] for v in row["views"]]
        if merged:
            row.pop("experimental_geometry_pending",None)
            cells=surface(row)
            if cells:
                xyz=voxel_centers(cells,GRAPH_VOXEL_M)
                # Keep a true observed surface point nearest the robust extent center.
                center=np.quantile(xyz,[.05,.95],axis=0).mean(axis=0)
                row["position"]=xyz[np.argmin(np.linalg.norm(xyz-center,axis=1))].tolist()
            verdicts[eid]={"status":"confirmed","category":row["category"],"review_stage":"gpt_group",
                           "requires_external_review":False,"evidence_refs":row["evidence_refs"]}
        elif row.get("gpt_instance_review")=="kept":
            verdicts[eid]={"status":"confirmed","category":row["category"],"review_stage":"gpt_group",
                           "requires_external_review":False,"evidence_refs":row["evidence_refs"]}
        if verdicts.get(eid,{}).get("requires_external_review"):
            continue
        final[eid]=row
    # Group review may change the actual exported surface union. Repeat the
    # cheap deterministic containment gate, without another model request.
    from .landmark_geometry import (nested_core_pairs,nested_core_merges,
        landmark_shape_risk,subordinate_metadata,DETAIL_CARRIERS,PROTOCOL)
    remap={member:g["retained_id"] for g in group_audit.get("merged",[])
           for member in g["member_ids"]}
    final_distinct={frozenset(remap.get(e,e) for e in pair) for pair in distinct}
    existing_plans=audit.get("identity_merges",{})
    protected={remap.get(m["reference"],m["reference"]) for m in existing_plans.values()}
    labels={eid:r["category"] for eid,r in final.items()}
    pairs=nested_core_pairs(final,labels)
    shape={eid:risk for eid,c in labels.items() if (risk:=landmark_shape_risk(final[eid],c))}
    trusted=set(final)-{eid for eid in shape if verdicts[eid].get("review_stage") not in {"gpt","gpt_group"}}
    verdicts,merges=nested_core_merges(final,verdicts,pairs,trusted,final_distinct,
        protected=protected,recovered={remap.get(e,e) for e in mixed_ids})
    merged_sources={eid:final.pop(eid) for eid in merges}
    # Preserve verified details on the surviving, still compatible carrier,
    # including a carrier whose ID was consolidated by the group stage.
    for r in final.values():
        r.pop("subordinate_details",None)
    for eid,plan in {**existing_plans,**merges}.items():
        if plan.get("relation")!="attachment":
            continue
        ref=remap.get(plan["reference"],plan["reference"])
        if ref in final and final[ref]["category"] in DETAIL_CARRIERS.get(plan["donor_category"],()):
            source=merged_sources.get(eid) or originals.get(eid)
            if source is not None:
                final[ref].setdefault("subordinate_details",[]).append(subordinate_metadata(eid,source,plan))
    group_audit["final_core_geometry"]={"protocol":PROTOCOL,"pairs":pairs,"merges":merges,
                                      "shape_risks":shape,"gpt_calls":0}
    write_json(Path(dest)/"audit.json",group_audit)
    return final,verdicts,group_audit

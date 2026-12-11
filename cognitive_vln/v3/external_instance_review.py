"""Import external visual verdicts for immutable frozen evidence."""
from collections import Counter
from math import isfinite
from pathlib import Path

from ..io import file_digest, read_json, write_json
from .instance_labeler import load_frozen, validate_response, apply_labels, PROTOCOL
from .observation_repair import repair_plan

REVIEW_PROTOCOL="external_frozen_visual_review_v1"


def reviewable_refs(frozen,eid):
    row=frozen["instances"][eid]
    acquired=set(frozen["metadata"]["refs"])
    refs=set()
    for obs in row.get("attributes",[]):
        ref=obs["frame"]
        poly=obs["values"].get("polygon")
        if (ref in acquired and ref in row["views"] and isinstance(poly,list) and len(poly)>=3
                and all(isinstance(p,(list,tuple)) and len(p)==2 and all(
                    isinstance(x,(int,float)) and isfinite(x) and 0<=x<=1 for x in p)
                    for p in poly)):
            refs.add(ref)
    return sorted(refs)


def validate_external(frozen,raw,input_sha):
    if (raw.get("protocol")!=REVIEW_PROTOCOL or raw.get("input_sha256")!=input_sha
            or raw.get("identity")!=frozen["identity"]):
        raise ValueError("external review belongs to a different frozen input")
    verdicts=raw.get("objects")
    if not isinstance(verdicts,dict) or set(verdicts)!=set(frozen["instances"]):
        raise ValueError("external review must contain exactly one verdict for every frozen ID")
    objects={};repairs={}
    for eid,entry in sorted(verdicts.items()):
        if not isinstance(entry,dict) or not {"status","category","evidence_refs","reason"}<=entry.keys():
            raise ValueError("incomplete external verdict: "+eid)
        if set(entry)-{"status","category","evidence_refs","reason","remove_refs","visual_attributes"}:
            raise ValueError("unexpected external verdict fields: "+eid)
        reason=entry["reason"]
        if not isinstance(reason,str) or not reason.strip():
            raise ValueError("missing visual reason: "+eid)
        refs=reviewable_refs(frozen,eid)
        clean={k:entry[k] for k in ("status","category","evidence_refs")}
        if not refs and clean=={"status":"uncertain","category":None,"evidence_refs":[]}:
            verdict=clean
        else:
            result,errors=validate_response({"objects":{eid:clean}},{eid:refs})
            if errors or eid not in result:
                raise ValueError(f"invalid external verdict {eid}: {errors}")
            verdict=result[eid]
        verdict.update(reason=reason,review_stage="gpt",
                       validation_protocol=REVIEW_PROTOCOL,requires_external_review=False)
        from .navigation_attachment_policy import attach_visual_attributes
        attach_visual_attributes(verdict,entry.get("visual_attributes",{}),verdict["evidence_refs"])
        removals=entry.get("remove_refs",{})
        if not isinstance(removals,dict) or any(not isinstance(k,str) or not isinstance(v,str)
                or not v.strip() for k,v in removals.items()):
            raise ValueError("invalid exact observation removals: "+eid)
        if removals:
            plan=repair_plan(frozen["instances"][eid],frozen["evidence"][eid],
                             {**verdict,"remove_refs":removals},refs)
            if plan is not None:
                repairs[eid]=plan
        objects[eid]=verdict
    return {"protocol":PROTOCOL,"annotation_protocol":REVIEW_PROTOCOL,
            "input_sha256":input_sha,"model":"external ChatGPT visual review",
            "model_meta":{"source":"externally supplied visual verdicts","protocol":REVIEW_PROTOCOL},
            "objects":objects,"observation_repairs":repairs,"calls":0,
            "cache_hits":0,"input_tokens":0,"output_tokens":0,
            "errors":{},"unresolved":sorted(k for k,v in objects.items() if v["status"]=="uncertain"),
            "missing_images":sorted(k for k in objects if not reviewable_refs(frozen,k)),
            "counts":dict(Counter(v["status"] for v in objects.values()))}


def apply_external_review(world,frozen_path,review_path,output,*,identity):
    frozen=load_frozen(frozen_path,identity=identity)
    audit=validate_external(frozen,read_json(review_path),file_digest(frozen_path))
    if not any(v["status"]=="confirmed" for v in audit["objects"].values()):
        raise ValueError("external review contains no confirmed objects")
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    world.entities=apply_labels(frozen,audit)
    write_json(output/"annotation_audit.json",audit)
    return {k:v for k,v in audit.items() if k not in
            {"objects","observation_repairs","errors","unresolved","missing_images"}} | {
                "frozen_instances":str(frozen_path),
                "external_review_sha256":file_digest(review_path),
                "unresolved_count":len(audit["unresolved"]),
                "missing_images_count":len(audit["missing_images"])}

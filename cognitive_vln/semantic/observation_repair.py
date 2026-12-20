"""Auditable mask-level corrections; VLMs select evidence, never invent geometry."""
from collections import Counter
from copy import deepcopy

import numpy as np

from ..io import digest
from ..pipeline.surface_voxels import FIELD, GRAPH_FIELD, GRAPH_VOXEL_M, decode_surface, voxel_centers
from ..pipeline.point_landmarks import point_only, representative_point

REPAIR_PROTOCOL = "retained_measured_surface_without_reclustering_v1"


def observation_key(obs):
    return digest([obs["frame"], obs["values"].get("polygon")])


def surface_risks(row):
    """A large unsupported surface is a review cue, not a rejection rule."""
    obs = row.get("attributes", [])
    cells = [decode_surface(o["values"].get(GRAPH_FIELD) or "") for o in obs]
    counts = Counter(c for ps in cells for c in ps)
    risks = {}
    for i, ps in enumerate(cells):
        unique = sum(counts[c] == 1 for c in ps)
        risks[i] = {"surface_voxels": len(ps), "unique_voxels": unique,
                    "unique_fraction": unique / max(1, len(ps))}
    return risks


def selected_index(row, ref, polygon):
    matches=[i for i,o in enumerate(row["attributes"])
             if o["frame"]==ref and o["values"].get("polygon")==polygon]
    return matches[0] if len(matches)==1 else None


def repair_plan(row, evidence, verdict, presented):
    """Validate removal IDs are exactly the shown outline, not an unseen mask."""
    removals=verdict.get("remove_refs",{})
    if not removals:
        return None
    if verdict["status"]!="confirmed":
        raise ValueError("mask repair needs a confirmed surviving object")
    if set(removals) & set(verdict["evidence_refs"]):
        raise ValueError("removed view cannot support the repaired label")
    entries={**evidence.get("survey_views",{}),**evidence.get("view_images",{})}
    indices={}
    for ref, reason in removals.items():
        if ref not in presented or ref not in entries:
            raise ValueError("cannot remove an unseen observation")
        idx=entries[ref].get("observation_index")
        if type(idx) is not int or not 0<=idx<len(row["attributes"]):
            raise ValueError("missing exact frozen mask identity; refreeze observations")
        obs=row["attributes"][idx]
        if obs["frame"]!=ref or entries[ref].get("observation_key")!=observation_key(obs):
            raise ValueError("frozen mask identity does not match observation")
        indices[idx]={"index":idx,"ref":ref,"key":observation_key(obs),"reason":reason}
    retained=[o for i,o in enumerate(row["attributes"]) if i not in indices]
    if not retained or not set(verdict["evidence_refs"]) <= {o["frame"] for o in retained}:
        raise ValueError("repair must retain cited evidence")
    # Only the remaining measured RGB-D surface can determine the new position.
    repaired=trim_observations(row, list(indices.values()))
    # The reviewer has confirmed the surviving physical identity. A broken
    # rendered surface or missing connecting view is not evidence of a
    # distinct object. Do not re-run MaskClustering or require connectivity.
    # Explicit mixed-object verdicts still use the separate recovery path.
    if not point_only(row) and (verdict.get("object_type")=="mixed"
            or "mixed_instances" in verdict.get("issues",[])):
        raise ValueError("explicit mixed identity requires separate recovery")
    if repaired["position"] is None or not np.isfinite(repaired["position"]).all():
        raise ValueError("repair needs a finite measured XYZ")
    return {"removed":list(indices.values()),"before_position":row["position"],
            "after_position":repaired["position"],"before_count":len(row["attributes"]),
            "after_count":len(repaired["attributes"]),
            "repair_protocol":REPAIR_PROTOCOL,
            "position_method":("retained_measured_point" if point_only(row)
                               else "retained_surface_quantile_center")}


def point_mixed_repair_plan(row, evidence, verdict, presented):
    """Resolve an explicitly removed mixed point observation, not a mixed object.
    
    A complete set of surviving, cited physical observations is required.
    Never clear unrelated issues or infer a point from a reflected image.
    """
    if (not point_only(row) or row.get("experimental_geometry_pending")
            or verdict.get("status")!="confirmed"
            or verdict.get("object_type")!="independent_object"
            or not verdict.get("category")
            or set(verdict.get("issues",[]))!={"mixed_instances"}
            or not verdict.get("repair_decision_present")
            or not verdict.get("remove_refs")
            or set(verdict.get("suspect_refs",[]))-set(verdict["remove_refs"])):
        return None
    plan=repair_plan(row,evidence,verdict,presented)
    repaired=trim_observations(row,plan["removed"])
    surviving=repaired["attributes"]
    if ({o["frame"] for o in surviving} != set(verdict["evidence_refs"])
            or any(o["values"].get("possible_reflection") for o in surviving)):
        return None
    if repaired["position"] is None or not np.isfinite(repaired["position"]).all():
        return None
    return {**plan,"resolved_issues":["mixed_instances"],"point_only":True}


def trim_observations(row, removed):
    """Rebuild a fresh row without the rejected observations. Original stays immutable."""
    out=deepcopy(row)
    old=out["attributes"]
    indices=set()
    for deletion in removed:
        i=deletion["index"]
        if type(i) is not int or not 0<=i<len(old) or observation_key(old[i])!=deletion["key"]:
            raise ValueError("repair evidence changed")
        indices.add(i)
    kept=[o for i,o in enumerate(old) if i not in indices]
    if point_only(row):
        if not kept:
            raise ValueError("point landmark has no remaining visual evidence")
        refs=sorted({o["frame"] for o in kept})
        measured=[o for o in kept if not o["values"].get("possible_reflection")
                  and o["values"].get("center_xyz") is not None
                  and np.asarray(o["values"]["center_xyz"]).shape==(3,)
                  and np.isfinite(o["values"]["center_xyz"]).all()]
        if not measured:
            raise ValueError("point landmark repair has no surviving measured XYZ")
        out.update(attributes=kept, views=refs, evidence_refs=refs,
                   position=representative_point(measured), instance_observations=len(refs),
                   confidence=max(o["values"].get("confidence", 0.) for o in kept), anchors=[])
        if len(out.get("merged_entity_ids", [])) == len(old):
            out["merged_entity_ids"] = [eid for i,eid in enumerate(out["merged_entity_ids"]) if i not in indices]
        out.pop("region_binding", None)
        # Old glass grouping support may still contain a deleted reflection.
        out.pop("glass_distance_supports", None)
        out["observation_repair"] = {"removed":deepcopy(removed), "point_only":True}
        return out
    cells=set().union(*(decode_surface(o["values"].get(GRAPH_FIELD) or "") for o in kept
                         if not o["values"].get("possible_reflection")))
    if not cells:
        raise ValueError("repair has no remaining measured 3D surface")
    bounds=np.quantile(voxel_centers(cells,GRAPH_VOXEL_M),[.05,.95],axis=0)
    refs=sorted({o["frame"] for o in kept})
    out.update(attributes=kept,views=refs,evidence_refs=refs,
               position=bounds.mean(axis=0).tolist(),instance_observations=len(refs),
               confidence=max(o["values"].get("confidence",0.) for o in kept),anchors=[])
    if len(out.get("merged_entity_ids",[]))==len(old):
        out["merged_entity_ids"]=[eid for i,eid in enumerate(out["merged_entity_ids"]) if i not in indices]
    out.pop("region_binding",None)
    out["observation_repair"]={"removed":deepcopy(removed),"bounds_xyz":bounds.tolist()}
    return out


def merge_identity_observations(reference, donor, donor_id, plan):
    """Union only explicitly eligible measured observations, preserving raw rows."""
    out=deepcopy(reference)
    seen={observation_key(o) for o in out["attributes"]}
    allowed=set(plan["observation_keys"])
    donor_obs=donor["attributes"]
    if not allowed <= {observation_key(o) for o in donor_obs}:
        raise ValueError("identity merge evidence changed")
    old_cells=set().union(*(decode_surface(o["values"].get(GRAPH_FIELD) or "")
                            for o in out["attributes"] if not o["values"].get("possible_reflection")))
    old_ids=out.get("merged_entity_ids",[])
    donor_ids=donor.get("merged_entity_ids",[])
    aligned=len(old_ids)==len(out["attributes"]) and len(donor_ids)==len(donor_obs)
    added=0
    for i,o in enumerate(donor_obs):
        key=observation_key(o)
        if key not in allowed or key in seen:
            continue
        out["attributes"].append(deepcopy(o))
        if aligned:
            old_ids.append(donor_ids[i])
        seen.add(key)
        added+=1
    if added and not aligned:
        out.pop("merged_entity_ids",None)
    out.setdefault("geometry_identity_merges",[]).append({"source":donor_id,"added_observations":added})
    if added:
        refs=sorted(set(out["views"])|{o["frame"] for o in out["attributes"]})
        out.update(views=refs,evidence_refs=sorted(set(out.get("evidence_refs",[]))|set(refs)),
                   instance_observations=len(refs))
        cells=set().union(*(decode_surface(o["values"].get(GRAPH_FIELD) or "")
                            for o in out["attributes"] if not o["values"].get("possible_reflection")))
        if cells != old_cells:
            bounds=np.quantile(voxel_centers(cells,GRAPH_VOXEL_M),[.05,.95],axis=0)
            out.update(position=bounds.mean(axis=0).tolist(),anchors=[])
            out.pop("region_binding",None)
    return out


def recover_reviewed_surface(row, category, frozen):
    """Retry the ordinary depth gate on original masks after a point loses eligibility."""
    from ..mapping.build import load_depth
    from ..pipeline.depth_quality import DepthQuality
    from ..pipeline.world import mask_samples, project_surface
    from .mixed_instance_recovery import verified_path

    metadata = frozen.get("metadata", {})
    policy = metadata.get("object_policy")
    limits = metadata.get("range_report", {})
    if not policy or not limits or not frozen.get("recovery_views"):
        return None
    quality = DepthQuality(min_depth_m=limits["sensor_depth_min_m"])
    kept = []
    for obs in row["attributes"]:
        values = obs["values"]
        source = frozen["recovery_views"].get(obs["frame"])
        if not source or values.get("possible_reflection") or not values.get("polygon"):
            continue
        camera = source["camera"]
        depth = np.asarray(load_depth(verified_path(source["depth"]))).squeeze()
        if depth.shape != (camera["height"], camera["width"]):
            raise ValueError("review depth calibration mismatch")
        v, u, valid = mask_samples(depth, values["polygon"], limits["sensor_depth_max_m"])
        valid, details, problem = quality(depth, v, u, valid, camera, policy)
        if problem:
            continue
        center, bounds, surface, graph = project_surface(
            depth, v, u, valid, camera, "sam31_rgbd", category)
        if not graph:
            continue
        # The original material and approximate position remain in the frozen evidence.
        measured = dict(values)
        for key in ("localization_mode", "material_hint", "material_prompt", "surface_risk_profile"):
            measured.pop(key, None)
        measured.update(center_xyz=center, bounds_xyz=bounds, depth_quality=details,
                        depth_supported_pixels=int(valid.sum()), mask_pixels=len(u),
                        median_range_m=details["median_range_m"],
                        median_mask_range_m=details["median_mask_range_m"])
        measured[FIELD], measured[GRAPH_FIELD] = surface, graph
        kept.append({**obs, "values": measured})
    if not kept:
        return None
    result = dict(row, attributes=kept)
    for key in ("localization_mode", "localization_quality", "glass_distance_supports",
                "point_space_member_ids", "merged_entity_ids"):
        result.pop(key, None)
    result = trim_observations(result, [])
    result["observation_repair"]["reason"] = "reviewed_category_requires_surface"
    return result


def repaired_rows(frozen,audit):
    rows=dict(frozen["instances"])
    for child,parent in audit.get("mixed_recovery_parents",{}).items():
        if parent not in frozen["instances"] or child in frozen["instances"]:
            raise ValueError("invalid mixed recovery child lineage")
        rows[child]=frozen["instances"][parent]
    for eid,plan in audit.get("observation_repairs",{}).items():
        if "retained_surfaces" in plan:
            from .mixed_instance_recovery import apply
            rows[eid]=apply(rows[eid],plan)
        else:
            rows[eid]=trim_observations(rows[eid],plan["removed"])
    for eid,plan in audit.get("identity_merges",{}).items():
        if plan.get("preserve_reference"):
            continue
        ref=plan["reference"]
        rows[ref]=merge_identity_observations(rows[ref],rows[eid],eid,plan)
    return rows


def survey_evidence(row, ordered, image_for, root, eid, primary_refs, risks):
    """Small sheets show other observations in the existing Qwen request."""
    from pathlib import Path
    from PIL import Image, ImageDraw
    from ..io import file_digest
    root=Path(root)
    views={}
    images=[]
    for ref,poly in ordered:
        if ref in primary_refs:
            continue
        idx=selected_index(row,ref,poly)
        if idx is None:
            continue
        try:
            path=Path(image_for(ref)).resolve()
            with Image.open(path) as src:
                thumb=src.convert("RGB")
            thumb.thumbnail((224,224))
        except (OSError,ValueError,KeyError):
            continue
        w,h=thumb.size
        pts=[(x*(w-1),y*(h-1)) for x,y in poly]
        ImageDraw.Draw(thumb).line(pts+[pts[0]],fill="red",width=2)
        views[ref]={"observation_index":idx,"observation_key":observation_key(row["attributes"][idx]),
                    "source_path":str(path),"source_sha256":file_digest(path),"surface_risk":risks.get(idx,{})}
        images.append((ref,thumb))
    pages=[]
    for offset in range(0,len(images),12):
        batch=images[offset:offset+12]
        page=Image.new("RGB",(224*3,246*((len(batch)+2)//3)),"#202020")
        draw=ImageDraw.Draw(page)
        for i,(ref,thumb) in enumerate(batch):
            x,y=(i%3)*224,(i//3)*246
            draw.text((x+2,y+2),ref,fill="white")
            page.paste(thumb,(x,y+20))
        path=root/f"{eid}-survey-{offset//12:02d}.jpg"
        page.save(path,quality=85)
        pages.append({"path":str(path),"sha256":file_digest(path),"refs":[r for r,_ in batch]})
    return views,pages

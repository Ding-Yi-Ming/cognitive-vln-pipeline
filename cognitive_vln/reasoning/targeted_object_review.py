"""Small, offline GPT verification of detector proposals; never new labels or geometry."""
from collections import Counter, defaultdict, deque
from pathlib import Path
from math import isfinite, ceil

from PIL import Image, ImageDraw

from ..pipeline.object_fusion import severe_conflicts

from ..io import relpath, write_json
from ..pipeline.teacher import TeacherError
from ..mapping.landmark_tiers import (is_core_review_category, SAM_CORE_RISK_OBJECTS,
                                 core_risk_needs_visual_review, gpt_visual_confirmation)
from .region_boundary_review import run_region_boundary_review
from .object_regions import region_fallback_choices, record_region_fallback, FALLBACK_PROTOCOL
from .evidence_trust import object_trust
from .mapping_review_priority import low_value_weak, review_priority, trusted_core_spatial, SpatialReviewQueue
from ..mapping.teacher_mapping import MappingTeacher
from .review_cache import review_settings
from .large_instance_review import run_large_instance_review
from .portal_review import run_portal_review
from .object_regions import bind_object_regions, priority_region_policy, core_region_required
from ..mapping.geometry import Floor
from ..mapping.original_photos import is_original_ref

PROTOCOL = "targeted_detector_object_verification_v11"
REVIEWED = {"confirmed", "corrected", "gpt_observed"}
# Keep the historical ordinary risk ordering; mandatory high-layer verification
# has its own auditable list and queue.
CORE_RISK_REVIEW = SAM_CORE_RISK_OBJECTS
RISK_CATEGORIES = {
    "sam31": ("desk", "bench", "sofa", "bathtub", "stool", "curtain",
              "mirror", "cabinet", "bed", "coffee table", "table",
              "plant", "toilet", "shelf", "lamp", "television", "fireplace"),
    "yoloe": ("mirror", "bench", "bathtub", "bed", "picture", "curtain",
              "desk", "stool", "sofa", "shower", "mat", "aquarium",
              "thermostat", "cat tree"),
}
DEFAULTS = {"max_calls": 12, "batch_size": 12, "views_per_entity": 2,
            "navigation_focused": True, "mandatory_spatial_review": True, "label_calls": 3, "boundary_calls": 2,
            "ownership_calls": 2, "portal_calls": 1, "instance_calls": 4,
            "min_candidate_confidence": .50, "crop_resolution": 512, "context_resolution": 320}
PROMPT = """Verify only the existing detector proposals shown in the annotated
images. Each row includes an exact entity ID, detector category, and reference
view(s); the red mask outline identifies the proposed object. The crop and full
view show the same observation. Each view states its own detector label and confidence;
compare conflicting labels, including views that disagree with the fused label.
Judge the stated fused category using actual pixels, not confidence or room type. Check whether the highlighted pixels depict an
independent real object of the stated category, rather than another object, a
reflection, a wall, or a fragment misidentified as a separate object.
The entity category is the label being verified; other detector-proposed
labels and observations are conflicting evidence, not requests to relabel.
For VLM-labeled instances, local VLM category and SAM hypotheses are fallible;
inherited observation labels are not independent votes. Compare the actual
pixels and explicitly consider the supplied alternative hypotheses.
A mirror reflection is not a second physical landmark. Confirm only if the
stated label and independent physical instance are clear across the evidence.
When credible_conflict is true, a confirmed result must cite the supplied views
for both the fused label and the credible competing label.
Return confirmed only with clear visual support; rejected only if the supplied
evidence clearly contradicts the label/instance; uncertain for ambiguous,
occluded, tiny, or conflicting evidence. Never reject just because the room
type is unexpected. Do not invent, relabel, merge, or change object coordinates and do not
modify regions, topology, or approach points. Region boundaries are reviewed
separately; never return a region ID. Return exactly one result per requested
entity, using only its supplied view references, as
{"entity_updates":{"entity_id":{"status":"confirmed/rejected/uncertain",
"evidence_refs":["frame:view"]}}}. No other keys or descriptions."""


REGION_FALLBACK_PROMPT = """The shared room-boundary review has finished. Resolve
ONLY the remaining ambiguous or unsupported physical object locations. Each highlighted mask
is an existing SAM observation of the identified object; its category and
confidence are not being re-verified in this request. Examine its actual pixels,
full scene, measured object XYZ, individual depth observation centers/bounds and
camera poses, and the local color-labelled physical room map. Determine which
side of the wall or functional boundary the actual object occupies. Choose the
best-supported exact candidate region ID for each object even if its center
lies in an unassigned boundary or outside mapped physical coverage. Alternatives
marked review_only are search candidates, not evidence of ownership. Do not
choose the nearest room merely because no other candidate is close. Do not use the camera's room or a typical
room category as the sole reason. Objects on opposite faces of the same wall
can belong to different rooms. Do not change the region partition, object label,
status, position, or geometry. Return null only when the supplied visual and
spatial evidence really cannot support any candidate. Cite actual supplied
view references (at least one). Return JSON only:
{"region_updates":{"entity_id":{"region_id":"candidate_region_id or null",
"evidence_refs":["frame:view"]}}}. Return one result per object, no other fields.
"""


def settings(config):
    defaults = {**DEFAULTS, **config.get("targeted_object_review", {})}
    for key in ("max_calls", "batch_size", "views_per_entity", "crop_resolution", "context_resolution"):
        if type(defaults[key]) is not int or defaults[key] <= 0:
            raise ValueError(f"targeted_object_review.{key} must be a positive integer")
    if type(defaults["navigation_focused"]) is not bool:
        raise ValueError("targeted_object_review.navigation_focused must be boolean")
    if type(defaults["mandatory_spatial_review"]) is not bool:
        raise ValueError("targeted_object_review.mandatory_spatial_review must be boolean")
    for key in ("label_calls", "boundary_calls", "ownership_calls", "portal_calls", "instance_calls"):
        if type(defaults[key]) is not int or defaults[key] < 0:
            raise ValueError(f"targeted_object_review.{key} must be a nonnegative integer")
    if defaults["views_per_entity"] < 2:
        raise ValueError("conflict review needs at least two views")
    if not (0 <= defaults["min_candidate_confidence"] <= 1):
        raise ValueError("invalid targeted review confidence")
    return defaults


def conflicting_labels(row, threshold):
    """Trigger review from credible competing labels, even if fused tier is reliable."""
    labels = {v["category"] for d in row.get("detections", [])
              if (v := d.get("values", {})).get("category")
              and v.get("confidence", 0.) >= threshold
              and v.get("depth_supported_pixels", 0) >= 5
              and v.get("depth_supported_pixels", 0)/max(1,v.get("mask_pixels", 0)) >= .25}
    return sorted(labels) if len(labels) > 1 else []


def mandatory_core_review(row, backend):
    """Potential high-layer objects, not every weak SAM proposal.

    Include reliable positioned objects even before approach refinement, and
    claimed confirmed rows lacking auditable visual evidence. A valid earlier
    category or instance verdict is sufficient; never pay to review it twice.
    A weak proposal can still enter the high layer through ordinary GPT review.
    """
    return (backend=="sam31" and row.get("position") is not None
            and row.get("status")!="rejected"
            and (row.get("region_binding") or {}).get("method") not in
                {"no_position","no_region_support","ambiguous"}
            and core_risk_needs_visual_review(row,sam31=True)
            and (row.get("status") in REVIEWED or
                 (row.get("status")=="multi_view_detection" and
                  (row.get("detector_evidence") or {}).get("tier")=="reliable")))


def review_candidates(entities, backend, cfg, *, deferred=None):
    """Prioritize actual ambiguity and audit-demonstrated reliable core errors.

    Round-robin by category within each priority so one prolific false-positive
    class cannot consume the whole bounded review budget.
    """
    risk = RISK_CATEGORIES[backend]
    queues = defaultdict(lambda: defaultdict(list))
    reasons = {}
    for eid, row in sorted(entities.items()):
        # Fixed SAM final maps cannot retain objects without spatial support.
        # Category-only GPT confirmation cannot recover missing XYZ or cells.
        if backend == "sam31" and (row.get("region_binding") or {}).get("method") in {"no_position", "no_region_support", "ambiguous"}:
            continue
        mandatory = mandatory_core_review(row,backend)
        if not mandatory and (row.get("requires_instance_review") or row.get("status") == "rejected"
                or not row.get("detections") or row.get("status") in REVIEWED):
            continue
        category = row["category"]
        evidence = row.get("detector_evidence") or {}
        core = is_core_review_category(category)
        risky = category in risk
        confidence = row.get("confidence")
        plausible = isinstance(confidence, (int, float)) and confidence >= cfg["min_candidate_confidence"]
        localized = row.get("position") is not None and bool(row.get("targets"))
        weak = evidence.get("tier") != "reliable" or row.get("status") == "uncertain"
        alternatives = set(evidence.get("alternative_labels", []))
        observed = set(evidence.get("observed_labels", []))
        for obs in row.get("detections", []):
            v = obs.get("values", {})
            alternatives.update(a["category"] for a in v.get("alternative_categories", [])
                                if isinstance(a, dict) and a.get("category"))
            if v.get("category"):
                observed.add(v["category"])
        conflicts = severe_conflicts(category, observed | alternatives)
        reflection = evidence.get("possible_reflection") or any(
            o.get("values", {}).get("possible_reflection") for o in row.get("detections", []))
        credible = conflicting_labels(row, cfg["min_candidate_confidence"])
        critical = bool(conflicts or reflection or credible or mandatory)
        if mandatory or (critical and row.get("status") not in REVIEWED):
            row["requires_gpt_confirmation"] = True
        # Only empirically audited potential core landmarks receive this mandatory gate.
        if not critical and not (weak and (risky or (core and plausible))):
            continue
        if (not critical and cfg.get("navigation_focused",True) and backend=="sam31" and low_value_weak(row)):
            if deferred is not None:
                deferred[eid]="weak_secondary_landmark"
            continue
        reasons[eid] = (["cross_category_conflict"] if conflicts else []) + (
            ["possible_reflection"] if reflection else []) + (["high_risk_category"] if risky else [])
        if mandatory:
            reasons[eid].extend(["audited_reliable_core_error","mandatory_core_visual_review"])
        if credible:
            reasons[eid].append("credible_label_conflict")
        if weak:
            reasons[eid].extend(evidence.get("reasons") or ["uncertain_evidence"])
        reasons[eid] = list(dict.fromkeys(reasons[eid]))
        # A localized severe/reflection conflict matters more to navigation
        # than a desk/table disagreement without any reachable approach.
        priority = (0 if localized and (conflicts or reflection or credible) else
                    1 if mandatory else
                    2 if localized and risky and core else
                    3 if localized and core else
                    4 if critical else
                    5 if localized else 6)
        queues[priority][category].append((eid, float(confidence or 0.)))
    ordered = []
    for priority in sorted(queues):
        per_category = queues[priority]
        categories = sorted(per_category, key=lambda c: (risk.index(c) if c in risk else len(risk), c))
        parts = [deque(eid for eid, _ in sorted(per_category[c], key=lambda r: (-r[1], r[0]))) for c in categories]
        while any(parts):
            for part in parts:
                if part:
                    ordered.append(part.popleft())
    return ordered, reasons


def select_observations(obj, limit, conflict_threshold=.50):
    """Select the fused label and credible competing label, preserving reflection review."""
    by_ref = {}
    reflection_refs = set()
    for obs in obj.get("detections", []):
        v = obs.get("values", {})
        ref, poly = obs.get("frame"), v.get("polygon")
        if ref not in obj.get("evidence_refs", []) or not isinstance(poly, list) or len(poly) < 3:
            continue
        if any(not isinstance(p, (list, tuple)) or len(p) != 2 or
               any(not isinstance(x, (int, float)) or not isfinite(x) or not 0 <= x <= 1
                   for x in p) for p in poly):
            continue
        label = v.get("category", obj["category"])
        if v.get("possible_reflection") or v.get("possible_reflection_hint"):
            reflection_refs.add(ref)
        rank = (v.get("depth_supported_pixels", 0) >= 5, v.get("confidence", 0.), v.get("mask_pixels", 0))
        key = (ref, label)
        if key not in by_ref or rank > by_ref[key][0]:
            by_ref[key] = (rank, poly, label)
    ordered = sorted(by_ref.items(), key=lambda item: (item[1][0], item[0]), reverse=True)
    primary = [r for r in ordered if r[1][2] == obj["category"]]
    severe = [r for r in ordered if severe_conflicts(obj["category"], [r[1][2]])]
    credible = conflicting_labels(obj, conflict_threshold)
    rivals = [r for r in ordered if r[1][2] != obj["category"] and r[1][2] in credible
              and (not primary or r[0][0] != primary[0][0][0])]
    reflections = [r for r in ordered if r[0][0] in reflection_refs]
    selected = primary[:1] + rivals[:1] + reflections[:1] + severe[:1] + primary[1:] + ordered
    seen, result = set(), []
    for (ref,_), (_,poly,label) in selected:
        if ref not in seen:
            result.append((ref,poly,label))
            seen.add(ref)
        if len(result) >= limit:
            break
    return result


def panel(path, polygon, context_size=320, crop_size=512, *, dim_crop_background=False,
          include_undimmed_crop=False):
    """Crop native source pixels before downsampling; retain the actual pixel count."""
    with Image.open(path) as original:
        image = original.convert("RGB")
    w, h = image.size
    points = [(x*(w-1), y*(h-1)) for x, y in polygon]
    left, top = min(x for x, _ in points), min(y for _, y in points)
    right, bottom = max(x for x, _ in points), max(y for _, y in points)
    pad = max(8., .30*max(right-left, bottom-top))
    box = (max(0, int(left-pad)), max(0, int(top-pad)),
           min(w, int(right+pad)+1), min(h, int(bottom+pad)+1))
    crop = image.crop(box)
    original_crop = crop
    if dim_crop_background:
        mask = Image.new("L",crop.size)
        ImageDraw.Draw(mask).polygon([(x-box[0], y-box[1]) for x,y in points],fill=255)
        dark = Image.blend(crop,Image.new("RGB",crop.size,"#202020"),.80)
        crop = Image.composite(crop,dark,mask)
    def letterbox(src, size, contour):
        scale = min(size/src.width, size/src.height)
        resized = src.resize((max(1,round(src.width*scale)), max(1,round(src.height*scale))),
                             Image.Resampling.LANCZOS)
        tile = Image.new("RGB", (size, size), "#202020")
        x, y = (size-resized.width)//2, (size-resized.height)//2
        tile.paste(resized, (x,y))
        outline = [(u*scale+x,v*scale+y) for u,v in contour]
        ImageDraw.Draw(tile).line(outline+[outline[0]], fill="#ff3030", width=2)
        return tile
    local_points = [(x-box[0],y-box[1]) for x,y in points]
    result = (letterbox(image, context_size, points), letterbox(crop, crop_size, local_points),
              {"source_pixels":[w,h], "native_crop_pixels":list(crop.size)})
    if include_undimmed_crop:
        return (*result, letterbox(original_crop, crop_size, local_points))
    return result


def boundary_panel(row, data, width):
    """Render the actual candidate footprints, occupied cells and object XYZ.

    Use the existing grid; the drawing never supplies a new region or pose.
    """
    choices = region_fallback_choices(row)
    if not choices or not data:
        return None, []
    maps = {f["id"]: f for f in data.get("floor_maps", [])}
    regions = data["semantic"]["regions"]
    if any(c["floor"] not in maps or c["region"] not in regions for c in choices):
        return None, []
    palette = ("#86c5ed", "#e9b66b", "#a9d790", "#c6a0e5", "#e897a8")
    enriched = [{**c, "category": regions[c["region"]].get("category", "unknown"),
                 "map_color": palette[i % len(palette)]} for i,c in enumerate(choices)]
    floors = list(dict.fromkeys(c["floor"] for c in choices))
    # A separate map for each candidate storey avoids mixing stacked rooms.
    size = min(300, width // 2)
    height = 26 + len(floors)*(size+24) + 24*len(choices)
    panel = Image.new("RGB", (width, height), "#202020")
    draw = ImageDraw.Draw(panel)
    draw.text((4,4), "Local XZ: red cross=object; bright color=nav; dark tint=physical; outline=seam", fill="white")
    p = row["position"]
    span=max(3.0,2*(max((c.get("navigation_distance_m",c["distance_m"]) for c in choices),default=0.)+.3))
    scale = size/span
    for j,fid in enumerate(floors):
        f = maps[fid]
        top = 26 + j*(size+24)
        draw.text((4,top), f"Floor {fid} | {span:.1f}m x {span:.1f}m | +X right, +Z down", fill="white")
        tile = Image.new("RGB", (size,size), "#111111")
        td = ImageDraw.Draw(tile)
        cell = f["cell_m"]
        ox,oz = f["origin_xz_cell"]
        def rect(c):
            x,z = c
            a = ((x+ox)*cell-p[0])*scale+size/2
            b = ((z+oz)*cell-p[2])*scale+size/2
            return (a,b,a+cell*scale,b+cell*scale)
        def paint(cells,color):
            for c in cells:
                a,b,d,e = rect(c)
                if d >= 0 and e >= 0 and a < size and b < size:
                    td.rectangle((a,b,d,e),fill=color)
        paint(f.get("free",[]), "#404040")
        paint(f.get("occupied",[]), "#777777")
        for c in enriched:
            if c["floor"] == fid:
                r=regions[c["region"]]
                # Light color = navigation; dark matching tint = owned non-nav.
                tint=tuple(int(int(c["map_color"][k:k+2],16)*.55) for k in (1,3,5))
                paint(r.get("physical_cells",r["cells"]),tint)
                paint(r["cells"],c["map_color"])
                for boundary in r.get("physical_boundary_cells",[]):
                    a,b,ex,ey=rect(boundary)
                    if ex>=0 and ey>=0 and a<size and b<size:
                        td.rectangle((a,b,ex,ey),outline=c["map_color"])
                td.rectangle(rect(c.get("navigation_cell",c["cell"])),outline="white",width=2)
        # The object location is independent of the selected camera views.
        mid = size//2
        td.line((mid-8,mid,mid+8,mid),fill="#ff3333",width=3)
        td.line((mid,mid-8,mid,mid+8),fill="#ff3333",width=3)
        panel.paste(tile,(0,top+20))
    y = 26 + len(floors)*(size+24)
    for i,c in enumerate(enriched):
        draw.rectangle((4,y+24*i+3,16,y+24*i+15), fill=c["map_color"])
        draw.text((22,y+24*i+3), f'{c["region"]} | {c["category"]} | nav {c.get("navigation_distance_m",c["distance_m"]):.3f}m | floor {c["floor"]}',fill="white")
    return panel, enriched


def render_batch(batch, entities, image_for, dest, number, views_per_entity,
                 context_size=320, crop_size=512, conflict_threshold=.50, start_index=0, *, region_context=None, backfill_missing_views=False):
    """Separate high-detail image per entity; never shrink crops into a giant mosaic."""
    images, presented = [], {}
    for i, eid in enumerate(batch,start_index):
        row = entities[eid]
        actual, panels = [], []
        limit=max(views_per_entity,len(row.get("detections",[]))) if backfill_missing_views else views_per_entity
        conflict=bool(conflicting_labels(row,conflict_threshold))
        for ref, polygon, label in select_observations(row, limit, conflict_threshold):
            replace_index=None
            if len(actual)>=views_per_entity:
                if not conflict or len({o["category"] for o in actual})>=2:
                    break
                # A missing preferred competing view must not cause a mandatory
                # landmark to be skipped if another archived rival is usable.
                if label==actual[0]["category"]:
                    continue
                replace_index=len(actual)-1
            values=next((d["values"] for d in row["detections"]
                         if d["frame"]==ref and d["values"].get("polygon")==polygon
                         and d["values"].get("category",row["category"])==label),{})
            try:
                source = image_for(ref)
                path, origin = source if isinstance(source,tuple) else (source,"provided_rgb")
                full, crop, metadata = panel(path, polygon, context_size, crop_size)
            except (OSError, KeyError, ValueError):
                continue
            observation={"view":ref, "category":label,
                         "confidence":values.get("confidence"), **metadata,
                         "image_source":origin,
                         **{k:values[k] for k in ("camera_xyz", "center_xyz", "bounds_xyz",
                         "proposal_hint","proposal_alternatives","possible_reflection_hint","category_source") if k in values}}
            if is_original_ref(ref):
                observation.pop("camera_xyz",None)
            if replace_index is None:
                actual.append(observation);panels.append((full,crop))
            else:
                actual[replace_index]=observation;panels[replace_index]=(full,crop)
        if not actual or (region_context is None and conflicting_labels(row, conflict_threshold)
                          and len({o["category"] for o in actual}) < 2):
            continue
        height = max(context_size,crop_size)+40
        spatial,choices=boundary_panel(row,region_context,context_size+crop_size) if region_context is not None else (None,[])
        if region_context is not None and spatial is None:
            continue
        sheet = Image.new("RGB",(context_size+crop_size,height*len(actual)+(spatial.height if spatial else 0)),"#161616")
        draw = ImageDraw.Draw(sheet)
        for j, (obs,(full,crop)) in enumerate(zip(actual,panels)):
            y=j*height
            draw.text((4,y+2), f"{eid} | fused: {row['category']} | {obs['view']}", fill="white")
            draw.text((4,y+17), f"view label: {obs['category']} | confidence: {obs['confidence']} | source: {obs['source_pixels']}", fill="white")
            sheet.paste(full,(0,y+40)); sheet.paste(crop,(context_size,y+40))
        if spatial:
            sheet.paste(spatial,(0,height*len(actual)))
        file = dest/f"batch-{number:02d}-{i:02d}.jpg"
        sheet.save(file, quality=95)
        images.append(file)
        presented[eid] = {"category":row["category"], "views":[o["view"] for o in actual],
                          "observations":actual, "image":file.name,
                          "mask_labels":{o["view"]:o["category"] for o in actual},
                          "credible_conflict":bool(conflicting_labels(row, conflict_threshold)),
                          "alternative_labels":(row.get("detector_evidence") or {}).get("alternative_labels",[]),
                          "observed_labels":(row.get("detector_evidence") or {}).get("observed_labels",[]),
                          "possible_reflection":bool((row.get("detector_evidence") or {}).get("possible_reflection")
                              or any(o.get("possible_reflection_hint") for o in actual)),
                          **({"vlm_candidate_categories":row["vlm_annotation"]["candidate_categories"]}
                             if (row.get("vlm_annotation") or {}).get("candidate_categories") else {})}
        if choices:
            presented[eid].update(region_candidates=choices,object_xyz=row["position"])
            for obs in actual:
                fid,view=obs["view"].split(":",1)
                camera=region_context.get("frames",{}).get(fid,{}).get("views",{}).get(view,{}).get("camera",{})
                if camera and not is_original_ref(obs["view"]):
                    obs["camera_pose"]={k:camera[k] for k in ("position","rotation_xyzw") if k in camera}
    return presented, images


def validate_response_partial(response, presented):
    """Never let an invalid entity discard independent valid results."""
    if not isinstance(response, dict) or not isinstance(response.get("entity_updates"),dict):
        return {}, {eid:"missing entity_updates object" for eid in presented}
    updates=response["entity_updates"]; valid={}; errors={}
    if set(response)!={"entity_updates"}:
        errors["response"]="unexpected top-level fields"
    for eid in sorted(set(updates)-set(presented)):
        errors[eid]="unknown entity"
    for eid, shown in presented.items():
        result=updates.get(eid)
        keys={"status","evidence_refs"}
        if (not isinstance(result,dict) or set(result)!=keys
                or not isinstance(result["status"],str) or result["status"] not in {"confirmed","rejected","uncertain"}
                or not isinstance(result["evidence_refs"],list) or not result["evidence_refs"]
                or any(not isinstance(ref,str) or ref not in shown["views"] for ref in result["evidence_refs"])):
            errors[eid]="invalid, missing or unsupported GPT review"
            continue
        if (result["status"]=="confirmed" and shown.get("credible_conflict")
                and len({shown["mask_labels"].get(r) for r in result["evidence_refs"]})<2):
            errors[eid]="confirmation must cite both competing category observations"
            continue
        valid[eid]=result
    return valid, errors


def validate_response(response, presented):
    """Strict compatibility helper; the batch runner uses row-level validation."""
    updates,errors=validate_response_partial(response,presented)
    if errors:
        raise ValueError(f"invalid or unsupported GPT review: {errors}")
    return updates


def validate_region_fallback(response, presented):
    """Accept per-object ownership only with an exact candidate and shown evidence."""
    if not isinstance(response,dict) or not isinstance(response.get("region_updates"),dict):
        return {},{eid:"missing region_updates" for eid in presented}
    rows=response["region_updates"]
    valid={};errors={}
    if set(response)!={"region_updates"}:
        errors["response"]="unexpected fields"
    for eid in set(rows)-set(presented):
        errors[eid]="unknown entity"
    for eid,shown in presented.items():
        row=rows.get(eid)
        if not isinstance(row,dict) or set(row)!={"region_id","evidence_refs"}:
            errors[eid]="invalid/missing region verdict"
            continue
        rid=row["region_id"];refs=row["evidence_refs"]
        if (rid is not None and (not isinstance(rid,str) or rid not in
                {c["region"] for c in shown["region_candidates"]})):
            errors[eid]="invalid candidate region"
        elif not isinstance(refs,list) or not refs or any(
                not isinstance(ref,str) or ref not in shown["views"] for ref in refs):
            errors[eid]="unsupported evidence"
        else:
            valid[eid]=row
    return valid,errors


from ..performance import timed

@timed("object_ownership_review")
def run_residual_region_fallback(data,capture,config,dest,cfg,image_for,max_calls,*,ensure_core=False, attempted_signatures=None):
    """Only after shared boundary review, resolve individual remaining objects."""
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    entities=data["semantic"]["entities"]
    unresolved={eid for eid,row in entities.items() if row.get("region") is None and
                row.get("region_binding") and row.get("status")!="rejected"}
    priority=priority_region_policy(data)
    skipped_secondary={eid for eid in unresolved if priority and not core_region_required(entities[eid])}
    unresolved-=skipped_secondary
    prior=attempted_signatures or {}
    already_attempted={eid for eid in unresolved if eid in prior and
        prior[eid]==(entities[eid]["region_binding"].get("fallback_signature"))}
    supported={eid for eid in unresolved if region_fallback_choices(entities[eid])}
    deferred={eid for eid in supported if cfg.get("navigation_focused",True) and low_value_weak(entities[eid])
              and not (entities[eid].get("detector_evidence") or {}).get("tier")=="reliable"}
    if priority:
        deferred=set()
    candidates=sorted(supported-deferred-already_attempted,key=lambda eid:(review_priority(entities[eid]),
                        -(entities[eid].get("confidence") or 0.),eid))
    required={eid for eid in unresolved if (core_region_required(entities[eid]) if priority
                    else ensure_core and trusted_core_spatial(entities[eid]))}
    queue=SpatialReviewQueue(candidates,required,max_calls,cfg["batch_size"])
    audit={"protocol":FALLBACK_PROTOCOL,"status":"not_needed",
           "eligible":len(candidates),"eligible_ids":candidates,"unbound_before":len(unresolved),
           "unsupported_ids":sorted(unresolved-supported), "deferred_low_value_ids":sorted(deferred),
           "selected":[],"resolved":[],"updates":{},"errors":[],"not_presented":[],
           "skipped_secondary_ids":sorted(skipped_secondary),"already_attempted_ids":sorted(already_attempted),
           "attempted_signatures":{eid:prior[eid] for eid in already_attempted},
           "requests":0,"api_attempts":0,"cache_hits":0,
           "presented_refs":[],"image_manifest":[],"native_image_refs":[],"max_calls":max_calls}
    def finish():
        audit["selected"]=list(dict.fromkeys(audit["selected"]))
        audit["not_presented"]=sorted(set(audit["not_presented"])-set(audit["selected"]))
        audit.update(queue.metrics(audit["updates"],audit["selected"],audit["requests"],audit["api_attempts"]))
        if priority:
            audit["required_core_ids"]=sorted(required)
            audit["required_core_count"]=len(required)
        audit["mandatory_unsupported_ids"]=sorted(required-supported)
        audit["mandatory_pending_ids"]=sorted(eid for eid in required if entities[eid].get("region") is None)
        audit["selected_count"]=len(audit["selected"])
        audit["resolved_count"]=len(audit["resolved"])
        audit["pending_ids"]=sorted(eid for eid in unresolved if entities[eid].get("region") is None)
        audit["unbound_after"]=len(audit["pending_ids"])
        audit["presented_refs"]=sorted(set(audit["presented_refs"]))
        audit["native_image_refs"]=sorted(set(audit["native_image_refs"]))
        if audit["status"]!="unavailable":
            audit["status"]=("not_needed" if not unresolved else
                             "completed" if not audit["pending_ids"] else
                             "budget_limited" if len(audit["selected"])<len(candidates) and
                             audit["requests"]>=queue.limit else "partial")
        write_json(dest/"audit.json",audit)
        return audit
    if not candidates or not queue.limit:
        return finish()
    try:
        teacher=MappingTeacher("gpt",{**review_settings(config["review"],capture),
            "max_calls_total":queue.limit,"max_output_tokens":min(config["review"]["max_output_tokens"],4096),
            "image_detail":"high"},dest)
    except TeacherError as error:
        audit["status"]="unavailable";audit["errors"].append(str(error))
        return finish()
    for number in range(1,queue.limit+1):
        shown,images={},[]
        scanned=0
        while len(shown)<cfg["batch_size"]:
            eid=queue.pop(number)
            if eid is None:break
            batch=[eid]
            rows,files=render_batch(batch,entities,image_for,dest,number,
                cfg["views_per_entity"]+(2 if priority and eid in queue.retried else 0),
                cfg["context_resolution"],cfg["crop_resolution"],cfg["min_candidate_confidence"],
                start_index=scanned,region_context=data,backfill_missing_views=eid in queue.required)
            scanned+=len(batch)
            audit["not_presented"].extend(eid for eid in batch if eid not in rows)
            shown.update(rows);images.extend(files)
        if not shown:
            break
        audit["selected"].extend(shown)
        audit["presented_refs"].extend(ref for row in shown.values() for ref in row["views"])
        audit["native_image_refs"].extend(o["view"] for row in shown.values()
            for o in row["observations"] if o["image_source"]=="native_detector_rgb")
        audit["image_manifest"].extend(str(p) for p in images)
        context={"scene":data["source"]["scene"],"phase":"object_region_fallback","entities":shown}
        if any(eid in queue.retried for eid in shown):
            context["mandatory_retry"]=True
        write_json(dest/f"request-{number:02d}.json",context)
        try:
            audit["requests"]+=1
            response=teacher.json_request(REGION_FALLBACK_PROMPT,context,images)
            write_json(dest/f"response-{number:02d}.json",response)
            updates,errors=validate_region_fallback(response,shown)
            if errors:
                audit["errors"].append(errors)
                teacher.reject_review(REGION_FALLBACK_PROMPT,context,images)
            else:
                teacher.accept_review(REGION_FALLBACK_PROMPT,context,images,response)
            queue.retry(set(shown)-set(updates))
            for eid,update in updates.items():
                if update["region_id"] is not None:
                    try:
                        record_region_fallback(entities[eid],update)
                    except ValueError as error:
                        audit["errors"].append({eid:str(error)})
                        queue.retry([eid])
                        continue
                    audit["resolved"].append(eid)
                elif priority:
                    # A valid unresolved judgement is included in the final
                    # audit; reserve one retry, rather than resending it at
                    # every later export with the identical spatial evidence.
                    audit["attempted_signatures"][eid]=entities[eid]["region_binding"].get("fallback_signature")
                    queue.retry([eid])
                audit["updates"][eid]=update
        except (TeacherError,OSError,ValueError,TypeError,KeyError,IndexError) as error:
            audit["errors"].append(str(error));queue.retry(shown)
    audit["api_attempts"]=teacher.calls if isinstance(teacher.calls,int) else 0
    audit["cache_hits"]=teacher.cache_hits if isinstance(teacher.cache_hits,int) else 0
    return finish()



def ensure_final_core_regions(data, capture, config, dest, *, image_paths=None, earlier=None):
    """Mandatory final ownership pass, never a second label verification.

    Reuse validated ownership and do not resubmit the same already attempted
    evidence from the early pass. A changed partition or new instance is new
    mandatory work. Missing/insufficient evidence remains explicitly pending.
    """
    if not priority_region_policy(data):
        return {}
    floors=[Floor.load(f) for f in data["floor_maps"]]
    bind_object_regions(data,floors,require_bound=True)
    def image_for(ref):
        if image_paths is not None and ref in image_paths and Path(image_paths[ref]).is_file():
            return image_paths[ref], "native_detector_rgb"
        fid,view=ref.split(":")
        return relpath(capture,data["frames"][fid]["views"][view]["rgb"]), "archived_rgb"
    earlier=earlier if isinstance(earlier,dict) else {}
    audit=run_residual_region_fallback(data,capture,config,dest,settings(config),image_for,0,
        ensure_core=True,attempted_signatures=earlier.get("attempted_signatures",{}))
    bind_object_regions(data,floors,require_bound=True)
    data["source"]["final_core_region_review"]={k:v for k,v in audit.items()
        if k not in {"updates","image_manifest","presented_refs","native_image_refs"}}
    return audit

def compact_label_context(presented):
    """Label review needs pixels and label provenance, not 3D ownership data."""
    result={}
    for eid,row in presented.items():
        result[eid]={k:v for k,v in row.items() if k!="observations"}
        result[eid]["observations"]=[{k:v for k,v in obs.items()
            if k in {"view","category","confidence","native_crop_pixels","source_pixels","image_source"}}
            for obs in row.get("observations",[])]
    return result


@timed("targeted_object_review")
def run_targeted_review(data, capture, config, dest, backend, *, image_paths=None, apply_updates=True, apply_instance_updates=None):
    """Bounded verification, retaining original labels and auditing failures."""
    dest = Path(dest); dest.mkdir(parents=True, exist_ok=True)
    cfg = settings(config)
    def image_for(ref):
        if image_paths is not None and ref in image_paths and Path(image_paths[ref]).is_file():
            return image_paths[ref], "native_detector_rgb"
        fid, view = ref.split(":")
        return relpath(capture, data["frames"][fid]["views"][view]["rgb"]), "archived_rgb"

    # Allocate each stage an explicit reserve in the same bounded total.
    # Unused slots flow forward; retries count as actual API attempts.
    total=cfg["max_calls"]
    # Small explicit test/ablation budgets still support the two-step region
    # workflow. With two slots, a residual ownership conflict takes precedence
    # over category verification; with >=3 slots retain category capacity.
    cat=min(cfg["label_calls"],0 if total==2 else max(1,total//3))
    portal=min(max(0,total-cat-2),cfg["portal_calls"]) if total>=4 else 0
    fallback_min=min(total-cat-portal,cfg["ownership_calls"],max(0,total//3)) if total!=2 else min(1,cfg["ownership_calls"])
    boundary_min=min(total-cat-portal-fallback_min,cfg["boundary_calls"])
    # With one call, category review alone remains usable.
    if total==1:
        cat=total;portal=fallback_min=boundary_min=0
    def phase_cap(key,available):
        return min(available,cfg[key]) if cfg["navigation_focused"] else available
    instance_apply = apply_updates if apply_instance_updates is None else apply_instance_updates
    instance = run_large_instance_review(data,capture,config,dest/"large_instances",image_for,
        max_calls=phase_cap("instance_calls",total-cat-portal-fallback_min-boundary_min),
        apply_updates=instance_apply,ensure_core=cfg["mandatory_spatial_review"]) if backend=="sam31" else {}
    if instance_apply and instance.get("merged") and data.get("floor_maps"):
        bind_object_regions(data,[Floor.load(f) for f in data["floor_maps"]])
    def spent(stage):
        # Mandatory spatial overflow is independent; never consume later
        # ordinary/portal reserves just because an important queue was large.
        return stage.get("ordinary_budget_used",max(stage.get("requests",0),stage.get("api_attempts",0)))
    remaining=max(0,total-spent(instance))
    boundary = run_region_boundary_review(data,capture,config,dest/"region_boundaries",
        image_paths=image_paths,max_calls=phase_cap("boundary_calls",max(0,remaining-cat-portal-fallback_min)),
        ensure_core=cfg["mandatory_spatial_review"]) if backend=="sam31" else {}
    remaining=max(0,remaining-spent(boundary))
    fallback=run_residual_region_fallback(data,capture,config,dest/"object_region_fallback",
        cfg,image_for,phase_cap("ownership_calls",max(0,remaining-cat-portal)),
        ensure_core=cfg["mandatory_spatial_review"]) if backend=="sam31" else {}
    remaining=max(0,remaining-spent(fallback))
    structural=run_portal_review(data,capture,config,dest/"structural_portals",
        image_paths=image_paths,max_calls=min(portal,max(0,remaining-cat))) if backend=="sam31" else {}
    data["source"]["structural_portal_review"]={k:v for k,v in structural.items() if k not in {"selected","updates","errors"}}
    object_calls=phase_cap("label_calls",max(0,remaining-spent(structural))) if backend=="sam31" else max(0,remaining-spent(structural))
    entities = data["semantic"]["entities"]
    deferred={}
    candidates, reasons = review_candidates(entities, backend, cfg, deferred=deferred)
    mandatory=[eid for eid in candidates if mandatory_core_review(entities[eid],backend)]
    mandatory_set=set(mandatory)
    ordinary=[eid for eid in candidates if eid not in mandatory_set]
    mandatory_batches=ceil(len(mandatory)/cfg["batch_size"])
    # One first pass over EVERY mandatory entity, plus at most one retry for
    # missing/invalid verdicts. This capacity is separate from ordinary calls.
    # Never silently truncate the required set at the old shared budget.
    budget = object_calls*cfg["batch_size"]
    chosen = []
    already_verified=[eid for eid,row in entities.items() if backend=="sam31"
                      and row.get("category") in CORE_RISK_REVIEW
                      and row.get("position") is not None and gpt_visual_confirmation(row)
                      and (row.get("region_binding") or {}).get("method") not in
                          {"no_position","no_region_support","ambiguous"}]
    audit = {"protocol": PROTOCOL, "backend": backend, "settings": cfg,
             "risk_categories": list(RISK_CATEGORIES[backend]), "eligible": len(candidates),
             "selected": chosen, "reasons": reasons, "deferred_low_value":deferred, "updates": {}, "errors": [],
             "unreviewed": [], "requests": 0, "status": "not_needed",
             "presented_refs": [], "image_manifest": [], "native_image_refs": [],
             "not_presented": [], "invalid_entities": {}, "cache_hits":0, "api_attempts":0, "budget":budget,
             "region_boundary_review":{k:v for k,v in boundary.items() if k not in {"updates","selected","errors"}},
             "object_region_fallback":{k:v for k,v in fallback.items()
                if k not in {"updates","selected","resolved","errors","image_manifest","presented_refs","native_image_refs","eligible_ids","pending_ids","unsupported_ids","not_presented"}},
             "large_instance_review":{k:v for k,v in instance.items() if k not in {"groups","merged","rejected","uncertain","presented_refs","image_manifest","errors"}},
             "structural_portal_review":{k:v for k,v in structural.items() if k not in {"updates","selected","errors"}},
             "shared_max_calls":cfg["max_calls"],"object_max_calls":object_calls,
             "mandatory_core_review":{"categories":sorted(set(CORE_RISK_REVIEW) |
                    {row["category"] for row in entities.values()
                     if (row.get("vlm_annotation") or {}).get("requires_external_review")}) if backend=="sam31" else [],
                "required_ids":mandatory,"required_count":len(mandatory),
                "already_verified_ids":already_verified,"already_verified_count":len(already_verified),
                "required_by_category":dict(Counter(entities[eid]["category"] for eid in mandatory)),
                "planned_batches":mandatory_batches,"max_calls":mandatory_batches*2,
                "requests":0,"api_attempts":0,"cache_hits":0,"status":"not_needed"},
             "effective_shared_max_calls":cfg["max_calls"]+mandatory_batches*2+
                sum(max(0,s.get("effective_max_calls",0)-s.get("ordinary_max_calls",0))
                    for s in (instance,boundary,fallback)),
             "mandatory_spatial_review":{
                "enabled":backend=="sam31" and cfg["mandatory_spatial_review"],
                "additional_calls_used":sum(s.get("additional_calls_used",0) for s in (instance,boundary,fallback)),
                "pending_instance_ids":instance.get("mandatory_pending_entities",[]),
                "pending_region_ids":fallback.get("mandatory_pending_ids",[]),
                "unsupported_region_ids":fallback.get("mandatory_unsupported_ids",[])},
             "conflict_eligible": sum("credible_label_conflict" in r for r in reasons.values())}
    def finish():
        updated = audit["updates"]
        audit["unreviewed"] = [eid for eid in candidates if eid not in updated]
        audit["counts"] = dict(Counter(r["status"] for r in updated.values()))
        audit["selected_count"] = len(chosen)
        audit["reviewed_count"] = len(updated)
        audit["conflict_reviewed_count"] = sum("credible_label_conflict" in reasons[eid] for eid in updated)
        # These compatibility metrics now describe residual object-level reviews.
        audit["region_boundary_eligible"] = fallback.get("eligible",0)
        audit["region_boundary_selected"] = fallback.get("selected_count",0)
        audit["region_boundary_resolved"] = fallback.get("resolved_count",0)
        audit["presented_count"] = len(audit["image_manifest"])
        audit["unreviewed_count"] = len(audit["unreviewed"])
        audit["total_requests"] = audit["requests"]+boundary.get("requests",0)+fallback.get("requests",0)+instance.get("requests",0)+structural.get("requests",0)
        audit["total_api_attempts"] = audit["api_attempts"]+boundary.get("api_attempts",0)+fallback.get("api_attempts",0)+instance.get("api_attempts",0)+structural.get("api_attempts",0)
        audit["total_cache_hits"] = audit["cache_hits"]+boundary.get("cache_hits",0)+fallback.get("cache_hits",0)+instance.get("cache_hits",0)+structural.get("cache_hits",0)
        required=audit["mandatory_core_review"]
        required["presented_ids"]=sorted(mandatory_set&set(chosen))
        required["presented_count"]=len(required["presented_ids"])
        required["reviewed_ids"]=sorted(mandatory_set&updated.keys())
        required["reviewed_count"]=len(required["reviewed_ids"])
        required["counts"]=dict(Counter(updated[eid]["status"] for eid in required["reviewed_ids"]))
        required["unreviewed_ids"]=[eid for eid in mandatory if eid not in updated]
        required["unreviewed_count"]=len(required["unreviewed_ids"])
        required["missing_image_ids"]=sorted(mandatory_set&set(audit["not_presented"]))
        if mandatory and required["status"]!="unavailable":
            required["status"]="partial" if required["unreviewed_ids"] else "completed"
        audit["selected"]=list(dict.fromkeys(chosen))
        audit["selected_count"]=len(audit["selected"])
        audit["not_presented"]=sorted(set(audit["not_presented"])-set(chosen))
        if candidates and not (object_calls or mandatory_batches):
            audit["status"]="budget_limited"
        elif candidates and audit["status"] != "unavailable":
            audit["status"] = ("partial" if required["unreviewed_ids"] or
                               len(updated)!=len(audit["selected"]) or not chosen or
                               audit["not_presented"] or audit["errors"] else
                               "budget_limited" if len(updated)<len(candidates) else "completed")
        audit["presented_refs"] = sorted(set(audit["presented_refs"])|set(fallback.get("presented_refs",[])))
        audit["image_manifest"].extend(fallback.get("image_manifest",[]))

        audit["native_image_refs"] = sorted(set(audit["native_image_refs"])|set(fallback.get("native_image_refs",[])))
        if instance:
            summary={k:v for k,v in instance.items() if k not in {"groups","rejected_rows","presented_refs","image_manifest"}}
            data["source"]["large_instance_review"]=summary
            audit["presented_refs"]=sorted(set(audit["presented_refs"])|set(instance["presented_refs"]))
            audit["image_manifest"].extend(instance["image_manifest"])
        spatial=audit["mandatory_spatial_review"]
        remaining_ids=set(entities)-{eid for eid,r in updated.items() if r["status"]=="rejected"}
        spatial["pending_instance_ids"]=[eid for eid in spatial["pending_instance_ids"]
                                         if eid in remaining_ids]
        spatial["pending_region_ids"]=[eid for eid in spatial["pending_region_ids"]
                                       if eid in remaining_ids]
        spatial["status"]=("disabled" if not spatial["enabled"] else
                           "partial" if spatial["pending_instance_ids"] or spatial["pending_region_ids"] else "completed")
        write_json(dest/"audit.json", audit)
        return audit
    def review_stage(ids, max_calls, root, *, required=False):
        if not ids or not max_calls:
            return
        root.mkdir(parents=True,exist_ok=True)
        metric=audit["mandatory_core_review"] if required else None
        teacher_cfg = {**review_settings(config["review"],capture), "max_calls_total": max_calls,
                       "max_output_tokens": min(config["review"]["max_output_tokens"], 4096),
                       "image_detail":"high"}
        try:
            teacher = MappingTeacher("gpt", teacher_cfg, root)
        except TeacherError as error:
            if metric is not None:
                metric["status"]="unavailable"
            audit["status"]="unavailable"
            audit["errors"].append(str(error))
            return
        # The required queue is never limited by the normal 3-call quota.
        # A retry covers only required IDs with usable images but no valid
        # verdict, not those honestly judged uncertain.
        first_pass=ceil(len(ids)/cfg["batch_size"]) if required else max_calls
        queue=deque(ids)
        for number in range(1,max_calls+1):
            if required and number==first_pass+1:
                queue=deque(eid for eid in ids if eid in chosen and eid not in audit["updates"])
            presented,images={},[]
            scanned=0
            while queue and len(presented)<cfg["batch_size"]:
                batch=[queue.popleft() for _ in range(min(len(queue),cfg["batch_size"]-len(presented)))]
                rows,files=render_batch(batch,entities,image_for,root,number,cfg["views_per_entity"],
                    cfg["context_resolution"],cfg["crop_resolution"],cfg["min_candidate_confidence"],start_index=scanned,
                    backfill_missing_views=required)
                scanned+=len(batch)
                audit["not_presented"].extend(eid for eid in batch if eid not in rows)
                presented.update(rows);images.extend(files)
            if not presented:
                # A required first pass may exhaust the queue early when
                # archived images are absent; still allow its retry pass.
                if required and number<first_pass:
                    continue
                if required and number==first_pass:
                    continue
                break
            chosen.extend(presented)
            audit["presented_refs"].extend(ref for row in presented.values() for ref in row["views"])
            audit["native_image_refs"].extend(o["view"] for row in presented.values()
                for o in row["observations"] if o["image_source"]=="native_detector_rgb")
            audit["image_manifest"].extend(str(p) for p in images)
            context={"scene":data["source"]["scene"],"entities":compact_label_context(presented) if cfg["navigation_focused"] else presented}
            # A distinct retry context prevents an invalid cached response
            # from being reused for the same mandatory batch.
            if required:
                context["review_scope"]="mandatory_core_landmarks"
                if number>first_pass:
                    context["mandatory_retry"]=True
            write_json(root/f"request-{number:02d}.json",context)
            try:
                audit["requests"]+=1
                if metric is not None: metric["requests"]+=1
                response=teacher.json_request(PROMPT,context,images)
                write_json(root/f"response-{number:02d}.json",response)
                updates,errors=validate_response_partial(response,presented)
                if errors:
                    if apply_updates:
                        for eid in errors.keys() & presented.keys():
                            entities[eid]["requires_gpt_confirmation"]=True
                    audit["errors"].append(f"{root.name} batch {number}: {errors}")
                    audit["invalid_entities"].update({eid:error for eid,error in errors.items() if eid in presented})
                    teacher.reject_review(PROMPT,context,images)
                else:
                    teacher.accept_review(PROMPT,context,images,response)
            except (TeacherError,OSError,ValueError,TypeError,KeyError,IndexError) as error:
                audit["errors"].append(f"{root.name} batch {number}: {error}")
                continue
            for eid, update in updates.items():
                row = entities[eid]
                audit["invalid_entities"].pop(eid,None)
                audit["updates"][eid] = {**update, "category": row["category"],
                                          "detector_confidence": row.get("confidence")}
                if not apply_updates:
                    continue
                if update["status"] == "rejected":
                    del entities[eid]
                else:
                    row.update(status=update["status"], review_evidence=update["evidence_refs"],
                               semantic_source="gpt_targeted_object_review",
                               gpt_object_review=update["status"])
                    if update["status"] == "confirmed":
                        row["requires_gpt_confirmation"] = False
        calls=teacher.calls if isinstance(teacher.calls,int) else 0
        hits=teacher.cache_hits if isinstance(teacher.cache_hits,int) else 0
        audit["api_attempts"]+=calls
        audit["cache_hits"]+=hits
        if metric is not None:
            metric["api_attempts"]=calls
            metric["cache_hits"]=hits
    review_stage(mandatory,mandatory_batches*2,dest/"mandatory_core",required=True)
    review_stage(ordinary,object_calls,dest)
    return finish()

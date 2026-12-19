"""Review rendered geometry first; native RGB-D only fills uncovered landmarks.

This is deliberately a navigation-landmark proximity/coverage *filter*, not identity proof. Raw
native masks are never destroyed or unioned into rendered geometry.
"""
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from time import perf_counter
import tempfile

import numpy as np
from scipy.spatial import cKDTree

from ..io import file_digest, write_json
from ..pipeline.mask_graph_fusion import observation_domain
from ..pipeline.point_landmarks import point_only
from ..pipeline.surface_voxels import GRAPH_FIELD, GRAPH_VOXEL_M, decode_surface, voxel_centers
from .identity_containment import IDENTITY_CONTAINMENT, contained
from .near_identity_premerge import native_glass_protected
from .mask_identity import all_masks_covered, same_frame_conflict
from .local_category_agreement import same_carrier_names
from .pre_review_geometry import cells, safe, _link_evidence
from ..mapping.object_vocabulary import normalize_label, known_object_category
from ..mapping.official_object_terms import FINE_OBJECT_PARENTS, OFFICIAL_FAMILY_HINTS

PROTOCOL = "confirmed_render_compatible_union_bidirectional_v11"
LEGACY_PROTOCOLS = ("confirmed_render_open_gpt_bidirectional_surface_dedup_v9",
                    "confirmed_render_vocab_all_source_hard_surface_dedup_v8",
                    "confirmed_render_vocab_all_source_post_review_dedup_v7",
                    "confirmed_render_vocab_point_position_surface_post_review_native_supplement_v6",
                    "confirmed_render_union_native_supplement_v1",
                    "confirmed_render_position_union_native_supplement_v2",
                    "confirmed_render_semantic_position_union_native_supplement_v3",
                    "confirmed_render_vocab_position_surface_native_supplement_v4",
                    "confirmed_render_vocab_position_surface_post_review_native_supplement_v5")
# Generic fixture descriptions can denote any of these specific lights.
# This relation is local to native position filtering: do not equate
# different specific light types or change the global review vocabulary.
_LIGHT_FIXTURE_TYPES = frozenset(("lamp","ceiling light","pendant light",
    "chandelier","wall lamp","floor lamp","table lamp"))
# Direct broad/specific names from the existing core/detail inventory that
# can describe the same carrier. This is NOT the full navigation retrieval
# hierarchy: do not use transitive closure or equate distinct siblings/parts.
_POSITION_FINE_CHILDREN = frozenset((
    "armchair","bar stool","ottoman","coffee table","dining table","nightstand",
    "side table","dresser","wardrobe","bookshelf","vanity","floor lamp",
    "table lamp","wall lamp","painting","poster","cushion","bath mat",
    "doormat","shower curtain","bathrobe","coatrack","potted plant",
    "bunk bed","recliner","rocking chair","office chair","dining chair",
    "towel rack","radiator","wall clock","alarm clock","step stool"))
_POSITION_OFFICIAL_CHILDREN = frozenset((
    "ceiling light","runner carpet","mat","coffee grinder","electric grill",
    "paper towel roll","paper towel dispenser","tape dispenser","wine rack",
    "spice rack"))
_POSITION_VOCAB_PAIRS = frozenset(
    frozenset((child,parent))
    for mapping,allowed in ((FINE_OBJECT_PARENTS,_POSITION_FINE_CHILDREN),
                            (OFFICIAL_FAMILY_HINTS,_POSITION_OFFICIAL_CHILDREN))
    for child,parent in mapping.items() if child in allowed)
# Explicitly distinct object parts must not become position aliases via legacy
# instruction-oriented lookup (e.g. headboard -> bed).
_POSITION_PART_NAMES = frozenset(("picture frame","photo frame","headboard",
    "footboard","bed frame","bedframe","bed canopy","tabletop","drawer",
    "drawers","curtain rod","shower curtain rod","closet rod"))
POSITION_DISTANCE_M = .75
POINT_POSITION_DISTANCE_M = .15
COVERAGE_DISTANCE_M = .10
WORK_KEYS = ("calls","cache_hits","gpt_calls","gpt_cache_hits","input_tokens","output_tokens","seconds")

def _raw_ids(eid,row):
    return {eid}|set(row.get("merged_entity_ids",[]) or [])

def _position_category_match(a,b):
    """Match vocabulary aliases and direct same-carrier relations only."""
    if not a or not b:
        return False
    a,b=normalize_label(a),normalize_label(b)
    if not a or not b:
        return False
    if a==b:
        return True
    if a in _POSITION_PART_NAMES or b in _POSITION_PART_NAMES:
        return False
    ca=known_object_category(a,strip_modifiers=False) or a
    cb=known_object_category(b,strip_modifiers=False) or b
    if ca in _POSITION_PART_NAMES or cb in _POSITION_PART_NAMES:
        return False
    return (ca==cb or same_carrier_names(ca,cb)
        or frozenset((ca,cb)) in _POSITION_VOCAB_PAIRS
        or (ca=="light fixture" and cb in _LIGHT_FIXTURE_TYPES)
        or (cb=="light fixture" and ca in _LIGHT_FIXTURE_TYPES)
        or (a=="light fixture" and b in _LIGHT_FIXTURE_TYPES)
        or (b=="light fixture" and a in _LIGHT_FIXTURE_TYPES))


def _surface_category_match(a,b):
    """Geometry-only carrier aliases, never a 75cm position equivalence.

    A shower head and the shower fixture may describe the same installed
    carrier; require actual surface coverage, not proximity alone.
    """
    return (_position_category_match(a,b) or
            frozenset((normalize_label(a),normalize_label(b)))==frozenset(("shower","shower head")))


def _confirmed_surface_cells(row, *, hard=False):
    """Collect valid retained measured surfaces of an already reviewed object.

    Multiple masks from one frame are allowed here: they were not suitable
    for pre-review mask inheritance, but they do not invalidate the confirmed
    physical landmark as a reference for coverage. For final hard dedup,
    use all retained measured voxels including optical-risk observations.
    Never synthesize a point landmark surface or use pending geometry.
    """
    if point_only(row) or row.get("experimental_geometry_pending"):
        return set()
    return set().union(*(decode_surface(o["values"].get(GRAPH_FIELD) or "")
        for o in row.get("attributes",[])
        if hard or (not o["values"].get("possible_reflection")
        and not o["values"].get("possible_reflection_hint")
        and len(o["values"].get("polygon") or [])>=3)))


def _position(row, *, confirmed_point=False):
    """Use a finite measured world XYZ; no surface-connectivity requirement."""
    if row.get("experimental_geometry_pending") or not row.get("attributes"):
        return None
    if not confirmed_point and any(o["values"].get("possible_reflection") or
           o["values"].get("possible_reflection_hint") for o in row["attributes"]):
        return None
    try:
        p=np.asarray(row.get("position"),dtype=float)
    except (TypeError,ValueError):
        return None
    return p if p.shape==(3,) and np.isfinite(p).all() else None


def _optical_risk(row):
    # Broad category names (table, cabinet, vase) are NOT material evidence.
    return any(o["values"].get("material_hint") in ("glass","transparent_plastic","specular")
               or o["values"].get("possible_reflection")
               or o["values"].get("possible_reflection_hint")
               for o in row.get("attributes",[]))


def _confirmed(row):
    v=row.get("vlm_annotation",{})
    return (v.get("status")=="confirmed" and not v.get("requires_external_review")
            and not v.get("issues") and not v.get("suspect_refs")
            and not row.get("experimental_geometry_pending") and bool(row.get("category")))


def plan_within_source(rows, blocked=()):
    """Final-label deduplication without a 75cm same-source position rule.

    Retain a fixed confirmed carrier and never average coordinates or invent
    geometry. Final compatible-label 10cm/80% surface coverage is a hard
    suppression rule, independent of material, reflection and old vetoes.
    Distinct evidence still gates the weaker mask/point routes.
    """
    veto={frozenset(p) for p in blocked if len(p)==2}
    records={}
    for eid,row in rows.items():
        domain=observation_domain(row)
        if domain not in ("simulator","original") or not _confirmed(row):
            continue
        ps=_confirmed_surface_cells(row,hard=True)
        xyz=voxel_centers(ps,GRAPH_VOXEL_M) if len(ps)>=12 else None
        records[eid]={"domain":domain,"point":point_only(row),"pos":_position(row),
                      "risk":_optical_risk(row),"ids":_raw_ids(eid,row),
                      "n":len(ps),"xyz":xyz,"tree":cKDTree(xyz) if xyz is not None else None,
                      "lo":xyz.min(0) if xyz is not None else None,
                      "hi":xyz.max(0) if xyz is not None else None}
    def conflicts(a,b):
        return (any(frozenset((x,y)) in veto for x in records[a]["ids"] for y in records[b]["ids"])
                or same_frame_conflict(rows[a],rows[b]))

    def hard_surface(a,b):
        x,y=records[a],records[b]
        if (x["domain"]!=y["domain"] or not _surface_category_match(rows[a]["category"],rows[b]["category"])
                or x["tree"] is None or y["tree"] is None):
            return None
        if np.linalg.norm(np.maximum(0.,np.maximum(x["lo"]-y["hi"],y["lo"]-x["hi"])))>COVERAGE_DISTANCE_M+1e-8:
            return None
        n=int(np.count_nonzero(y["tree"].query(x["xyz"],k=1)[0]<=COVERAGE_DISTANCE_M+1e-8))
        if not contained(n,x["n"]):
            return None
        return {"reason":"same_source_surface_coverage","coverage_fraction":n/x["n"]}

    def weak(a,b):
        x,y=records[a],records[b]
        if (x["domain"]!=y["domain"] or not _position_category_match(rows[a]["category"],rows[b]["category"])
                or conflicts(a,b)):
            return None
        if all_masks_covered(rows[a],rows[b]):
            return {"reason":"same_source_mask_identity"}
        if x["point"] or y["point"]:
            if x["pos"] is not None and y["pos"] is not None:
                d=float(np.linalg.norm(x["pos"]-y["pos"]))
                if d<=POINT_POSITION_DISTANCE_M+1e-8:
                    return {"reason":"same_source_point_position","position_distance_m":d}
        return None

    # Compute both directed coverages once. Prefer the larger measured
    # carrier, then cleaner geometry and more views. A carrier stays fixed;
    # no inferred transitive identity or arbitrary ambiguous-candidate veto.
    order=sorted(records,key=lambda eid:(records[eid]["point"],-records[eid]["n"],
                 records[eid]["risk"],-len(rows[eid].get("attributes",[])),eid))
    incoming=defaultdict(dict)
    for i,a in enumerate(order):
        for b in order[i+1:]:
            for donor,carrier in ((a,b),(b,a)):
                d=hard_surface(donor,carrier)
                if d is not None:
                    incoming[carrier][donor]=d
    filtered={};fixed=set();members=defaultdict(list)
    # Prefer fixed direct carriers with many measured cells. If only the
    # reverse direction meets 80%, that direction is also eligible.
    for b in order:
        if b in filtered:
            continue
        donors={a:d for a,d in incoming[b].items() if a not in filtered and a not in fixed}
        if not donors:
            continue
        fixed.add(b)
        for a,d in donors.items():
            filtered[a]={**d,"reference":b,"source_domain":records[a]["domain"]}
            members[b].append(a)
    # Preserve existing point/mask behavior for everything not resolved by
    # hard surface coverage. Never remove a fixed hard-surface carrier.
    survivors=[]
    for a in order:
        if a in filtered:
            continue
        if a in fixed:
            survivors.append(a)
            continue
        options=[]
        for b in survivors:
            d=weak(a,b)
            if d is not None and not any(conflicts(a,c) for c in members[b]):
                options.append((b,d))
        if len(options)!=1:
            survivors.append(a)
            continue
        b,d=options[0]
        filtered[a]={**d,"reference":b,"source_domain":records[a]["domain"]}
        members[b].append(a)
    return {"filtered":filtered,"before":len(rows),"after":len(rows)-len(filtered),
            "reason_counts":dict(Counter(d["reason"] for d in filtered.values())),
            "gpt_calls":0}


def _stage_distinct(audit):
    # Reuse existing visual distinct verdicts, including non-edge members
    # of previously validated identity partitions.
    from .cross_category_review import distinct_endpoints
    out=set()
    review=audit.get("cross_category_review") or {}
    if all(k in review for k in ("pairs","verdicts","coverage")):
        out.update(distinct_endpoints(review))
    review=audit.get("cross_source_identity_review") or {}
    for pid,p in review.get("pairs",{}).items():
        if review.get("coverage",{}).get(pid) and review.get("verdicts",{}).get(pid,{}).get("relation")=="distinct":
            out.add(frozenset((p["target"],p["reference"])))
    for g in review.get("groups",{}).values():
        objects=g.get("partition",{}).get("objects",[])
        for i,group in enumerate(objects):
            for other in objects[i+1:]:
                out.update(frozenset((a,b)) for a in group["members"] for b in other["members"])
    return out


def plan_native_coverage(native_rows, rendered_rows, proposals, blocked=(), *, post_review=False):
    """Filter native duplicates by compatible-name XYZ proximity, then surface coverage.

    Position matching requires only a reliable finite center and a matching
    or compatible category; no overlap requirement. Any pair involving a
    point landmark uses the smaller 15cm XYZ threshold. Native point
    landmarks, including glass points, use only this semantic position route.
    Broad non-point furniture protection applies before semantic review.
    After review material-risk centers cannot alone trigger a 75cm removal.
    Use only compatible rendered surfaces in both passes. A nearby counter
    must not erase a sink before independent semantic review.
    After review compatible-label 10cm/80% coverage is a hard rule: optical
    flags, historical distinct vetoes and extra observations do not block it.
    Neither route
    modifies the confirmed rendered geometry or sends duplicate images to GPT.
    After semantic review, both sides use their confirmed labels and retained
    measured surfaces. Only semantically compatible surfaces may cover a
    confirmed native object; a different known object is not a duplicate.
    """
    veto={frozenset(p) for p in blocked if len(p)==2}
    def distinct(a,b):
        return any(frozenset((x,y)) in veto for x in a for y in b)
    refs={}
    restored_surface_refs=[]
    position_refs=defaultdict(list)
    for eid,row in sorted(rendered_rows.items()):
        v=row.get("vlm_annotation",{})
        if (observation_domain(row)!="simulator"
                or v.get("status")!="confirmed" or v.get("requires_external_review")
                or v.get("issues") or v.get("suspect_refs") or not row.get("category")):
            continue
        label=normalize_label(row["category"])
        p=_position(row,confirmed_point=post_review)
        raw=_raw_ids(eid,row)
        if label and p is not None:
            position_refs[label].append((eid,p,raw,point_only(row),_optical_risk(row)))
        ps=_confirmed_surface_cells(row,hard=post_review)
        if len(ps)<12:
            continue
        xyz=voxel_centers(ps,GRAPH_VOXEL_M)
        refs[eid]=(cKDTree(xyz),xyz.min(0),xyz.max(0),raw,label,xyz)
        if not safe(row):
            restored_surface_refs.append(eid)
    filtered={};decisions={};protected=[]
    for eid,row in sorted(native_rows.items()):
        label=row.get("category") if post_review else proposals.get(eid,{}).get("proposed_category")
        if observation_domain(row)!="original":
            decisions[eid]={"reason":"not_native"};continue
        native_point=point_only(row)
        if not post_review and not native_point and native_glass_protected(row,label):
            protected.append(eid)
            decisions[eid]={"reason":"protected_glass_or_point"};continue
        if post_review:
            v=row.get("vlm_annotation",{})
            if (v.get("status")!="confirmed" or v.get("requires_external_review")
                    or v.get("issues") or v.get("suspect_refs") or not label):
                decisions[eid]={"reason":"unconfirmed_or_unresolved_native"};continue
        # Before review use the detector proposal; afterwards use the final
        # semantic label (no new semantic model call).
        # A matching confirmed simulator landmark is enough for ordinary
        # navigation landmarks, even when their measured surfaces are disjoint.
        raw=_raw_ids(eid,row)
        p=_position(row,confirmed_point=post_review)
        matches=[]
        if p is not None and label:
            native_label=normalize_label(label)
            for rendered_label,entries in position_refs.items():
                if not _position_category_match(native_label,rendered_label):
                    continue
                for ref,q,ref_raw,reference_point,reference_risk in entries:
                    # Preserve the 75cm hard filter across sources for ordinary
                    # objects. Optical-risk centers alone are not reliable;
                    # measured surfaces still enter the coverage fallback.
                    if post_review and not (native_point or reference_point) and (_optical_risk(row) or reference_risk):
                        continue
                    threshold=POINT_POSITION_DISTANCE_M if native_point or reference_point else POSITION_DISTANCE_M
                    distance=float(np.linalg.norm(p-q))
                    if distance<=threshold+1e-8:
                        matches.append((distance,ref,distinct(raw,ref_raw),rendered_label,threshold,reference_point))
        if any(blocked_pair for _,_,blocked_pair,_,_,_ in matches):
            decisions[eid]={"reason":"explicit_distinct_evidence",
                            "position_distinct_ids":sorted(ref for _,ref,b,_,_,_ in matches if b)}
            if not post_review or native_point:
                continue
            # A distinct position match does not veto the final hard
            # compatible-label surface rule.
            matches=[]
        if matches:
            distance,ref,_,rendered_label,threshold,reference_point=min(matches)
            d={"reason":"covered_by_same_category_position",
               "position_distance_m":distance,"position_distance_threshold_m":threshold,
               "native_point_landmark":native_point,"reference_point_landmark":reference_point,
               "matched_category":rendered_label,
               "native_proposed_category":native_label,
               "position_category_match":"exact" if native_label==rendered_label else "compatible",
               "covering_rendered_ids":[ref],"position_matching_ids":sorted(r for _,r,_,_,_,_ in matches)}
            filtered[eid]=d
            decisions[eid]=d
            continue
        # Point-only landmarks have no measured object extent. Do not let
        # the ordinary surface fallback or the 75cm threshold erase them.
        if native_point:
            decisions[eid]={"reason":"unmatched_point_landmark" if p is not None else "unreliable_point_position",
                            "position_distance_threshold_m":POINT_POSITION_DISTANCE_M}
            continue
        if post_review:
            ps=_confirmed_surface_cells(row,hard=True)
        else:
            if not safe(row):
                decisions[eid]={"reason":"unreliable_geometry"};continue
            ps=cells(row)
        if len(ps)<12:
            decisions[eid]={"reason":"insufficient_measured_surface"};continue
        ordered=sorted(ps)
        xyz=voxel_centers(ordered,GRAPH_VOXEL_M)
        lo,hi=xyz.min(0),xyz.max(0)
        covered=np.zeros(len(ordered),dtype=bool)
        contributors={}
        # A known distinct rendered identity is not a valid covering surface.
        # If any nearby candidate is explicitly distinct, retain the native
        # candidate rather than allowing another neighbor to erase it.
        distinct_near=False
        reverse_matches={}
        native_tree=cKDTree(xyz) if post_review else None
        for ref,(tree,rlo,rhi,ref_raw,ref_label,ref_xyz) in refs.items():
            if not _surface_category_match(label,ref_label):
                continue
            if np.linalg.norm(np.maximum(0.,np.maximum(lo-rhi,rlo-hi)))>COVERAGE_DISTANCE_M+1e-8:
                continue
            matched=tree.query(xyz,k=1)[0]<=COVERAGE_DISTANCE_M+1e-8
            n=int(np.count_nonzero(matched))
            if not n:
                continue
            if distinct(raw,ref_raw):
                distinct_near=True
                if not post_review:
                    continue
            covered|=matched
            contributors[ref]=n
            if post_review:
                rev=int(np.count_nonzero(native_tree.query(ref_xyz,k=1)[0]<=COVERAGE_DISTANCE_M+1e-8))
                if contained(rev,len(ref_xyz)):
                    reverse_matches[ref]=rev/len(ref_xyz)
        n=int(np.count_nonzero(covered))
        matched_cells={c for c,ok in zip(ordered,covered) if ok}
        unsupported=[o["frame"] for o in row["attributes"]
                     if not (decode_surface(o["values"].get(GRAPH_FIELD) or "") & matched_cells)
                     and (not post_review or (not o["values"].get("possible_reflection")
                         and not o["values"].get("possible_reflection_hint")
                         and len(o["values"].get("polygon") or [])>=3
                         and decode_surface(o["values"].get(GRAPH_FIELD) or "")))]
        d={"surface_voxels":len(ps),"covered_voxels":n,"coverage_fraction":n/len(ps),
           "covering_rendered_ids":sorted(contributors),
           "per_reference_matched_voxels":contributors,"unsupported_refs":unsupported}
        if reverse_matches and post_review and not contained(n,len(ps)):
            ref=max(reverse_matches,key=lambda eid:(reverse_matches[eid],contributors[eid],eid))
            d.update(reason="covered_by_confirmed_rendered_reverse_surface",
                     covering_rendered_ids=[ref],reverse_coverage_fraction=reverse_matches[ref])
            filtered[eid]=d
        elif distinct_near and not post_review:
            d["reason"]="explicit_distinct_evidence"
        elif not contained(n,len(ps)):
            d["reason"]="explicit_distinct_evidence" if distinct_near else "uncovered_surface"
        elif unsupported and not post_review:
            d["reason"]="unsupported_observation"
        else:
            d["reason"]="covered_by_confirmed_rendered_union"
            if post_review and len(contributors)==1 and not distinct_near and not unsupported:
                d["identity_policy"]="single_confirmed_reference"
            filtered[eid]=d
        decisions[eid]=d
    return {"protocol":PROTOCOL,"phase":"post_review" if post_review else "pre_review",
            "distance_threshold_m":COVERAGE_DISTANCE_M,
            "position_distance_threshold_m":POSITION_DISTANCE_M,
            "point_position_distance_threshold_m":POINT_POSITION_DISTANCE_M,
            "identity_containment":IDENTITY_CONTAINMENT,
            "rendered_reference_count":len(refs),
            "restored_rendered_surface_reference_count":len(restored_surface_refs),
            "restored_rendered_surface_reference_ids":restored_surface_refs,
            "rendered_position_reference_count":sum(map(len,position_refs.values())),
            "position_filtered_count":sum(d["reason"]=="covered_by_same_category_position" for d in filtered.values()),
            "position_compatible_filtered_count":sum(d.get("position_category_match")=="compatible" for d in filtered.values()),
            "point_position_filtered_count":sum(d.get("position_distance_threshold_m")==POINT_POSITION_DISTANCE_M for d in filtered.values()),
            "surface_filtered_count":sum(d["reason"] in ("covered_by_confirmed_rendered_union",
                "covered_by_confirmed_rendered_reverse_surface") for d in filtered.values()),
            "native_before":len(native_rows),
            "native_after":len(native_rows)-len(filtered),"filtered":filtered,
            "protected_native_glass_ids":protected,"decisions":decisions,
            "reason_counts":dict(Counter(d["reason"] for d in decisions.values()))}

def subset_frozen(frozen, ids):
    ids=set(ids)
    if not ids<=set(frozen["instances"]):
        raise ValueError("incremental review subset has unknown IDs")
    return {**frozen,"instances":{eid:r for eid,r in frozen["instances"].items() if eid in ids},
            "evidence":{eid:r for eid,r in frozen["evidence"].items() if eid in ids}}

def write_subset(frozen, ids, source_path, output):
    output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    root=Path(tempfile.mkdtemp(prefix="frozen_subset-",dir=output))
    stage=subset_frozen(frozen,ids)
    for rec in stage["evidence"].values():
        _link_evidence(rec,Path(source_path).resolve().parent,root)
    path=root/"frozen_instances.json"
    write_json(path,stage)
    return path

def _empty_audit():
    return {"objects":{},"counts":{},"model":"none","unresolved":[],"missing_images":[],
            "gpt_status":"not_needed",**{k:0 for k in WORK_KEYS}}

def _stage_work(audit):
    total=audit.get("pre_review_cross_source_total_work",{})
    return {k:total.get(k,audit.get(k,0)) for k in WORK_KEYS}

def annotate_incremental(path, output, config, *, worker_factory, identity=None):
    from .instance_labeler import annotate, apply_labels, load_frozen, annotation_settings_sha256
    from .landmark_mapping import proposed_label_evidence
    path,output=Path(path).resolve(),Path(output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    frozen=load_frozen(path,identity=identity)
    if any(frozen.get("metadata",{}).get(k) for k in
           ("pre_review_geometry","pre_review_cross_source")):
        raise ValueError("native incremental review needs the original source-frozen instances")
    started=perf_counter()
    rows=frozen["instances"]
    sim_ids=sorted(eid for eid,row in rows.items() if observation_domain(row)=="simulator")
    native_ids=sorted(set(rows)-set(sim_ids))
    stage_cfg=deepcopy(config)
    stage_cfg.setdefault("instance_labeling",{})["native_incremental_supplement"]=False
    print(f"Render-first review: {len(sim_ids)} rendered candidates; "
          f"{len(native_ids)} native/mixed candidates deferred",flush=True)
    def run_stage(ids,name):
        if not ids:
            return _empty_audit()
        dest=output/name
        stage_path=write_subset(frozen,ids,path,dest)
        return annotate(stage_path,dest,stage_cfg,worker_factory=worker_factory,identity=identity)
    sim_audit=run_stage(sim_ids,"rendered_review")
    rendered=apply_labels(subset_frozen(frozen,sim_ids),sim_audit)
    native_rows={eid:rows[eid] for eid in native_ids}
    proposals={eid:proposed_label_evidence(row) for eid,row in native_rows.items()}
    blocked=frozen.get("metadata",{}).get("spatial_audit",{}).get("blocked_distinct_pairs",[])
    coverage=plan_native_coverage(native_rows,rendered,proposals,blocked)
    coverage.update(source_frozen_instances=str(path),source_sha256=file_digest(path),
                    rendered_confirmed_count=len(rendered))
    keep=sorted(set(native_ids)-set(coverage["filtered"]))
    write_json(output/"native_incremental_coverage_audit.json",coverage)
    print(f"Native incremental coverage: {len(native_ids)} -> {len(keep)} "
          f"({coverage['position_filtered_count']} semantic-position (ordinary {POSITION_DISTANCE_M:g}m, point {POINT_POSITION_DISTANCE_M:g}m), including {coverage['position_compatible_filtered_count']} compatible-name and {coverage['point_position_filtered_count']} point-pair matches; "
          f"{coverage['surface_filtered_count']} additional surface-covered; "
          f"{coverage['restored_rendered_surface_reference_count']} restored confirmed surface references; "
          f"{len(coverage['protected_native_glass_ids'])} protected)",flush=True)
    native_audit=run_stage(keep,"native_supplement_review")
    # Reuse the final semantic labels and repaired geometry. The first pass
    # cannot match SAM mistakes such as dishwasher -> oven. Do not request a
    # further teacher verdict or modify either stage's original audit.
    native_confirmed=apply_labels(subset_frozen(frozen,keep),native_audit)
    final_blocked=set(frozenset(p) for p in blocked if len(p)==2)
    final_blocked.update(_stage_distinct(sim_audit))
    final_blocked.update(_stage_distinct(native_audit))
    within=plan_within_source({**rendered,**native_confirmed},final_blocked)
    if config.get("mapping", {}).get("directional_bindings"):
        from .directional_bindings import inherited_views
        write_json(output / "directional-views.json", inherited_views({**rendered, **native_confirmed}, within))
    within_ids=set(within["filtered"])
    rendered_final={eid:r for eid,r in rendered.items() if eid not in within_ids}
    native_final={eid:r for eid,r in native_confirmed.items() if eid not in within_ids}
    write_json(output/"within_source_post_review_dedup_audit.json",within)
    post_coverage=plan_native_coverage(native_final,rendered_final,{},final_blocked,post_review=True)
    post_coverage["within_source_dedup"]=within
    print(f"Same-source post-review dedup: {within['before']} -> {within['after']} (no model calls)",flush=True)
    write_json(output/"native_post_review_dedup_audit.json",post_coverage)
    print(f"Native post-review dedup: {len(native_confirmed)} -> {post_coverage['native_after']} "
          f"({post_coverage['position_filtered_count']} semantic-position, including {post_coverage['point_position_filtered_count']} point-pair matches; "
          f"{post_coverage['surface_filtered_count']} compatible surface-covered; "
          f"{len(post_coverage['protected_native_glass_ids'])} protected; no model calls)",flush=True)
    stages=[{"name":"rendered","source_ids":sim_ids,"audit":sim_audit},
            {"name":"native","source_ids":keep,"audit":native_audit}]
    objects={}
    for stage in stages:
        overlap=set(objects)&set(stage["audit"]["objects"])
        if overlap:
            raise ValueError("incremental stage instance ID collision")
        objects.update(stage["audit"]["objects"])
    # Coverage is not a semantic verdict. Keep an explicit rejected audit
    # record, but never pass these IDs through the semantic exporter.
    for eid,d in coverage["filtered"].items():
        objects[eid]={"status":"rejected","category":None,"review_stage":"native_coverage",
                      "issues":[],"suspect_refs":[],"requires_external_review":False,
                      "coverage_filtered":True,"covering_rendered_ids":d["covering_rendered_ids"],
                      "coverage_filter_reason":d["reason"],
                      **({"position_distance_m":d["position_distance_m"]} if "position_distance_m" in d else {})}
    # Keep the original confirmed verdict in the native stage; the composite
    # view records final-map suppression separately from semantic rejection.
    for eid,d in post_coverage["filtered"].items():
        original=objects.get(eid,{"status":"confirmed","category":native_confirmed[eid]["category"]})
        objects[eid]={**original,"status":"rejected","category":None,
                      "semantic_status":original["status"],"semantic_category":original["category"],
                      "review_stage":"native_post_review_dedup","post_review_duplicate":True,
                      "covering_rendered_ids":d["covering_rendered_ids"],
                      "coverage_filter_reason":d["reason"],
                      **({"position_distance_m":d["position_distance_m"]} if "position_distance_m" in d else {})}
    for eid,d in within["filtered"].items():
        original=objects.get(eid,{"status":"confirmed","category":(rendered.get(eid) or native_confirmed[eid])["category"]})
        objects[eid]={**original,"status":"rejected","category":None,
                      "semantic_status":original["status"],"semantic_category":original["category"],
                      "review_stage":"within_source_post_review_dedup","post_review_duplicate":True,
                      "covering_instance_ids":[d["reference"]],"coverage_filter_reason":d["reason"]}
    # Keep the normal audit surface for callers. Stage-specific reports retain
    # their exact repair/identity lineage for independent replay.
    audit={**(sim_audit if sim_ids else native_audit)}
    for key in ("pre_review_geometry","pre_review_cross_source",
                "pre_review_cross_source_attempts","pre_review_cross_source_total_work",
                "pre_review_cross_source_restored_ids"):
        audit.pop(key,None)
    for key in ("identity_merges","observation_repairs","mixed_recovery_parents",
                "mixed_instance_recovery","local_verdicts","primary_local_verdicts",
                "gpt_verdicts","proposed_labels","errors","gpt_required_reasons"):
        audit[key]={eid:v for a in (sim_audit,native_audit) for eid,v in a.get(key,{}).items()}
    for key in ("unresolved","missing_images","gpt_required_ids","gpt_unreviewed_ids"):
        audit[key]=sorted(set(sim_audit.get(key,[]))|set(native_audit.get(key,[])))
    for key in WORK_KEYS:
        audit[key]=sum(_stage_work(a)[key] for a in (sim_audit,native_audit))
    audit["online_semantic_reuse_ids"]=sorted(set(sim_audit.get("online_semantic_reuse_ids",[]))|set(native_audit.get("online_semantic_reuse_ids",[])))
    audit["online_semantic_reuse_count"]=len(audit["online_semantic_reuse_ids"])
    audit["qwen_local_reviewed_count"]=sum(a.get("qwen_local_reviewed_count",a.get("local_reviewed_count",0)) for a in (sim_audit,native_audit))
    audit.update(objects=objects,counts=dict(Counter(v["status"] for v in objects.values())),
                 total_instances=len(objects),source_instance_count=len(rows),
                 input_sha256=file_digest(path),settings_sha256=annotation_settings_sha256(config),
                 review_frozen_instances=str(path),seconds=perf_counter()-started,
                 native_incremental={"protocol":PROTOCOL,"stages":stages,"coverage":coverage,
                                     "post_review_coverage":post_coverage},
                 native_post_review_filtered_count=len(post_coverage["filtered"]),
                 native_post_review_position_filtered_count=post_coverage["position_filtered_count"],
                 native_post_review_point_position_filtered_count=post_coverage["point_position_filtered_count"],
                 native_post_review_surface_filtered_count=post_coverage["surface_filtered_count"],
                 within_source_post_review_filtered_count=len(within_ids),
                 rendered_final_instance_count=len(rendered_final),
                 native_final_instance_count=post_coverage["native_after"],
                 final_exported_instance_count=len(rendered_final)+post_coverage["native_after"],
                 native_coverage_filtered_count=len(coverage["filtered"]),
                 native_position_filtered_count=coverage["position_filtered_count"],
                 native_point_position_filtered_count=coverage["point_position_filtered_count"],
                 native_position_compatible_filtered_count=coverage["position_compatible_filtered_count"],
                 native_surface_filtered_count=coverage["surface_filtered_count"],
                 native_review_candidate_count=len(keep),
                 gpt_status=("partial" if any(a.get("gpt_status") in ("partial","unavailable")
                         for a in (sim_audit,native_audit)) else
                     "completed" if any(a.get("gpt_status")=="completed" for a in (sim_audit,native_audit))
                     else sim_audit.get("gpt_status",native_audit.get("gpt_status","not_needed"))))
    write_json(output/"annotation_audit.json",audit)
    return audit

def apply_incremental(frozen, audit):
    """Replay both independently audited stages against original raw rows."""
    from .instance_labeler import apply_labels
    report=audit["native_incremental"]
    if report.get("protocol") not in (PROTOCOL,*LEGACY_PROTOCOLS):
        raise ValueError("unsupported native incremental review protocol")
    seen=set();result={};rendered_export=set();native_export=set()
    for stage_index,stage in enumerate(report["stages"]):
        ids=set(stage["source_ids"])
        if seen&ids:
            raise ValueError("overlapping incremental review stages")
        seen.update(ids)
        part=apply_labels(subset_frozen(frozen,ids),stage["audit"])
        if set(result)&set(part):
            raise ValueError("incremental exported instance ID collision")
        result.update(part)
        if stage_index==0:
            rendered_export.update(part)
        else:
            native_export.update(part)
    filtered=set(report["coverage"]["filtered"])
    if seen&filtered or seen|filtered!=set(frozen["instances"]):
        raise ValueError("incomplete native incremental audit lineage")
    # Replay the same-source pass before cross-source suppression.
    within=report.get("post_review_coverage",{}).get("within_source_dedup",{}).get("filtered",{})
    for eid,d in within.items():
        ref=d.get("reference")
        if (eid not in result or ref not in result or ref in within
                or observation_domain(result[eid])!=observation_domain(result[ref])
                or observation_domain(result[eid]) not in ("simulator","original")):
            raise ValueError("invalid same-source post-review dedup lineage")
    for eid in within:
        result.pop(eid)
        rendered_export.discard(eid)
        native_export.discard(eid)
    # Replay recorded cross-source removals only, including mixed-recovery child IDs.
    for eid,d in report.get("post_review_coverage",{}).get("filtered",{}).items():
        refs=set(d.get("covering_rendered_ids",[]))
        if eid not in native_export or not refs or not refs<=rendered_export:
            raise ValueError("invalid native post-review dedup lineage")
        if observation_domain(result[eid])!="original":
            raise ValueError("post-review dedup target is not a native instance")
        if d.get("identity_policy")=="single_confirmed_reference":
            from .instance_lineage import observation_keys
            ref=next(iter(refs))
            native=result[eid]
            # Preserve source evidence as metadata, never add native geometry
            # to the simulator cluster or count it as a simulator camera view.
            result[ref].setdefault("native_supplementary_evidence",[]).append({
                "native_instance_id":eid,"source":"matterport3d_original_rgbd",
                "category":native.get("category"),"raw_mask_ids":observation_keys(native),
                "evidence_refs":sorted({o["frame"] for o in native.get("attributes",[]) if o.get("frame")}),
                "coverage_fraction":d.get("coverage_fraction"),
                "identity_policy":d["identity_policy"]})
        result.pop(eid)
    return result

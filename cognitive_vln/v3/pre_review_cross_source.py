"""Render-primary identity premerge: native visual evidence, never native geometry."""
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from time import perf_counter
import tempfile

from ..io import file_digest, write_json
from ..pipeline.mask_graph_fusion import observation_domain
from ..pipeline.surface_voxels import GRAPH_FIELD, decode_surface
from .identity_containment import IDENTITY_CONTAINMENT, contained
from .observation_repair import observation_key
from .pre_review_geometry import cells, safe, _link_evidence

PROTOCOL = "render_primary_near_containment_visual_only_v2"
REVIEW_INSTRUCTION = """
cross_source_supplements are original marked RGB-D masks from provisional
same-source or cross-source identity groups. Inspect ALL supplemental masks:
do they depict the SAME physical object as the primary target? Partial,
broken rendered surfaces are valid evidence if the physical identity is clear.
Appearance and depth may differ between sources. If any supplemental identity
or mask is doubtful, report uncertain (or instance_consistent=false/null in
local validation). Do not confirm a mixed or distinct group. Supplements are
read-only visual evidence, not primary geometry: never cite their refs in
evidence_refs or suspect_refs/remove_refs or alter primary geometry using them.
Failed or corrected groups restore the original candidates separately.
"""

def displayed_masks(row, record):
    """Complete, uniquely identified original masks, not projected geometry."""
    obs=row.get("attributes",[])
    entries={**record.get("survey_views",{}),**record.get("view_images",{})}
    pages=record.get("survey_pages",[])
    survey_refs={ref for p in pages for ref in p["refs"]}
    primary=[ref for ref in record.get("views",[]) if ref in record.get("view_images",{})]
    if not primary:
        return None
    # A high-resolution native view is always included. Remaining masks may
    # use the existing survey sheets (not duplicated full-resolution crops).
    chosen=list(dict.fromkeys([primary[0],*[ref for ref in primary if ref not in survey_refs]]))
    refs=set(chosen)|survey_refs
    indices=set()
    for ref in refs:
        e=entries.get(ref,{})
        i=e.get("observation_index")
        if (type(i) is not int or not 0<=i<len(obs) or obs[i]["frame"]!=ref
                or e.get("observation_key")!=observation_key(obs[i])):
            return None
        indices.add(i)
    if indices!=set(range(len(obs))) or not obs:
        return None
    images=[]
    for ref in chosen:
        for role in ("context","outlined_crop"):
            images.append({**record["view_images"][ref]["images"][role],
                           "role":role,"refs":[ref]})
    images.extend({**p,"role":"remaining_mask_survey"} for p in pages)
    return images

def plan_cross_source(rows, proposals, evidence, blocked=()):
    """Directed native->rendered matching, independent of relative surface size."""
    allowed={eid for eid,row in rows.items() if safe(row)
             and proposals.get(eid,{}).get("proposed_category")}
    rendered={eid:cells(rows[eid]) for eid in allowed
              if observation_domain(rows[eid])=="simulator"}
    native={eid:cells(rows[eid]) for eid in allowed
            if observation_domain(rows[eid])=="original"}
    index=defaultdict(list)
    for eid,ps in sorted(rendered.items()):
        if len(ps)>=12:
            for c in ps:
                index[c].append(eid)
    raw_ids={eid:set(rows[eid].get("merged_entity_ids",[]))|{eid} for eid in allowed}
    veto={frozenset(p) for p in blocked if len(p)==2}
    candidates={}
    render_evidence_ok={}
    for eid,ps in sorted(native.items()):
        if len(ps)<12 or displayed_masks(rows[eid],evidence[eid]) is None:
            continue
        counts=Counter(ref for c in ps for ref in index[c])
        options=[]
        for ref,n in counts.items():
            if (proposals[eid]["proposed_category"]!=proposals[ref]["proposed_category"]
                    or not contained(n,len(ps))
                    or any(frozenset((a,b)) in veto for a in raw_ids[eid] for b in raw_ids[ref])):
                continue
            if ref not in render_evidence_ok:
                render_evidence_ok[ref]=displayed_masks(rows[ref],evidence[ref]) is not None
            if not render_evidence_ok[ref]:
                continue
            # Every native outline must have direct measured support; an
            # entirely unrelated view cannot disappear into a supplement.
            if any(not (decode_surface(o["values"][GRAPH_FIELD]) & rendered[ref])
                   for o in rows[eid]["attributes"]):
                continue
            options.append((ref,n))
        # Multiple plausible rendered identities require visual adjudication.
        if len(options)!=1:
            continue
        ref,n=options[0]
        candidates[eid]={"reference":ref,"proposal_category":proposals[eid]["proposed_category"],
                         "shared_voxels":n,"target_surface_fraction":n/len(ps),
                         "reference_surface_fraction":n/len(rendered[ref]),
                         "position":deepcopy(rows[eid]["position"]),
                         "observations":[{"source_instance":eid,"frame":o["frame"],
                                          "polygon":deepcopy(o["values"]["polygon"])}
                                         for o in rows[eid]["attributes"]]}
    # Native donors for a single rendered ID must not carry mutually
    # contradictory same-frame masks or prior MaskClustering distinct vetoes.
    grouped=defaultdict(list)
    for eid,p in candidates.items():
        grouped[p["reference"]].append(eid)
    rejected=set()
    for ids in grouped.values():
        for i,a in enumerate(ids):
            frames={o["frame"]:observation_key(o) for o in rows[a]["attributes"]}
            for b in ids[i+1:]:
                if (any(frozenset((x,y)) in veto for x in raw_ids[a] for y in raw_ids[b])
                        or any(o["frame"] in frames and observation_key(o)!=frames[o["frame"]]
                               for o in rows[b]["attributes"])):
                    rejected.update((a,b))
    return {eid:p for eid,p in candidates.items() if eid not in rejected}

def replay_cross_source(frozen, report):
    if not report or not report.get("merges"):
        return frozen
    if report.get("protocol") not in (PROTOCOL,"render_primary_exact_containment_visual_only_v1"):
        raise ValueError("unsupported cross-source premerge protocol")
    old=frozen.get("metadata",{}).get("pre_review_cross_source")
    if old:
        if old!=report:
            raise ValueError("cross-source premerge provenance differs")
        return frozen
    rows=dict(frozen["instances"])
    for eid,p in report["merges"].items():
        ref=p["reference"]
        if eid not in rows or ref not in rows:
            raise ValueError("invalid premerge lineage")
        source,carrier=observation_domain(rows[eid]),observation_domain(rows[ref])
        cross=p.get("cross_source",True)
        if ((cross and (source,carrier)!=("original","simulator"))
                or (not cross and (source!=carrier or source=="mixed"))):
            raise ValueError("invalid premerge source domains")
        row=deepcopy(rows[ref])
        row.setdefault("cross_source_aliases" if cross else "pre_review_same_source_aliases",[]).append(
            {"id":eid,"position":p["position"],"evidence_refs":[o["frame"] for o in p["observations"]],
             "pre_review":True})
        row.setdefault("supplementary_visual_observations",[]).extend(deepcopy(p["observations"]))
        rows[ref]=row
        rows.pop(eid)
    return {**frozen,"instances":rows}

def prepare_cross_source(path, output, config, *, excluded=()):
    from .instance_labeler import load_frozen, settings
    from .landmark_mapping import proposed_label_evidence
    path,output=Path(path).resolve(),Path(output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    frozen=load_frozen(path)
    prior=frozen.get("metadata",{}).get("pre_review_cross_source")
    if prior:
        # Restore the pre-cross-source manifest for a fallback review.
        if excluded:
            base=Path(prior["source_frozen_instances"])
            if file_digest(base)!=prior["source_sha256"]:
                raise ValueError("cross-source fallback source changed")
            return prepare_cross_source(base,output,config,excluded=excluded)
        write_json(output/"pre_review_cross_source_audit.json",prior)
        return path,prior
    started=perf_counter()
    rows=frozen["instances"]
    plans={}; near_stats={}
    if (settings(config)["pre_review_geometry_merge"]
            and config.get("mapping",{}).get("render_primary_instances",False)):
        proposals={eid:proposed_label_evidence(row) for eid,row in rows.items()}
        blocked=frozen.get("metadata",{}).get("spatial_audit",{}).get("blocked_distinct_pairs",[])
        if settings(config)["near_visual_premerge"]:
            from .near_identity_premerge import plan_near_sources
            plans,near_stats=plan_near_sources(rows,proposals,frozen["evidence"],blocked,excluded)
        else:
            plans=plan_cross_source(rows,proposals,frozen["evidence"],blocked)
            plans={eid:p for eid,p in plans.items() if eid not in excluded}
    report={"protocol":PROTOCOL,"source_frozen_instances":str(path),
            "source_sha256":file_digest(path),"before":len(rows),"after":len(rows)-len(plans),
            "identity_containment":IDENTITY_CONTAINMENT,"merges":plans,
            "excluded_after_review":sorted(excluded),**near_stats}
    if not plans:
        report["seconds"]=perf_counter()-started
        write_json(output/"pre_review_cross_source_audit.json",report)
        return path,report
    root=Path(tempfile.mkdtemp(prefix="pre_review_cross_source-",dir=output))
    derived=replay_cross_source(frozen,report)
    records={eid:deepcopy(rec) for eid,rec in frozen["evidence"].items() if eid not in plans}
    for eid,rec in records.items():
        _link_evidence(rec,path.parent,root)
    for eid,p in plans.items():
        rec=frozen["evidence"][eid]
        _link_evidence(rec,path.parent,root)
        records[p["reference"]].setdefault("cross_source_supplements",[]).append(
            {"donor_id":eid,"images":displayed_masks(rows[eid],rec)})
    derived["evidence"]=records
    report["seconds"]=perf_counter()-started
    derived["metadata"]={**frozen["metadata"],"pre_review_cross_source":report}
    dest=root/"frozen_instances.json"
    write_json(dest,derived)
    write_json(output/"pre_review_cross_source_audit.json",report)
    print(f"Pre-review visual groups: {report['before']} -> {report['after']} "
          f"({len(plans)} provisional donor identities, carrier geometry unchanged)",flush=True)
    return dest,report

def failed_donors(report,audit):
    """Never suppress a native candidate behind a failed/corrected carrier."""
    failed=set()
    for eid,p in report.get("merges",{}).items():
        ref=p["reference"]
        v=audit.get("objects",{}).get(ref,{})
        if (v.get("status")!="confirmed" or v.get("category")!=p["proposal_category"]
                or v.get("issues") or v.get("suspect_refs") or v.get("requires_external_review")
                or ref in audit.get("observation_repairs",{})
                or ref in audit.get("mixed_instance_recovery",{})):
            failed.add(eid)
    return failed

def validate_supplements(rec, root):
    for supplement in rec.get("cross_source_supplements",[]):
        if not supplement.get("donor_id") or not supplement.get("images"):
            raise ValueError("invalid native supplement evidence")
        for entry in supplement["images"]:
            image=(root/entry["path"]).resolve()
            if (root not in image.parents or file_digest(image)!=entry["sha256"]
                    or entry["role"] not in ("context","outlined_crop","remaining_mask_survey")):
                raise ValueError("native supplement evidence changed")

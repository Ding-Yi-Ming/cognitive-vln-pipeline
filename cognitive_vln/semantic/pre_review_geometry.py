"""Conservative measured mask consolidation before any semantic model review.

Source-frozen rows are immutable. Derived rows retain their original mask
observations and use the existing observation-inheritance implementation.
No cross-source point-cloud union and no assumption that a SAM label is truth.
"""
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from time import perf_counter
import os
import shutil
import tempfile

from ..io import file_digest, read_json, write_json
from ..pipeline.mask_graph_fusion import observation_domain
from ..pipeline.point_landmarks import point_only
from ..pipeline.surface_voxels import GRAPH_FIELD, GRAPH_VOXEL_M, decode_surface
from ..pipeline.mask_surface_refinement import clipped_observation
from .cross_category_review import find_conflicts, surface_contained
from .identity_containment import IDENTITY_CONTAINMENT, OBSERVATION_INHERITANCE_CONTAINMENT, contained
from .observation_repair import observation_key, merge_identity_observations

PROTOCOL = "pre_review_measured_mask_inheritance_v2_one_way_80"

def cells(row):
    return set().union(*(decode_surface(o["values"].get(GRAPH_FIELD) or "")
                         for o in row.get("attributes",[])))

def safe(row):
    obs=row.get("attributes",[])
    if (not obs or point_only(row) or observation_domain(row)=="mixed"
            or row.get("experimental_geometry_pending")):
        return False
    if len({o["frame"] for o in obs}) != len(obs):
        # Frozen evidence has one outline per frame. Never hide a second mask.
        return False
    return all(not o["values"].get("possible_reflection")
               and not o["values"].get("possible_reflection_hint")
               and o["values"].get(GRAPH_FIELD)
               and len(o["values"].get("polygon") or [])>=3 for o in obs)

def measured_plan(rows, proposals, pairs, blocked=(), eligible=None):
    """Propose direct donor -> fixed carrier inheritance using existing gates.

    Identity eligibility is one-way 80%. Each donor mask with less than
    99.5% support contributes its original visible outline but only already
    measured carrier cells. Masks without any shared cells stay independent
    for review rather than silently losing an entire observation.
    Distinct co-view masks and original MaskClustering vetoes forbid inheritance.
    Cross-source geometry remains separate even when identities may match.
    """
    allowed=set(rows) if eligible is None else set(eligible)
    checked={eid for eid,r in rows.items() if eid in allowed and safe(r)
             and proposals.get(eid,{}).get("proposed_category")}
    surfaces={eid:cells(rows[eid]) for eid in checked}
    raw_ids={eid:set(rows[eid].get("merged_entity_ids",[]))|{eid} for eid in checked}
    veto={frozenset(p) for p in blocked if len(p)==2}
    candidates=defaultdict(list)
    for pid,p in pairs.items():
        t,r=p["target"],p["reference"]
        if t not in checked or r not in checked:
            continue
        if (observation_domain(rows[t])!=observation_domain(rows[r])
                or proposals[t]["proposed_category"]!=proposals[r]["proposed_category"]
                or not contained(len(surfaces[t]&surfaces[r]),len(surfaces[t]))
                or len(surfaces[t])<12 or len(surfaces[r])<12):
            continue
        if any(frozenset((a,b)) in veto for a in raw_ids[t] for b in raw_ids[r]):
            continue
        ref_frames={o["frame"]:o for o in rows[r]["attributes"]}
        keys=[]; clipped_keys=[]
        for o in rows[t]["attributes"]:
            prior=ref_frames.get(o["frame"])
            ps=decode_surface(o["values"].get(GRAPH_FIELD) or "")
            overlap=ps & surfaces[r]
            if (not overlap or (prior is not None and (observation_key(prior)!=observation_key(o)
                         or decode_surface(prior["values"].get(GRAPH_FIELD) or "")!=ps))):
                break
            key=observation_key(o)
            keys.append(key)
            if len(overlap) < OBSERVATION_INHERITANCE_CONTAINMENT*len(ps):
                clipped_keys.append(key)
        else:
            candidates[t].append((pid,p,keys,clipped_keys))
    merges={}; carriers=set(); members=defaultdict(set)
    for t in sorted(candidates,key=lambda eid:(-len(surfaces[eid]),eid)):
        if t in carriers:
            continue
        for pid,p,keys,clipped_keys in sorted(candidates[t],key=lambda link:(
                -link[1]["shared_voxels"],-link[1]["reference_voxels"],link[1]["reference"],link[0])):
            r=p["reference"]
            if r in merges:
                continue
            # Donors must independently agree with the original carrier and
            # each other's co-view evidence; do not form transitive chains.
            peers={r}|members[r]
            if any(frozenset((a,b)) in veto for peer in peers
                   for a in raw_ids[t] for b in raw_ids[peer]):
                continue
            existing={o["frame"]:o for peer in peers for o in rows[peer]["attributes"]}
            if any(o["frame"] in existing and (observation_key(o)!=observation_key(existing[o["frame"]])
                   or decode_surface(o["values"].get(GRAPH_FIELD) or "")!=
                   decode_surface(existing[o["frame"]]["values"].get(GRAPH_FIELD) or ""))
                   for o in rows[t]["attributes"]):
                continue
            merges[t]={"reference":r,"pair_id":pid,"observation_keys":keys,
                       "clipped_observation_keys":clipped_keys,
                       "proposal_category":proposals[t]["proposed_category"],
                       "shared_voxels":p["shared_voxels"],
                       "target_surface_fraction":p["target_surface_fraction"],
                       "reference_surface_fraction":p["reference_surface_fraction"]}
            carriers.add(r);members[r].add(t)
            break
    return merges

def merged_rows(rows, plans):
    out=dict(rows)
    if any(p["reference"] in plans for p in plans.values()):
        raise ValueError("pre-review merge may not chain")
    for donor,plan in plans.items():
        ref=plan["reference"]
        source=rows[donor]
        clipped=set(plan.get("clipped_observation_keys",[]))
        if clipped:
            source=deepcopy(source)
            # Always clip against the ORIGINAL carrier, not a previously
            # extended union. The original frozen donor remains immutable.
            base=cells(rows[ref])
            for i,o in enumerate(source["attributes"]):
                if observation_key(o) not in clipped:
                    continue
                original=decode_surface(o["values"].get(GRAPH_FIELD) or "")
                kept=original & base
                if not kept:
                    raise ValueError("pre-review clipped mask lost carrier support")
                new=clipped_observation(o,kept,original,GRAPH_VOXEL_M)
                new["values"]["pre_review_clipped_mask"]=True
                source["attributes"][i]=new
        out[ref]=merge_identity_observations(out[ref],source,donor,plan)
        out.pop(donor)
    return out

def replay_premerge(frozen, report):
    if not report or not report.get("merges"):
        return frozen
    if report.get("protocol") not in (PROTOCOL,"pre_review_measured_mask_inheritance_v1"):
        raise ValueError("unsupported pre-review geometry protocol")
    existing=frozen.get("metadata",{}).get("pre_review_geometry")
    if existing:
        if existing!=report:
            raise ValueError("pre-review geometry provenance differs")
        return frozen
    return {**frozen,"instances":merged_rows(frozen["instances"],report["merges"])}

def _link_evidence(rec, source_root, dest_root):
    # Keep relative paths valid under the derived artifact without copying
    # gigabytes of unchanged visual evidence. Fall back to copy across devices.
    def link(relative):
        src=(source_root/relative).resolve()
        dst=dest_root/relative
        if source_root not in src.parents or dest_root not in dst.resolve().parents:
            raise ValueError("unsafe evidence path")
        dst.parent.mkdir(parents=True,exist_ok=True)
        if dst.exists():
            if file_digest(src)!=file_digest(dst):
                raise ValueError("derived evidence path collision")
            return
        try:
            os.link(src,dst)
        except OSError:
            shutil.copy2(src,dst)
    if rec.get("image"):
        link(rec["image"])
    for e in rec.get("view_images",{}).values():
        for item in e["images"].values():
            link(item["path"])
        if "semantic_crop" in e:
            link(e["semantic_crop"]["path"])
    for e in [*rec.get("survey_pages",[]),*rec.get("projected_contexts",[])]:
        link(e["path"])

def prepare_review_input(path, output, config, *, identity=None):
    """Make a derived frozen manifest before Qwen or GPT; preserve raw input."""
    from .instance_labeler import load_frozen, freeze_instances, settings
    from .landmark_mapping import proposed_label_evidence
    from .mixed_instance_recovery import verified_path
    path=Path(path).resolve()
    if not settings(config)["pre_review_geometry_merge"]:
        if identity is not None:
            load_frozen(path,identity=identity)
        return path
    frozen=load_frozen(path,identity=identity)
    if frozen.get("metadata",{}).get("pre_review_geometry"):
        output=Path(output).resolve()
        output.mkdir(parents=True,exist_ok=True)
        write_json(output/"pre_review_geometry_audit.json",frozen["metadata"]["pre_review_geometry"])
        return path
    started=perf_counter()
    output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    rows=frozen["instances"]
    if (settings(config)["near_visual_premerge"]
            and config.get("mapping",{}).get("render_primary_instances",False)):
        # Use one reversible visual-only near-surface stage for both sources.
        # Do not clip or suppress a rendered fragment in an irreversible
        # earlier pass. All original masks remain available for fallback.
        report={"protocol":PROTOCOL,"source_frozen_instances":str(path),
                "source_sha256":file_digest(path),"before":len(rows),"after":len(rows),
                "eligible":len(rows),"merges":{},"seconds":perf_counter()-started,
                "deferred_to_near_visual_premerge":True}
        write_json(output/"pre_review_geometry_audit.json",report)
        return path
    # Only complete, traceable mask evidence may be consolidated. Reuse the
    # acquired RGB recorded by the existing recovery/survey manifest.
    sources={}
    for ref,rec in frozen.get("recovery_views",{}).items():
        if rec.get("rgb"):
            sources[ref]=rec["rgb"]
    for rec in frozen["evidence"].values():
        for ref,e in rec.get("survey_views",{}).items():
            if e.get("source_path") and e.get("source_sha256"):
                sources.setdefault(ref,{"path":e["source_path"],"sha256":e["source_sha256"]})
    images={}
    def image_for(ref):
        if ref not in images:
            if ref in sources:
                record=sources[ref]
                if "sha256" in record:
                    src=Path(record["path"]).resolve(strict=True)
                    if file_digest(src)!=record["sha256"]:
                        raise ValueError("original survey RGB changed")
                    images[ref]=src
                else:
                    images[ref]=Path(verified_path(record))
            else:
                # Old artifacts can lack a recovery catalog. Do not guess
                # unverified RGB or merge an instance without raw evidence.
                raise ValueError("no verified acquired RGB for "+ref)
        return images[ref]
    eligible=set()
    for eid,row in rows.items():
        if not safe(row) or not frozen["evidence"][eid].get("views"):
            continue
        try:
            for o in row["attributes"]:
                image_for(o["frame"])
            eligible.add(eid)
        except (OSError,ValueError,KeyError):
            pass
    proposals={eid:proposed_label_evidence(rows[eid]) for eid in sorted(eligible)}
    pairs=find_conflicts(frozen,proposals,sorted(eligible),post_label=True)
    # The general conflict index now includes every one-way 80% pair,
    # including tiny same-label fragments; no separate nested branch needed.
    blocked=frozen.get("metadata",{}).get("spatial_audit",{}).get("blocked_distinct_pairs",[])
    plans=measured_plan(rows,proposals,pairs,blocked,eligible)
    report={"protocol":PROTOCOL,"source_frozen_instances":str(path),
            "source_sha256":file_digest(path),"before":len(rows),
            "eligible":len(eligible),"candidate_pairs":len(pairs),
            "identity_containment":IDENTITY_CONTAINMENT,
            "geometry_inheritance_containment":OBSERVATION_INHERITANCE_CONTAINMENT,
            "after":len(rows)-len(plans),"merges":plans}
    if not plans:
        report["seconds"]=perf_counter()-started
        write_json(output/"pre_review_geometry_audit.json",report)
        return path
    # Always use a fresh directory: never overwrite an original evidence
    # hardlink if a later replay changes which representatives are merged.
    root=Path(tempfile.mkdtemp(prefix="pre_review_geometry-",dir=output))
    merged=merged_rows(rows,plans)
    changed={p["reference"] for p in plans.values()}
    # Regenerate only changed representatives with all inherited exact
    # outlines. Keep unchanged evidence and the original depth catalog.
    derived_path=freeze_instances({eid:merged[eid] for eid in sorted(changed)},image_for,root,config,
                                  identity=frozen["identity"],metadata=frozen["metadata"])
    derived=read_json(derived_path)
    # Fail closed if a newly combined mask cannot be displayed exactly.
    invalid=set()
    for eid in changed:
        rec=derived["evidence"][eid]
        entries={**rec.get("survey_views",{}),**rec.get("view_images",{})}
        obs=merged[eid]["attributes"]
        observed={e.get("observation_index") for e in entries.values()
                  if type(e.get("observation_index")) is int
                  and 0<=e["observation_index"]<len(obs)
                  and e.get("observation_key")==observation_key(obs[e["observation_index"]])}
        if observed!=set(range(len(obs))):
            invalid.add(eid)
    if invalid:
        # Retain all original candidates of any group whose newly generated
        # evidence cannot be represented exactly; unrelated groups still run.
        failed={eid:p for eid,p in plans.items() if p["reference"] in invalid}
        plans={eid:p for eid,p in plans.items() if eid not in failed}
        report.update(merges=plans,after=len(rows)-len(plans),
                      restored_incomplete_evidence=sorted(failed))
        merged=merged_rows(rows,plans)
        changed.difference_update(invalid)
        for eid in invalid:
            rec=derived["evidence"].pop(eid)
            paths=[rec.get("image"),*[x["path"] for e in rec.get("view_images",{}).values()
                     for x in e["images"].values()],
                   *[e["path"] for e in rec.get("survey_pages",[])]]
            for relative in filter(None,paths):
                (root/relative).unlink(missing_ok=True)
        if not plans:
            report["seconds"]=perf_counter()-started
            write_json(output/"pre_review_geometry_audit.json",report)
            shutil.rmtree(root)
            return path
    for eid in sorted(set(merged)-changed):
        rec=frozen["evidence"][eid]
        _link_evidence(rec,path.parent,root)
        derived["evidence"][eid]=deepcopy(rec)
    derived["instances"]=merged
    if "recovery_views" in frozen:
        derived["recovery_views"]=frozen["recovery_views"]
    report["seconds"]=perf_counter()-started
    derived["metadata"]={**frozen["metadata"],"pre_review_geometry":report}
    write_json(derived_path,derived)
    write_json(output/"pre_review_geometry_audit.json",report)
    print(f"Pre-review measured masks: {report['before']} -> {report['after']} "
          f"({len(plans)} direct merges)",flush=True)
    return derived_path

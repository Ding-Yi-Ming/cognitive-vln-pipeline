"""Adaptive original-photo selection on observed RGB-D evidence.

One-to-one replacement is preferred; supplementary views are admitted by
marginal measured coverage and viewing-direction gain, not a photo budget.
No evaluation poses, annotations or unvisited global photo discovery.
"""
from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment
from ..habitat import camera_points


def surface_cells(camera, depth, voxel=.15, grid=64):
    d = np.asarray(depth).squeeze()
    v,u = np.meshgrid(np.linspace(0,d.shape[0]-1,grid).round().astype(int),
                      np.linspace(0,d.shape[1]-1,grid).round().astype(int), indexing="ij")
    z=d[v,u]
    valid=np.isfinite(z)&(z>.15)&(z<10.)
    p=camera_points(u[valid],v[valid],z[valid],camera)
    return set(map(tuple,np.floor(p/voxel).astype(np.int64).tolist()))


def assign_unique(candidates, allowed, used=()):
    """Maximum-cardinality matching, then geometry quality (not greedy order)."""
    used=set(used)
    ids=sorted({r["index"] for rows in candidates for r in rows
                if r["index"] not in used and allowed(r)})
    if not ids or not candidates:
        return {}
    n=len(candidates)
    columns={idx:i for i,idx in enumerate(ids)}
    score=np.zeros((n,len(ids)+n),dtype=float)
    score[:,:len(ids)]=-1e6
    records={}
    for i,rows in enumerate(candidates):
        for r in rows:
            if r["index"] in columns and allowed(r):
                j=columns[r["index"]]
                # Each quality bonus <1; n+1 makes cardinality dominant.
                quality=.5*min(r["a"],r["b"])+.4*r["b"]+.1*r["dot"]
                score[i,j]=n+1+quality
                records[i,j]=r
    rr,cc=linear_sum_assignment(score,maximize=True)
    return {int(i):records[int(i),int(j)] for i,j in zip(rr,cc)
            if (int(i),int(j)) in records}


def select_adaptive(photos, simulator, *, min_global_coverage=.995,
                    min_double_coverage=.98, min_local_coverage=.95,
                    min_direct_agreement=.40, min_gain=.10, voxel=.15):
    """simulator: list of (camera, metric depth, RGB array).

    Geometry-guarded replacements first, then H3-style weighted coverage
    selection over remaining originals. The real-only ledger also values
    native photo texture/detail on surfaces previously supported only by
    simulated RGB, but must pass the calibrated local matching gate.
    No count limit; stop when no photo has sufficient marginal evidence.
    """
    from ..v3.adaptive_keyframes import AdaptiveCoverageAcquisition, settings, features
    from PIL import Image
    if not 0 < min_gain <= 1:
        raise ValueError("invalid marginal evidence threshold")
    candidates=[photos.candidates(c,d,novel_only=True) for c,d,_ in simulator]
    sim=[surface_cells(c,d,voxel) for c,d,_ in simulator]
    baseline=Counter(k for cells in sim for k in cells)
    single=set(baseline)
    double={k for k,v in baseline.items() if v>=2}
    real_cache={}
    def real(r):
        idx=r["index"]
        if idx not in real_cache:
            real_cache[idx]=surface_cells(photos.rows[idx]["camera"],photos.depth(idx),voxel)
        return real_cache[idx]
    current=baseline.copy()
    slots={}
    used=set()
    def coverage(test, keys, count):
        return sum(test[k]>=count for k in keys)/max(1,len(keys)) if keys else 1.
    def accept(i,r,mode):
        if not sim[i]:
            return False
        trial=current.copy()
        trial.subtract(sim[i])
        trial.update(real(r))
        if (coverage(trial,single,1)<min_global_coverage
                or coverage(trial,double,2)<min_double_coverage
                or coverage(trial,sim[i],1)<min_local_coverage):
            return False
        # Preserve local coverage for ALL previously replaced views too.
        if any(coverage(trial,sim[j],1)<min_local_coverage for j in slots):
            return False
        current.clear();current.update(trial)
        slots[i]=(r,mode)
        used.add(r["index"])
        return True
    strong=assign_unique(candidates,lambda r:r["replace_ready"])
    for i,r in sorted(strong.items(),key=lambda x:(-x[1]["b"],x[0])):
        accept(i,r,"strong_pair")
    def relaxed(r):
        return min(r["a"],r["b"])>=min_direct_agreement and r["offset"]<=1.
    # Re-solve on unmatched slots: failed geometry certificates cannot block
    # another unique photo, nor force a global coverage regression.
    banned=set()
    while True:
        remaining=[[] if i in slots else [r for r in rows
                   if (i,r["index"]) not in banned] for i,rows in enumerate(candidates)]
        proposal=assign_unique(remaining,relaxed,used)
        if not proposal:
            break
        for i,r in sorted(proposal.items(),key=lambda x:(-x[1]["b"],x[0])):
            if not accept(i,r,"coverage_guarded"):
                banned.add((i,r["index"]))
    extras=[]
    best={}
    for i,rows in enumerate(candidates):
        for r in rows:
            if r["index"] in used:
                continue
            prev=best.get(r["index"])
            if prev is None or r["rank"]>prev[1]["rank"]:
                best[r["index"]]=(i,r)
    # The existing H3 port supplies gradient-weighted surface and independent
    # viewing-direction features. Keep two ledgers: all retained observations,
    # and original photographs (not rendered texture). A real-domain gain is
    # useful only when it covers a substantial independently observed surface.
    acq_cfg={"coverage_acquisition":{"enabled":True,"voxel_m":voxel,
                                      "grid":64,"insert_ratio":1-min_gain}}
    all_ledger=AdaptiveCoverageAcquisition(acq_cfg)
    real_ledger=AdaptiveCoverageAcquisition(acq_cfg)
    fcfg=settings(acq_cfg)
    feature_cache={}
    def real_feature(r):
        idx=r["index"]
        if idx not in feature_cache:
            with Image.open(photos.rows[idx]["rgb"]) as im:
                rgb=np.asarray(im.convert("RGB"))
            feature_cache[idx]=features(photos.rows[idx]["camera"],photos.depth(idx),
                                        rgb,fcfg,10.)
        return feature_cache[idx]
    for i,(camera,depth,rgb) in enumerate(simulator):
        if i not in slots:
            all_ledger._remember(features(camera,depth,rgb,fcfg,10.))
    for r,_ in slots.values():
        f=real_feature(r)
        all_ledger._remember(f);real_ledger._remember(f)
    extra_reasons={}
    while best:
        ranked=[]
        for idx,(i,r) in best.items():
            f=real_feature(r)
            g,frac,_,_=all_ledger._gain(f)
            rg,rfrac,_,_=real_ledger._gain(f)
            # Treat low-depth appearance as a distinct local visual view only
            # via the existing RGB novelty safeguard. No fabricated depth.
            visual=all_ledger._rgb_only_novel(f) and real_ledger._rgb_only_novel(f)
            if frac>=min_gain or rfrac>=min_gain or visual:
                ranked.append((max(g,rg*.75),frac,rfrac,visual,-idx,idx,i,r))
        if not ranked:
            break
        _,frac,rfrac,visual,_,idx,i,r=max(ranked,key=lambda x:x[:5])
        f=real_feature(r)
        all_ledger._remember(f);real_ledger._remember(f)
        current.update(real(r));extras.append((i,r));used.add(idx);del best[idx]
        extra_reasons[str(idx)]={"all_view_weighted_gain_fraction":frac,
                                "original_domain_weighted_gain_fraction":rfrac,
                                "low_depth_visual_novelty":visual}
    # A selected supplementary photo may now allow an additional simulator
    # view to be dropped. Reuse it rather than spending a second image slot.
    # Each original replaces at most one simulator view, with the same
    # cumulative local/global coverage checks as above.
    promoted=set()
    for k,(i,r) in enumerate(extras):
        if i in slots or not relaxed(r):
            continue
        trial=current.copy()
        trial.subtract(sim[i])
        if (coverage(trial,single,1)>=min_global_coverage
                and coverage(trial,double,2)>=min_double_coverage
                and coverage(trial,sim[i],1)>=min_local_coverage
                and all(coverage(trial,sim[j],1)>=min_local_coverage for j in slots)):
            current.clear();current.update(trial)
            slots[i]=(r,"coverage_guarded")
            promoted.add(k)
    extras=[entry for k,entry in enumerate(extras) if k not in promoted]
    report={"input_slots":len(sim),"promoted_supplements":len(promoted),"marginal_gain_threshold":min_gain,
            "supplementary_selection":extra_reasons,"redundant_original_candidates":len(best),
            "matched_candidate_slots":sum(bool(r) for r in candidates),
            "unique_candidate_photos":len({r["index"] for rows in candidates for r in rows}),
            "strong_pair_replacements":sum(mode=="strong_pair" for _,mode in slots.values()),
            "coverage_guarded_replacements":sum(mode=="coverage_guarded" for _,mode in slots.values()),
            "supplements":len(extras),"planned_unique_originals":len(used),
            "planned_total_views":len(sim)+len(extras),
            "sampled_surface_coverage":coverage(current,single,1),
            "sampled_double_observation_coverage":coverage(current,double,2),
            "min_replaced_local_coverage":min((coverage(current,sim[i],1) for i in slots),default=1.),
            "note":"Measured surface/angle and original-domain coverage proxies; not semantic recall or proven image-content equivalence."}
    return slots,extras,report


def finalize_capture_originals(frames, capture, mapping, scene, depth_loader):
    """Final global semantic selection over archived, actually acquired views.

    Preserve the online teacher's original_views and the geometry manifest;
    semantic_original_views is a separate calibrated evidence overlay.
    """
    from pathlib import Path
    from PIL import Image
    from ..io import relpath, write_json
    from .original_photos import OriginalPhotos
    root=Path(capture)
    folder=root/"semantic_original_selection"
    photos=OriginalPhotos(mapping,scene,folder)
    if photos.status!="available":
        return photos.report()
    locations, simulator=[],[]
    for frame in frames:
        if frame.get("geometry_reused_from"):
            continue
        for name,record in frame["views"].items():
            decision=frame.get("semantic_acquisition",{}).get(name)
            if not record.get("rgb") or record.get("rgb_role")=="geometry_only" or (
                    decision is not None and not decision.get("selected")):
                continue
            with Image.open(relpath(root,record["rgb"])) as im:
                rgb=np.asarray(im.convert("RGB").resize((256,256)))
            depth=depth_loader(relpath(root,record["depth"]))
            locations.append((frame,name))
            simulator.append((record["camera"],depth,rgb))
    if not locations:
        raise ValueError("no acquired semantic RGB-D views for original-photo selection")
    slots,extras,report=select_adaptive(photos,simulator,
        min_gain=mapping.get("original_photos",{}).get("min_marginal_gain",.10))
    if not report["planned_unique_originals"]:
        write_json(root/"semantic_original_photo_audit.json",{**photos.report(),**report})
        raise RuntimeError("zero original RGB-D photos matched selected views")
    for frame in frames:
        if not frame.get("geometry_reused_from"):
            frame["semantic_original_views"]={}
    def add(i,r,mode,replacement):
        frame,name=locations[i]
        record=photos.materialize(r,replace=replacement)
        record.update(matched_simulator_view=name,selection_reason=mode)
        for field in ("rgb","depth"):
            record[field]=str((folder/record[field]).relative_to(root))
        frame["semantic_original_views"][name+"_"+str(r["index"])]=record
    for i,(r,mode) in slots.items():
        add(i,r,mode,True)
    for i,r in extras:
        add(i,r,"marginal_novel_evidence",False)
    audit={**photos.report(),**report}
    write_json(root/"semantic_original_photo_audit.json",audit)
    return audit

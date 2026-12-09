"""Fixed-budget original-photo selection, no ground-truth or evaluation poses.

Optimize a maximum-cardinality unique original-photo assignment among measured
local candidates. Prefer strong pairwise replacements; admit more replacements
only when the retained selected-view surface coverage is conserved. The
coverage relaxation is an explicit project adaptation, not semantic recall.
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


def select_budgeted(photos, simulator, *, extra_budget=0,
                    min_global_coverage=.995, min_double_coverage=.98,
                    min_local_coverage=.95, min_direct_agreement=.40,
                    voxel=.15):
    """simulator = list of (camera, metric depth).

    Exactly one primary slot per input view. Supplementary originals use
    only an explicit extra budget. A weak pair is allowed only with a global
    and local measured surface retention certificate. Raw simulator depth is
    not substituted for real-photo depth. Double coverage counts observations,
    not angular independence; semantic equivalence must be tested separately.
    """
    if extra_budget<0:
        raise ValueError("extra budget must be nonnegative")
    candidates=[photos.candidates(c,d,novel_only=True) for c,d in simulator]
    sim=[surface_cells(c,d,voxel) for c,d in simulator]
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
    # Spend the optional budget on independent photos with missing surface
    # support first, then stronger measured local agreement.
    while best and len(extras)<extra_budget:
        idx,(i,r)=max(best.items(),key=lambda x:(
            sum(current[k]<2 for k in real(x[1][1]) if k in single),
            sum(current[k]==0 for k in real(x[1][1]) if k in single),
            min(x[1][1]["a"],x[1][1]["b"]),-x[0]))
        current.update(real(r));extras.append((i,r));used.add(idx);del best[idx]
    report={"input_slots":len(sim),"extra_budget":extra_budget,
            "matched_candidate_slots":sum(bool(r) for r in candidates),
            "unique_candidate_photos":len({r["index"] for rows in candidates for r in rows}),
            "strong_pair_replacements":sum(mode=="strong_pair" for _,mode in slots.values()),
            "coverage_guarded_replacements":sum(mode=="coverage_guarded" for _,mode in slots.values()),
            "supplements":len(extras),"planned_unique_originals":len(used),
            "planned_total_views":len(sim)+len(extras),
            "sampled_surface_coverage":coverage(current,single,1),
            "sampled_double_observation_coverage":coverage(current,double,2),
            "min_replaced_local_coverage":min((coverage(current,sim[i],1) for i in slots),default=1.),
            "note":"Geometric planning proxy; not independent-angle or semantic recall."}
    return slots,extras,report

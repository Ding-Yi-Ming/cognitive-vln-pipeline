"""Measured near-surface grouping with immutable carrier geometry.

Reuse the existing 25mm measured voxels and cKDTree nearest-surface
association used by cross_source_identity. No inferred geometry, no
transitive identity closure. Eligible donors are excluded from review; the
raw frozen manifest is retained for offline audit.
"""
from collections import defaultdict
from copy import deepcopy

import numpy as np
from scipy.spatial import cKDTree

from ..pipeline.mask_graph_fusion import observation_domain
from ..pipeline.point_landmarks import point_only
from ..pipeline.surface_voxels import GRAPH_FIELD, GRAPH_VOXEL_M, decode_surface, voxel_centers
from ..pipeline.material_risk import MATERIAL_PROMPTS, INTRINSIC
from .identity_containment import contained
from .local_category_agreement import same_carrier_names
from .observation_repair import observation_key

PROTOCOL = "near_surface_hard_dedup_v2"
WITHIN_M = .05
CROSS_M = .075
# Deliberately only for geometric deduplication, not category agreement.
_VISUAL_FAMILIES = (
    frozenset(("light fixture","lamp","ceiling light","pendant light","chandelier",
               "wall lamp","floor lamp","table lamp")),
    frozenset(("blind","blinds","curtain")),
    frozenset(("chair","armchair","sofa","stool","bench","bar stool","dining chair",
               "office chair","recliner","rocking chair")),
    frozenset(("table","coffee table","dining table","side table","desk","nightstand")),
    frozenset(("cabinet","vanity","dresser","wardrobe")),
)
# Native glass whose detector reports an ordinary category still deserves
# its own review for the high-risk transparent furniture classes.
_NATIVE_GLASS_FURNITURE = frozenset(("table","coffee table","dining table",
    "side table","desk","shower","shower enclosure","aquarium","cabinet",
    "display cabinet","glass","drinking glass","mirror","vase"))

def grouping_compatible(a,b):
    return bool(a and b and (a==b or same_carrier_names(a,b)
                or any(a in g and b in g for g in _VISUAL_FAMILIES)))

def native_glass_protected(row,category=None):
    if observation_domain(row)!="original":
        return False
    if point_only(row) or category in _NATIVE_GLASS_FURNITURE:
        return True
    for o in row.get("attributes",[]):
        v=o["values"]
        hints=[v.get("material_prompt"),v.get("proposal_hint"),v.get("discovery_category"),
               *[a.get("category") for field in ("proposal_alternatives","alternative_categories")
                 for a in v.get(field,[]) if isinstance(a,dict)]]
        if v.get("material_hint") in ("glass","transparent_plastic"):
            return True
        for h in hints:
            if not isinstance(h,str):
                continue
            h=h.lower()
            if ("glass" in h.split() or "transparent" in h.split() or "crystal" in h.split()
                    or MATERIAL_PROMPTS.get(h,(None,None,None))[1] in ("glass","transparent_plastic")
                    or INTRINSIC.get(h,(None,None))[0]=="glass"
                    or h in _NATIVE_GLASS_FURNITURE):
                return True
    return False

def plan_near_sources(rows, proposals, evidence, blocked=(), excluded=()):
    from .pre_review_geometry import cells,safe
    from .pre_review_cross_source import displayed_masks
    excluded=set(excluded)
    domains={eid:observation_domain(row) for eid,row in rows.items()}
    labels={eid:p.get("proposed_category") for eid,p in proposals.items()}
    protected={eid for eid,row in rows.items() if native_glass_protected(row,labels.get(eid))}
    records={}
    for eid,row in sorted(rows.items()):
        if not labels.get(eid) or not safe(row):
            continue
        ps=cells(row)
        if len(ps)<12 or displayed_masks(row,evidence[eid]) is None:
            continue
        xyz=voxel_centers(ps,GRAPH_VOXEL_M)
        records[eid]=(ps,xyz,cKDTree(xyz),xyz.min(0),xyz.max(0))
    veto={frozenset(p) for p in blocked if len(p)==2}
    raw_ids={eid:set(rows[eid].get("merged_entity_ids",[]))|{eid} for eid in records}
    frames={eid:{o["frame"]:observation_key(o) for o in rows[eid]["attributes"]}
            for eid in records}
    def separated(a,b):
        return (any(frozenset((x,y)) in veto for x in raw_ids[a] for y in raw_ids[b])
                or any(ref in frames[b] and key!=frames[b][ref] for ref,key in frames[a].items()))
    # Direct matches against the original carrier, not the evolving group.
    options=defaultdict(list)
    for a,(ps,xyz,tree,lo,hi) in records.items():
        if a in protected or a in excluded:
            continue
        for b,(qs,qxyz,qtree,qlo,qhi) in records.items():
            if a==b or not grouping_compatible(labels[a],labels[b]):
                continue
            cross=domains[a]!=domains[b]
            if cross:
                if domains[a]!="original" or domains[b]!="simulator":
                    continue
            elif (len(ps),a)>=(len(qs),b):
                continue
            delta=CROSS_M if cross else WITHIN_M
            if np.linalg.norm(np.maximum(0.,np.maximum(lo-qhi,qlo-hi)))>delta+1e-8:
                continue
            if separated(a,b):
                continue
            d=qtree.query(xyz,k=1)[0]
            n=int(np.count_nonzero(d<=delta+1e-8))
            if not contained(n,len(ps)):
                continue
            # A completely unsupported donor view must remain independently
            # visible, even if another view dominates its union.
            if any(not np.any(qtree.query(voxel_centers(decode_surface(o["values"][GRAPH_FIELD]),
                       GRAPH_VOXEL_M),k=1)[0]<=delta+1e-8)
                   for o in rows[a]["attributes"]):
                continue
            exact=len(ps&qs)
            options[a].append((b,cross,n,exact,delta))
    plans={};members=defaultdict(set);carriers=set()
    # Preserve rendered carriers first; native->rendered before native->native.
    # No chaining: a selected representative is never a subsequent donor.
    order=sorted(options,key=lambda a:(domains[a]!="simulator",
                 -len(records[a][0]),a))
    for a in order:
        if a in carriers:
            continue
        for b,cross,n,exact,delta in sorted(options[a],key=lambda q:(
                not q[1],-q[2],-q[3],-len(records[q[0]][0]),q[0])):
            if b in plans or any(separated(a,x) for x in members[b]):
                continue
            ps,qs=records[a][0],records[b][0]
            plans[a]={"reference":b,"proposal_category":labels[b],
                      "donor_category":labels[a],"cross_source":cross,
                      "source_domain":domains[a],"reference_domain":domains[b],
                      "shared_voxels":exact,"near_matched_voxels":n,
                      "target_surface_fraction":n/len(ps),
                      "exact_target_surface_fraction":exact/len(ps),
                      "reference_surface_fraction":exact/len(qs),
                      "distance_threshold_m":delta,"position":deepcopy(rows[a]["position"]),
                      "observations":[{"source_instance":a,"frame":o["frame"],
                          "polygon":deepcopy(o["values"]["polygon"])} for o in rows[a]["attributes"]]}
            carriers.add(b);members[b].add(a)
            break
    return plans,{"eligible":len(records),"candidate_donors":len(options),
                  "candidate_pairs":sum(map(len,options.values())),
                  "protected_native_glass_ids":sorted(protected),
                  "within_source_merges":sum(not p["cross_source"] for p in plans.values()),
                  "cross_source_merges":sum(p["cross_source"] for p in plans.values())}

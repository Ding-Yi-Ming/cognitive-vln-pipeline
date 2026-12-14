"""Global semantic keyframe culling after online H3 acquisition.

The target contains ONLY measured robot surface samples. Reuse the existing
OpenMask3D calibrated depth projection and the existing aligned RGB novelty
test. Reverse-delete across all windows while preserving cumulative surface,
independent ray-pair, local, and visual evidence. This is a semantic export
adaptation, not upstream SLAM tracking or an exact minimum-set-cover solver.
Never modify raw RGB-D, acquisition decisions, teacher traces or geometry.
"""
from collections import Counter
from functools import lru_cache
from math import ceil, cos, radians
from pathlib import Path

import numpy as np
from PIL import Image

from ..habitat import camera_points
from ..io import relpath
from ..pipeline.instance_view_geometry import visible_projection
from ..semantic.adaptive_keyframes import settings as h3_settings
from .original_photo_selection import appearance_profile, update_appearance_explanation

PROTOCOL="global_reprojected_semantic_cover_v1"
DEFAULTS={"enabled":True,"min_surface_retained":.995,
          "min_independent_retained":.98,"min_local_retained":.95,
          "min_visual_explained":.85,"min_local_visual_explained":.85,
          "valid_depth_visual_certificate":False}


def settings(mapping):
    cfg={**DEFAULTS,**mapping.get("global_photo_selection",{})}
    if (type(cfg["enabled"]) is not bool or
            type(cfg["valid_depth_visual_certificate"]) is not bool or
            any(not 0<cfg[k]<=1 for k in DEFAULTS
                if k not in {"enabled","valid_depth_visual_certificate"})):
        raise ValueError("invalid global photo selection settings")
    return cfg


def sampled_points(camera, depth, grid, max_depth):
    depth=np.asarray(depth).squeeze()
    h,w=depth.shape
    if (h,w)!=(camera["height"],camera["width"]):
        raise ValueError("uncalibrated target depth")
    n=min(grid,h,w)
    v,u=np.meshgrid(np.linspace(0,h-1,n).round().astype(int),
                    np.linspace(0,w-1,n).round().astype(int),indexing="ij")
    z=depth[v,u]
    valid=np.isfinite(z)&(z>.15)&(z<max_depth)
    return np.asarray(camera_points(u[valid],v[valid],z[valid],camera),dtype=np.float32)


def voxel_samples(points, voxel):
    if not len(points):
        return np.empty((0,3),np.int64),np.empty((0,3),np.float32)
    cells=np.floor(points/voxel).astype(np.int64)
    keys,idx=np.unique(cells,axis=0,return_index=True)
    return keys,points[idx]


def robot_target(frames, capture, depth_loader, cfg, max_depth):
    """One actual measured representative per robot-observed H3 voxel."""
    target={}
    processed=0
    for frame in frames:
        if frame.get("geometry_reused_from"):
            continue
        for record in frame["views"].values():
            depth=depth_loader(relpath(capture,record["depth"]))
            keys,pts=voxel_samples(sampled_points(record["camera"],depth,
                                     cfg["grid"],max_depth),cfg["voxel_m"])
            for k,p in zip(keys.tolist(),pts):
                key=tuple(k)
                if key not in target:
                    target[key]=p.copy()
            processed+=1
            if processed%1000==0:
                print(f"Global target: {processed} robot views; {len(target)} measured voxels",flush=True)
    if not target:
        raise ValueError("empty measured robot target")
    return list(target),np.asarray(list(target.values()),dtype=np.float32)


def projected_support(points, camera, depth, voxel, max_depth):
    """Existing OpenMask3D visibility port: measured depth, not voxel equality."""
    d=np.asarray(depth).squeeze()
    d=np.where(np.isfinite(d)&(d>.15)&(d<max_depth),d,0.)
    ids,_=visible_projection(points,camera,d,voxel_m=voxel)
    return np.asarray(ids,dtype=np.int32)


def candidates(frames):
    """Only actually retained H3 photos; preserve all raw evidence separately."""
    rows=[]
    for frame in frames:
        if frame.get("geometry_reused_from"):
            continue
        for name,record in frame["views"].items():
            decision=frame.get("semantic_acquisition",{}).get(name)
            if decision and decision.get("selected") and record.get("rgb") and record.get("rgb_role")!="geometry_only":
                rows.append((frame,name,record,False,decision))
        for name,record in frame.get("original_views",{}).items():
            if record.get("selection_protocol")!="online_original_first_h3_v1":
                raise ValueError("global refinement requires joint H3 original acquisition")
            decision=frame.get("original_acquisition",{}).get(name,{})
            rows.append((frame,"original_"+name,record,True,decision))
    return rows


def pair_support(points, supports, positions, angle):
    """Exact unordered independent ray-pair witness counts on common target."""
    n=len(points)
    count=np.zeros(n,dtype=np.int32)
    pairs=[[] for _ in supports]
    cutoff=cos(radians(angle))
    for i,a in enumerate(supports):
        for j in range(i):
            ids=np.intersect1d(a,supports[j],assume_unique=True)
            if not len(ids):
                continue
            x=positions[i]-points[ids];y=positions[j]-points[ids]
            norm=np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1)
            good=(norm>1e-8)&(np.einsum("ij,ij->i",x,y)<=cutoff*norm)
            ids=ids[good].astype(np.int32,copy=False)
            if len(ids):
                count[ids]+=1
                pairs[i].append((j,ids));pairs[j].append((i,ids))
    return count,pairs


def coverage_counts(points,supports,positions,h3):
    count=np.zeros(len(points),dtype=np.int32)
    for ids in supports:
        count[ids]+=1
    if h3["independent_views"]==1:
        return count,count.copy(),[[] for _ in supports]
    independent,pairs=pair_support(points,supports,positions,h3["view_angle_deg"])
    return count,independent,pairs


def coverage_summary(count, independent):
    n=len(count)
    single=int(np.count_nonzero(count))
    double=int(np.count_nonzero(independent))
    return {"surface_voxels":single,"independent_voxels":double,
            "surface_fraction":single/max(1,n),
            "independent_fraction":double/max(1,n)}


def refine_global_selection(frames, capture, mapping, depth_loader, *, reference_frames=None,protected_refs=()):
    """Cull retained images globally with cumulative, non-transitive certificates.

    The optional pure-simulator H3 reference is audit-only and uses the same
    measured target and projection test. No fixed image count. In independent
    source mode both domains are eligible for culling, but each removed view
    needs same-source photometric witnesses and local image coverage. Legacy
    joint mode retains its original asymmetric replacement policy.
    Weak/missing depth is not fabricated: retain weak-depth evidence and
    require the explained fraction of ALL sampled pixels, including invalid
    depth in the denominator. This conservatively protects large glass holes.
    """
    cfg=settings(mapping)
    if not cfg["enabled"]:
        return {"protocol":PROTOCOL,"status":"disabled"}
    h3=h3_settings(mapping)
    max_depth=float(mapping.get("max_depth_m",10.))
    root=Path(capture)
    rows=candidates(frames)
    if not rows or not any(row[3] for row in rows):
        return {"protocol":PROTOCOL,"status":"no_joint_originals"}
    print("Global photo refinement: building measured robot target",flush=True)
    target_keys,points=robot_target(frames,root,depth_loader,h3,max_depth)
    key_index={k:i for i,k in enumerate(target_keys)}
    supports=[];positions=[];profiles=[];raw_counts=[];extra_counts=[]
    for i,(frame,name,record,original,decision) in enumerate(rows):
        camera=record["camera"]
        depth=depth_loader(relpath(root,record["depth"]))
        with Image.open(relpath(root,record["rgb"])) as im:
            rgb=np.asarray(im.convert("RGB"))
        ids=projected_support(points,camera,depth,h3["voxel_m"],max_depth)
        supports.append(ids);positions.append(np.asarray(camera["position"],np.float32))
        profiles.append(appearance_profile(camera,depth,rgb))
        keys,_=voxel_samples(sampled_points(camera,depth,h3["grid"],max_depth),h3["voxel_m"])
        raw_ids=np.asarray(sorted({key_index[tuple(k)] for k in keys.tolist()
                                  if tuple(k) in key_index}),dtype=np.int32)
        raw_counts.append(len(raw_ids))
        extra_counts.append(len(np.setdiff1d(ids,raw_ids,assume_unique=True)))
        if (i+1)%100==0:
            print(f"Global projection: {i+1}/{len(rows)} photos",flush=True)
    count,independent,pairs=coverage_counts(points,supports,positions,h3)
    before=coverage_summary(count,independent)
    before_single=count>0
    before_double=independent>0
    ref_report=None
    reference_single=reference_double=None
    if reference_frames is not None:
        refs=candidates(reference_frames)
        known={(frame["id"],name):i for i,(frame,name,*_) in enumerate(rows)}
        rs=[];rp=[]
        for frame,name,record,original,_ in refs:
            if original:
                raise ValueError("expected pure simulator reference")
            idx=known.get((frame["id"],name))
            if idx is not None:
                rs.append(supports[idx]);rp.append(positions[idx])
            else:
                d=depth_loader(relpath(root,record["depth"]))
                rs.append(projected_support(points,record["camera"],d,h3["voxel_m"],max_depth))
                rp.append(np.asarray(record["camera"]["position"],np.float32))
        rc,ri,_=coverage_counts(points,rs,rp,h3)
        reference_single=rc>0
        reference_double=ri>0
        ref_report={"photos":len(refs),**coverage_summary(rc,ri),
                    "joint_missing_reference_surface_voxels":int(np.count_nonzero((rc>0)&~before_single)),
                    "joint_missing_reference_independent_voxels":int(np.count_nonzero((ri>0)&~before_double))}
        del rc,ri,rs,rp
    # Keep all support already present up to configured tolerances; never
    # hide an upstream coverage deficit by pretending to meet a reference.
    min_single=ceil(cfg["min_surface_retained"]*before["surface_voxels"])
    min_double=ceil(cfg["min_independent_retained"]*before["independent_voxels"])
    if ref_report:
        # Preserve identities, not just equal numbers of covered voxels.
        # If online selection already missed reference support, keep all
        # available reference support rather than worsening that deficit.
        min_reference_single=min(int(np.count_nonzero(reference_single&before_single)),
                                  ceil(cfg["min_surface_retained"]*ref_report["surface_voxels"]))
        min_reference_double=min(int(np.count_nonzero(reference_double&before_double)),
                                  ceil(cfg["min_independent_retained"]*ref_report["independent_voxels"]))
    active=set(range(len(rows)))
    removed={}
    witnesses={}
    reasons=Counter()
    checks={}
    # Preserve the pure-render H3 pool as a starting point, not a quota.
    # In source-preserving mode both domains can shrink. Geometry alone
    # cannot certify that a different image domain preserved object appearance.
    independent_sources=h3.get("independent_source_ledgers",False)
    # Reuse the aligned RGB-D certificate on local image tiles as well as
    # the whole image. Include invalid depth samples in each denominator:
    # a small transparent object must not disappear behind a global average.
    valid_certificate=cfg["valid_depth_visual_certificate"]
    local_tiles=[]
    if independent_sources or valid_certificate:
        for profile in profiles:
            depth=profile["depth"]
            yy,xx=np.indices(depth.shape)
            tiles=(yy*6//depth.shape[0])*6+xx*6//depth.shape[1]
            valid=np.isfinite(depth)&(depth>.15)&(depth<10.)
            measured=np.bincount(tiles[valid],minlength=36)
            total=np.bincount(tiles.ravel(),minlength=36)
            # Only substantial, textured weak-depth patches demand separate
            # 2-D evidence. Uniform scan holes are not semantic observations.
            weak=set()
            salient=set()
            for t in range(36):
                yy0,xx0=np.where(tiles==t)
                if not len(yy0):
                    continue
                crop=profile["color"][max(0,yy0.min()-1):yy0.max()+2,
                                      max(0,xx0.min()-1):xx0.max()+2]
                if np.max(np.ptp(crop.reshape(-1,3),axis=0))>=.20:
                    salient.add(t)
                missing=profile["color"][(tiles==t)&~valid]
                if (len(missing)>=max(8,ceil(.25*total[t])) and
                        np.max(np.ptp(missing,axis=0))>=.20):
                    weak.add(t)
            local_tiles.append((tiles[valid],measured,total,tiles,valid,weak,salient))
    def local_visual_ok(i,union):
        if not independent_sources and not valid_certificate:
            return True
        ids,measured,total,_,_,_,salient=local_tiles[i]
        explained=np.bincount(ids[union],minlength=len(total))
        if not valid_certificate:
            return bool(np.all(explained>=np.ceil(cfg["min_local_visual_explained"]*total)))
        # Pool coverage across informative, measured regions instead of
        # requiring every tile to pass. Also protect a substantial coherent
        # unmatched patch even when the whole frame is mostly redundant.
        informative=np.asarray(sorted(salient),dtype=int)
        if not len(informative):
            return True
        support=measured[informative]
        missing=support-explained[informative]
        return (int(missing.sum()) <= (1-cfg["min_local_visual_explained"])*int(support.sum())+1e-9
                and not np.any((missing>=16)&(missing>=.5*support)))

    @lru_cache(maxsize=4096)
    def weak_pair(i,j):
        """Bounded same-domain 2-D check; never invent depth for holes."""
        a,b=profiles[i],profiles[j]
        if (rows[i][3]!=rows[j][3] or
                np.linalg.norm(positions[i]-positions[j])>.25 or
                abs(np.dot(a["quaternion"],b["quaternion"]))<cos(radians(10.)/2)):
            return frozenset()
        _,_,_,tiles,valid,weak,_=local_tiles[i]
        if not weak:
            return frozenset()
        # Compare local image patches within a two-sample translation for
        # nearby camera poses. This is only an appearance witness.
        ca,cb=a["color"],b["color"]
        if ca.shape!=cb.shape:
            return frozenset()
        matched=set()
        for t in weak:
            yy,xx=np.where((tiles==t)&~valid)
            for dy in range(-2,3):
                for dx in range(-2,3):
                    y,x=yy+dy,xx+dx
                    inside=(y>=0)&(y<cb.shape[0])&(x>=0)&(x<cb.shape[1])
                    if not inside.any():
                        continue
                    delta=np.max(np.abs(ca[yy[inside],xx[inside]]-cb[y[inside],x[inside]]),axis=1)
                    if np.count_nonzero(delta<=.20)>=ceil(cfg["min_local_visual_explained"]*len(yy)):
                        matched.add(t)
                        break
                if t in matched:
                    break
        return frozenset(matched)
    # Cached pairwise aligned appearance. Legacy joint mode uses the original
    # geometry-only simulator-to-native certificate for historical comparisons.
    @lru_cache(maxsize=4096)
    def explained_pair(i,j):
        a,b=profiles[i],profiles[j]
        seen=np.zeros(len(a["world"]),bool);explained=seen.copy()
        if (independent_sources and rows[i][3]!=rows[j][3]) or (rows[i][3] and not rows[j][3]):
            return explained
        update_appearance_explanation(a,b,seen,explained)
        return seen if not rows[i][3] and rows[j][3] else explained

    def certificate(i,available):
        p=profiles[i]
        n=p["count"]
        # The original whole-frame safeguard still protects observations
        # without enough measured geometry. Partial holes do not count as
        # failed reprojections under the new certificate.
        minimum=(h3["min_valid_depth_fraction"] if valid_certificate else cfg["min_visual_explained"])
        if (rows[i][4].get("reason")=="rgb_only_novel"
                or len(p["world"])/max(1,n)<minimum):
            return False,0.,set(),"weak_depth_visual_protected"
        if valid_certificate:
            n=len(p["world"])
        union=np.zeros(len(p["world"]),bool)
        weak=local_tiles[i][5] if valid_certificate else set()
        weak_covered=set()
        used=set()
        for j in sorted(available,key=lambda j:(not rows[j][3],float(np.linalg.norm(positions[i]-positions[j])),j)):
            if (independent_sources and rows[i][3]!=rows[j][3]) or (rows[i][3] and not rows[j][3]):
                continue
            mask=explained_pair(i,j)
            extra_weak=weak_pair(i,j)-weak_covered if weak else set()
            if np.any(mask&~union) or extra_weak:
                used.add(j)
                union|=mask
                weak_covered.update(extra_weak)
            frac=float(np.count_nonzero(union)/max(1,n))
            if (frac>=cfg["min_visual_explained"] and local_visual_ok(i,union)
                    and weak<=weak_covered):
                return True,frac,used,"visual_redundant"
        frac=float(np.count_nonzero(union)/max(1,n))
        reason=("visual_novel_or_unproven" if frac<cfg["min_visual_explained"] else
                "textured_weak_depth_evidence_required" if not weak<=weak_covered else
                "local_visual_evidence_required")
        return False,frac,used,reason

    def local_ok(trial,indices):
        return all(not len(supports[i]) or
                   np.count_nonzero(trial[supports[i]]>0)>=ceil(cfg["min_local_retained"]*len(supports[i]))
                   for i in indices)

    # Both sources compete for removal by measured redundancy, not a quota.
    # Retain the legacy source preference only for old joint-mode comparisons.
    order=sorted(active,key=lambda i:(False if independent_sources else rows[i][3],
                    int(np.count_nonzero(count[supports[i]]==1)),
                    len(supports[i]),i))
    protected_refs=set(protected_refs)
    aliases={f["id"]:f.get("geometry_reused_from") for f in frames}
    for ref in tuple(protected_refs):
        fid,_,view=ref.partition(":")
        while aliases.get(fid):
            fid=aliases[fid];protected_refs.add(fid+":"+view)
    for index,i in enumerate(order,1):
        if rows[i][0]["id"]+":"+rows[i][1] in protected_refs:
            reasons["online_semantic_evidence_required"]+=1
            checks[i]={"reason":"online_semantic_evidence_required"}
            continue
        ids=supports[i]
        trial=count.copy();trial[ids]-=1
        if h3["independent_views"]==1:
            trial_ind=trial.copy()
        else:
            trial_ind=independent.copy()
            for j,common in pairs[i]:
                if j in active:
                    trial_ind[common]-=1
        if np.count_nonzero(trial)<min_single or np.count_nonzero(trial_ind)<min_double:
            reasons["global_surface_or_direction_required"]+=1
            checks[i]={"reason":"global_surface_or_direction_required"}
            continue
        if ref_report and (np.count_nonzero(reference_single&(trial>0))<min_reference_single
                or np.count_nonzero(reference_double&(trial_ind>0))<min_reference_double):
            reasons["pure_simulator_reference_required"]+=1
            checks[i]={"reason":"pure_simulator_reference_required"}
            continue
        if not local_ok(trial,[*removed,i]):
            reasons["local_surface_required"]+=1
            checks[i]={"reason":"local_surface_required"}
            continue
        available=active-{i}
        ok,frac,used,reason=certificate(i,available)
        if not ok:
            reasons[reason]+=1
            checks[i]={"reason":reason,"explained_fraction":frac}
            continue
        # If a previously removed view relied on i, re-certify it against
        # the final survivors. Never form chains of unsupported removals.
        updated={}
        for prev in sorted(removed):
            if i not in witnesses[prev]:
                continue
            valid,vfrac,vused,_=certificate(prev,available)
            if not valid:
                break
            updated[prev]=(vfrac,vused)
        else:
            active.remove(i)
            count,independent=trial,trial_ind
            removed[i]={"reason":"global_reprojected_visual_redundancy",
                        "explained_fraction":frac}
            witnesses[i]=used
            for prev,(vfrac,vused) in updated.items():
                witnesses[prev]=vused
                removed[prev]["explained_fraction"]=vfrac
            reasons["removed"]+=1
            if len(removed)%25==0:
                print(f"Global refinement: removed {len(removed)}/{len(rows)} photos",flush=True)
            continue
        reasons["earlier_visual_witness_required"]+=1
        checks[i]={"reason":"earlier_visual_witness_required","explained_fraction":frac}

    after=coverage_summary(count,independent)
    def ref(i):
        return rows[i][0]["id"]+":"+rows[i][1]
    decisions={}
    for i,(frame,name,record,original,_) in enumerate(rows):
        item={"selected":i in active,"source":"original" if original else "simulator",
              "reprojected_target_voxels":len(supports[i]),
              "exact_voxel_target_overlap":raw_counts[i],
              "reprojection_only_target_voxels":extra_counts[i],
              **(removed[i] if i in removed else checks.get(i,{"reason":"retained"}))}
        if i in removed:
            item["visual_witnesses"]=[ref(j) for j in sorted(witnesses[i])]
            item["final_local_surface_fraction"]=float(np.count_nonzero(count[supports[i]])/max(1,len(supports[i]))) if len(supports[i]) else 1.
        decisions[ref(i)]=item
    # Only publish the overlay after the complete, successful audit.
    for frame in frames:
        frame.pop("semantic_global_selection",None)
    for i in removed:
        frame,name,*_=rows[i]
        frame.setdefault("semantic_global_selection",{})[name]=decisions[ref(i)]
    sources=lambda indices:{"simulator":sum(not rows[i][3] for i in indices),
                            "original":sum(rows[i][3] for i in indices),
                            "total":len(indices)}
    audit={"protocol":PROTOCOL,"status":"complete","settings":cfg,
           "visual_witness_policy":("valid_depth_and_textured_2d_holes" if valid_certificate else
               "same_source_local_and_global" if independent_sources else "legacy_joint"),
           "target_voxels":len(points),"before_counts":sources(range(len(rows))),
           "after_counts":sources(active),"removed_counts":sources(removed),
           "before_coverage":before,"after_coverage":after,
           "surface_retained":after["surface_voxels"]/before["surface_voxels"] if before["surface_voxels"] else 1.,
           "independent_retained":after["independent_voxels"]/before["independent_voxels"] if before["independent_voxels"] else 1.,
           "minimum_removed_local_coverage":min((decisions[ref(i)]["final_local_surface_fraction"]
                                               for i in removed),default=1.),
           "pure_simulator_h3_reference":ref_report,
           "reasons":dict(reasons),"decisions":decisions,
           "note":"Measured sampled coverage/photometric certificates, not semantic recall or exact minimum cover."}
    if ref_report:
        ref_surface=int(np.count_nonzero(reference_single&(count>0)))
        ref_independent=int(np.count_nonzero(reference_double&(independent>0)))
        audit["reference_surface_identity_retained"]=ref_surface/ref_report["surface_voxels"] if ref_report["surface_voxels"] else 1.
        audit["reference_independent_identity_retained"]=ref_independent/ref_report["independent_voxels"] if ref_report["independent_voxels"] else 1.
        audit["reference_coverage_pass"]=bool(
            audit["reference_surface_identity_retained"]>=cfg["min_surface_retained"]
            and audit["reference_independent_identity_retained"]>=cfg["min_independent_retained"])
    return audit

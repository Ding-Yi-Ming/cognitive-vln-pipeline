"""Entrance-priority view coverage for the single joint GPT annotation.

Adapt the repository's H3 marginal multi-view coverage idea to spatial
entrance hints instead of surface voxels. These are PHOTO selection targets,
never a list of allowed doors. Calibrated frustum coverage is a proxy, not
proof that a door is visible (occlusions and transparent surfaces remain).
"""
from collections import defaultdict
from math import cos, radians
from pathlib import Path
import numpy as np

from ..io import relpath
from ..v2.original_photos import is_original


def coverage_targets(data, floors):
    from .portal_review import crossing_candidates
    targets=defaultdict(list)
    def add(fid,key,point,kind,refs=()):
        if fid in floors:
            targets[fid].append({"id":key,"xyz":list(map(float,point)),
                                 "kind":kind,"refs":sorted(set(refs))})
    # Existing measured crossing hints receive priority but never constrain
    # what GPT can discover. Keep open passages and interior hints alike.
    for ident,g in crossing_candidates(data).items():
        if g["edges"]:
            point=np.mean(list(g["edges"].values()),axis=0)
            add(g["floor"],ident,point,"crossing_hint")
    sem=data["semantic"]
    # Previously confirmed evidence can be reused as input photos, not as
    # asserted portal identities or ground truth in the new annotation.
    for ident,p in sem.get("portals",{}).items():
        if p.get("position") is not None:
            add(p["floor"],"previous:"+ident,p["position"],"previous_entrance",
                p.get("evidence_refs",[]))
    nodes=data["geometry"]["nodes"]
    seen=set()
    for e in data["geometry"]["edges"].values():
        a,b=nodes[e["from"]],nodes[e["to"]]
        if a["floor"]==b["floor"]:
            continue
        pair=tuple(sorted((e["from"],e["to"])))
        if pair in seen:continue
        seen.add(pair)
        for n in (a,b):
            add(n["floor"],"height:"+":".join(pair),n["position"],"height_transition")
    # Cover ordinary region interiors AND perimeter bins, including closed
    # doors or showers that have no measured crossing candidate.
    for rid,r in sorted(sem["regions"].items()):
        fid=r["floor"]
        if fid not in floors:continue
        f=floors[fid]
        cells={tuple(c) for c in r.get("cells",[])}
        step=max(1,round(.75/f.cell))
        bins=defaultdict(list)
        for x,z in sorted(cells):
            boundary=any((x+dx,z+dz) not in cells for dx,dz in ((1,0),(-1,0),(0,1),(0,-1)))
            bins[(x//step,z//step,boundary)].append((x,z))
        for (x,z,boundary),group in sorted(bins.items()):
            center=np.mean(group,axis=0)
            cell=min(group,key=lambda c:(float(np.linalg.norm(np.asarray(c)-center)),c))
            add(fid,f"space:{rid}:{x}:{z}:{int(boundary)}",f.xyz(cell),
                "perimeter" if boundary else "interior")
    return targets


def available_views(data,capture,image_paths):
    """Use every available measured RGB, not only SAM detector keyframes."""
    refs=defaultdict(set)
    for rid,r in data["semantic"]["regions"].items():
        for ref in r.get("evidence_refs",[]):
            refs[ref].add(rid)
    rows=[]
    for fid,frame in sorted(data.get("frames",{}).items()):
        for view,record in sorted(frame.get("views",{}).items()):
            if is_original(record):
                continue
            ref=fid+":"+view
            camera=record.get("camera",{})
            pos=camera.get("position")
            q=camera.get("rotation_xyzw")
            if (not isinstance(pos,(list,tuple)) or len(pos)!=3 or
                not isinstance(q,(list,tuple)) or len(q)!=4 or
                not np.isfinite([*pos,*q]).all() or np.linalg.norm(q)<1e-8):
                continue
            if any(not isinstance(camera.get(k),(int,float)) or camera[k]<=0
                   for k in ("fx","fy","width","height")):
                continue
            if any(not isinstance(camera.get(k),(int,float)) or not np.isfinite(camera[k])
                   for k in ("cx","cy")):
                continue
            path=(image_paths or {}).get(ref)
            if path is None or not Path(path).is_file():
                if not record.get("rgb"):
                    continue
                path=relpath(capture,record["rgb"])
            if not Path(path).is_file():
                continue
            rows.append((0.,ref,Path(path),camera,sorted(refs[ref])))
    return rows


def frustum_scores(rows, targets):
    """Calibrated projection, using two heights to avoid a floor-only test."""
    points=np.asarray([t["xyz"] for t in targets],dtype=float)
    quality=np.zeros((len(rows),len(targets)),dtype=np.float32)
    bearings=np.zeros((len(rows),len(targets),2),dtype=np.float32)
    by_ref={row[1]:i for i,row in enumerate(rows)}
    for i,row in enumerate(rows):
        camera=row[3];pos=np.asarray(camera["position"],float)
        q=np.asarray(camera["rotation_xyzw"],float);q/=np.linalg.norm(q)
        axis=-q[:3]
        delta=points-pos
        horizontal=np.linalg.norm(delta[:,[0,2]],axis=1)
        bearings[i]=delta[:,[0,2]]/np.maximum(horizontal[:,None],1e-6)
        for height in (.65,1.25):
            world=delta.copy();world[:,1]+=height
            local=world+2*np.cross(axis,np.cross(axis,world)+q[3]*world)
            depth=-local[:,2]
            z=np.maximum(depth,1e-6)
            u=camera["fx"]*local[:,0]/z+camera["cx"]
            v=camera["cy"]-camera["fy"]*local[:,1]/z
            valid=(depth>.15)&(horizontal<=4.5)&(u>=0)&(u<camera["width"])&(v>=0)&(v<camera["height"])
            # Favor the center of the image and useful observation distance,
            # not an extreme crop or a camera almost on the target itself.
            center=np.maximum(0.,1.-.5*(np.abs(u-camera["cx"])/camera["width"]
                                      +np.abs(v-camera["cy"])/camera["height"]))
            score=center/(1.+np.abs(horizontal-1.5)/3.)
            quality[i]=np.maximum(quality[i],np.where(valid,score,0.))
    # Prior GPT photo refs are evidence retrieval hints only. Keep their
    # strong priority even if the old door coordinate is slightly inaccurate.
    for j,t in enumerate(targets):
        for ref in t["refs"]:
            if ref in by_ref:quality[by_ref[ref],j]=max(1.,quality[by_ref[ref],j])
    return quality,bearings


def greedy_multiview(rows,targets,quality,bearings,limit):
    """Greedy weighted marginal coverage, with diversity for the second view."""
    n,m=quality.shape
    if not n or not m:return [],np.zeros(m,dtype=int)
    high=np.asarray([t["kind"] not in {"perimeter","interior"} for t in targets])
    weights=np.asarray([5. if t["kind"]=="previous_entrance" else
                        4. if t["kind"] in {"crossing_hint","height_transition"} else
                        1. if t["kind"]=="perimeter" else .5 for t in targets])
    count=np.zeros(m,dtype=int)
    first=np.full(m,-1,dtype=int)
    chosen=[];used=np.zeros(n,dtype=bool)
    positions=np.asarray([r[3]["position"] for r in rows])
    # First cover as many distinct entrance locations as possible, then
    # seek independent second views; generic space coverage comes last.
    for phase,desired in ((high,1),(high,2),(~high,1),(~high,2)):
        while len(chosen)<limit:
            active=phase&(count<desired)
            if not active.any():break
            # A selected photograph contributes to ALL locations it covers,
            # even locations outside the currently prioritized phase.
            eligible=(quality>0)&(count<2)
            second=np.flatnonzero(count==1)
            if second.size:
                prior=first[second]
                dot=np.einsum("ijk,jk->ij",bearings[:,second,:],bearings[prior,second,:])
                displacement=np.linalg.norm(positions[:,None,:]-positions[prior][None,:,:],axis=2)
                # Independent support is preferred in selection, not a
                # semantic acceptance gate for GPT's confirmed entrances.
                eligible[:,second]&=(dot<=cos(radians(12)))&(displacement>=.20)
            gain=np.sum(eligible*active*quality*weights,axis=1)
            gain[used]=-1
            best=int(np.argmax(gain))
            if gain[best]<=0:break
            hits=np.flatnonzero(eligible[best])
            new=hits[count[hits]==0];first[new]=best
            count[hits]+=1;used[best]=True;chosen.append(best)
    return chosen,count


def prioritize_entrance_views(data,floors,capture,image_paths,limit):
    rows=available_views(data,capture,image_paths)
    targets=coverage_targets(data,floors)
    result={};audit={}
    for fid,f in sorted(floors.items()):
        # Adjacent height layers may share actual camera observations.
        local=[r for r in rows if -.2<=r[3]["position"][1]-f.y<=3.]
        ts=targets.get(fid,[])
        if not local or not ts:
            result[fid]=[]
            audit[str(fid)]={"available_views":len(local),"targets":len(ts),
                             "coverage":[],"selected":0}
            continue
        quality,bearings=frustum_scores(local,ts)
        chosen,count=greedy_multiview(local,ts,quality,bearings,limit)
        result[fid]=[local[i] for i in chosen]
        # Coverage is expressly a pose/frustum estimate, not visual recall.
        details=[{"id":t["id"],"kind":t["kind"],"xyz":t["xyz"],
                  "estimated_independent_views":int(count[j]),
                  "available_frustum_views":int(np.count_nonzero(quality[:,j])),
                  "selected_frustum_refs":[local[i][1] for i in chosen if quality[i,j]>0]}
                 for j,t in enumerate(ts)]
        primary=[r for r in details if r["kind"] not in {"perimeter","interior"}]
        audit[str(fid)]={"available_views":len(local),"targets":len(ts),"selected":len(chosen),
                         "priority_targets":len(primary),
                         "priority_two_view_coverage":sum(r["estimated_independent_views"]>=2 for r in primary),
                         "priority_uncovered":sum(r["estimated_independent_views"]==0 for r in primary),
                         "coverage":details}
    return result,audit

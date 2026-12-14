"""View-bound RGB-D evidence for water, drops, and other non-walkable surfaces.

Visual annotations propose a region, not a traversability verdict. Only actual
depth returns, independently observed from separated camera stations, certify
cells. Unknown pixels and unseen interiors never acquire guessed coordinates.
"""
from collections import defaultdict
from math import dist, isfinite

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import label

from ..habitat import camera_points


CATEGORIES={"swimming_pool","water","drop_off","void","glass"}
WATER_CATEGORIES={"swimming_pool","water"}
MIN_STATION_SEPARATION_M=.25


def validate_hazard_marks(marks,views):
    if not isinstance(marks,list) or len(marks)>8:
        raise ValueError("hazards must be a list of at most eight visible surface annotations")
    for mark in marks:
        if not isinstance(mark,dict) or mark.get("category") not in CATEGORIES or mark.get("view") not in views:
            raise ValueError("hazard category and view must refer to offered actual evidence")
        polygon=mark.get("polygon")
        if not isinstance(polygon,list) or not 3<=len(polygon)<=16:
            raise ValueError("hazard polygon must contain 3–16 normalized image vertices")
        if any(not isinstance(p,list) or len(p)!=2 or any(type(v) not in (int,float)
                       or not isfinite(v) or not 0<=v<=1 for v in p) for p in polygon):
            raise ValueError("hazard vertices must be normalized coordinates within the actual view")
        area=abs(sum(a[0]*b[1]-b[0]*a[1] for a,b in zip(polygon,polygon[1:]+polygon[:1])))/2
        if area<.0001:
            raise ValueError("hazard polygon has no usable image area")


def glass_boundary(mask,depth,camera,foot,cell,max_depth,audit=None):
    """Recover a floor-reaching glass segment from compatible paired supports.

    A small distant window must not connect a nearer door jamb to the
    background. Missing/transmitted depth is not itself a physical barrier.
    """
    def reject(reason):
        if audit is not None: audit["reason"]=reason
        return set()

    h,w=mask.shape
    valid=np.isfinite(depth)&(depth>.1)&(depth<max_depth)
    pairs=[]
    eligible=0
    for v in range(h):
        cols=np.flatnonzero(mask[v])
        if len(cols)<3: continue
        left,right=cols[0],cols[-1]
        # A disconnected mask row must not bridge separate structures.
        if len(cols)<.80*(right-left+1): continue
        band=max(2,min(round(w*.035),round((right-left+1)*.20)))
        lu=np.flatnonzero(valid[v,max(0,left-band):left])+max(0,left-band)
        ru=np.flatnonzero(valid[v,right+1:min(w,right+1+band)])+right+1
        if not len(lu) or not len(ru): continue
        eligible+=1
        # Nearest in IMAGE space, not the minimum depth in the entire band.
        l,r=int(lu[-1]),int(ru[0])
        dl,dr=float(depth[v,l]),float(depth[v,r])
        apparent=(r-l)*min(dl,dr)/float(camera["fx"])
        # Allow slanted glass, but reject depth jumps much larger than
        # the observed horizontal extent (foreground/background mixing).
        if abs(dl-dr)>max(.20,1.5*apparent+.15): continue
        pairs.append((v,l,r,apparent))
    if audit is not None:
        audit.update(paired_rows=len(pairs),candidate_rows=eligible)
    if len(pairs)<6 or len(pairs)<.65*eligible:
        return reject("incompatible_or_missing_paired_depth")
    v,l,r=np.asarray([p[:3] for p in pairs],dtype=int).T
    pts_l=camera_points(l,v,depth[v,l],camera)
    pts_r=camera_points(r,v,depth[v,r],camera)
    good=((pts_l[:,1]>foot[1]+.12)&(pts_l[:,1]<foot[1]+1.55)&
          (pts_r[:,1]>foot[1]+.12)&(pts_r[:,1]<foot[1]+1.55))
    if good.sum()<6: return reject("no_body_height_support")
    left,right=pts_l[good][:,[0,2]],pts_r[good][:,[0,2]]
    ca,cb=np.median(left,axis=0),np.median(right,axis=0)
    inliers=(np.linalg.norm(left-ca,axis=1)<.13)&(np.linalg.norm(right-cb,axis=1)<.13)
    if inliers.sum()<6 or inliers.mean()<.60: return reject("inconsistent_paired_anchors")
    a,b=np.median(left[inliers],axis=0),np.median(right[inliers],axis=0)
    span=float(np.linalg.norm(b-a))
    apparent=float(np.median(np.asarray([p[3] for p in pairs])[good][inliers]))
    if audit is not None: audit.update(span_m=span,apparent_width_m=apparent)
    if not .2<=span<=5. or span>2.*apparent+.15:
        return reject("span_inconsistent_with_mask")
    normal=np.array([-(b-a)[1],(b-a)[0]])/span
    origin=np.asarray(camera["position"])
    o=origin[[0,2]]
    sign=np.sign((o-a)@normal)
    if abs((o-a)@normal)<.15: return reject("degenerate_plane")
    # Intersect lower mask silhouette with the measured vertical plane.
    # A raised window is not a floor obstacle. Bottom-clipped or unsupported
    # silhouettes remain unverified rather than inventing an opaque wall.
    columns=np.flatnonzero(mask.any(axis=0))
    columns=columns[max(1,len(columns)//10):len(columns)-max(1,len(columns)//10)]
    if len(columns)<3: return reject("insufficient_lower_silhouette")
    bottom=np.array([np.flatnonzero(mask[:,u])[-1] for u in columns])
    if np.mean(bottom>=h-2)>.20: return reject("lower_silhouette_clipped")
    rays=camera_points(columns,bottom,np.ones(len(columns)),camera)-origin
    den=rays[:,[0,2]]@normal
    usable=np.abs(den)>1e-6
    t=np.zeros(len(den))
    t[usable]=((a-o)@normal)/den[usable]
    usable&=(t>.1)&(t<max_depth)
    if usable.mean()<.70: return reject("unsupported_lower_silhouette")
    bottom_height=float(np.median(origin[1]+rays[usable,1]*t[usable]-foot[1]))
    if audit is not None: audit["bottom_height_m"]=bottom_height
    if not -.30<=bottom_height<=.35: return reject("not_floor_reaching")
    v,u=np.nonzero(mask&valid)
    if len(u):
        subs=np.arange(0,len(u),max(1,len(u)//500))
        pts=camera_points(u[subs],v[subs],depth[v[subs],u[subs]],camera)
        signed=(pts[:,[0,2]]-a)@normal*sign
        if np.mean(signed>.12)>.15 or (np.mean(signed<-.15)<.25 and
                                     len(u)>.50*mask.sum()):
            return reject("interior_depth_inconsistent")
    if audit is not None: audit["reason"]="floor_reaching_paired_support"
    return {tuple(map(int,p)) for p in np.floor(np.linspace(a,b,max(2,int(span/cell*3)+1))/cell).astype(int)}


def anchored_missing_water(mask,depth,camera,foot,cell,max_depth):
    """Use the existing v8 measured-ground-anchored zero-depth projection.

    Only the overlap with the actual water polygon and its own zero-depth
    pixels becomes a semantic hazard. No ray is extended beyond the v8
    support limits; unanchored blackness remains unknown.
    """
    from .support_boundary import MissingGroundEvidence
    missing=np.asarray(mask)&np.isfinite(depth)&(depth==0)
    if missing.sum()<16:
        return set()
    local=MissingGroundEvidence(cell,max_depth)
    local.observe_depth(depth,camera,foot)
    rows=[(x,z,y) for (x,z),heights in local.region.items() for y in heights]
    if not rows:
        return set()
    cells=np.asarray(rows,dtype=float)
    xyz=np.column_stack(((cells[:,0]+.5)*cell,cells[:,2],(cells[:,1]+.5)*cell))
    q=np.asarray(camera["rotation_xyzw"],dtype=float)
    rel=xyz-np.asarray(camera["position"],dtype=float)
    axis=-q[:3]
    optical=rel+2*np.cross(axis,np.cross(axis,rel)+q[3]*rel)
    d=-optical[:,2]
    i=np.flatnonzero((d>.1)&(d<max_depth))
    if not len(i):
        return set()
    u=np.rint(camera["cx"]+camera["fx"]*optical[i,0]/d[i]).astype(int)
    v=np.rint(camera["cy"]-camera["fy"]*optical[i,1]/d[i]).astype(int)
    h,w=depth.shape
    inside=(u>=0)&(u<w)&(v>=0)&(v<h)
    i,u,v=i[inside],u[inside],v[inside]
    return {tuple(map(int,p)) for p in cells[i[missing[v,u]],:2]}


class HazardEvidence:
    def __init__(self,cell,max_depth):
        self.cell,self.max_depth=cell,max_depth
        self.votes=defaultdict(lambda:defaultdict(lambda:defaultdict(dict)))
        self.observations={}
        self.rejected=set()
        self._confirmed=defaultdict(lambda:defaultdict(set))
        # Repeated water labels alone cannot distinguish a level floor/rug
        # from a level water surface. Keep the tentative safety veto, but
        # require strong geometric evidence or source-bound GPT confirmation.
        self.strong_water_votes=set()
        self.reviewed_water_confirmations=set()

    def observe(self,layer,foot,depth,camera,ref,mark):
        category=mark["category"]
        signature=(ref,category,tuple(map(tuple,mark["polygon"])))
        if signature in self.observations:
            return
        depth=np.asarray(depth).squeeze()
        h,w=depth.shape
        mask=Image.new("1",(w,h))
        ImageDraw.Draw(mask).polygon([(int(x*(w-1)),int(y*(h-1))) for x,y in mark["polygon"]],fill=1)
        # Use real returned pixels only, never ray-plane fill across missing depth.
        valid=np.asarray(mask)&np.isfinite(depth)&(depth>.10)&(depth<self.max_depth)
        v,u=np.nonzero(valid)
        projection={}
        lower_cells=set()
        if category=="glass":
            cells=glass_boundary(np.asarray(mask),depth,camera,foot,self.cell,self.max_depth,projection)
        elif len(u):
            points=camera_points(u,v,depth[v,u],camera)
            relative=points[:,1]-foot[1]
            # Water may be approximately level with the walking surface; drops
            # need actual lower returns. Above-floor rim/wall pixels are rejected.
            good=np.isfinite(points).all(axis=1)&(relative<=(-.25 if category in {"drop_off","void"} else .08))
            coords=np.floor(points[good][:,[0,2]]/self.cell).astype(int)
            unique,counts=np.unique(coords,axis=0,return_counts=True)
            cells={tuple(map(int,p)) for p,n in zip(unique,counts) if n>=2}
            if category in WATER_CATEGORIES:
                lower=np.isfinite(points).all(axis=1)&(relative<=-.25)
                coords=np.floor(points[lower][:,[0,2]]/self.cell).astype(int)
                unique,counts=np.unique(coords,axis=0,return_counts=True)
                lower_cells={tuple(map(int,p)) for p,n in zip(unique,counts) if n>=2}
        else:
            cells=set()
        strong=set()
        if category in WATER_CATEGORIES:
            measured_count=len(cells)
            anchored=anchored_missing_water(np.asarray(mask),depth,camera,foot,self.cell,self.max_depth)
            cells |= anchored
            strong=lower_cells|anchored
            projection.update(measured_return_cells=measured_count,
                              anchored_missing_cells=len(anchored),
                              lower_return_cells=len(lower_cells),
                              strong_water_cells=len(strong),
                              weak_water_cells=len(cells-strong),
                              inferred_from_ground_anchored_missing_depth=bool(anchored))
        station=tuple(float(x) for x in camera["position"])
        for cell in cells:
            evidence=self.votes[layer][category][cell]
            if category in WATER_CATEGORIES:
                if cell in strong:
                    self.strong_water_votes.add((layer,category,cell,ref))
            elif any(dist(station,old)>=MIN_STATION_SEPARATION_M for old in evidence.values()):
                self._confirmed[layer][category].add(cell)
            evidence[ref]=station
        self.observations[signature]={"category":category,"floor_id":layer,"evidence_ref":ref,
                                      "polygon":mark["polygon"],"camera_position":list(station),
                                      "depth_supported_cells":len(cells),
                                      "status":"depth_supported_candidate" if cells else "visual_only_no_depth"}
        if projection:
            self.observations[signature]["projection_audit"]=projection

    def confirm_water_review(self,layer,category,cell,refs):
        """Record only the original source votes approved by GPT."""
        if category not in WATER_CATEGORIES:
            raise ValueError("water confirmation requires a water category")
        if not refs or not set(refs)<=set(self.votes.get(layer,{}).get(category,{}).get(cell,{})):
            raise ValueError("water confirmation requires original source votes")
        self.reviewed_water_confirmations.update((layer,category,cell,ref) for ref in refs)

    def water_confirmed(self,layer,category,cell,active):
        if any((layer,category,cell,ref) in self.reviewed_water_confirmations for ref in active):
            return True
        stations=[station for ref,station in active.items()
                  if (layer,category,cell,ref) in self.strong_water_votes]
        return any(dist(a,b)>=MIN_STATION_SEPARATION_M
                   for i,a in enumerate(stations) for b in stations[i+1:])

    def active_votes(self,layer,category):
        cells=self.votes.get(layer,{}).get(category,{})
        if not self.rejected: return cells
        result={}
        for cell,refs in cells.items():
            active={ref:station for ref,station in refs.items()
                    if (layer,category,cell,ref) not in self.rejected}
            if active: result[cell]=active
        return result

    def keys(self,layer,walk=()):
        return set().union(*(set(self.active_votes(layer,category))
                     for category in self.votes.get(layer,{})))-set(walk)

    def blocks_cell(self,layer,cell):
        return any((layer,category,cell,ref) not in self.rejected
                   for category,cells in self.votes.get(layer,{}).items()
                   for ref in cells.get(cell,{}))

    def masks(self,layer,origin,shape,walk):
        confirmed=np.zeros(shape,dtype=bool);suspected=confirmed.copy();regions=[]
        for category in sorted(self.votes.get(layer,{})):
            cells=self.active_votes(layer,category)
            mask=np.zeros(shape,dtype=bool);verified=mask.copy()
            for cell in cells:
                idx=tuple(np.asarray(cell)-origin)
                if walk[idx]: continue
                mask[idx]=True
                if category in WATER_CATEGORIES:
                    verified[idx]=self.water_confirmed(layer,category,cell,cells[cell])
                elif cell in self._confirmed[layer][category]:
                    stations=list(cells[cell].values())
                    if (len(cells[cell])==len(self.votes[layer][category][cell]) or
                        any(dist(a,b)>=MIN_STATION_SEPARATION_M
                            for i,a in enumerate(stations) for b in stations[i+1:])):
                        verified[idx]=True
            confirmed|=verified
            suspected|=mask&~verified
            for status,group in (("confirmed_non_traversable",verified),("suspected_non_traversable",mask&~verified)):
                labels,n=label(group)
                for i in range(1,n+1):
                    local=np.argwhere(labels==i)
                    refs=sorted({ref for p in local for ref in cells[tuple(p+origin)]})
                    regions.append({"category":category,"status":status,"cells":local.tolist(),
                                    "evidence_refs":refs})
        return confirmed,suspected&~confirmed,regions

    def report(self):
        # Historical polygons stay intact; expose the effective rejection state
        # so later semantic reviewers do not mistake retracted evidence for walls.
        removed=defaultdict(set)
        for layer,category,cell,ref in self.rejected:
            if ref in self.votes.get(layer,{}).get(category,{}).get(cell,{}):
                removed[(layer,category,ref)].add(cell)
        result=[]
        for key in sorted(self.observations):
            row=self.observations[key]
            count=len(removed[(row["floor_id"],row["category"],row["evidence_ref"])])
            result.append({**row,"retracted_by_gpt_cells_for_view":count} if count else row)
        return result


def apply_marks(fusion,frames,decision,load_depth,root):
    """Same exact archived RGB-D inputs for collection, resume and offline build."""
    marks=decision.get("choice",{}).get("hazards",[])
    if not marks: return
    frame=frames[decision["frame"]]
    surveyed=(decision.get("route_survey") or {}).get("frames",{})
    labels=set(frame["views"])|set(surveyed)
    validate_hazard_marks(marks,labels)
    from ..io import relpath
    for mark in marks:
        view=mark["view"]
        if view in frame["views"]:
            actual=frame;actual_view=view
        else:
            actual=frames[surveyed[view]];actual_view="front"
        if actual["episode_id"]!=frame["episode_id"]:
            raise ValueError("hazard evidence must belong to the actual decision task")
        item=actual["views"][actual_view]
        foot=actual["pose"]["position"]
        layer=fusion.floor(foot[1])["id"]
        fusion.hazards.observe(layer,foot,load_depth(relpath(root,item["depth"])),
                               item["camera"],f'{actual["id"]}:{actual_view}',mark)
        fusion.invalidate(layer)


def detector_marks(response,view,min_confidence=.55):
    """Adapt SAM text-prompt segments for unusual barriers."""
    names={"swimming pool":"swimming_pool","water surface":"water","water":"water",
           "glass door":"glass","glass wall":"glass","glass partition":"glass","glass panel":"glass",
           "glass shower door":"glass","glass shower partition":"glass","glass railing":"glass","glass window":"glass"}
    marks=[]
    for row in response.get("detections",[]):
        category=names.get(str(row.get("category","")).lower().replace("_"," ").strip())
        if not category or float(row.get("confidence",0))<min_confidence: continue
        polygon=row.get("polygon",[])
        if len(polygon)>16:
            polygon=[polygon[i] for i in np.linspace(0,len(polygon)-1,16).astype(int)]
        mark={"category":category,"view":view,"polygon":polygon}
        try:
            validate_hazard_marks([mark],{view})
        except ValueError:
            continue
        marks.append(mark)
    # Preserve water evidence in the bounded online catalogue even if many
    # glass-panel prompts fired in the same photograph.
    return sorted(marks,key=lambda r:r["category"] not in {"water","swimming_pool"})[:8]


def replay_detector_marks(fusion,frame,load_depth,root):
    """Apply only archived detector marks to the original measured view."""
    marks=frame.get("boundary_marks",[])
    if marks:
        apply_marks(fusion,{frame["id"]:frame},{"frame":frame["id"],"choice":{"hazards":marks}},
                    load_depth,root)

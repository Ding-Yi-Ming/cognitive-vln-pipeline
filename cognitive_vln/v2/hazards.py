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


def glass_boundary(mask,depth,camera,foot,cell,max_depth):
    """Recover a finite glass segment from measured supports on BOTH sides.

    Reject unsupported/background-only interpretations. Do not project the
    glass mask using a possibly transmitted depth image.
    """
    h,w=mask.shape
    sides=[[],[]]
    valid=np.isfinite(depth)&(depth>.1)&(depth<max_depth)
    band=max(2,round(w*.035))
    for v in range(h):
        cols=np.flatnonzero(mask[v])
        if len(cols)<3: continue
        for i,edge in enumerate((cols[0],cols[-1])):
            a,b=(max(0,edge-band),edge) if i==0 else (edge+1,min(w,edge+1+band))
            u=np.flatnonzero(valid[v,a:b])+a
            if len(u):
                # Closest measured structure near the glass edge.
                k=u[np.argmin(depth[v,u])]
                sides[i].append((k,v))
    anchors=[]
    for side in sides:
        if len(side)<6: return set()
        u,v=np.asarray(side).T
        pts=camera_points(u,v,depth[v,u],camera)
        pts=pts[(pts[:,1]>foot[1]+.12)&(pts[:,1]<foot[1]+1.55)]
        if len(pts)<6: return set()
        center=np.median(pts[:,[0,2]],axis=0)
        inliers=np.linalg.norm(pts[:,[0,2]]-center,axis=1)<.13
        if inliers.mean()<.60: return set()
        anchors.append(np.median(pts[inliers][:,[0,2]],axis=0))
    a,b=anchors
    span=np.linalg.norm(b-a)
    if not .2<=span<=5.: return set()
    normal=np.array([-(b-a)[1],(b-a)[0]])/span
    o=np.asarray(camera["position"])[[0,2]]
    sign=np.sign((o-a)@normal)
    if abs((o-a)@normal)<.15: return set()
    v,u=np.nonzero(mask&valid)
    if len(u):
        subs=np.arange(0,len(u),max(1,len(u)//500))
        pts=camera_points(u[subs],v[subs],depth[v[subs],u[subs]],camera)
        signed=(pts[:,[0,2]]-a)@normal*sign
        # Look for transmitted or missing returns. If the interior is a nearer
        # object or lies on the background plane, do not invent glass geometry.
        if np.mean(signed>.12)>.15 or (np.mean(signed<-.15)<.25 and
                                     len(u)>.50*mask.sum()): return set()
    return {tuple(map(int,p)) for p in np.floor(np.linspace(a,b,max(2,int(span/cell*3)+1))/cell).astype(int)}


class HazardEvidence:
    def __init__(self,cell,max_depth):
        self.cell,self.max_depth=cell,max_depth
        self.votes=defaultdict(lambda:defaultdict(lambda:defaultdict(dict)))
        self.observations={}
        self._confirmed=defaultdict(lambda:defaultdict(set))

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
        if category=="glass":
            cells=glass_boundary(np.asarray(mask),depth,camera,foot,self.cell,self.max_depth)
        elif len(u):
            points=camera_points(u,v,depth[v,u],camera)
            relative=points[:,1]-foot[1]
            # Water may be approximately level with the walking surface; drops
            # need actual lower returns. Above-floor rim/wall pixels are rejected.
            good=np.isfinite(points).all(axis=1)&(relative<=(-.25 if category in {"drop_off","void"} else .08))
            coords=np.floor(points[good][:,[0,2]]/self.cell).astype(int)
            unique,counts=np.unique(coords,axis=0,return_counts=True)
            cells={tuple(map(int,p)) for p,n in zip(unique,counts) if n>=2}
        else:
            cells=set()
        station=tuple(float(x) for x in camera["position"])
        for cell in cells:
            evidence=self.votes[layer][category][cell]
            if any(dist(station,old)>=MIN_STATION_SEPARATION_M for old in evidence.values()):
                self._confirmed[layer][category].add(cell)
            evidence[ref]=station
        self.observations[signature]={"category":category,"floor_id":layer,"evidence_ref":ref,
                                      "polygon":mark["polygon"],"camera_position":list(station),
                                      "depth_supported_cells":len(cells),
                                      "status":"depth_supported_candidate" if cells else "visual_only_no_depth"}

    def keys(self,layer,walk=()):
        return set().union(*(set(cells) for cells in self.votes.get(layer,{}).values()))-set(walk)

    def masks(self,layer,origin,shape,walk):
        confirmed=np.zeros(shape,dtype=bool);suspected=confirmed.copy();regions=[]
        for category,cells in sorted(self.votes.get(layer,{}).items()):
            mask=np.zeros(shape,dtype=bool);verified=mask.copy()
            for cell in cells:
                idx=tuple(np.asarray(cell)-origin)
                if walk[idx]: continue
                mask[idx]=True
                if cell in self._confirmed[layer][category]:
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
        return [self.observations[key] for key in sorted(self.observations)]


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
    """Reuse YOLOE segmentation for unusual barriers, no additional model."""
    names={"swimming pool":"swimming_pool","water surface":"water","water":"water",
           "glass door":"glass","glass wall":"glass","glass partition":"glass","glass panel":"glass"}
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
    return marks[:8]


def replay_detector_marks(fusion,frame,load_depth,root):
    """Apply only archived detector marks to the original measured view."""
    marks=frame.get("boundary_marks",[])
    if marks:
        apply_marks(fusion,{frame["id"]:frame},{"frame":frame["id"],"choice":{"hazards":marks}},
                    load_depth,root)

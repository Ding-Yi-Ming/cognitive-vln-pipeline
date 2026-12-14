"""Online, source-independent semantic keyframes on actually observed RGB-D.

H2-Mapping: coverage maximization over observed voxels.
OVI-MAP: keep nonredundant directional surface evidence.
This is an adaptation for selecting whole-scene images before instance
segmentation, not either paper's complete mapping algorithm. The collector
never receives original-photo indexes, test poses or annotated objects.
"""
from collections import Counter, defaultdict
from math import cos, radians
import numpy as np
from PIL import Image

from ..habitat import camera_points
from ..io import relpath

PROTOCOL="online_surface_coverage_acquisition_v1"
DEFAULTS={"enabled":False,"voxel_m":.15,"station_m":1.0,"grid":32,
          "novel_surface_fraction":.15,"novel_direction_fraction":.15,
          "local_novel_fraction":.40,"visual_change":.20,"probe_every":12}


def settings(mapping):
    cfg={**DEFAULTS,**mapping.get("coverage_acquisition",{})}
    if (type(cfg["enabled"]) is not bool or not .05<=cfg["voxel_m"]<=.30
            or not .25<=cfg["station_m"]<=2 or cfg["grid"] not in (16,32,64)
            or any(not 0<cfg[key]<=1 for key in ("novel_surface_fraction",
                "novel_direction_fraction","local_novel_fraction","visual_change"))
            or type(cfg["probe_every"]) is not int or cfg["probe_every"]<1):
        raise ValueError("invalid mapping.coverage_acquisition")
    return cfg


class CoverageAcquisition:
    def __init__(self,mapping):
        self.cfg=settings(mapping)
        self.surface=set()
        self.direction=set()
        self.stations=set()
        self.colors={}
        self.nearby=defaultdict(list)
        self.stats=Counter()
        self.redundant=0

    @property
    def enabled(self):
        return self.cfg["enabled"]

    def _data(self,camera,depth,rgb):
        n=self.cfg["grid"]
        depth=np.asarray(depth).squeeze()
        if depth.shape!=(camera["height"],camera["width"]):
            raise ValueError("coverage depth differs from camera calibration")
        ys=np.linspace(0,depth.shape[0]-1,n).astype(int)
        xs=np.linspace(0,depth.shape[1]-1,n).astype(int)
        u,v=np.meshgrid(xs,ys)
        d=depth[v,u].ravel()
        # Align pixel sample locations to both independently sized RGB and depth.
        rgb=np.asarray(rgb)
        if rgb.ndim!=3 or rgb.shape[-1]!=3:
            raise ValueError("coverage RGB must be color")
        yi=np.rint(v*(rgb.shape[0]-1)/max(1,depth.shape[0]-1)).astype(int)
        xi=np.rint(u*(rgb.shape[1]-1)/max(1,depth.shape[1]-1)).astype(int)
        visual=rgb[yi,xi].astype(np.float32)/255.
        valid=np.isfinite(d)&(d>.15)&(d<10.)
        p=np.asarray(camera["position"],float)
        q=np.asarray(camera["rotation_xyzw"],float)
        p3=camera_points(u.ravel()[valid],v.ravel()[valid],d[valid],camera)
        vox=np.floor(p3/self.cfg["voxel_m"]).astype(int)
        rays=p-p3
        yaw=np.floor((np.arctan2(rays[:,0],rays[:,2])+np.pi)/(2*np.pi)*12).astype(int)%12
        el=np.floor((np.arctan2(rays[:,1],np.linalg.norm(rays[:,[0,2]],axis=1))+np.pi/2)/np.pi*6).astype(int).clip(0,5)
        surface=list(map(tuple,vox))
        direction=[(*key,int(a),int(b)) for key,a,b in zip(surface,yaw,el)]
        forward=camera_points(np.array([camera["cx"]]),np.array([camera["cy"]]),np.array([1.]),camera)[0]-p
        station=tuple(np.floor(p/self.cfg["station_m"]).astype(int))+(int(np.floor((np.arctan2(forward[0],forward[2])+np.pi/4)/(np.pi/2)))%4,)
        return p,q,station,valid,surface,direction,visual

    def _remember(self,data):
        p,q,station,valid,surface,direction,visual=data
        self.surface.update(surface)
        self.direction.update(direction)
        self.stations.add(station)
        for key,color in zip(surface,visual.reshape(-1,3)[valid]):
            if key not in self.colors:
                self.colors[key]=(color.copy(),color.copy())
            else:
                lo,hi=self.colors[key]
                np.minimum(lo,color,out=lo); np.maximum(hi,color,out=hi)
        self.nearby[station[:3]].append((p,q,visual.copy()))

    def _missing_depth_change(self,data):
        p,q,station,valid,_,_,visual=data
        if valid.all():
            return False
        invalid=~valid.reshape(visual.shape[:2])
        # Only a nearby previously selected view can show that RGB-only
        # pixels are redundant. Never delete them merely for invalid depth.
        candidates=[]
        x,y,z=station[:3]
        for dx in (-1,0,1):
            for dy in (-1,0,1):
                for dz in (-1,0,1):
                    for old,angle,pixels in self.nearby[(x+dx,y+dy,z+dz)]:
                        dist=np.linalg.norm(p-old)
                        if dist<=.75 and abs(np.dot(q,angle))>=cos(radians(25)/2):
                            candidates.append((dist,pixels))
        if not candidates:
            return True
        _,closest=min(candidates,key=lambda row:row[0])
        changed=(np.max(np.abs(visual-closest),axis=-1)>self.cfg["visual_change"])&invalid
        return self._local(changed.ravel())

    def _local(self,mask):
        n=self.cfg["grid"]
        return any(block.mean()>=self.cfg["local_novel_fraction"]
                   for block in mask.reshape(n,n).reshape(4,n//4,4,n//4).transpose(0,2,1,3).reshape(16,-1))

    def select(self,camera,depth,rgb):
        data=self._data(camera,depth,rgb)
        p,q,station,valid,points,bins,visual=data
        new=np.array([key not in self.surface for key in points],bool)
        new_dir=np.array([key not in self.direction for key in bins],bool)
        rgb_new=np.zeros(len(points),bool)
        for i,(key,color) in enumerate(zip(points,visual.reshape(-1,3)[valid])):
            if key in self.colors:
                lo,hi=self.colors[key]
                rgb_new[i]=bool(np.any(color<lo-self.cfg["visual_change"]) or np.any(color>hi+self.cfg["visual_change"]))
        def fraction(mask):
            return float(mask.mean()) if len(mask) else 0.
        def localized(mask):
            pixels=np.zeros(len(valid),bool)
            pixels[valid]=mask
            return self._local(pixels)
        surface_gain=len(set(points)-self.surface)/max(1,len(set(points)))
        direction_gain=len(set(bins)-self.direction)/max(1,len(set(bins)))
        visual_gain=fraction(rgb_new)
        if station not in self.stations:
            reason="new_station_direction"
        elif surface_gain>=self.cfg["novel_surface_fraction"] or localized(new):
            reason="new_surface"
        elif direction_gain>=self.cfg["novel_direction_fraction"] or localized(new_dir):
            reason="new_surface_direction"
        elif visual_gain>=self.cfg["novel_surface_fraction"] or localized(rgb_new) or self._missing_depth_change(data):
            reason="new_appearance"
        else:
            self.redundant+=1
            reason="coverage_probe" if self.redundant%self.cfg["probe_every"]==0 else "coverage_redundant"
        selected=reason!="coverage_redundant"
        if selected:
            self._remember(data)
        self.stats[reason]+=1
        return {"protocol":PROTOCOL,"selected":selected,"reason":reason,
                "new_surface_fraction":round(surface_gain,4),"new_direction_fraction":round(direction_gain,4),
                "new_appearance_fraction":round(visual_gain,4)}

    def restore(self,frames,capture,depth_loader):
        """Replay stored source-independent decisions, not official imagery."""
        for frame in frames:
            if frame.get("geometry_reused_from"):
                continue
            for name,decision in frame.get("semantic_acquisition",{}).items():
                if decision.get("protocol")!=PROTOCOL:
                    raise ValueError("unknown semantic acquisition protocol on resume")
                if decision["reason"] in {"coverage_probe","coverage_redundant"}:
                    self.redundant+=1
                self.stats[decision["reason"]]+=1
                if decision["selected"]:
                    view=frame["views"][name]
                    with Image.open(relpath(capture,view["rgb"])) as rgb:
                        self._remember(self._data(view["camera"],depth_loader(relpath(capture,view["depth"])),
                                                  np.asarray(rgb.convert("RGB"))))

    def report(self):
        n=sum(self.stats.values())
        return {"protocol":PROTOCOL,"enabled":self.enabled,"candidate_views":n,
                "selected_views":n-self.stats["coverage_redundant"],"counts":dict(self.stats),
                "observed_surface_voxels":len(self.surface),"directional_surface_bins":len(self.direction),
                "station_directions":len(self.stations),"settings":self.cfg}


def acquisition_decision(frame,view,dense=False):
    # Dense ablations may use all archived RGB, but cannot silently turn a
    # depth-only live observation into an acquired RGB photo.
    record=frame.get("views",{}).get(view,{})
    if record.get("rgb_role")=="geometry_only":
        return {"selected":False,"reason":"rgb_not_acquired",
                "protocol":frame.get("semantic_acquisition",{}).get(view,{}).get("protocol",PROTOCOL)}
    if dense:
        return None
    decision=frame.get("semantic_acquisition",{}).get(view)
    if decision is None and record.get("rgb_role")=="raw_observation":
        return {"selected":False,"reason":"not_selected_by_h3","protocol":PROTOCOL}
    return decision

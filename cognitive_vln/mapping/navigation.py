"""Shared physical path and live RGB-D helpers for the current navigation graph."""
from math import dist
import numpy as np
from ..pipeline.world import Grid
from ..habitat import camera_points
from .elevation import ElevationEvidence
from ..render_quality import background_fraction
from .manual import panorama
from .geometry import Floor

def _line_checked_reference(floor,a,b,skip=0.):
    n=max(2,round(dist(a,b)/(.4*floor.cell))+1)
    points=[p for p in np.linspace(a,b,n) if dist(a,p)>=skip]
    cells=[floor.index(p) for p in points]
    if not all(floor.contains(p) for p in cells):
        return False
    if floor.heights is not None and any(abs(floor.xyz(c)[1]-p[1])>.24 for c,p in zip(cells,points)):
        return False
    return all(p==q or q in dict(floor.neighbors(p)) for p,q in zip(cells,cells[1:]))



def line_checked(floor,a,b,skip=0.):
    """The same sampled height, clearance, and verified-link checks.

    Check adjacency directly instead of constructing a weighted dictionary
    of all eight neighbors (including unused 3D edge lengths) for each sample.
    Vectorize cell indexing and membership for ordinary frozen floor arrays.
    Unusual floor implementations or coordinate dtypes retain the reference.
    """
    if type(floor) is not Floor:
        return _line_checked_reference(floor,a,b,skip)
    n=max(2,round(dist(a,b)/(.4*floor.cell))+1)
    points=np.linspace(a,b,n)
    if points.dtype != np.float64 or not np.isfinite(points).all():
        return _line_checked_reference(floor,a,b,skip)
    if skip != 0.:
        # Exact original sample inclusion, including equality at the boundary.
        points=np.asarray([p for p in points if dist(a,p)>=skip],dtype=float).reshape(-1,3)
    if len(points)==0:
        return True
    cells=np.floor(points[:,[0,2]]/floor.cell).astype(int)-floor.origin
    x,z=cells[:,0],cells[:,1]
    if np.any(x<0) or np.any(z<0) or np.any(x>=floor.nav.shape[0]) or np.any(z>=floor.nav.shape[1]):
        return False
    if not np.all(floor.nav[x,z]):
        return False
    if floor.heights is not None:
        y=np.where(floor.free[x,z],floor.heights[x,z].astype(float),floor.y)
        if np.any(np.abs(y-points[:,1])>.24):
            return False
    # np.linspace uses identical sample locations. Never infer a link from
    # occupancy alone in verified-link mode, or allow a legacy diagonal
    # to cut through a corner. Repeated samples in one cell are allowed.
    changed=np.any(cells[:-1]!=cells[1:],axis=1)
    for p,q in zip(cells[:-1][changed].tolist(),cells[1:][changed].tolist()):
        dx,dz=q[0]-p[0],q[1]-p[1]
        if abs(dx)>1 or abs(dz)>1:
            return False
        if floor.links is not None:
            if tuple(sorted((tuple(p),tuple(q)))) not in floor.links:
                return False
        elif dx and dz and not (floor.contains((q[0],p[1])) and floor.contains((p[0],q[1]))):
            return False
    return True


def cross_layer_checked(f,g,a,b):
    """Permit a short transition only via an explicitly walked layer link."""
    for src,other,dst in f.cross_links:
        if other!=g.id or (dst,f.id,src) not in g.cross_links:
            continue
        p,q=tuple(np.asarray(src)-f.origin),tuple(np.asarray(dst)-g.origin)
        if not f.contains(p) or not g.contains(q): continue
        u,v=f.xyz(p),g.xyz(q)
        if (dist(a,u)+dist(u,v)+dist(v,b)<=dist(a,b)+.14
                and line_checked(f,a,u) and line_checked(g,v,b)):
            return True
    return False


def smooth_path(floor,points):
    if len(points)<3:
        return points
    selected=[points[0]]
    start=0
    while start<len(points)-1:
        end=start+1
        for j in range(start+2,len(points)):
            if not line_checked(floor,points[start],points[j]):
                break
            end=j
        selected.append(points[end])
        start=end
    return selected


class Live:
    def __init__(self,sim,planner,cfg):
        self.sim,self.planner,self.cfg=sim,planner,cfg
        self.local=Grid(cfg["mapping"]["cell_m"],cfg["mapping"]["floor_bin_m"],planner.safety)
        self.position=None
        self.last_views={}

    def capture(self,obs,action=None,collided=False):
        position=self.sim.pose()["position"]
        if self.position is None or not collided and dist(position,self.position)>.02:
            self.local.traverse(self.position or position,position)
        self.position=position
        free,hit=set(),set()
        usable=False
        self.last_views={}
        terrain=ElevationEvidence(self.local.cell_m,self.planner.safety,
                                  self.cfg.get("sensors",{}).get("agent_height_m",1.5))
        for view,item in panorama(obs).items():
            depth=item["depth"]
            if (np.count_nonzero(np.isfinite(depth)&(depth>.04))/depth.size < self.cfg["mapping"]["min_depth_fraction"]
                or background_fraction(item)>self.cfg["mapping"]["max_background_fraction"]):
                continue
            usable=True
            camera=self.sim.camera(view)
            self.last_views[view]={"rgb":item["rgb"],"depth":depth,"camera":camera}
            depth_array=np.asarray(depth).squeeze()
            rows,cols=depth_array.shape
            # Include the exact samples used by the flat live guard, so a
            # new body-height hit cannot disappear in elevation-aware checks.
            uu=np.unique(np.r_[np.linspace(0,cols-1,min(64,cols)).astype(int),
                               np.linspace(2,cols-3,39).astype(int)])
            vv=np.unique(np.r_[np.linspace(0,rows-1,min(64,rows)).astype(int),
                               np.linspace(rows*.43,rows*.91,7).astype(int)])
            u,v=np.meshgrid(uu,vv)
            d=depth_array[v,u]
            valid=np.isfinite(d)&(d>.1)&(d<self.cfg["mapping"]["max_depth_m"])
            terrain.observe(camera_points(u[valid],v[valid],d[valid],camera))
            a,b=self.local.observe(depth,camera,position,self.cfg["mapping"]["max_depth_m"])
            free.update(a)
            hit.update(b)
        self.planner.live_free,self.planner.live_occupied=free-hit,hit
        self.planner.live_elevation=terrain
        return usable

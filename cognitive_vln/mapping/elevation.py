"""Local observed ground transitions; never a NavMesh or a height teleport.

The 0.20 m climb and 45 degree slope are Habitat-Sim's standard NavMesh
generation defaults. The scene's authored NavMesh remains the final motion
constraint. These values are not physical-robot locomotion limits.
"""
from collections import defaultdict
from math import ceil, tan, radians
import numpy as np
from .passage_changes import HeightColumns

MAX_STEP_M = .20
MAX_SLOPE_DEG = 45.
HEIGHT_QUANTUM_M = .025
GROUND_TOLERANCE_M = .075
# Existing ground-return band in Fusion.observe_points; shared with the
# exploration-only local step classifier, not the swept motion guard.
GROUND_RETURN_TOLERANCE_M = .105


class ElevationEvidence:
    """Sparse measured XYZ columns, retaining overlapping elevations separately."""
    def __init__(self, cell, radius, agent_height):
        self.cell, self.radius, self.agent_height = cell, radius, agent_height
        self._support_cache = {}
        self._surface_cache = {}
        self._changed_columns = set()
        self.columns = {}

    @property
    def columns(self):
        return self._columns

    @columns.setter
    def columns(self, values):
        # Checkpoint restoration replaces the source, forcing one cold index.
        self._columns = HeightColumns(self._mark_columns, values)
        self._changed_columns.clear()
        self._support_cache.clear()
        self._surface_cache.clear()

    def _mark_columns(self, dirty):
        self._changed_columns.update(dirty)
        for x,z in dirty:
            for q in ((x,z),(x-1,z),(x+1,z),(x,z-1),(x,z+1)):
                self._support_cache.pop(q,None)
                self._surface_cache.pop(q,None)

    def key(self, p):
        return tuple(np.floor(np.asarray(p)[[0, 2]] / self.cell).astype(int))

    def observe(self, points):
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        points = points[np.isfinite(points).all(axis=1)]
        voxels = np.column_stack((np.floor(points[:, [0, 2]] / self.cell),
                                  np.rint(points[:, 1] / HEIGHT_QUANTUM_M))).astype(int)
        dirty=set()
        for x, z, h in np.unique(voxels, axis=0):
            values=self.columns[(x,z)]
            if h not in values:
                # Batch the notifications once per changed column, not per point.
                set.add(values,h);dirty.add((x,z))
        self._mark_columns(dirty)
        return dirty

    def obstructed(self, p, ground, tolerance=GROUND_TOLERANCE_M):
        """Positive body returns above a local support surface, not its riser."""
        return any(ground + tolerance < h * HEIGHT_QUANTUM_M <= ground + self.agent_height
                   for h in self.columns.get(self.key(p), ()))

    def supported_surfaces(self, key):
        """Cache reference-independent support; dirty columns invalidate 5 cells.

        A reference height only filters and orders surfaces. Repeating all
        obstacle/neighbour queries for every origin height was redundant.
        """
        x,z=key=tuple(key)
        if key in self._surface_cache:return self._surface_cache[key]
        column=sorted(self.columns.get(key,()))
        heights=[float(h*HEIGHT_QUANTUM_M) for h in column]
        from bisect import bisect_right
        slope=self.cell*tan(radians(MAX_SLOPE_DEG))+.025
        x_neighbors=set(self.columns.get((x-1,z),()))|set(self.columns.get((x+1,z),()))
        z_neighbors=set(self.columns.get((x,z-1),()))|set(self.columns.get((x,z+1),()))
        supported=[]
        for h,y in zip(column,heights):
            i=bisect_right(heights,y+GROUND_TOLERANCE_M)
            if i<len(heights) and heights[i]<=y+self.agent_height:continue
            if any(abs(k-h)*HEIGHT_QUANTUM_M<=slope for k in x_neighbors) and any(
                    abs(k-h)*HEIGHT_QUANTUM_M<=slope for k in z_neighbors):
                supported.append(y)
        self._surface_cache[key]=tuple(supported)
        return self._surface_cache[key]

    def supports(self, p, reference):
        """Require a local horizontal patch, not a lone wall or ray endpoint."""
        key=self.key(p)
        cache=self._support_cache.setdefault(key,{})
        reference=float(reference)
        if reference in cache:return cache[reference]
        result=sorted((y for y in self.supported_surfaces(key)
                       if abs(y-reference)<=MAX_STEP_M+HEIGHT_QUANTUM_M/2+1e-8),
                      key=lambda y:(abs(y-reference),-y))
        # Bound memory for noisy unquantized references; cached lists are read
        # only by callers.
        if len(cache)>=16: cache.clear()
        cache[reference]=result
        return result

    def step(self, start, target, forbidden, *, support_query=None):
        """Certify one native horizontal action from measured support.

        A bounded vertical change at adjacent treads is allowed, but missing
        support, tall obstacles, hazardous cells and unobserved gaps are not.
        The expected elevations are for checking only, never setting the pose.
        """
        supports=self.supports if support_query is None else support_query
        a, b = np.asarray(start, dtype=float), np.asarray(target, dtype=float)
        delta = b[[0, 2]] - a[[0, 2]]
        distance = float(np.linalg.norm(delta))
        if not .04 <= distance <= .251:
            return None
        lateral = np.array([-delta[1], 0., delta[0]]) / distance
        # Check the swept robot width and support on both sides of each centre.
        initial = {self.key(a + lateral * r) for r in (-self.radius, 0., self.radius)}
        result = [a.copy()]
        previous = float(a[1])
        for t in np.linspace(0, 1, max(3, ceil(distance/(self.cell*.45))+1))[1:]:
            p = a + t * (b-a)
            p[1] = previous
            levels = supports(p, previous)
            if not levels:
                if self.key(p) not in initial:return None
                p[1] = previous
            else:
                p[1] = levels[0]
            # Prevent chaining many small changes down an effectively vertical
            # face. Allow one discrete ledge in addition to a 45 degree ramp.
            if abs(p[1]-a[1]) > MAX_STEP_M+t*distance*tan(radians(MAX_SLOPE_DEG))+.013:
                return None
            if forbidden(p):
                return None
            for r in (-self.radius, self.radius):
                q = p + lateral*r
                if self.key(q) in initial and abs(p[1]-a[1]) <= .075:
                    continue
                # A neighboring tread may be higher/lower along the staircase,
                # but a side drop or narrow ledge must not support the body.
                levels = supports(q, p[1])
                if not levels or abs(levels[0]-p[1]) > .10:
                    return None
                q[1] = levels[0]
                if forbidden(q):
                    return None
            result.append(p.copy())
            previous = float(p[1])
        if not any(abs(p[1]-a[1]) > GROUND_TOLERANCE_M for p in result):
            return None
        # The leading/trailing arcs of the destination cylinder must also have
        # observed support; a safe centre beside a deep drop is insufficient.
        along=np.array([delta[0],0.,delta[1]])/distance
        for angle in np.linspace(0,2*np.pi,8,endpoint=False):
            q=result[-1]+self.radius*(np.cos(angle)*along+np.sin(angle)*lateral)
            levels=supports(q,previous)
            if not levels:
                return None
            q[1]=levels[0]
            if forbidden(q):
                return None
        return result


class SweptStepCache:
    """Bounded exact memoization for remote discovery, never the live guard.

    Trace all support columns and safety vetoes actually queried, including
    failed early exits. Unchanged dependencies prove the native sweep would
    take the same deterministic branches. Never quantize motion coordinates.
    """
    def __init__(self, capacity=8192):
        from collections import OrderedDict
        self.entries=OrderedDict()
        self.capacity=capacity
        self.hits=self.misses=0
        self.evidence=None
        self.shape=None

    def step(self,evidence,source_id,start,target,forbidden):
        shape=(evidence.cell,evidence.radius,evidence.agent_height)
        if self.evidence is not evidence or self.shape!=shape:
            self.entries.clear();self.evidence=evidence;self.shape=shape
        key=(source_id,tuple(map(float,start)),tuple(map(float,target)))
        old=self.entries.get(key)
        if old is not None:
            support,veto,path=old
            if (all(evidence.supported_surfaces(k)==v for k,v in support.items())
                    and all(bool(forbidden(p))==v for p,v in veto.items())):
                self.entries.move_to_end(key);self.hits+=1
                return None if path is None else [np.asarray(p) for p in path]
        self.misses+=1
        support={};veto={}
        def query(p,y):
            k=evidence.key(p)
            support[k]=evidence.supported_surfaces(k)
            return evidence.supports(p,y)
        def blocked(p):
            k=tuple(map(float,p));v=bool(forbidden(p))
            veto[k]=v
            return v
        path=evidence.step(start,target,blocked,support_query=query)
        self.entries[key]=(support,veto,None if path is None else tuple(tuple(map(float,p)) for p in path))
        self.entries.move_to_end(key)
        while len(self.entries)>self.capacity:self.entries.popitem(last=False)
        return path


def walked_transition(floors, a, b):
    """Trace one action along actual previously executed, connected centres.

    No connecting two independently reset poses, even at similar heights.
    This fallback matters when steep treads hide their surface from RGB-D.
    """
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    distance=float(np.linalg.norm((b-a)[[0,2]]))
    if not .04<=distance<=.251:
        return None
    # Retain both hypotheses at a height-bin crossing: the same XZ cell can
    # contain the last point of one layer and the first of the next. A greedy
    # nearest-height choice would dead-end on the reverse staircase.
    states={}
    for i,p in enumerate(np.linspace(a,b,max(3,ceil(distance/.035)+1))):
        following={}
        for f in floors:
            key=f.index(p)
            if not f.contains(key,f.walk) or f.contains(key,f.hazard|f.suspected_hazard|f.support_boundary):
                continue
            h=f.xyz(key)[1]
            q=p.copy();q[1]=h
            if i==0:
                if abs(h-a[1])<=.12:
                    following[(f.id,key)]=(abs(h-a[1]),[q],f,key)
                continue
            for cost,path,old,cell in states.values():
                if abs(h-path[-1][1])>MAX_STEP_M+.025:
                    continue
                if old.id==f.id and cell!=key:
                    if tuple(sorted((cell,key))) not in f.walk_links:
                        continue
                if old.id!=f.id:
                    x,z=tuple(np.asarray(cell)+old.origin),tuple(np.asarray(key)+f.origin)
                    if (x,f.id,z) not in old.cross_links or (z,old.id,x) not in f.cross_links:
                        continue
                price=cost+abs(h-path[-1][1])
                k=(f.id,key)
                if k not in following or price<following[k][0]:
                    following[k]=(price,[*path,q],f,key)
        if not following:
            return None
        states=following
    known_height=abs(b[1]-a[1])>.075
    valid=[(cost,path) for cost,path,_,_ in states.values()
           if max(abs(q[1]-a[1]) for q in path)>.075
           and (not known_height or abs(path[-1][1]-b[1])<=.12)]
    return min(valid,key=lambda row:row[0]+(abs(row[1][-1][1]-b[1]) if known_height else 0.))[1] if valid else None

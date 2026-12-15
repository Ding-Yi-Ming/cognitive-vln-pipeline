"""World-aligned incremental coverage dependencies.

Inspired by the local updated-region and persistent frontier information
structure of FUEL (Zhou et al., RA-L 2021). No upstream C++ is copied.
Tiles retain only the result of the current algorithm on exact input windows.
Unknown-component topology and cross-tile connectivity are reconciled exactly.
"""
from collections import defaultdict, deque
from hashlib import blake2b
import numpy as np
from scipy.ndimage import label
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

TILE_CELLS=32
CARDINAL=((-1,0),(1,0),(0,-1),(0,1))


def window(lo,hi):
    return tuple(slice(int(a),int(b)) for a,b in zip(lo,hi))


def tiles(origin,shape):
    """Stable world keys, including negative coordinates and changing origins."""
    origin=np.asarray(origin,dtype=int)
    end=origin+shape
    for x in range(origin[0]//TILE_CELLS,(end[0]-1)//TILE_CELLS+1):
        for z in range(origin[1]//TILE_CELLS,(end[1]-1)//TILE_CELLS+1):
            low=np.array([x,z])*TILE_CELLS
            lo=np.maximum(origin,low)-origin
            hi=np.minimum(end,low+TILE_CELLS)-origin
            yield (int(x),int(z)),lo,hi


def tile_of(point):
    return tuple(int(v)//TILE_CELLS for v in point)


def fingerprint(origin,lo,hi,arrays,extra=()):
    """Content revision of the dependency window, not the layer/global revision."""
    h=blake2b(digest_size=24)
    h.update(repr((tuple(np.asarray(origin)+lo),tuple(np.asarray(origin)+hi),extra)).encode())
    sl=window(lo,hi)
    for array in arrays:
        a=np.ascontiguousarray(array[sl])
        h.update(repr((a.shape,a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.digest()


class SpatialTiles:
    def __init__(self):
        self.entries=defaultdict(dict)
        self.stats=defaultdict(int)

    def begin(self):
        self.stats.clear()

    def get(self,stage,key,revision,compute):
        old=self.entries[stage].get(key)
        if old is not None and old[0]==revision:
            self.stats[stage+"_hits"]+=1
            return old[1]
        value=compute()
        self.entries[stage][key]=(revision,value)
        self.stats[stage+"_rebuilds"]+=1
        return value

    def retain(self,stage,keys):
        keep=set(keys)
        for key in self.entries[stage].keys()-keep:
            del self.entries[stage][key]


def graph_links(f,source,base,walk,traversed,cache,edge_at):
    """Build verified edges only for changed owner tiles, with a two-cell halo."""
    origin=f.origin; shape=np.asarray(f.nav.shape)
    grouped=defaultdict(list)
    for a,b in traversed:
        grouped[tile_of(np.asarray(a)+origin)].append((tuple(np.asarray(a)+origin),tuple(np.asarray(b)+origin)))
    all_edges=set(); keys=set()
    for key,lo,hi in tiles(origin,shape):
        if not f.nav[window(lo,hi)].any():continue
        keys.add(key)
        low=np.maximum(0,lo-2);high=np.minimum(shape,hi+2)
        extra=tuple(sorted(grouped.get(key,())))
        # Robot centers are inside their cells. The halo also covers diagonal
        # corner checks and all five interpolated collision samples.
        sig=fingerprint(origin,low,high,(f.nav,base,walk,source.free,source.occupied,f.heights,f.offsets),
                        (f.cell,extra,tuple(lo-low),tuple(hi-low)))
        def compute():
            found=[]
            for x,z in np.argwhere(f.nav[window(lo,hi)])+lo:
                a=(int(x),int(z))
                for b in edge_at(a):
                    found.append((tuple(np.asarray(a)+origin),tuple(np.asarray(b)+origin)))
            return tuple(found)
        for a,b in cache.get("edge_tiles",key,sig,compute):
            all_edges.add((tuple(np.asarray(a)-origin),tuple(np.asarray(b)-origin)))
    cache.retain("edge_tiles",keys)
    return all_edges


def _merge_parts(grid,count,seams):
    """Union only local-component boundary links, not every traversable cell."""
    parent=list(range(count+1))
    def find(a):
        while parent[a]!=a:
            parent[a]=parent[parent[a]];a=parent[a]
        return a
    for a,b in seams:
        if a and b:
            a,b=find(int(a)),find(int(b))
            if a!=b:parent[max(a,b)]=min(a,b)
    if not count:return []
    roots=np.array([find(i) for i in range(count+1)])
    coords=np.argwhere(grid)
    values=roots[grid[tuple(coords.T)]]
    order=np.argsort(values,kind="stable")
    split=np.flatnonzero(np.diff(values[order]))+1
    # Parts in the same lexicographic seed order as the original full search.
    return sorted(np.split(coords[order],split),key=lambda p:tuple(p[0]))


def graph_components(f,cache):
    """Cache components inside each tile, reconcile cross-tile edges exactly."""
    origin=f.origin; shape=f.nav.shape
    internal=defaultdict(list);cross=[]
    for a,b in f.links:
        world_a=tuple(np.asarray(a)+origin);world_b=tuple(np.asarray(b)+origin)
        ka,kb=tile_of(world_a),tile_of(world_b)
        if ka==kb:internal[ka].append((world_a,world_b))
        else:cross.append((a,b))
    grid=np.zeros(shape,dtype=np.int32);count=0;keys=set()
    for key,lo,hi in tiles(origin,shape):
        mask=f.nav[window(lo,hi)]
        if not mask.any():continue
        keys.add(key)
        edges=tuple(sorted(internal.get(key,())))
        sig=fingerprint(origin,lo,hi,(f.nav,),edges)
        def compute():
            coords=np.argwhere(mask)
            local=np.full(mask.shape,-1,dtype=int)
            local[tuple(coords.T)]=np.arange(len(coords))
            start=origin+lo
            uv=[(local[tuple(np.asarray(a)-start)],local[tuple(np.asarray(b)-start)]) for a,b in edges]
            if uv:
                u,v=np.asarray(uv).T
                adj=coo_matrix((np.ones(len(u),dtype=bool),(u,v)),shape=(len(coords),len(coords))).tocsr()
            else:
                adj=coo_matrix((len(coords),len(coords)),dtype=bool).tocsr()
            n,labels=connected_components(adj,directed=False)
            result=np.zeros(mask.shape,dtype=np.int32);result[tuple(coords.T)]=labels+1
            return result,n
        local,n=cache.get("component_tiles",key,sig,compute)
        grid[window(lo,hi)]=np.where(local,local+count,0)
        count+=n
    cache.retain("component_tiles",keys)
    return _merge_parts(grid,count,((grid[a],grid[b]) for a,b in cross))


def approach_cells(f,free,targets,max_steps,cache,step_limit):
    """Bounded multi-source BFS only in tiles containing potential frontiers.

    A shortest path of at most max_steps cannot leave this halo. Seed order is
    identical to full-map BFS, preserving equal-distance tie breaking.
    """
    origin=f.origin;shape=np.asarray(f.nav.shape)
    depth={};approach={};keys=set()
    for key,lo,hi in tiles(origin,shape):
        if not targets[window(lo,hi)].any():continue
        keys.add(key)
        low=np.maximum(0,lo-max_steps);high=np.minimum(shape,hi+max_steps)
        sig=fingerprint(origin,low,high,(f.nav,free,f.heights,targets),
                        (max_steps,step_limit,tuple(lo-low),tuple(hi-low)))
        def compute():
            sl=window(low,high)
            nav,local_free,heights=f.nav[sl],free[sl],f.heights[sl]
            d={tuple(p):0 for p in np.argwhere(nav)}
            a={p:p for p in d};queue=deque(d)
            while queue:
                p=queue.popleft()
                if d[p]>=max_steps:continue
                for dx,dz in CARDINAL:
                    q=p[0]+dx,p[1]+dz
                    if (q not in d and 0<=q[0]<nav.shape[0] and 0<=q[1]<nav.shape[1]
                            and local_free[q] and abs(heights[p]-heights[q])<=step_limit):
                        d[q]=d[p]+1;a[q]=a[p];queue.append(q)
            world=origin+low
            found=[]
            for p in np.argwhere(targets[window(lo,hi)])+lo-low:
                p=tuple(p)
                if p in d:
                    found.append((tuple(np.asarray(p)+world),d[p],tuple(np.asarray(a[p])+world)))
            return tuple(found)
        for p,d,a in cache.get("approach_tiles",key,sig,compute):
            p=tuple(np.asarray(p)-origin)
            depth[p]=d;approach[p]=tuple(np.asarray(a)-origin)
    cache.retain("approach_tiles",keys)
    return depth,approach


def frontier_components(mask,origin,cache):
    """Incremental 8-connected clusters. Reconcile merges/splits across seams."""
    shape=mask.shape;grid=np.zeros(shape,dtype=np.int32);count=0;keys=set()
    bounds=[]
    for key,lo,hi in tiles(origin,shape):
        if not mask[window(lo,hi)].any():continue
        keys.add(key);bounds.append((lo,hi))
        sig=fingerprint(origin,lo,hi,(mask,))
        local,n=cache.get("frontier_tiles",key,sig,
                          lambda:label(mask[window(lo,hi)],structure=np.ones((3,3),dtype=int)))
        grid[window(lo,hi)]=np.where(local,local+count,0)
        count+=n
    cache.retain("frontier_tiles",keys)
    def seams():
        for lo,hi in bounds:
            for x,z in [(int(hi[0]-1),z) for z in range(lo[1],hi[1])]+[(x,int(hi[1]-1)) for x in range(lo[0],hi[0])]+[(x,int(lo[1])) for x in range(lo[0],hi[0])]:
                a=(x,z)
                if not grid[a]:continue
                for dx,dz in ((1,0),(0,1),(1,1),(1,-1)):
                    b=(x+dx,z+dz)
                    if (0<=b[0]<shape[0] and 0<=b[1]<shape[1]
                            and not (lo[0]<=b[0]<hi[0] and lo[1]<=b[1]<hi[1]) and grid[b]):
                        yield grid[a],grid[b]
    return _merge_parts(grid,count,seams())


def bounded_frontier_window(cells,shape,pad):
    return np.maximum(0,cells.min(axis=0)-pad),np.minimum(shape,cells.max(axis=0)+pad+1)

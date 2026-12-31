"""Sensor-only occupancy fusion and adaptive, clearance-checked geometric topology."""
from collections import Counter, defaultdict
from heapq import heappop, heappush
from itertools import product
from math import hypot

import numpy as np
from scipy.ndimage import distance_transform_edt, label

from ..habitat import camera_points
from .hazards import HazardEvidence
from .ground_support import landing_support
from .elevation import ElevationEvidence, MAX_STEP_M, GROUND_RETURN_TOLERANCE_M, HEIGHT_QUANTUM_M
from .support_boundary import MissingGroundEvidence
from .spatial_tiles import SpatialTiles, clearance_raster


LAYER_HEIGHT_M = .48
MAX_UNVERIFIED_STEP_M = MAX_STEP_M


NEIGHBORS = [(dx, dz, hypot(dx, dz)) for dx, dz in product((-1, 0, 1), repeat=2) if dx or dz]


class Fusion:
    def __init__(self, cell=.10, radius=.10, margin=.05, max_depth=5., agent_height=1.5):
        self.cell, self.safety, self.max_depth = cell, radius + margin, max_depth
        self.agent_height = agent_height
        self.floors = []
        self.hazards=HazardEvidence(cell,max_depth)
        self.repair_history=[]
        self.hit_repairs=defaultdict(dict)
        self.elevation=ElevationEvidence(cell,self.safety,agent_height)
        # Historical samples remain replayable; update medians only in touched cells.
        self._median_cache={}
        self._dirty_layers=set()
        self._finalized_layers={}
        self._coverage_cache={}

    def invalidate(self, ident):
        self._dirty_layers.add(ident)
        # Keep world-aligned spatial dependencies across raster revisions.
        # Coverage validates exact local content; never discard a whole layer's
        # unaffected edge, approach, frontier and visibility computations.

    def invalidate_elevation(self, cells):
        """A new 3-D return can change support in overlapping height layers."""
        if not cells: return
        for ident,layer in self._finalized_layers.items():
            # Include neighbor columns used by horizontal support tests.
            lo=layer.origin-1
            hi=layer.origin+np.asarray(layer.free.shape)+1
            if any(lo[0]<=x<hi[0] and lo[1]<=z<hi[1] for x,z in cells):
                self.invalidate(ident)

    def floor(self, y):
        # Fixed world-height bands make identities independent of capture/replay order.
        # These are geometric layers, not inferred rooms or architectural storeys.
        ident = int(np.floor(float(y)/LAYER_HEIGHT_M+.5))
        for row in self.floors:
            if row["id"] == ident:
                return row
        row = {"id": ident, "y": ident*LAYER_HEIGHT_M, "ray": Counter(), "hit": Counter(),
               "floor": Counter(), "ground_heights": defaultdict(list), "drop": Counter(),
               "collision": set(), "lidar_hit": Counter(), "walk": set(),
               "walk_links": set(), "walk_points": {}, "cross_links": set(),
               "missing_ground": MissingGroundEvidence(self.cell,self.max_depth)}
        self.floors.append(row)
        self.invalidate(ident)
        return row

    def cells(self, xyz):
        cells=np.floor(xyz[:,[0,2]]/self.cell).astype(np.int64)
        if not len(cells): return set()
        lo=cells.min(axis=0); span=cells.max(axis=0)-lo+1
        # Scalar unique is much cheaper than structured row sorting for rays.
        # Fall back for unusually large coordinate bounds.
        if int(span[0])*int(span[1])>=2**63:
            return set(map(tuple,np.unique(cells,axis=0)))
        packed=np.unique((cells[:,0]-lo[0])*span[1]+cells[:,1]-lo[1])
        return set(zip(packed//span[1]+lo[0],packed%span[1]+lo[1]))

    def observe(self, depth, camera, foot, *, capture_receipt=False):
        floor = self.floor(foot[1])
        self.invalidate(floor["id"])
        depth = np.asarray(depth).squeeze()
        floor["missing_ground"].observe_depth(depth,camera,foot)
        rows, cols = depth.shape
        u, v = np.meshgrid(np.linspace(2, cols-3, 78).astype(int), np.linspace(max(2, rows//6), rows-3, 56).astype(int))
        values = depth[v, u]
        good = (values > .10) & np.isfinite(values)
        if not good.any():
            return
        raw = values[good]
        # Only valid endpoints create obstacle or positive floor support.
        valid = raw < self.max_depth
        if not valid.any():
            return
        points = camera_points(u[good][valid], v[good][valid], raw[valid], camera)
        if not capture_receipt:
            self.observe_points(points, camera["position"], foot, source="rgbd")
            return None
        receipt=self.observe_points(points, camera["position"], foot, source="rgbd",capture_receipt=True)
        if receipt is not None:
            receipt["sampled_valid_depth_fraction"]=float(valid.sum()/values.size)
        return receipt

    def observe_points(self, points, origin, foot, *, source="lidar", raycast=True, capture_receipt=False):
        """Fuse measured metric XYZ returns in the shared Y-up world frame.

        LiDAR and RGB-D use the same floor/support rules. A traversed ray is
        not ground evidence. Below-floor returns are barriers on this layer,
        not free space or a guessed second storey. No-return rays stay unknown.
        """
        points=np.asarray(points,dtype=float).reshape(-1,3)
        origin=np.asarray(origin,dtype=float)
        foot=np.asarray(foot,dtype=float)
        good=np.isfinite(points).all(axis=1)
        if raycast:
            ranges=np.linalg.norm(points-origin,axis=1)
            good &= (ranges>.04)&(ranges<self.max_depth*1.75)
        points=points[good]
        if not len(points):
            return
        self.invalidate_elevation(self.elevation.observe(points))
        row=self.floor(foot[1])
        self.invalidate(row["id"])
        row["missing_ground"].observe_lower(points,origin,foot,MAX_UNVERIFIED_STEP_M)
        body=points[:,1]-foot[1]
        ground_points=points[np.abs(body)<=GROUND_RETURN_TOLERANCE_M]
        # Sort once in native NumPy, not a Python loop and median per point/cell.
        ground=set()
        if len(ground_points):
            keys=np.floor(ground_points[:,[0,2]]/self.cell).astype(int)
            ys=ground_points[:,1]
            order=np.lexsort((ys,keys[:,1],keys[:,0]))
            keys,ys=keys[order],ys[order]
            starts=np.r_[0,np.flatnonzero(np.any(keys[1:]!=keys[:-1],axis=1))+1]
            ends=np.r_[starts[1:],len(keys)]
            medians=(ys[(starts+ends-1)//2]+ys[(starts+ends)//2])*.5
            valid=np.floor(medians/LAYER_HEIGHT_M+.5).astype(int)==row["id"]
            for key,y in zip(map(tuple,keys[starts[valid]]),medians[valid]):
                ground.add(key)
                row["ground_heights"][key].append(float(y))
        hit=self.cells(points[(body>GROUND_RETURN_TOLERANCE_M)&(body<=self.agent_height+.05)])
        lower=self.cells(points[body < -MAX_UNVERIFIED_STEP_M])
        # A nearer supported surface (e.g. a bridge above a lower return) wins.
        # Otherwise measured lower surfaces must not be filled by 2-D ray dilation.
        row["drop"].update(lower-ground)
        row["floor"].update(ground)
        row["hit"].update(hit)
        if source=="lidar":
            row["lidar_hit"].update(hit)
        if not raycast:
            return {"floor_id":row["id"],"ground_returns":ground,"obstacle_returns":hit,
                    "lower_returns":lower-ground,"ray_cells":set()} if capture_receipt else None
        # Bound cost of processing dense external scans; endpoints above are
        # never discarded. Sample distinct 3-D endpoint voxels for ray tracing.
        _,indices=np.unique(np.floor(points/(self.cell*.75)).astype(int),axis=0,return_index=True)
        points=points[np.sort(indices)]
        if len(points)>1800:
            points=points[np.linspace(0,len(points)-1,1800).astype(int)]
        relative=points-origin
        planar=np.linalg.norm(relative[:,[0,2]],axis=1)
        mileage=np.arange(.05,self.max_depth*1.42,self.cell*.85)
        f=mileage[None,:]/np.maximum(planar[:,None],.001)
        height=origin[1]+f*relative[:,1,None]-foot[1]
        brow,col=np.nonzero((mileage[None,:]<planar[:,None]-self.cell*.65)&
                            (height>.10)&(height<self.agent_height))
        seen=self.cells(origin+relative[brow]*f[brow,col,None])
        row["ray"].update(seen-hit-lower)
        if capture_receipt:
            return {"floor_id":row["id"],"ground_returns":ground,"obstacle_returns":hit,
                    "lower_returns":lower-ground,"ray_cells":seen-hit-lower}

    def collision_target(self,before):
        """Record the attempted robot centre, not an invented wall polygon."""
        rotation=before.get("rotation_xyzw")
        if rotation is None:
            return
        a=np.asarray(before["position"],dtype=float)
        axis=np.asarray(rotation[:3]);w=float(rotation[3])
        forward=np.array([0.,0.,-1.])
        forward+=2*np.cross(axis,np.cross(axis,forward)+w*forward)
        forward[1]=0
        norm=np.linalg.norm(forward)
        if norm<.01:
            return
        goal=a+.25*forward/norm
        key=tuple(np.floor(goal[[0,2]]/self.cell).astype(int))
        row=self.floor(a[1])
        if key not in row["collision"]:
            row["collision"].add(key)
            self.invalidate(row["id"])

    def visit(self, position):
        """Actual robot-center observation, never a guessed free-space center."""
        p=np.asarray(position,dtype=float)
        row=self.floor(p[1]); cell=tuple(np.floor(p[[0,2]]/self.cell).astype(int))
        if cell not in row["walk"]:
            row["walk"].add(cell)
            self.invalidate(row["id"])
        center=(np.asarray(cell)+.5)*self.cell
        value=(float(np.linalg.norm(p[[0,2]]-center)),tuple(p))
        if cell not in row["walk_points"] or value<row["walk_points"][cell]:
            row["walk_points"][cell]=value
            self.invalidate(row["id"])
        return row,cell

    def motion(self, steps):
        for before, step in zip(steps, steps[1:]):
            if step.get("action") != "move_forward":
                continue
            a,b=np.asarray(before["position"]),np.asarray(step["position"])
            if step.get("collided") or np.linalg.norm(b-a)<.10:
                self.collision_target(before)
                continue
            # A reset/teleport or malformed trace must not certify a long bridge.
            if np.linalg.norm(b-a)<.05 or np.linalg.norm(b-a)>.50:
                continue
            prior=None
            for p in np.linspace(a,b,max(7,int(np.ceil(np.linalg.norm(b-a)/(self.cell*.25)))+1)):
                row,key=self.visit(p)
                if prior:
                    old, old_key = prior
                    if old is row and old_key != key:
                        link=tuple(sorted((old_key,key)))
                        if link not in row["walk_links"]:
                            row["walk_links"].add(link)
                            self.invalidate(row["id"])
                    elif old is not row:
                        # Only continuous, successful simulator actions can establish
                        # a transition. Episode resets never enter this method.
                        if (old_key,row["id"],key) not in old["cross_links"]:
                            old["cross_links"].add((old_key,row["id"],key))
                            row["cross_links"].add((key,old["id"],old_key))
                            self.invalidate(row["id"])
                            self.invalidate(old["id"])
                prior=(row,key)

    def ground_medians(self, floor):
        """Exact append-only medians; unchanged cells never rescan history."""
        cache=self._median_cache.setdefault(floor["id"],{})
        out={}
        for key,values in floor["ground_heights"].items():
            # Internal accumulator only appends; identity also handles restored rows.
            old=cache.get(key)
            if old is None or old[0] is not values or old[1]!=len(values):
                old=(values,len(values),float(np.median(values)))
                cache[key]=old
            out[key]=old[2]
        return out

    def finalize(self, *, incremental=False):
        # Reuse unchanged layers and certified world-aligned clearance tiles.
        # Support/hazard reconciliation remains exact on the native raster;
        # offline callers can force an independent full EDT.
        out = []
        for floor in sorted(self.floors, key=lambda row: row["y"]):
            ident=floor["id"]
            if incremental and ident not in self._dirty_layers and ident in self._finalized_layers:
                out.append(self._finalized_layers[ident]);continue
            hazard_keys=self.hazards.keys(floor["id"],floor["walk"])
            votes = set(floor["ray"]) | set(floor["hit"]) | set(floor["floor"]) | floor["walk"] | hazard_keys | set(floor["drop"]) | floor["collision"]
            if not votes:
                self._finalized_layers.pop(ident,None)
                self._coverage_cache.pop(ident,None)
                self._dirty_layers.discard(ident)
                continue
            # Large visible no-return patches may extend beyond the finite
            # endpoints. Include their measured image footprint in the raster
            # rather than silently clipping it to the old narrow ground strip.
            votes.update(floor["missing_ground"].region)
            cells = np.asarray(list(votes))
            padding=max(2,int(np.ceil(.30/self.cell)))
            offset = cells.min(axis=0) - padding
            size = tuple(cells.max(axis=0) - offset + padding + 1)
            rays, hit, ground = (np.zeros(size, dtype=np.int32) for _ in range(3))
            walk = np.zeros(size, dtype=bool)
            def scatter(mask, values, fill=None):
                if not values:
                    return
                ij=np.asarray(list(values),dtype=int)-offset
                mask[ij[:,0],ij[:,1]]=list(values.values()) if fill is None else fill
            for mask,key in ((rays,"ray"),(hit,"hit"),(ground,"floor")):
                scatter(mask,floor[key])
            scatter(walk,floor["walk"],True)
            hazard,suspected,hazard_regions=self.hazards.masks(floor["id"],offset,size,walk)
            # Measured drops and failed action targets are ordinary blocked
            # cells for planning. Real support/traversal can contradict a drop.
            blocked=np.zeros(size,dtype=bool)
            scatter(blocked,(set(floor["drop"])-set(floor["floor"])) | floor["collision"],True)
            blocked &= ~walk
            lidar=np.zeros(size,dtype=bool)
            scatter(lidar,floor["lidar_hit"],True)
            medians=self.ground_medians(floor)
            # Old riser votes from a lower viewpoint may now be the actual
            # tread/landing. Clear only cells with measured support at this
            # layer's observed elevation and no body-height return above it.
            # Explicit hazards, failed actions and deep drops remain vetoes.
            for key,y in medians.items():
                idx=tuple(np.asarray(key)-offset)
                if not (hit[idx] or lidar[idx]) or blocked[idx] or hazard[idx] or suspected[idx]:
                    continue
                x,z=(np.asarray(key)+.5)*self.cell
                p=[x,y,z]
                if any(abs(h-y)<=.05 for h in self.elevation.supports(p,y)):
                    hit[idx]=0
                    lidar[idx]=False
            # GPT can withdraw a limited contradicted RGB-D vote, not sensor
            # measurements. Any later lidar/collision/drop or extra hit invalidates it.
            from .geometry_repair import hit_override_active
            for key in self.hit_repairs.get(ident,{}):
                if hit_override_active(self,floor,key):
                    hit[tuple(np.asarray(key)-offset)]=0
            support=((ground > 0)&~(hazard|suspected|blocked|lidar))|walk
            # Nearest measured support carries the local elevation through short
            # ray-supported gaps, not an arbitrary story-wide plane.
            heights=np.full(size,floor["y"],dtype=float)
            scatter(heights,medians)
            for key,value in floor["walk_points"].items():
                heights[tuple(np.asarray(key)-offset)]=value[1][1]
            measured_support=support & (ground>0)
            missing_ground=floor["missing_ground"]
            if (missing_ground.confirmed or missing_ground.contour or missing_ground.region) and measured_support.any():
                ground_distance,ground_nearest=distance_transform_edt(~measured_support,return_indices=True)
                ground_height=heights[tuple(ground_nearest)]
            else:
                ground_distance,ground_height=None,heights
            if support.any():
                distances, nearest=distance_transform_edt(~support,return_indices=True)
                heights=heights[tuple(nearest)]
                free_support=distances<=max(1.,.20/self.cell)
            else:
                distances=None
                free_support=np.zeros(size,dtype=bool)
            # Conflicting surface returns remain occupied unless repeatedly contradicted by ray visibility.
            occupied = (hit > 0) & ((hit >= 2) | (rays <= 3)) & (hit * 5 >= rays)
            # Compute missing-floor limits before propagating a calibration.
            # A raw drop may also carry a stronger missing-ground veto.
            occupied = (occupied | lidar) & ~(walk|hazard)
            support_boundary=floor["missing_ground"].boundary_mask(
                offset,ground,walk,occupied,hazard|suspected,ground_height,ground_distance,self.elevation)
            # Reconcile a pose-to-surface offset only on linked, measured
            # landings. Keep raw depth, drop counts and checkpoints unchanged.
            veto=hazard|suspected|lidar|support_boundary|(hit>0)
            scatter(veto,floor["collision"],True)
            corrected=landing_support(floor,self.elevation,offset,size,veto)
            recovered=np.zeros(size,dtype=bool)
            scatter(recovered,corrected,True)
            blocked &= ~recovered
            occupied |= blocked & ~hazard
            support_boundary &= ~occupied
            suspected &= ~occupied
            filtered=[]
            for region in hazard_regions:
                mask=hazard if region["status"]=="confirmed_non_traversable" else suspected
                kept=[p for p in region["cells"] if mask[tuple(p)]]
                if kept: filtered.append({**region,"cells":kept})
            hazard_regions=filtered
            # This is a measured limit of support, not a fictitious occupied
            # wall. No-return geometry must override short ray-based gap fills.
            planar = ((rays > 0) | (ground > 0) | walk) & free_support
            free = (planar | recovered) & ~(occupied|hazard|suspected|support_boundary)
            for key,(_,y) in corrected.items():
                if key not in floor["walk"]:
                    heights[tuple(np.asarray(key)-offset)]=y
            # Robot center is confined to known free space, including around occlusion edges.
            if incremental:
                entry=self._coverage_cache.setdefault(ident,{})
                spatial=entry.setdefault("spatial",SpatialTiles())
                clear=clearance_raster(free,offset,self.cell,spatial)
                clearance_stats={k:v for k,v in spatial.stats.items() if k.startswith("clearance_tiles_")}
            else:
                clear = distance_transform_edt(free)*self.cell - self.cell*.5
                clearance_stats={}
            nav = free & (clear + 1e-8 >= self.safety)
            f=Floor(floor["id"],floor["y"],self.cell,offset.tolist(),free,occupied,clear,nav,heights=heights,
                    hazard=hazard,suspected_hazard=suspected,hazard_regions=hazard_regions,
                    support_boundary=support_boundary)
            # Positive floor evidence which conflicts with a body-obstacle
            # vote merits new observations, not automatic obstacle clearing.
            # Explicit collisions, drops, hazards and support limits are final
            # safety vetoes, never candidates for passage rechecking.
            f.clearance_tile_stats=clearance_stats
            f.review_conflict = occupied & (ground > 0) & (rays >= np.maximum(4, hit*2)) & ~(
                blocked | hazard | suspected | support_boundary)
            f.support_heights={k:h for k,(h,_) in corrected.items()}
            f.walk=walk
            f.walk_links={tuple(sorted((tuple(np.asarray(a)-offset),tuple(np.asarray(b)-offset))))
                          for a,b in floor["walk_links"]}
            f.walk_points={tuple(np.asarray(k)-offset):v[1] for k,v in floor["walk_points"].items()}
            # Cross-layer endpoints use absolute x/z cell identities so growing
            # raster origins cannot invalidate them.
            f.cross_links=set(floor["cross_links"])
            out.append(f)
            self._finalized_layers[ident]=f
            self._dirty_layers.discard(ident)
        return out


class Floor:
    def __init__(self, ident, y, cell, origin, free, occupied, clearance, nav, *, heights=None, links=None, offsets=None,
                 hazard=None, suspected_hazard=None, hazard_regions=None, support_boundary=None):
        self.id, self.y, self.cell, self.origin = ident, y, cell, np.array(origin)
        self.free, self.occupied, self.clearance, self.nav = free, occupied, clearance, nav
        self.heights, self.links, self.reference = heights, links, None
        self.offsets=offsets
        self.cross_links=set()
        self.support_heights={}
        self.walk=np.zeros_like(nav)
        self.walk_links=set()
        self.hazard=np.zeros_like(nav) if hazard is None else hazard
        self.suspected_hazard=np.zeros_like(nav) if suspected_hazard is None else suspected_hazard
        self.hazard_regions=hazard_regions or []
        self.support_boundary=np.zeros_like(nav) if support_boundary is None else support_boundary
        self.review_conflict=np.zeros_like(nav)
        # Semantic associations have their own structural barrier mask.
        # It is never used to infer traversability or clear an obstacle.
        self.binding_walls = np.zeros_like(nav, dtype=bool)

    def record_binding_walls(self, elevation):
        """Estimate vertical barriers from depth returns in this layer only.

        Require support in the lower, middle and upper body bands and an
        adjacent such column. Low furniture and missing floor are not walls.
        """
        supported = np.zeros_like(self.occupied, dtype=bool)
        bottom = self.y + GROUND_RETURN_TOLERANCE_M
        band = (elevation.agent_height - GROUND_RETURN_TOLERANCE_M) / 3
        if band <= 0:
            raise ValueError("Invalid body-height interval")
        for x, z in np.argwhere(self.occupied):
            column = elevation.columns.get((x + self.origin[0], z + self.origin[1]), ())
            mask = 0
            for h in column:
                y = h * HEIGHT_QUANTUM_M - bottom
                if 0 <= y <= 3 * band:
                    mask |= 1 << min(2, int(y / band))
                if mask == 7:
                    supported[x, z] = True
                    break
        from scipy.ndimage import convolve
        adjacent = convolve(supported.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), mode="constant")
        self.binding_walls = supported & (adjacent >= 2)

    def index(self, xyz):
        return tuple(np.floor(np.asarray(xyz)[[0, 2]] / self.cell).astype(int) - self.origin)

    def xyz(self, cell):
        x, z = (np.asarray(cell) + self.origin + .5)*self.cell
        if self.offsets is not None and self.contains(cell):
            x,z=np.asarray([x,z])+self.offsets[cell]
        return [float(x), float(self.heights[cell]) if self.heights is not None and self.contains(cell,self.free) else self.y, float(z)]

    def support_xyz(self, cell):
        """Measured ground for tread tests, separate from the navigation pose."""
        p=self.xyz(cell)
        if self.support_heights:
            p[1]=self.support_heights.get(tuple(self.origin+cell),p[1])
        return p

    def contains(self, cell, mask=None):
        x, z = cell
        values = self.nav if mask is None else mask
        return 0 <= x < values.shape[0] and 0 <= z < values.shape[1] and bool(values[cell])

    def neighbors(self, cell, *, distances=True):
        x, z = cell
        for dx, dz, cost in NEIGHBORS:
            other = x+dx, z+dz
            if not self.contains(other):
                continue
            if self.links is not None:
                if tuple(sorted((cell,other))) in self.links:
                    yield other, float(np.linalg.norm(np.subtract(self.xyz(cell),self.xyz(other)))) if distances else None
            elif not dx or not dz or self.contains((x+dx,z)) and self.contains((x,z+dz)):
                yield other, cost*self.cell if distances else None

    @property
    def blocked(self):
        """One non-traversable mask for consumers; unknown remains unobserved."""
        return self.occupied|self.hazard|self.suspected_hazard|self.support_boundary

    def dictionary(self):
        result = {"id":self.id, "y_m":self.y, "cell_m":self.cell, "origin_xz_cell":self.origin.tolist(),
                "shape":list(self.free.shape), "free":np.argwhere(self.free).tolist(),
                "occupied":np.argwhere(self.occupied).tolist(), "traversable":np.argwhere(self.nav).tolist(),
                "blocked":np.argwhere(self.blocked).tolist(),
                "clearance_m":self.clearance.round(4).tolist()}
        if self.hazard.any() or self.suspected_hazard.any() or self.hazard_regions:
            result["non_traversable"]=np.argwhere(self.hazard).tolist()
            result["suspected_non_traversable"]=np.argwhere(self.suspected_hazard).tolist()
            result["hazard_regions"]=self.hazard_regions
        if self.support_boundary.any():
            result["support_boundary"]=np.argwhere(self.support_boundary).tolist()
        if self.binding_walls.any():
            result["binding_walls"]=np.argwhere(self.binding_walls).tolist()
        if self.walk.any():
            result["walked_centers"]=np.argwhere(self.walk).tolist()
        if self.walk_links:
            result["walked_links"]=[[[int(v) for v in a],[int(v) for v in b]] for a,b in sorted(self.walk_links)]
        if self.links is not None:
            result["verified_links"] = [[list(a),list(b)] for a,b in sorted(self.links)]
        if self.heights is not None:
            result["heights_m"] = self.heights.round(6).tolist()
        if self.offsets is not None:
            result["center_snap_offsets_m"]=self.offsets.round(6).tolist()
        if self.cross_links:
            result["cross_layer_links"]=[[[int(v) for v in a],int(i),[int(v) for v in b]] for a,i,b in sorted(self.cross_links)]
        if self.reference is not None:
            result["reference"] = self.reference
        return result

    @classmethod
    def load(cls, source):
        arrays = []
        for key in ("free","occupied","traversable"):
            mask = np.zeros(source["shape"],dtype=bool)
            if source[key]:
                mask[tuple(np.asarray(source[key]).T)] = True
            arrays.append(mask)
        obj = cls(source["id"],source["y_m"],source["cell_m"],source["origin_xz_cell"],
                   arrays[0],arrays[1],np.asarray(source["clearance_m"]),arrays[2],
                   heights=np.asarray(source["heights_m"]) if "heights_m" in source else None,
                   links={tuple(sorted((tuple(a),tuple(b)))) for a,b in source["verified_links"]}
                         if "verified_links" in source else None,
                   offsets=np.asarray(source["center_snap_offsets_m"]) if "center_snap_offsets_m" in source else None)
        for field,key in (("hazard","non_traversable"),("suspected_hazard","suspected_non_traversable"),
                          ("support_boundary","support_boundary"), ("binding_walls","binding_walls")):
            values=source.get(key,[])
            if values: getattr(obj,field)[tuple(np.asarray(values,dtype=int).T)]=True
        obj.hazard_regions=source.get("hazard_regions",[])
        if np.any(obj.nav&(obj.hazard|obj.suspected_hazard|obj.support_boundary)):
            raise ValueError("blocked boundary overlaps traversable map cells")
        if np.any(obj.free&obj.support_boundary):
            raise ValueError("support boundary overlaps observed free cells")
        if source.get("walked_centers"):
            obj.walk[tuple(np.asarray(source["walked_centers"],dtype=int).T)]=True
        if np.any(obj.walk&obj.support_boundary):
            raise ValueError("support boundary overlaps walked evidence")
        obj.walk_links={tuple(sorted((tuple(a),tuple(b)))) for a,b in source.get("walked_links",[])}
        obj.cross_links={(tuple(a),i,tuple(b)) for a,i,b in source.get("cross_layer_links",[])}
        obj.reference=source.get("reference")
        return obj


def component_sets(floor):
    if floor.links is not None:
        remaining={tuple(p) for p in np.argwhere(floor.nav)}
        parts=[]
        while remaining:
            seed=min(remaining); remaining.remove(seed); pending=[seed]; part=[seed]
            while pending:
                for q,_ in floor.neighbors(pending.pop()):
                    if q in remaining:
                        remaining.remove(q); pending.append(q); part.append(q)
            parts.append(np.asarray(part))
        return parts
    # No diagonal admission without both orthogonal cells, so cardinal components are exact.
    labels, count = label(floor.nav)
    return [np.argwhere(labels == ident) for ident in range(1, count+1)]


def samples(floor, spacing=.85, dense=.55):
    """Regular coverage, with bounded densification at locally constricted corridors."""
    all_seeds = []
    regular_size, narrow_size = [max(2, round(x/floor.cell)) for x in (spacing,dense)]
    for points in component_sets(floor):
        count = len(points)
        bins = defaultdict(list)
        for p in points:
            bins[tuple((p + floor.origin)//regular_size)].append(tuple(p))
        seeds = []
        for tile, group in sorted(bins.items()):
            center = (np.asarray(tile) + .5)*regular_size - floor.origin
            cell = min(group,key=lambda p:(float(np.linalg.norm(np.subtract(p,center))) -
                                            min(float(floor.clearance[p]), .55), p))
            if not seeds or min(hypot(cell[0]-s[0],cell[1]-s[1]) for s in seeds)*floor.cell >= .39:
                seeds.append(cell)
        narrow = defaultdict(list)
        for row in points:
            p = tuple(row)
            if floor.clearance[p] < .39:
                narrow[tuple((row+floor.origin)//narrow_size)].append(p)
        for tile, cluster in sorted(narrow.items()):
            if len(cluster) < 3:
                continue
            center = (np.asarray(tile)+.5)*narrow_size - floor.origin
            p = min(cluster, key=lambda c:(float(np.linalg.norm(np.subtract(c,center))),-floor.clearance[c],c))
            if min(hypot(p[0]-s[0],p[1]-s[1]) for s in seeds)*floor.cell > dense:
                seeds.append(p)
        # Bound gaps in every component, including the sliver of a partially observed tile.
        positions = np.asarray(seeds)
        nearest = ((points[:,None,:]-positions[None,:,:])**2).sum(2).min(1)
        while nearest.max() * floor.cell**2 > .69**2:
            i = int(nearest.argmax())
            p = points[i]
            seeds.append(tuple(p))
            nearest = np.minimum(nearest,((points-p)**2).sum(1))
        all_seeds.extend(seeds)
    return all_seeds


def polyline_cells(cells):
    if len(cells) < 3:
        return cells
    keep = [cells[0]]
    for a,b,c in zip(cells,cells[1:],cells[2:]):
        if (b[0]-a[0], b[1]-a[1]) != (c[0]-b[0], c[1]-b[1]):
            keep.append(b)
    return [*keep, cells[-1]]


def floor_edges(floor, index):
    """Connect seed cells whose clearance-constrained regions touch."""
    owners, dists, parents = {}, {}, {}
    queue = []
    for ident, cell in index.items():
        owners[cell], dists[cell] = ident, 0.
        heappush(queue,(0.,ident,cell))
    while queue:
        cost, ident, here = heappop(queue)
        if (cost,ident) != (dists[here],owners[here]):
            continue
        for neighbor, increment in floor.neighbors(here):
            total = cost+increment
            if (total,ident) < (dists.get(neighbor,float("inf")),owners.get(neighbor,"")):
                dists[neighbor],owners[neighbor],parents[neighbor] = total,ident,here
                heappush(queue,(total,ident,neighbor))
    bridges = {}
    for here, a in owners.items():
        for other, extra in floor.neighbors(here):
            b = owners.get(other)
            if not b or a >= b:
                continue
            row = (dists[here]+extra+dists[other],here,other)
            if (a,b) not in bridges or row < bridges[a,b]:
                bridges[a,b] = row

    def ancestors(cell):
        chain = [cell]
        while cell in parents:
            cell = parents[cell]
            chain.append(cell)
        return chain

    edges = {}
    for (a,b),(distance,entry,exit_) in sorted(bridges.items()):
        cells = ancestors(entry)[::-1]+ancestors(exit_)
        assert cells[0] == index[a] and cells[-1] == index[b]
        points = [floor.xyz(p) for p in (cells if floor.links is not None else polyline_cells(cells))]
        radius = float(min(floor.clearance[cell] for cell in cells))
        for start,end,path,ordered in ((a,b,points,cells),(b,a,points[::-1],cells[::-1])):
            edges[f"{start}>{end}"] = {"from":start,"to":end,"path":path,
                                      "cells":[[int(v) for v in p] for p in ordered],
                                      "length_m":distance,"clearance_m":radius,"width_estimate_m":2*radius,
                                      "status":"geometry_verified","evidence":"observed clearance-constrained floor cells"}
    return edges


def extend_floor(floor, known_free, known_occupied, safety):
    """Return a per-episode floor with current observations in absolute x/z cells."""
    if floor.links is not None:
        # A frozen sensor-evidence map cannot grow through unverified live extensions.
        return floor
    observed = known_free | known_occupied
    if not observed:
        return floor
    points = np.asarray(sorted(observed))
    origin = np.minimum(floor.origin, points.min(axis=0)-1)
    stop = np.maximum(floor.origin+floor.nav.shape, points.max(axis=0)+2)
    shape = tuple(stop-origin)
    free, occupied = np.zeros(shape,dtype=bool), np.zeros(shape,dtype=bool)
    offset = floor.origin-origin
    previous = tuple(slice(i,i+n) for i,n in zip(offset,floor.nav.shape))
    free[previous], occupied[previous] = floor.free, floor.occupied
    boundary=np.zeros(shape,dtype=bool);boundary[previous]=floor.support_boundary
    for cell in known_free:
        free[tuple(cell-origin)] = True
    for cell in known_occupied:
        occupied[tuple(cell-origin)] = True
    free &= ~(occupied|boundary)
    clear = distance_transform_edt(free)*floor.cell-floor.cell*.5
    nav = free & (clear+1e-8>=safety)
    return Floor(floor.id,floor.y,floor.cell,origin,free,occupied,clear,nav,support_boundary=boundary)


def geometry(floors,traces=()):
    from .stair_graph import traced_cells,segments,register_connectors
    nodes, edges, endpoints = {}, {}, {}
    runs=traced_cells(floors,traces,LAYER_HEIGHT_M) if floors else []
    extra=defaultdict(set)
    for run in runs:
        for fid,cells in segments(run["chain"]):
            extra[fid].update((cells[0],cells[-1]))
    by_id={f.id:f for f in floors}
    for floor in floors:
        index = {}
        seeds=set(samples(floor))|extra[floor.id]
        for a,other,b in floor.cross_links:
            here=tuple(np.asarray(a)-floor.origin)
            target=by_id.get(other)
            if target is not None and floor.contains(here) and target.contains(tuple(np.asarray(b)-target.origin)):
                seeds.add(here)
        for cell in sorted(seeds):
            ident = f"g{len(nodes):05}"
            index[ident] = cell
            endpoints[(floor.id,tuple(np.asarray(cell)+floor.origin))]=ident
            nodes[ident] = {"position":floor.xyz(cell), "floor":floor.id, "cell":[int(v) for v in cell],
                            "clearance_m":float(floor.clearance[cell]),"adjacent":[]}
        links = floor_edges(floor,index)
        for eid, edge in links.items():
            nodes[edge["from"]]["adjacent"].append(eid)
        edges.update(links)
    for floor in floors:
        for a,other,b in sorted(floor.cross_links):
            start,end=endpoints.get((floor.id,a)),endpoints.get((other,b))
            if start is None or end is None: continue
            path=[nodes[start]["position"],nodes[end]["position"]]
            radius=min(nodes[start]["clearance_m"],nodes[end]["clearance_m"])
            eid=f"{start}>{end}"
            edges[eid]={"from":start,"to":end,"path":path,
                        "cells":[nodes[start]["cell"],nodes[end]["cell"]],
                        "from_floor":floor.id,"to_floor":other,
                        "length_m":float(np.linalg.norm(np.subtract(*path))),
                        "clearance_m":radius,"width_estimate_m":2*radius,
                        "status":"geometry_verified","evidence":"executed continuous motion across height layers"}
            nodes[start]["adjacent"].append(eid)
    register_connectors(floors,nodes,edges,endpoints,runs)
    return nodes,edges


def graph_distances(nodes,edges,start,blocked=()):
    costs, parents, queue = {start:0.}, {}, [(0.,start)]
    while queue:
        cost,node = heappop(queue)
        if cost != costs[node]:
            continue
        for ident in nodes[node]["adjacent"]:
            if ident in blocked:
                continue
            edge = edges[ident]
            destination = edge["to"]
            total = cost + edge["length_m"]
            if total < costs.get(destination,float("inf")):
                costs[destination] = total
                parents[destination] = ident
                heappush(queue,(total,destination))
    return costs,parents


def edge_route(edges, parents, target):
    parts = []
    while target in parents:
        ident = parents[target]
        parts.append(ident)
        target = edges[ident]["from"]
    return parts[::-1]


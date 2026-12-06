"""Experimental scale-aware measured RGB-D geometry, isolated from production defaults.

References: MaskClustering eb2d41c (mask_backprojection, graph/construction);
OpenMask3D 3bc3fc5 (PointProjector); Open3DIS bc2a3b3 (PointCloudToImageMapper).
Implementations here are native Python adaptations, not the official benchmarks.
"""
from collections import defaultdict
from dataclasses import dataclass
from math import isfinite

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ..habitat import camera_points
from .surface_voxels import GRAPH_VOXEL_M, encode_surface, decode_surface, voxel_centers


@dataclass(frozen=True)
class DepthQuality:
    """Resolution-aware local surface filtering (not a metric distance cutoff).

    calibrated_sigma_m(z)=constant+quadratic*z*z, optional for real sensors.
    A zero noise model is appropriate only for clean simulated depth; tune from
    repeat scans rather than blindly applying a manufacturer's maximum range.
    """
    min_pixels: int = 9
    min_fraction: float = .25
    component_fraction: float = .20
    sigma_constant_m: float = 0.
    sigma_quadratic: float = 0.
    voxel_m: float = GRAPH_VOXEL_M
    min_depth_m: float = .15

    def __post_init__(self):
        if (self.min_pixels < 3 or not 0 < self.min_fraction <= 1 or
                not 0 < self.component_fraction <= 1 or
                not all(isfinite(x) and x >= 0 for x in
                        (self.sigma_constant_m, self.sigma_quadratic,self.min_depth_m)) or self.voxel_m <= 0):
            raise ValueError("invalid experimental depth quality policy")

    def sigma(self, z):
        return self.sigma_constant_m + self.sigma_quadratic * z*z

    def __call__(self, depth, v, u, valid, camera, policy):
        values = depth[v,u].astype(float)
        valid = valid.copy() & (values>self.min_depth_m)
        ids = np.flatnonzero(valid)
        detail = {"method":"local_surface_quality", "mask_pixels":len(u),
                  "valid_depth_pixels":len(ids)}
        if not len(ids):
            return valid, detail, "no_valid_depth"
        xyz = camera_points(u[ids],v[ids],values[ids],camera)
        z = values[ids]
        ranges = np.linalg.norm(xyz-np.asarray(camera["position"]),axis=1)
        detail.update(median_range_m=float(np.median(ranges)),
                      median_mask_range_m=float(np.median(ranges)),
                      pixel_pitch_m=float(np.median(z)/min(camera["fx"],camera["fy"])))
        # Raster connectivity alone joins foreground and background across depth
        # discontinuities. Compare actual neighboring 3D points, scaling with
        # the pixel footprint and calibrated uncertainty, not object category.
        pixels = np.full(depth.shape,-1,dtype=np.int32)
        pixels[v[ids],u[ids]]=np.arange(len(ids))
        starts, ends = [], []
        for a,b in ((pixels[:,:-1],pixels[:,1:]),(pixels[:-1,:],pixels[1:,:])):
            good=(a>=0)&(b>=0)
            i,j=a[good],b[good]
            near_z=np.minimum(z[i],z[j])
            step=np.maximum(2*self.voxel_m,3*near_z/min(camera["fx"],camera["fy"]))+3*self.sigma(near_z)
            okay=np.linalg.norm(xyz[i]-xyz[j],axis=1)<=step
            starts.extend(i[okay]);ends.extend(j[okay])
        graph=coo_matrix((np.ones(len(starts),np.uint8),(starts,ends)),shape=(len(ids),len(ids))).tocsr()
        n, labels=connected_components(graph,directed=False)
        counts=np.bincount(labels,minlength=n)
        # Inspired by upstream 20% component denoising. Retain substantial
        # disconnected visible pieces (occlusion is not evidence of another ID).
        minimum=max(self.min_pixels, int(np.ceil(self.component_fraction*counts.max())))
        keep=counts[labels]>=minimum
        if keep.any():
            # A measured surface should span several pixels, not just one depth
            # sample inflated by reprojection. Thin objects may have one narrow axis.
            for k in set(labels[keep]):
                select=labels==k
                px=np.ptp(u[ids][select]); py=np.ptp(v[ids][select])
                if max(px,py)<2:
                    keep[select]=False
        # Exclude ranges whose calibrated 3-sigma error exceeds the robust
        # object scale; don't silently loosen precision for tiny far objects.
        if keep.any():
            extent=float(np.linalg.norm(np.ptp(xyz[keep],axis=0)))
            keep &= 3*self.sigma(z) <= max(self.voxel_m,extent/3)
        valid[:]=False
        valid[ids[keep]]=True
        count=int(valid.sum())
        fraction=count/max(1,len(u))
        detail.update(component_sizes=sorted(map(int,counts),reverse=True)[:16],
                      retained_components=len(set(labels[keep])),depth_supported_pixels=count,
                      depth_supported_fraction=fraction, rejected_depth_pixels=len(ids)-count)
        reason=None
        if count<max(self.min_pixels,policy["min_depth_pixels"]) or fraction<max(self.min_fraction,policy["min_depth_fraction"]):
            reason="insufficient_resolved_surface"
        return valid,detail,reason


def project_visible(xyz, depth, camera, quality, *, sensor_min=.15, sensor_max=10.):
    """Inverse of camera_points; compare optical Z with the actual depth raster.

    Occluded, out of image, invalid or inconsistent depth = unknown, not
    negative identity evidence. No bounding-box interiors or synthetic points.
    """
    q=np.asarray(camera["rotation_xyzw"],float)
    axis=-q[:3]
    local=np.asarray(xyz)-np.asarray(camera["position"])
    local=local+2*np.cross(axis,np.cross(axis,local)+q[3]*local)
    z=-local[:,2]
    indices=np.flatnonzero(np.isfinite(z)&(z>sensor_min)&(z<sensor_max))
    if not len(indices):
        return indices
    u=np.rint(camera["cx"]+camera["fx"]*local[indices,0]/z[indices]).astype(int)
    v=np.rint(camera["cy"]-camera["fy"]*local[indices,1]/z[indices]).astype(int)
    h,w=depth.shape
    okay=(u>=0)&(u<w)&(v>=0)&(v<h)
    ids=indices[okay]
    measured=depth[v[okay],u[okay]]
    # Quantized voxel centers and one-pixel rasterization can differ even for
    # perfect depth. The calibrated noise term is explicitly recorded.
    tol=np.maximum(2*quality.voxel_m,z[ids]/min(camera["fx"],camera["fy"]))+3*quality.sigma(z[ids])
    return ids[np.isfinite(measured)&(measured>sensor_min)&(measured<sensor_max)&(np.abs(measured-z[ids])<=tol)]


class SceneEvidence:
    """Independent measured scene cloud + depth-checked common view witnesses."""
    def __init__(self, views, quality, *, sensor_min=.15, sensor_max=10.):
        self.views=views
        self.quality=quality
        self.sensor_min=sensor_min
        self.sensor_max=sensor_max
        self.cells=set()
        for depth, camera in views.values():
            v,u=np.where(np.isfinite(depth)&(depth>sensor_min)&(depth<sensor_max))
            pts=camera_points(u,v,depth[v,u],camera)
            self.cells.update(decode_surface(encode_surface(pts,quality.voxel_m)))
        self.stats={"scene_surface_voxels":len(self.cells),"scene_views":len(views)}
        self.canonical=[]
        self.frame_visible={}

    def memberships(self, points, refs, frame_ids, resolution):
        """Replace mask-only scene universe with independent depth observations.

        Common views are meaningful only where depth is consistent and the
        directed SAM masks cover the projected surface. No detection is unknown.
        Split evidence is kept separately for review, not treated as absence.
        """
        union=sorted(set().union(*points))
        if not union:
            self.stats.update(unknown_memberships=0,split_candidates=0,mask_surface_voxels=0)
            return [set() for _ in points],[set() for _ in points],set(),{}
        if resolution != self.quality.voxel_m:
            raise ValueError("scene evidence requires fine measured surfaces")
        all_cells=np.asarray(sorted(self.cells),dtype=np.int64)
        scene_xyz=voxel_centers(all_cells,resolution)
        # Use the public implementation's 3 cm surface association radius,
        # but require an actual independently measured scene voxel.
        neighbors=cKDTree(scene_xyz).query_ball_point(voxel_centers(union,resolution),.03000001)
        lookup={p: set(map(int,all_cells[n])) for p,n in zip(union,neighbors)}
        self.canonical=[set().union(*(lookup[p] for p in cells)) if cells else set() for cells in points]
        common=np.asarray(sorted(set().union(*self.canonical)),dtype=np.int64)
        xyz=voxel_centers(common,resolution)
        by_frame=defaultdict(list)
        for i,f in enumerate(frame_ids):
            by_frame[f].append(i)
        visible=[set() for _ in points]; contained=[set() for _ in points]
        split_counts=[0]*len(points); observed=[0]*len(points)
        unknown=0
        for f,ref in enumerate(refs):
            depth,cam=self.views[ref]
            ids=project_visible(xyz,depth,cam,self.quality,sensor_min=self.sensor_min,sensor_max=self.sensor_max)
            present=set(map(int,common[ids]))
            self.frame_visible[f]=present
            masks=by_frame[f]
            for i,cells in enumerate(self.canonical):
                seen=cells & present
                if len(seen)<max(min(3,len(cells)),.30*len(cells)) or not seen:
                    continue
                matches=[(len(seen & self.canonical[m]),m) for m in masks]
                if not matches:
                    unknown+=1
                    continue
                count,winner=max(matches)
                if count/len(seen)>.80:
                    # Overlapping nested masks may both provide support; choose
                    # all proven containing masks, not a random winning ID.
                    visible[i].add(f)
                    contained[i].update(m for n,m in matches if n/len(seen)>.80)
                    observed[i]+=1
                    continue
                covered=set().union(*(self.canonical[m]&seen for n,m in matches if n))
                # Need actual multi-mask coverage; missing masks are unknown.
                if len(covered)/len(seen)>.80:
                    split_counts[i]+=1
                    observed[i]+=1
                else:
                    unknown+=1
        bad={i for i,n in enumerate(observed) if n>=3 and split_counts[i]>=2 and split_counts[i]/n>.30}
        splits={i:(split_counts[i],observed[i]) for i in bad}
        for i in range(len(points)):
            contained[i].difference_update(bad)
            visible[i].intersection_update(frame_ids[m] for m in contained[i])
        self.stats.update(unknown_memberships=unknown,split_candidates=len(bad),
                          mask_surface_voxels=len(common))
        return visible,contained,bad,splits

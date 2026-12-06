"""Scale-aware measured RGB-D surface filtering for offline object mapping.

References: MaskClustering eb2d41c (mask_backprojection, graph/construction);
OpenMask3D 3bc3fc5 (PointProjector); Open3DIS bc2a3b3 (PointCloudToImageMapper).
Implementations here are native Python adaptations, not the official benchmarks.
"""
from dataclasses import dataclass
from math import isfinite

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..habitat import camera_points
from .surface_voxels import GRAPH_VOXEL_M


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
            raise ValueError("invalid depth quality policy")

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



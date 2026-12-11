"""Streaming semantic acquisition adapted from H2/H3-Mapping's published
intersection + gradient-weighted maximum-set-coverage keyframe strategy.

We implement the mathematical algorithm on calibrated Habitat observations,
not the upstream GPL CUDA/NeRF implementation. Unlike a mapping optimiser,
a semantic collector needs a permanent coverage ledger (including independent
views) rather than a fixed optimiser window, periodic reinsertion or a frame
cap. Candidate panoramas are considered in RAM before RGB persistence.
"""
from collections import Counter
import base64
import zlib
from math import cos, radians

import numpy as np
from scipy.ndimage import convolve

from ..habitat import camera_points

PROTOCOL = "h3_weighted_multiview_acquisition_v1"
DEFAULTS = {
    "enabled": True, "strategy": "h3_weighted_cover",
    "voxel_m": .15, "grid": 64, "insert_ratio": .85, "window_poses": 10,
    "window_surface_coverage": .98,
    "independent_views": 2, "view_angle_deg": 15.,
    "min_valid_depth_fraction": .15, "rgb_only_pose_m": .75,
    "rgb_only_angle_deg": 25., "rgb_only_change": .20,
    "original_gain_bonus": 1.10,
    "independent_source_ledgers": False,
    "protect_local_weak_depth": False,
    "native_supplement_min_gain": None,
}


def settings(mapping):
    cfg = {**DEFAULTS, **mapping.get("coverage_acquisition", {})}
    if (type(cfg["enabled"]) is not bool or not 0 < cfg["voxel_m"]
            or type(cfg["grid"]) is not int or cfg["grid"] < 8
            or not 0 < cfg["insert_ratio"] < 1
            or not 0 < cfg["window_surface_coverage"] <= 1
            or type(cfg["window_poses"]) is not int or cfg["window_poses"] < 1
            or cfg["independent_views"] not in (1, 2)
            or not 0 < cfg["view_angle_deg"] < 180
            or not 0 < cfg["min_valid_depth_fraction"] <= 1
            or cfg["rgb_only_pose_m"] <= 0 or not 0 < cfg["rgb_only_angle_deg"] < 180
            or not 0 < cfg["rgb_only_change"] <= 1
            or not 1. <= cfg["original_gain_bonus"] <= 2.
            or type(cfg["independent_source_ledgers"]) is not bool
            or type(cfg["protect_local_weak_depth"]) is not bool
            or (cfg["native_supplement_min_gain"] is not None and
                (not 0 < cfg["native_supplement_min_gain"] <= 1
                 or not cfg["independent_source_ledgers"]))):
        raise ValueError("invalid H3 semantic acquisition settings")
    return cfg


def features(camera, depth, rgb, cfg, max_depth):
    """Calibrated voxel set and H3's gradient-aided weights.

    H3 uses an 8-neighbour Laplacian, masks depth discontinuities, divides
    colour gradient by 24, sums it per voxel, multiplies by pixel support,
    and floors the result at one. CPU sampling is our explicit adaptation.
    """
    depth = np.asarray(depth).squeeze()
    rgb = np.asarray(rgb)
    if depth.shape != (camera["height"], camera["width"]) or rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("uncalibrated RGB-D acquisition")
    n = min(cfg["grid"], *depth.shape)
    y = np.linspace(0, depth.shape[0]-1, n).round().astype(int)
    x = np.linspace(0, depth.shape[1]-1, n).round().astype(int)
    v, u = np.meshgrid(y, x, indexing="ij")
    d = depth[v, u].astype(np.float32)
    ri = np.rint(v*(rgb.shape[0]-1)/max(1, depth.shape[0]-1)).astype(int)
    ci = np.rint(u*(rgb.shape[1]-1)/max(1, depth.shape[1]-1)).astype(int)
    color = rgb[ri, ci].astype(np.float32)/255.
    valid = np.isfinite(d) & (d > .15) & (d < max_depth)
    clean_d = np.where(valid, d, 0.)
    kernel = np.full((3, 3), -1., dtype=np.float32)
    kernel[1, 1] = 8.
    edge = np.abs(convolve(color.sum(axis=2), kernel, mode="nearest"))
    edge[np.abs(convolve(clean_d, kernel, mode="nearest")) > .01] = 0.
    p = camera_points(u[valid], v[valid], d[valid], camera)
    voxels, inverse, counts = np.unique(
        np.floor(p/cfg["voxel_m"]).astype(np.int64), axis=0,
        return_inverse=True, return_counts=True)
    weights = np.maximum(1., np.bincount(inverse, weights=edge[valid]/24., minlength=len(voxels))*counts)
    position = np.asarray(camera["position"], dtype=float)
    rays = position - ((voxels+.5)*cfg["voxel_m"])
    norms = np.linalg.norm(rays, axis=1)
    rays = rays / np.maximum(norms[:, None], 1e-8)
    # RGB-only evidence never creates synthetic geometry. Quantised low-res
    # appearance is just a fallback when most depth is unavailable.
    # Use the same 6x6 local support and 85% minimum as global pruning.
    # Record only weak tile IDs, without inferring missing object geometry.
    weak_tiles=[]
    if cfg["protect_local_weak_depth"]:
        yy,xx=np.indices(valid.shape)
        tile=(yy*6//valid.shape[0])*6+xx*6//valid.shape[1]
        count=np.bincount(tile.ravel(),minlength=36)
        measured=np.bincount(tile[valid],minlength=36)
        weak_tiles=np.flatnonzero((count>0)&(measured<np.ceil(.85*count))).tolist()
    return {"keys": [tuple(v) for v in voxels.tolist()], "weights": weights,
            "weak_tiles":weak_tiles,
            "rays": rays.astype(np.float32), "position": position,
            "rotation": np.asarray(camera["rotation_xyzw"], float),
            "valid_fraction": float(valid.mean()), "appearance": color}


class AdaptiveCoverageAcquisition:
    def __init__(self, mapping):
        self.cfg = settings(mapping)
        self.max_depth = float(mapping.get("max_depth_m", 10.))
        self.first = {}       # first independent direction for each voxel
        self.complete = set() # voxels with requested independent support
        self.stats = Counter()
        self.rgb_only = []
        self.local_weak_rgb = []
        self.observed = set()
        self.dot = cos(radians(self.cfg["view_angle_deg"]))
        self.pose_dot = cos(radians(self.cfg["rgb_only_angle_deg"])/2.)
        self.native_sampler = (AdaptiveCoverageAcquisition({**mapping,
            "coverage_acquisition":{**self.cfg,"independent_source_ledgers":False,
                "native_supplement_min_gain":None,
                **({"independent_views":1,"protect_local_weak_depth":False}
                   if self.cfg["native_supplement_min_gain"] is not None else {})}})
            if self.cfg["independent_source_ledgers"] else None)

    @property
    def enabled(self):
        return self.cfg["enabled"]

    def _features(self, camera, depth, rgb):
        return features(camera, depth, rgb, self.cfg, self.max_depth)

    def _gain(self, candidate):
        keys, rays, weights = candidate["keys"], candidate["rays"], candidate["weights"]
        unknown = np.array([k not in self.first for k in keys], dtype=bool)
        # Most revisited surfaces are already fully covered. Evaluate viewing
        # angles only on the remaining singly observed ones.
        independent = np.zeros(len(keys), dtype=bool)
        if self.cfg["independent_views"] == 2:
            idx = [i for i,k in enumerate(keys) if not unknown[i] and k not in self.complete]
            if idx:
                prior = np.asarray([self.first[keys[i]] for i in idx])
                independent[idx] = np.einsum("ij,ij->i", prior, rays[idx]) <= self.dot
        novel = unknown | independent
        total = max(1., float(weights.sum()))
        gain = float(weights[novel].sum())
        return gain, gain/total, float(weights[unknown].sum()/total), independent

    def _rgb_only_novel(self, candidate):
        # A general valid-depth safeguard, not a glass/mirror category rule.
        if candidate["valid_fraction"] >= self.cfg["min_valid_depth_fraction"]:
            return False
        for pos, angle, appearance in self.rgb_only:
            if (np.linalg.norm(pos-candidate["position"]) <= self.cfg["rgb_only_pose_m"]
                    and abs(np.dot(angle,candidate["rotation"])) >= self.pose_dot
                    and appearance.shape == candidate["appearance"].shape):
                change = np.mean(np.max(np.abs(appearance-candidate["appearance"]), axis=-1)
                                 > self.cfg["rgb_only_change"])
                if change <= self.cfg["insert_ratio"]:
                    return False
        return True

    def _local_weak_novel(self, candidate):
        """Protect small weak-depth regions even when most of the image is valid.
        
        A nearby previously accepted same-source view is only a cheap visual
        redundancy witness. No new metric geometry is inferred.
        """
        weak=candidate.get("weak_tiles",[])
        if not self.cfg["protect_local_weak_depth"] or not weak:
            return False
        appearance=np.rint(candidate["appearance"]*255).astype(np.uint8)
        yy,xx=np.indices(appearance.shape[:2])
        tile=(yy*6//yy.shape[0])*6+xx*6//xx.shape[1]
        covered=set()
        for pos,angle,prior,prior_tiles in self.local_weak_rgb:
            if (np.linalg.norm(pos-candidate["position"])>self.cfg["rgb_only_pose_m"]
                    or abs(np.dot(angle,candidate["rotation"]))<self.pose_dot
                    or prior.shape!=appearance.shape):
                continue
            comparable=set(weak)&set(prior_tiles)-covered
            if not comparable:
                continue
            delta=np.max(np.abs(appearance.astype(np.int16)-prior.astype(np.int16)),axis=-1)
            for t in comparable:
                pixels=delta[tile==t]
                if len(pixels) and np.mean(pixels<=255*self.cfg["rgb_only_change"])>=.85:
                    covered.add(t)
            if covered>=set(weak):
                return False
        return True

    def _remember(self, candidate):
        _, _, _, independent = self._gain(candidate)
        for i, k in enumerate(candidate["keys"]):
            if k not in self.first:
                self.first[k] = candidate["rays"][i].copy()
                if self.cfg["independent_views"] == 1:
                    self.complete.add(k)
            elif independent[i]:
                self.complete.add(k)
        if candidate["valid_fraction"] < self.cfg["min_valid_depth_fraction"]:
            self.rgb_only.append((candidate["position"].copy(), candidate["rotation"].copy(),
                                  candidate["appearance"].copy()))
        if self.cfg["protect_local_weak_depth"] and candidate.get("weak_tiles"):
            self.local_weak_rgb.append((candidate["position"].copy(),candidate["rotation"].copy(),
                np.rint(candidate["appearance"]*255).astype(np.uint8),tuple(candidate["weak_tiles"])))

    def select_panorama(self, candidates, *, preferred=(), prepared_features=None,
                        supplement_target=None, supplement_min_gain=None):
        """Greedy weighted marginal set coverage over a bounded observation window.

        The H3 ScanNet insertion ratio is retained as the initial overlap
        operating point; here its complement is applied to global weighted
        missing coverage instead of last-frame IoU. No fixed quota and no
        forced temporal insertions. Recompute gain after every accepted view.
        With native alternatives, the coverage target is the simulator/robot
        window only. Candidates compete on common target weights, with a small
        native-source gain bonus, never absolute source priority. The original
        simulator-only policy is unchanged. Full measured native geometry may
        satisfy later observed targets, but never creates a mandatory target.
        """
        pending={name:self._features(*values) for name,values in candidates.items()}
        prepared_features=prepared_features or {}
        if pending.keys() & prepared_features.keys():
            raise ValueError("duplicate candidate keys")
        pending.update(prepared_features)
        preferred=set(preferred)
        if not preferred <= pending.keys():
            raise ValueError("unknown preferred candidate")
        # Keep the full observed ledger for backward-compatible resume and
        # audit; the compulsory coverage domain is defined ONLY by the
        # physically acquired robot/simulator candidates in this window.
        window_voxels=set()
        target_weights={}
        for name,candidate in pending.items():
            self.observed.update(candidate["keys"])
            if name in preferred:
                continue
            window_voxels.update(candidate["keys"])
            if preferred:
                for k,w in zip(candidate["keys"],candidate["weights"]):
                    target_weights[k]=max(target_weights.get(k,0.),float(w))
        # Compare marginal gain on a source-independent weighting of the
        # same target surface. Native-only points cannot inflate the score.
        # Normalize eligibility by each full image's own weights so a tiny
        # overlap is not mistaken for a high-coverage replacement.
        scored={}
        full_weights={}
        common_weights={}
        if preferred:
            for name,candidate in pending.items():
                mask=np.asarray([k in window_voxels for k in candidate["keys"]],dtype=bool)
                keys=[k for k,keep in zip(candidate["keys"],mask) if keep]
                scored[name]={**candidate,"keys":keys,
                              "rays":candidate["rays"][mask],
                              "weights":candidate["weights"][mask]}
                full_weights[name]=max(1.,float(candidate["weights"].sum()))
                common_weights[name]=np.asarray([target_weights[k] for k in keys])
        # For supplementary native observations, only robot-observed cells
        # can contribute to the marginal score. Outside-target surfaces and
        # window completion are never compulsory native coverage.
        if supplement_target is not None:
            if preferred or supplement_min_gain is None:
                raise ValueError("invalid native supplement selection")
            for name,candidate in pending.items():
                mask=np.asarray([k in supplement_target for k in candidate["keys"]],dtype=bool)
                scored[name]={**candidate,
                    "keys":[k for k,keep in zip(candidate["keys"],mask) if keep],
                    "rays":candidate["rays"][mask],"weights":candidate["weights"][mask]}
                full_weights[name]=max(1.,float(candidate["weights"].sum()))
        window_missing=window_voxels-self.first.keys()
        decisions={}
        # Lazy greedy maximum coverage: all marginal scores can only
        # decrease as more evidence is selected. Re-evaluate the highest
        # upper bound until its score is current, then accept it. Candidates
        # below the overlap operating point cannot become eligible.
        from heapq import heappush, heappop
        heap=[]
        generation=0
        def score(name):
            candidate=pending[name]
            restricted=scored.get(name,candidate)
            gain, fraction, novel, independent = self._gain(restricted)
            if preferred:
                unknown=np.asarray([k not in self.first for k in restricted["keys"]],dtype=bool)
                fraction=gain/full_weights[name]
                novel=float(restricted["weights"][unknown].sum()/full_weights[name])
                # Rank using robot target weights, not photo-specific texture
                # or points outside the target.
                rank_gain=float(common_weights[name][unknown|independent].sum())
            else:
                rank_gain=gain
            if supplement_target is not None:
                fraction=gain/full_weights[name]
                unknown=np.asarray([k not in self.first for k in restricted["keys"]],dtype=bool)
                novel=float(restricted["weights"][unknown].sum()/full_weights[name])
                # No native-only compulsory coverage or weak-depth override.
                # A new native-domain witness needs substantial measured
                # marginal support within the robot's observed target.
                return bool(gain>0 and fraction>=supplement_min_gain),gain,fraction,novel,False,False
            weak_depth = self._rgb_only_novel(candidate)
            local_weak = self._local_weak_novel(candidate)
            need_first_coverage = len(window_missing) > (1.-self.cfg["window_surface_coverage"])*len(window_voxels)
            # H3 exhausts unoptimised voxels in repeated coverage rounds.
            # Do not stop on a low per-image gain if the current observed
            # window still has a material uncovered surface.
            eligible = bool(gain > 0 and (fraction >= 1-self.cfg["insert_ratio"]
                            or (need_first_coverage and novel>0))) or weak_depth or local_weak
            return eligible, rank_gain, fraction, novel, weak_depth, local_weak
        def record(name, values):
            eligible,gain,fraction,novel,weak_depth,local_weak=values
            candidate=pending.pop(name)
            reason=("rgb_only_novel" if weak_depth and fraction < 1-self.cfg["insert_ratio"]
                    else "local_weak_depth_novel" if local_weak and fraction < 1-self.cfg["insert_ratio"]
                    else "window_surface_completion" if eligible and fraction < 1-self.cfg["insert_ratio"]
                    else "weighted_coverage_gain" if eligible else "coverage_redundant")
            decision={"protocol":PROTOCOL, "selected":eligible, "reason":reason,
                      "weighted_missing_fraction":round(fraction,6),
                      "weighted_new_surface_fraction":round(novel,6),
                      "weighted_independent_fraction":round(max(0.,fraction-novel),6),
                      "valid_depth_fraction":round(candidate["valid_fraction"],6),
                      "observed_voxels":len(candidate["keys"]),
                      "selection_order":sum(self.stats.values())}
            if supplement_target is not None:
                decision.update(target_policy="native_marginal_robot_surface",
                    target_observed_voxels=len(scored[name]["keys"]),
                    outside_target_voxels=len(candidate["keys"])-len(scored[name]["keys"]),
                    supplement_min_gain=supplement_min_gain)
            if preferred:
                decision.update(target_policy="robot_observed_surface_v2",
                    target_observed_voxels=len(scored[name]["keys"]),
                    outside_target_voxels=len(candidate["keys"])-len(scored[name]["keys"]),
                    target_weighted_gain=round(gain,6))
            if eligible:
                if (candidate["valid_fraction"] < self.cfg["min_valid_depth_fraction"]
                        or (self.cfg["protect_local_weak_depth"] and candidate.get("weak_tiles"))):
                    # Store only the small RGB-only comparison signature;
                    # JPEG encoding must not perturb future resume choices.
                    profile=np.rint(candidate["appearance"]*255).astype(np.uint8)
                    decision["rgb_only_profile"]={"shape":list(profile.shape),
                        "data":base64.b64encode(zlib.compress(profile.tobytes())).decode("ascii")}
                self._remember(candidate)
                window_missing.difference_update(candidate["keys"])
            if name in preferred:
                decision["source"]="matterport3d_original_rgbd"
                if not eligible:
                    # No rejected photograph is archived. Save only the sampled
                    # geometry needed to reconstruct the observed ledger on resume.
                    keys=np.asarray(candidate["keys"],dtype="<i4").reshape(-1,3)
                    decision["observed_keys_zlib"]=base64.b64encode(
                        zlib.compress(keys.tobytes())).decode("ascii")
            self.stats[reason]+=1
            decisions[name]=decision
        def heap_entry(name, values):
            bonus=self.cfg["original_gain_bonus"] if name in preferred else 1.
            return (-values[1]*bonus,0 if name in preferred else 1,name,generation,values)
        for name in list(pending):
            values=score(name)
            if values[0]:
                heappush(heap,heap_entry(name,values))
            else:
                record(name,values)
        while heap:
            _,_,name,when,values=heappop(heap)
            if when!=generation:
                values=score(name)
                if values[0]:
                    heappush(heap,heap_entry(name,values))
                else:
                    record(name,values)
                continue
            record(name,values)
            generation+=1
        return decisions

    def select_source_preserving(self, candidates, native_features):
        """Keep the pure-render H3 baseline and select calibrated photos separately."""
        if self.native_sampler is None:
            raise ValueError("independent source ledgers are not enabled")
        decisions=self.select_panorama(candidates)
        for decision in decisions.values():
            decision["source_ledger"]="simulator"
        minimum=self.cfg["native_supplement_min_gain"]
        native=self.native_sampler.select_panorama({},prepared_features=native_features,
            **({"supplement_target":self.observed,"supplement_min_gain":minimum}
               if minimum is not None else {}))
        for key,decision in native.items():
            decision.update(source="matterport3d_original_rgbd",source_ledger="original")
            if not decision["selected"]:
                keys=np.asarray(native_features[key]["keys"],dtype="<i4").reshape(-1,3)
                decision["observed_keys_zlib"]=base64.b64encode(
                    zlib.compress(keys.tobytes())).decode("ascii")
        return {**decisions,**native}

    def select(self,camera,depth,rgb):
        return self.select_panorama({"view":(camera,depth,rgb)})["view"]

    def restore(self, frames, capture, depth_loader):
        from PIL import Image
        from ..io import relpath
        rows=[(decision,frame["views"][name]) for frame in frames if not frame.get("geometry_reused_from")
              for name,decision in frame.get("semantic_acquisition",{}).items()]
        if self.native_sampler is not None:
            originals=[d for f in frames if not f.get("geometry_reused_from")
                       for d in f.get("original_acquisition",{}).values()]
            if any(d.get("source_ledger")!="original" for d in originals):
                raise ValueError("joint acquisition cannot resume with independent source ledgers; use a fresh capture")
            self.native_sampler.restore(
                [{**f,"semantic_acquisition":{}} for f in frames],capture,depth_loader)
        else:
            for frame in frames:
                if frame.get("geometry_reused_from"):
                    continue
                for name,decision in frame.get("original_acquisition",{}).items():
                    rows.append((decision,frame.get("original_views",{}).get(name)))
        for decision,view in sorted(rows,key=lambda row:row[0]["selection_order"]):
            if decision.get("protocol") != PROTOCOL:
                raise ValueError("different semantic acquisition protocol; start a fresh capture")
            if view is None:
                if decision["selected"] or decision.get("source")!="matterport3d_original_rgbd":
                    raise ValueError("missing selected original acquisition")
                raw=zlib.decompress(base64.b64decode(decision["observed_keys_zlib"]))
                self.observed.update(map(tuple,np.frombuffer(raw,dtype="<i4").reshape(-1,3).tolist()))
                self.stats[decision["reason"]]+=1
                continue
            depth=depth_loader(relpath(capture,view["depth"]))
            if decision["selected"]:
                with Image.open(relpath(capture,view["rgb"])) as image:
                    rgb=np.asarray(image.convert("RGB"))
                candidate=self._features(view["camera"],depth,rgb)
                profile=decision.get("rgb_only_profile")
                if profile is not None:
                    raw=zlib.decompress(base64.b64decode(profile["data"]))
                    candidate["appearance"]=np.frombuffer(raw,dtype=np.uint8).reshape(profile["shape"]).astype(np.float32)/255.
                self._remember(candidate)
            else:
                # Geometry sample coordinates stay identical because the
                # sampler grid is determined by depth, not the RGB resolution.
                shape=np.asarray(depth).squeeze().shape
                candidate=self._features(view["camera"],depth,np.zeros((*shape,3),np.uint8))
            self.observed.update(candidate["keys"])
            self.stats[decision["reason"]]+=1

    def report(self):
        count=sum(self.stats.values())
        report={"protocol":PROTOCOL,"enabled":self.enabled,"candidate_views":count,
                "selected_views":count-self.stats["coverage_redundant"],"counts":dict(self.stats),
                "observed_surface_voxels":len(self.observed),"covered_surface_voxels":len(self.first),
                "independently_covered_voxels":len(self.complete),
                "observed_surface_coverage":len(self.first)/max(1,len(self.observed)),
                "settings":self.cfg}
        if self.native_sampler is not None:
            native=self.native_sampler.report()
            report["source_ledgers"]={"simulator":dict(report),"original":native}
            report["candidate_views"]+=native["candidate_views"]
            report["selected_views"]+=native["selected_views"]
            report["counts"]=dict(self.stats+self.native_sampler.stats)
            report["coverage_domain"]=("simulator; native marginal gain on robot-observed surface"
                if self.cfg["native_supplement_min_gain"] is not None else
                "simulator; original coverage reported separately")
        return report

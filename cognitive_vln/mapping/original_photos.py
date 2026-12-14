"""Mapping-only original Matterport3D RGB-D evidence.

Read the official undistorted .conf format (MaskClustering dataset/matterport.py);
do not use semantic annotations, goal poses, or unvisited photo inventory for
discovery. A photo is admitted only through an acquired simulated observation.
Its own camera/depth are preserved and never used for motion/occupancy fusion.
"""
from collections import Counter
from functools import lru_cache
from math import cos, radians
from pathlib import Path
from time import perf_counter
import shutil

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ..habitat import camera_points
from ..io import relpath
from ..pipeline.instance_view_geometry import world_to_camera

PROTOCOL = "mp3d_original_rgbd_local_v1"
# Standard MP3D Z-up world -> Habitat Y-up world. Undistorted .conf poses
# already use optical -Z forward, +Y up (GAPS / MaskClustering).
MP3D_TO_HABITAT = np.array([[1.,0.,0.], [0.,0.,1.], [0.,-1.,0.]])
SIZE = (1280, 1024)
DEFAULTS = {"enabled": False, "root": "data/mp3d_photographs",
            "require_dataset": False, "max_position_m": .85,
            "max_angle_deg": 35., "min_overlap": .15, "min_agreement": .70,
            "replace_agreement": .70, "replace_position_m": .45, "replace_angle_deg": 20.,
            "max_gpt_photos": 4, "max_upward_pitch_deg": 20.,
            "depth_cache_images": 256, "feature_cache_images": 1024}


def settings(mapping):
    overrides=mapping.get("original_photos",{})
    s = {**DEFAULTS, **overrides}
    if "replace_position_m" not in overrides:
        s["replace_position_m"]=min(s["replace_position_m"],s["max_position_m"])
    if "replace_angle_deg" not in overrides:
        s["replace_angle_deg"]=min(s["replace_angle_deg"],s["max_angle_deg"])
    if (type(s["enabled"]) is not bool or type(s["require_dataset"]) is not bool
            or not 0 < s["max_position_m"] <= 2
            or not 0 < s["max_angle_deg"] <= 90
            or not 0 <= s["max_upward_pitch_deg"] <= 90
            or not 0 < s["min_overlap"] <= s["replace_agreement"] <= 1
            or not 0 < s["min_agreement"] <= 1
            or not 0 < s["replace_position_m"] <= s["max_position_m"]
            or not 0 < s["replace_angle_deg"] <= s["max_angle_deg"]
            or any(type(s[k]) is not int or s[k]<1 for k in ("depth_cache_images","feature_cache_images"))
            or type(s["max_gpt_photos"]) is not int or not 0 <= s["max_gpt_photos"] <= 4):
        raise ValueError("invalid mapping.original_photos settings")
    return s


def camera_pitch_deg(camera):
    """Calibrated Habitat optical -Z direction; positive elevation looks up."""
    forward=Rotation.from_quat(camera["rotation_xyzw"]).apply([0.,0.,-1.])
    return float(np.degrees(np.arcsin(np.clip(forward[1],-1.,1.))))


def parse_conf(path, root, size=SIZE):
    """Official 3x3 intrinsics, 4x4 camera-to-world, 1/4000 metre depth."""
    rows, intr, declared = [], None, None
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if not parts or parts[0].startswith("#"):
            continue
        if parts[0] == "n_images":
            declared = int(parts[1])
        elif parts[0] == "intrinsics_matrix":
            intr = np.asarray(parts[1:], float).reshape(3,3)
        elif parts[0] == "scan":
            if intr is None or len(parts) != 19:
                raise ValueError("invalid Matterport undistorted scan/calibration")
            t = np.asarray(parts[3:], float).reshape(4,4)
            if (not np.isfinite(t).all() or not np.isfinite(intr).all()
                    or not np.allclose(t[3], [0,0,0,1], atol=1e-5)
                    or not np.allclose(t[:3,:3].T @ t[:3,:3], np.eye(3), atol=.002)
                    or np.linalg.det(t[:3,:3]) < .99
                    or min(intr[0,0],intr[1,1]) <= 0):
                raise ValueError("invalid calibrated Matterport camera")
            # Match the official MaskClustering loader's raw pixel matrix;
            # both RGB and depth are decoded in identical array orientation.
            rgb = relpath(root, "undistorted_color_images/"+parts[2])
            depth = relpath(root, "undistorted_depth_images/"+parts[1])
            if not rgb.is_file() or not depth.is_file():
                raise FileNotFoundError(f"missing paired original RGB-D: {rgb.name}")
            camera = {"position": (MP3D_TO_HABITAT @ t[:3,3]).tolist(),
                      "rotation_xyzw": Rotation.from_matrix(MP3D_TO_HABITAT @ t[:3,:3]).as_quat().tolist(),
                      "fx":float(intr[0,0]),"fy":float(intr[1,1]),
                      "cx":float(intr[0,2]),"cy":float(intr[1,2]),
                      "width":size[0],"height":size[1],
                      "coordinate_system":"habitat_x_right_y_up_z_back","depth_units":"m"}
            rows.append({"photo_id":rgb.stem,"rgb":rgb,"depth":depth,"camera":camera})
    if not rows or (declared is not None and declared != len(rows)):
        raise ValueError("incomplete Matterport camera configuration")
    if len({r["photo_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate original image IDs")
    return rows


def overlap_samples(camera, depth, *, grid=24):
    """Exact original overlap_stats sampling, reused across candidate pairs."""
    d=np.asarray(depth).squeeze()
    if d.shape!=(camera["height"],camera["width"]):
        raise ValueError("depth shape differs from calibrated camera")
    u,v=np.meshgrid(np.linspace(0,camera["width"]-1,grid).astype(int),
                    np.linspace(0,camera["height"]-1,grid).astype(int))
    u,v=u.ravel(),v.ravel()
    z=d[v,u]
    valid=np.isfinite(z)&(z>.15)&(z<10.)
    world=camera_points(u[valid],v[valid],z[valid],camera) if valid.any() else None
    return world,len(u)


def overlap_from_samples(samples, b, db):
    """Same arithmetic, depth gate and denominator as overlap_stats."""
    world,sample_count=samples
    db=np.asarray(db).squeeze()
    if db.shape!=(b["height"],b["width"]):
        raise ValueError("depth shape differs from calibrated camera")
    if world is None:
        return 0.,0.,0.
    local = world_to_camera(world,b)
    z = -local[:,2]
    i = np.flatnonzero(np.isfinite(local).all(1)&(z>.15)&(z<10.))
    if not len(i):
        return 0.,0.,0.
    x = np.rint(b["fx"]*local[i,0]/z[i]+b["cx"]).astype(int)
    y = np.rint(b["cy"]-b["fy"]*local[i,1]/z[i]).astype(int)
    inside = (x>=0)&(x<b["width"])&(y>=0)&(y<b["height"])
    i,x,y=i[inside],x[inside],y[inside]
    expected = z[i]
    measured = db[y,x]
    comparable = np.isfinite(measured)&(measured>.15)&(measured<10.)
    agree = comparable & (np.abs(measured-expected)<=np.maximum(.12,.035*expected))
    count=int(np.count_nonzero(comparable))
    return float(agree.sum()/sample_count), float(agree.sum()/max(1,count)), float(count/sample_count)



def overlap_stats(a, da, b, db, *, grid=24):
    """Bidirectional matching primitive; unchanged measured overlap semantics."""
    return overlap_from_samples(overlap_samples(a,da,grid=grid),b,db)


def measured_overlap(a, da, b, db, *, grid=24):
    return overlap_stats(a,da,b,db,grid=grid)[0]


class OriginalPhotos:
    def __init__(self, mapping, scene_path, output):
        self.cfg = settings(mapping)
        self.output = Path(output)
        self.stats = Counter()
        self.rows = []
        self.status = "disabled"
        self.saved = {}
        self.claimed = set()
        self.timings=Counter()
        # Instance-owned bounded caches (no global lru retaining old scenes).
        self.depth=lru_cache(maxsize=self.cfg["depth_cache_images"])(self._load_depth)
        self._samples=lru_cache(maxsize=self.cfg["feature_cache_images"])(self._load_samples)
        self._semantic_features=lru_cache(maxsize=self.cfg["feature_cache_images"])(self._load_semantic_features)
        if not self.cfg["enabled"]:
            return
        scene_path = Path(scene_path)
        if scene_path.suffix != ".glb":
            self.status = "unsupported_scene"
            return
        sid = scene_path.stem
        base = Path(self.cfg["root"])
        candidates = (base/sid, base/"v1"/"scans"/sid, base/"scans"/sid, base/"v1"/"scans"/sid/sid, base/"scans"/sid/sid, base/sid/sid, base)
        root = next((p for p in candidates if (p/"undistorted_camera_parameters"/f"{sid}.conf").is_file()),None)
        if root is None:
            self.status = "dataset_missing"
            if self.cfg["require_dataset"]:
                raise FileNotFoundError(f"original Matterport3D RGB-D missing for {sid} under {base}")
            print(f"Original RGB-D: {sid} missing under {base}; using simulator RGB-D for planned semantic views.",flush=True)
            return
        # Fail closed for an incomplete or invalid dataset, rather than silently
        # associating one image with somebody else's depth.
        self.rows = parse_conf(root/"undistorted_camera_parameters"/f"{sid}.conf",root)
        self.tree = cKDTree([r["camera"]["position"] for r in self.rows])
        self.quats = np.asarray([r["camera"]["rotation_xyzw"] for r in self.rows])
        self.pitches=np.asarray([camera_pitch_deg(r["camera"]) for r in self.rows])
        self.stats["indexed_upward_excluded_photos"]=int(np.count_nonzero(
            self.pitches>self.cfg["max_upward_pitch_deg"]))
        self.status = "available"
        print(f"Original RGB-D: indexed {len(self.rows)} calibrated photos for {sid}; local acquisition only.",flush=True)

    def _load_depth(self,index):
        t=perf_counter()
        r = self.rows[index]
        with Image.open(r["depth"]) as im:
            raw = np.asarray(im)
        with Image.open(r["rgb"]) as im:
            if im.size != SIZE:
                raise ValueError("original RGB does not match official undistorted calibration")
        if raw.shape != SIZE[::-1] or raw.dtype.kind not in "ui" or raw.max() > 65535:
            raise ValueError("original depth does not match official undistorted calibration")
        result=raw.astype(np.float32)/4000.
        result.setflags(write=False)
        self.timings["depth_decode_seconds"]+=perf_counter()-t
        return result

    def _load_samples(self,index):
        t=perf_counter()
        result=overlap_samples(self.rows[index]["camera"],self.depth(index))
        self.timings["native_overlap_sampling_seconds"]+=perf_counter()-t
        return result

    def _load_semantic_features(self,index,sampler):
        t=perf_counter()
        row=self.rows[index]
        with Image.open(row["rgb"]) as im:
            rgb=np.asarray(im.convert("RGB"))
        result=sampler._features(row["camera"],self.depth(index),rgb)
        self.timings["native_h3_features_seconds"]+=perf_counter()-t
        return result

    def semantic_features(self,index,sampler):
        # One sampler is used throughout each live capture/replay. Its
        # feature settings are immutable; the feature function is stateless.
        return self._semantic_features(index,sampler)

    def restore(self, frames):
        for frame in frames:
            if frame.get("geometry_reused_from"):
                continue
            # Older captures can have a separate finalized overlay. Remember
            # those IDs too, so continuing a capture cannot reacquire them.
            records=[*frame.get("original_views",{}).values(),
                     *frame.get("semantic_original_views",{}).values()]
            for rec in records:
                if rec.get("selection_protocol")=="online_original_first_h3_v1" and rec["photo_id"] in self.saved:
                    raise ValueError("duplicate online original photo ID in capture")
                self.saved[rec["photo_id"]] = {k:rec[k] for k in ("rgb","depth","camera","photo_id","source")}
                if rec.get("replaces_simulator"):
                    self.claimed.add(rec["photo_id"])

    def candidates(self, camera, depth, *, novel_only=False, allow_replacement=True):
        if not self.rows:
            return []
        self.stats["simulator_candidates"] += 1
        q = np.asarray(camera["rotation_xyzw"])
        p = np.asarray(camera["position"])
        indices = self.tree.query_ball_point(p,self.cfg["max_position_m"])
        self.stats["position_candidates"] += len(indices)
        if not indices:
            self.stats["no_position_candidate"] += 1
        threshold = cos(radians(self.cfg["max_angle_deg"])/2)
        matches = []
        simulator_samples=None
        for index in indices:
            r = self.rows[index]
            if self.pitches[index]>self.cfg["max_upward_pitch_deg"]:
                self.stats["upward_pitch_rejected_candidates"]+=1
                continue
            if novel_only and r["photo_id"] in self.saved:
                self.stats["already_acquired_original_skips"] += 1
                continue
            dot = abs(float(np.dot(q,self.quats[index])))
            if dot < threshold:
                self.stats["angle_rejected_candidates"] += 1
                continue
            self.stats["angle_compatible_candidates"] += 1
            try:
                raw = self.depth(index)
                native_samples=self._samples(index)
                if simulator_samples is None:
                    t=perf_counter()
                    simulator_samples=overlap_samples(camera,depth)
                    self.timings["simulator_overlap_sampling_seconds"]+=perf_counter()-t
                t=perf_counter()
                a,ca,oa = overlap_from_samples(native_samples,camera,depth)
                b,cb,ob = overlap_from_samples(simulator_samples,r["camera"],raw)
                self.timings["bidirectional_projection_seconds"]+=perf_counter()-t
            except (OSError, ValueError) as e:
                self.stats["invalid_original_candidates"] += 1
                continue
            # Different fields of view are expected. Calibrate using the
            # common measured region, but replace only broad full-view overlap.
            if min(oa,ob)<self.cfg["min_overlap"]:
                self.stats["overlap_rejected_candidates"] += 1
                continue
            if min(ca,cb)<self.cfg["min_agreement"]:
                self.stats["depth_consistency_rejected_candidates"] += 1
                continue
            self.stats["geometry_compatible_candidates"] += 1
            offset=float(np.linalg.norm(p-r["camera"]["position"]))
            replace_ready=(allow_replacement and r["photo_id"] not in self.saved
                           and min(a,b)>=self.cfg["replace_agreement"]
                           and offset<=self.cfg["replace_position_m"]
                           and dot>=cos(radians(self.cfg["replace_angle_deg"])/2))
            # Prefer unused, independently calibrated real photos over a repeated
            # match, even when only supplementary coverage is possible.
            rank = (replace_ready, r["photo_id"] not in self.saved,
                    min(a,b), (a+b)/2, dot, -offset, -index)
            matches.append({"index": index, "photo_id": r["photo_id"],
                            "a": a, "b": b, "ca": ca, "cb": cb,
                            "offset": offset, "dot": dot, "replace_ready": bool(replace_ready),
                            "rank": rank})
        if not matches:
            self.stats["no_compatible_photo"] += 1
        return sorted(matches, key=lambda r: r["rank"], reverse=True)

    def match(self, camera, depth, *, novel_only=False, allow_replacement=True):
        matches = self.candidates(camera, depth, novel_only=novel_only,
                                  allow_replacement=allow_replacement)
        if not matches:
            return None
        return self.materialize(matches[0], replace=matches[0]["replace_ready"])

    def materialize(self, match, *, replace=False):
        i, a, b, ca, cb = (match[k] for k in ("index", "a", "b", "ca", "cb"))
        r=self.rows[i]
        ident=r["photo_id"]
        first = ident not in self.saved
        if first:
            folder=self.output/"original_rgbd"
            folder.mkdir(parents=True,exist_ok=True)
            rgb=folder/(ident+".jpg")
            dep=folder/(ident+".npz")
            shutil.copyfile(r["rgb"],rgb)
            np.savez_compressed(dep,depth=self.depth(i))
            self.saved[ident] = {"rgb":str(rgb.relative_to(self.output)),
                "depth":str(dep.relative_to(self.output)),"camera":r["camera"],
                "photo_id":ident,"source":"matterport3d_original_rgbd"}
        # Never let one photograph replace an arbitrary number of independent
        # simulator viewpoints. Repeated matches remain eligible via ordinary keyframes.
        replace = bool(replace and first and ident not in self.claimed)
        if replace:
            self.claimed.add(ident)
            self.stats["simulator_replacements"] += 1
        self.stats["compatible_matches"] += 1
        self.stats["new_original_photos" if first else "repeated_original_matches"] += 1
        if first and not replace:
            self.stats["supplementary_original_photos"] += 1
        return {**self.saved[ident],"replaces_simulator":replace,
                "original_to_simulator_agreement":round(a,4),
                "simulator_to_original_agreement":round(b,4),
                "original_common_fov_consistency":round(ca,4),
                "simulator_common_fov_consistency":round(cb,4),
                "position_difference_m":round(match["offset"],4)}

    def report(self):
        return {"protocol":PROTOCOL,"status":self.status,"settings":self.cfg,
                "indexed_photos":len(self.rows),"unique_acquired_photos":len(self.saved),
                "claimed_replacements":len(self.claimed),"counts":dict(self.stats),
                "timings":dict(self.timings),
                "cache":{name:fn.cache_info()._asdict() for name,fn in
                         (("depth",self.depth),("overlap_samples",self._samples),
                          ("semantic_features",self._semantic_features))}}


def semantic_frames(raw):
    """Overlay unique locally acquired photo evidence AFTER geometry fusion.

    Keep original robot pose and simulator views (for safety/region review).
    Real image entries have their own calibrated camera and depth, plus a
    traceable originating simulator view. Aliases never add independent views.
    """
    frames={}
    seen=set()
    for frame in raw:
        views={k:dict(v) for k,v in frame["views"].items()}
        row={**frame,"views":views}
        if not frame.get("geometry_reused_from"):
            finalized="semantic_original_views" in frame
            selected=frame.get("semantic_original_views",frame.get("original_views",{}))
            for name,record in selected.items():
                simulator_name=record.get("matched_simulator_view",name)
                if simulator_name not in views:
                    raise ValueError("original RGB-D has no acquired simulator counterpart")
                ident=record["photo_id"]
                if ident not in seen:
                    ref="original_"+name
                    if ref in views:
                        raise ValueError("duplicate original view name")
                    views[ref]={**record,"matched_simulator_view":simulator_name}
                    if record.get("replaces_simulator"):
                        if views[simulator_name].get("semantic_replaced_by"):
                            raise ValueError("multiple replacements claimed for one simulator view")
                        views[simulator_name]["semantic_replaced_by"]=ref
                    seen.add(ident)
                elif finalized or record.get("selection_protocol")=="online_original_first_h3_v1":
                    raise ValueError("duplicate photo in original semantic selection")
        # Global refinement is a semantic-only overlay. Preserve the online
        # acquisition decisions in raw capture for exact ledger restoration.
        pruned=frame.get("semantic_global_selection",{})
        if pruned and not frame.get("geometry_reused_from"):
            acquisition=dict(row.get("semantic_acquisition",{}))
            for name,decision in pruned.items():
                if name not in views or decision.get("selected") is not False:
                    raise ValueError("invalid global semantic selection overlay")
                acquisition[name]={**acquisition.get(name,{}),
                    "selected":False,"reason":"global_reprojected_visual_redundancy",
                    "global_selection":decision}
            row["semantic_acquisition"]=acquisition
        row["views"]={**{k:v for k,v in views.items() if is_original(v)},
                      **{k:v for k,v in views.items() if not is_original(v)}}
        frames[frame["id"]]=row
    return frames


def semantic_views(frame):
    """Do not render or segment replaced simulator RGB; preserve all real RGB-D."""
    return ((name,record) for name,record in frame["views"].items()
            if not record.get("semantic_replaced_by") and record.get("rgb_role") not in {"geometry_only","raw_observation"})


def is_original(record):
    return record.get("source")=="matterport3d_original_rgbd"


def is_original_ref(ref):
    return isinstance(ref,str) and ref.partition(":")[2].startswith("original_")


def teacher_photo_evidence(records, root, max_photos, image_count):
    """Only image pixels and indices; no original ID or camera metadata."""
    images=[]; seen=set()
    for record in records:
        if len(images)>=max_photos:
            break
        photo=record["photo_id"]
        if photo in seen:
            continue
        seen.add(photo)
        source=relpath(root,record["rgb"])
        target=relpath(root,"gpt_original_rgbd/"+source.name)
        if not target.is_file():
            target.parent.mkdir(parents=True,exist_ok=True)
            # Strip EXIF/other camera metadata from GPT-specific copy only.
            with Image.open(source) as im:
                Image.fromarray(np.array(im.convert("RGB"))).save(target,quality=95)
        images.append(target)
    return images,[{"image_index_1based":image_count+i+1} for i in range(len(images))]

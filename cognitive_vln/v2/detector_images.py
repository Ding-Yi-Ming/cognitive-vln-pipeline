"""Independent native RGB rendering for offline object detection only."""
from contextlib import ExitStack
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from ..habitat import Habitat
from ..io import relpath
from ..pipeline.cli import scene
from ..sam31_detector import IMAGE_SIZE
from .original_photos import is_original


class DetectorImages:
    """Render exactly acquired poses, leaving the archived RGB and depth untouched.

    Normalized RGB mask coordinates still refer to the archived depth camera:
    we validate the pose, FOV and aspect ratio before using the new image.
    No navigation, exploration, annotations or evaluation poses are used.
    """
    def __init__(self, cfg, frames, capture, output, scene_identity):
        self.cfg = cfg
        self.capture = Path(capture)
        self.output = Path(output)
        self.resolution = cfg["mapping"].get("detector_rgb_resolution")
        self.imgsz = cfg["mapping"].get("detector_imgsz", IMAGE_SIZE)
        self.frames = frames
        self.scene_identity = scene_identity
        self.stack = ExitStack()
        self.sim = None
        self.frame = None
        self.observation = None
        for name, value in (("detector_rgb_resolution", self.resolution),
                            ("detector_imgsz", self.imgsz)):
            if value is None and name == "detector_rgb_resolution":
                continue
            if type(value) is not int or value <= 0:
                raise ValueError(f"mapping.{name} must be a positive integer")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return self.stack.__exit__(*exc)

    def _start(self):
        assets = scene(self.cfg)
        actual = assets.identity()
        if (not {"scene_asset_sha256", "navmesh_sha256"} <= self.scene_identity.keys()
                or any(actual.get(k) != v for k, v in self.scene_identity.items())):
            raise ValueError("detector replay requires the same scene asset and navmesh as capture")
        sensors = dict(self.cfg["sensors"])
        sensors.pop("mapping_range", None)
        sensors["panoramic"] = any(view != "front" for f in self.frames.values() for view, record in f["views"].items() if not is_original(record))
        depth_size = sensors.get("depth_resolution", 256)
        width, height = (depth_size, depth_size) if isinstance(depth_size, int) else depth_size
        rgb_height = round(self.resolution * height / width)
        if rgb_height * width != self.resolution * height:
            raise ValueError("detector RGB must have the same aspect ratio as archived depth")
        self.rgb_size = (self.resolution, rgb_height)
        sensors["rgb_resolution"] = self.rgb_size
        self.sim = self.stack.enter_context(Habitat(assets.path, self.cfg["seed"], self.cfg["gpu"],
                                                     sensors=sensors))

    def path(self, frame, view, record):
        if is_original(record):
            original=relpath(self.capture,record["rgb"])
            # Preserve the native photo and its own camera/depth; the
            # detector image export is also used by frozen-instance replay.
            if self.resolution is None:
                return original
            path=relpath(self.output,f"detector_rgb/{frame['id']}/{view}.jpg")
            path.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(original,path)
            return path
        if self.resolution is None:
            return relpath(self.capture, record["rgb"])
        if self.sim is None:
            self._start()
        if self.frame != frame["id"]:
            pose = frame["pose"]
            self.observation = self.sim.reset(pose["position"], pose["rotation_xyzw"])
            self.frame = frame["id"]
        camera, saved = self.sim.camera(view), record["camera"]
        if (not np.allclose(camera["position"], saved["position"], rtol=0, atol=1e-5)
                or abs(np.dot(camera["rotation_xyzw"], saved["rotation_xyzw"])) < .99999
                or not all(np.isclose(camera[k], saved[k]) for k in ("fx", "fy", "cx", "cy", "width", "height"))):
            raise ValueError("detector replay camera differs from captured depth calibration")
        rgb = self.observation.get("views", {"front": self.observation})[view]["rgb"]
        if rgb.shape[:2] != self.rgb_size[::-1]:
            raise ValueError("detector RGB was not rendered at the requested native resolution")
        path = relpath(self.output, f"detector_rgb/{frame['id']}/{view}.jpg")
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb).save(path, quality=95)
        return path

    def archived_fallback(self, frame, view, record):
        """Emergency semantic fallback: use the paired archived simulator RGB."""
        original=relpath(self.capture,record["rgb"])
        if self.resolution is None:
            return original
        path=relpath(self.output,f"detector_rgb/{frame['id']}/{view}.jpg")
        path.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(original,path)
        return path

    def metadata(self):
        return {"rgb_resolution": self.resolution, "imgsz": self.imgsz,
                "source": "native_same_pose_render" if self.resolution is not None else "archived_rgb",
                "original_rgbd_views": sum(is_original(r) for f in self.frames.values() for r in f["views"].values())}

"""No GPU required: verify isolation, native render request and replay configuration."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from cognitive_vln import cli
from cognitive_vln.io import read_json, write_json
from cognitive_vln.sam31_detector import IMAGE_SIZE
from cognitive_vln.mapping.detector_images import DetectorImages
from cognitive_vln.semantic.replay_objects import pose_signature


class DetectorResolution(unittest.TestCase):
    def setUp(self):
        self.cfg = read_json("configs/main.json")
        self.camera = {"position": [0, 1.25, 0], "rotation_xyzw": [0, 0, 0, 1],
                       "fx": 128, "fy": 128, "cx": 127.5, "cy": 127.5,
                       "width": 256, "height": 256}
        self.record = {"camera": self.camera, "rgb": "observations/front.jpg"}
        self.frame = {"id": "f0", "pose": {"position": [0, 0, 0], "rotation_xyzw": [0, 0, 0, 1]},
                      "views": {"front": self.record}}
        self.identity = {"scene_asset_sha256": "a", "navmesh_sha256": "b"}

    def test_native_rgb_replay_keeps_other_sensors(self):
        self.cfg["mapping"].update(experimental_detector_rerender=True,detector_rgb_resolution=648)
        before = deepcopy(self.cfg)
        with TemporaryDirectory() as root, patch("cognitive_vln.mapping.detector_images.scene") as assets, \
                patch("cognitive_vln.mapping.detector_images.Habitat") as habitat:
            capture, output = Path(root)/"capture", Path(root)/"out"
            capture.mkdir()
            assets.return_value = SimpleNamespace(path="scene.glb", identity=lambda: self.identity)
            simulator = habitat.return_value.__enter__.return_value
            simulator.camera.return_value = self.camera
            simulator.reset.return_value = {"rgb": np.zeros((648, 648, 3), dtype=np.uint8)}
            with DetectorImages(self.cfg, {"f0": self.frame}, capture, output, self.identity) as images:
                path = images.path(self.frame, "front", self.record)
                self.assertEqual(images.imgsz, IMAGE_SIZE)
                self.assertEqual(images.metadata()["source"], "native_same_pose_render")
                with Image.open(path) as img:
                    self.assertEqual(img.size, (648, 648))
                self.assertEqual(images.path(self.frame, "front", self.record), path)
                simulator.reset.assert_called_once_with([0, 0, 0], [0, 0, 0, 1])
                self.assertFalse(list(capture.iterdir()))
            used = habitat.call_args.kwargs["sensors"]
            self.assertEqual(used["rgb_resolution"], (648, 648))
            self.assertEqual(used["depth_resolution"], 256)
            self.assertEqual(used["hfov_deg"], before["sensors"]["hfov_deg"])
            self.assertEqual(self.cfg, before)
            self.assertEqual(self.cfg["sensors"]["rgb_resolution"], 224)

    def test_calibration_mismatch_rejected(self):
        self.cfg["mapping"].update(experimental_detector_rerender=True,detector_rgb_resolution=648)
        with TemporaryDirectory() as root, patch("cognitive_vln.mapping.detector_images.scene") as assets, \
                patch("cognitive_vln.mapping.detector_images.Habitat") as habitat:
            assets.return_value = SimpleNamespace(path="scene.glb", identity=lambda: self.identity)
            simulator = habitat.return_value.__enter__.return_value
            simulator.camera.return_value = {**self.camera, "fx": 150}
            with DetectorImages(self.cfg, {"f0": self.frame}, root, root, self.identity) as images:
                with self.assertRaisesRegex(ValueError, "calibration"):
                    images.path(self.frame, "front", self.record)

    def test_archived_rgb_and_sam_input_defaults(self):
        del self.cfg["mapping"]["detector_rgb_resolution"]
        del self.cfg["mapping"]["detector_imgsz"]
        with TemporaryDirectory() as root, patch("cognitive_vln.mapping.detector_images.Habitat") as habitat:
            with DetectorImages(self.cfg, {"f0": self.frame}, root, root, self.identity) as images:
                self.assertEqual(images.path(self.frame, "front", self.record), Path(root)/self.record["rgb"])
                self.assertEqual(images.imgsz, IMAGE_SIZE)
            habitat.assert_not_called()

    def test_rebuild_overrides_only_offline_settings(self):
        with TemporaryDirectory() as root:
            capture, output = Path(root)/"capture", Path(root)/"rebuild"
            old = deepcopy(self.cfg)
            old["mapping"]["detector_rgb_resolution"] = 224
            old["mapping"]["detector_imgsz"] = 480
            old["mapping"]["cell_m"] = .17
            old["mapping"]["semantic_keyframes"] = {"probe_every":0,"max_probes":0,"near_only":True}
            old["mapping"]["object_evidence"] = {"sam31_max_range_m":3.,"min_mask_area_fraction":0.}
            old["targeted_object_review"] = {"max_calls":4,"batch_size":12}
            old["review"]["max_visual_review_views"]=24
            write_json(capture/"config.json", old)
            cli.write_json(capture/"capture.json", {"code_revision":cli.code_revision(),"exploration_policy_version":cli.POLICY_VERSION})
            with patch.object(cli.build, "main"), patch.object(cli.review, "main"):
                cli.main(["rebuild-map", "--capture", str(capture), "--output", str(output)])
            effective = read_json(output/"rebuild_config.json")
            self.assertIsNone(effective["mapping"]["detector_rgb_resolution"])
            self.assertFalse(effective["mapping"]["experimental_detector_rerender"])
            self.assertEqual(effective["mapping"]["detector_imgsz"], IMAGE_SIZE)
            self.assertEqual(effective["mapping"]["cell_m"], .17)
            self.assertEqual(effective["mapping"]["semantic_keyframes"], {"probe_every":12,"max_probes":64,"near_only":False})
            self.assertIsNone(effective["mapping"]["object_evidence"]["sam31_max_range_m"])
            self.assertEqual(effective["mapping"]["object_evidence"]["min_mask_area_fraction"],.003)
            self.assertEqual(effective["targeted_object_review"]["max_calls"], 12)
            self.assertEqual(effective["targeted_object_review"]["crop_resolution"], 512)
            self.assertEqual(effective["review"], self.cfg["review"])
            self.assertEqual(effective["sensors"], old["sensors"])
            self.assertEqual(read_json(capture/"config.json"), old)

    def test_pose_sampling_unchanged(self):
        self.assertEqual(pose_signature(self.camera), (0, 6, 0, 0, 0, 0, 12))

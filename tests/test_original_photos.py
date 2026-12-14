"""Mapping-only original RGB-D tests; no Habitat or GPU required."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
from PIL import Image

from cognitive_vln.mapping.original_photos import (
    MP3D_TO_HABITAT, OriginalPhotos, measured_overlap, semantic_frames, semantic_views,
)
from cognitive_vln.mapping.detector_images import DetectorImages
from cognitive_vln.mapping.build import load_depth


class OriginalPhotoTests(TestCase):
    def fixture(self, root):
        scene = root / "test_scene"
        for folder in ("undistorted_color_images", "undistorted_depth_images",
                       "undistorted_camera_parameters"):
            (scene / folder).mkdir(parents=True)
        Image.new("RGB", (1280,1024), "white").save(scene/"undistorted_color_images"/"a.jpg")
        Image.fromarray(np.full((1024,1280),8000,np.uint16)).save(
            scene/"undistorted_depth_images"/"a.png")
        camera = scene/"undistorted_camera_parameters"/"test_scene.conf"
        camera.write_text("n_images 1\nintrinsics_matrix 1000 0 639.5 0 1000 511.5 0 0 1\n"
                          "scan a.png a.jpg 1 0 0 2 0 1 0 3 0 0 1 4 0 0 0 1\n")
        return scene, camera

    def test_calibration_and_matched_unique_capture(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            scene,_=self.fixture(root)
            archive=root/"capture"
            photos=OriginalPhotos({"original_photos":{"enabled":True,"root":str(root)}},
                                  root/"test_scene.glb",archive)
            self.assertEqual(photos.status,"available")
            camera=photos.rows[0]["camera"]
            np.testing.assert_allclose(camera["position"], MP3D_TO_HABITAT @ [2,3,4])
            depth=np.full((1024,1280),2.,np.float32)
            self.assertEqual(measured_overlap(camera,depth,camera,depth),1.)
            self.assertEqual(measured_overlap(camera,depth,camera,depth*2),0.)
            self.assertIsNone(photos.match(camera,depth*2))
            wide={**camera,"fx":500.,"fy":500.}
            # Native photo narrower than simulated FOV is admitted, not a replacement.
            extra=photos.match(wide,depth)
            self.assertIsNotNone(extra)
            self.assertFalse(extra["replaces_simulator"])
            # Use a fresh capture for the replacement and resume tests.
            archive=root/"capture2"
            photos=OriginalPhotos({"original_photos":{"enabled":True,"root":str(root)}},
                                  root/"test_scene.glb",archive)
            first=photos.match(camera,depth)
            second=photos.match(camera,depth)
            self.assertTrue(first["replaces_simulator"])
            self.assertFalse(second["replaces_simulator"])
            self.assertEqual(first["rgb"],second["rgb"])
            np.testing.assert_allclose(load_depth(archive/first["depth"]),depth)
            self.assertEqual(photos.report()["unique_acquired_photos"],1)
            sim={"rgb":"sim.jpg","depth":"sim.npz","camera":camera}
            frame={"id":"f0","views":{"front":sim},"original_views":{"front":first}}
            repeat={"id":"f1","views":{"front":sim},"original_views":{"front":second}}
            alias={**frame,"id":"f2","geometry_reused_from":"f0"}
            overlay=semantic_frames([frame,repeat,alias])
            self.assertEqual(list(overlay["f0"]["views"]),["original_front","front"])
            self.assertEqual([name for name,_ in semantic_views(overlay["f0"])],["original_front"])
            self.assertEqual(list(overlay["f1"]["views"]),["front"])
            self.assertEqual(list(overlay["f2"]["views"]),["front"])
            self.assertNotIn("semantic_replaced_by",sim)
            self.assertEqual(frame["views"],{"front":sim})
            out=root/"out"
            with DetectorImages({"mapping":{"detector_rgb_resolution":648}},
                                overlay,archive,out,{}) as images:
                image=images.path(overlay["f0"],"original_front",first)
                with Image.open(image) as im:
                    self.assertEqual(im.size,(1280,1024))
                self.assertIsNone(images.sim)
            resumed=OriginalPhotos({"original_photos":{"enabled":True,"root":str(root)}},
                                   root/"test_scene.glb",archive)
            resumed.restore([frame,repeat,alias])
            self.assertFalse(resumed.match(camera,depth)["replaces_simulator"])
            self.assertEqual(resumed.report()["unique_acquired_photos"],1)

    def test_missing_assets_keeps_simulator_evidence(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            mapping={"original_photos":{"enabled":True,"root":str(root)}}
            photos=OriginalPhotos(mapping,root/"absent.glb",root/"capture")
            self.assertEqual(photos.status,"dataset_missing")
            self.assertIsNone(photos.match({},None))
            frame={"id":"f0","views":{"front":{"rgb":"sim.jpg"}}}
            self.assertEqual(semantic_frames([frame]),{"f0":frame})
            mapping["original_photos"]["require_dataset"]=True
            with self.assertRaises(FileNotFoundError):
                OriginalPhotos(mapping,root/"absent.glb",root/"capture")



    def test_calibrated_pitch_rejects_upward_only(self):
        from scipy.spatial.transform import Rotation
        from cognitive_vln.mapping.original_photos import camera_pitch_deg
        for pitch in (-42.,0.,42.):
            camera={"rotation_xyzw":Rotation.from_euler("x",pitch,degrees=True).as_quat()}
            self.assertAlmostEqual(camera_pitch_deg(camera),pitch)
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.fixture(root)
            photos=OriginalPhotos({"original_photos":{"enabled":True,"root":str(root)}},
                                  root/"test_scene.glb",root/"capture")
            camera=photos.rows[0]["camera"]
            photos.pitches[0]=42.
            self.assertEqual(photos.candidates(camera,None),[])
            self.assertEqual(photos.stats["upward_pitch_rejected_candidates"],1)


    def test_cached_projection_matches_public_overlap(self):
        from cognitive_vln.mapping.original_photos import overlap_stats, overlap_samples, overlap_from_samples
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.fixture(root)
            photos=OriginalPhotos({"original_photos":{"enabled":True,"root":str(root)}},
                                  root/"test_scene.glb",root/"capture")
            c=photos.rows[0]["camera"]
            d=photos.depth(0)
            other={**c,"position":(np.asarray(c["position"])+[.2,0.,0.]).tolist()}
            assert overlap_stats(c,d,other,d)==overlap_from_samples(photos._samples(0),other,d)
            assert photos.depth(0) is d
            assert photos._samples(0) is photos._samples(0)
            assert photos.report()["cache"]["depth"]["hits"]>=1

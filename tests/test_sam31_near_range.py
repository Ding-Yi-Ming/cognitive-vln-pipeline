"""CPU regression tests for the SAM mapping-only metric range gate."""
import unittest

import numpy as np

from cognitive_vln.pipeline.world import World
from cognitive_vln.pipeline.surface_voxels import FIELD, decode_surface, VOXEL_M


CAMERA = {"position": [0., 1.25, 0.], "rotation_xyzw": [0., 0., 0., 1.],
          "cx": 49.5, "cy": 49.5, "fx": 50., "fy": 50.}
CENTER = [[.4, .4], [.6, .4], [.6, .6], [.4, .6]]


def response(polygon=CENTER):
    return {"detections": [{"category": "chair", "polygon": polygon, "confidence": .92}]}


class SamNearRangeTests(unittest.TestCase):
    def world(self, **policy):
        return World("test", {"cell_m": .1, "floor_bin_m": .48, "object_evidence": policy},
                     {"radius_m": .1, "depth_max_m": 10.})

    def apply(self, world, distance, frame="f0", polygon=CENTER, **kwargs):
        depth = np.full((100, 100), distance, dtype=float) if np.isscalar(distance) else distance
        return world.detect(response(polygon), frame, depth, CAMERA, None, **kwargs)

    def test_near_is_fused_and_far_is_not(self):
        w = self.world()
        self.assertEqual(self.apply(w, 4.)["rejected"][0]["reason"], "out_of_range")
        self.assertFalse(w.entities)
        self.assertEqual(self.apply(w, 1.8, "f1")["accepted_categories"], ["chair"])
        entity = next(iter(w.entities.values()))
        self.assertIsNotNone(entity["position"])
        self.assertLessEqual(entity["attributes"][0]["values"]["median_near_range_m"], 3.)
        self.assertEqual(w.sam31_range_report()["counts"], {"out_of_range": 1, "accepted": 1})

    def test_invalid_and_sparse_depth_dont_create_unlocalized_entities(self):
        w = self.world()
        for value in (0., np.nan, np.inf, 10.):
            self.assertEqual(self.apply(w, value)["rejected"][0]["reason"], "no_valid_depth")
        depth = np.zeros((100, 100), dtype=float)
        depth[49:51, 49:51] = 1.8
        self.assertEqual(self.apply(w, depth)["rejected"][0]["reason"], "insufficient_near_depth_support")
        self.assertFalse(w.entities)

    def test_partial_large_object_crossing_range_is_kept(self):
        w = self.world()
        # A large object spans 2.6 m to 3.6 m. Its mask median is beyond
        # 3 m, but 8/21 columns (about 38%) have valid near-range support.
        depth = np.full((100, 100), 3.6)
        depth[40:61, 40:48] = 2.6
        result = self.apply(w, depth)
        self.assertEqual(result["accepted_categories"], ["chair"])
        self.assertFalse(result["rejected"])
        entity = next(iter(w.entities.values()))
        values = entity["attributes"][0]["values"]
        self.assertGreater(values["median_mask_range_m"], 3.)
        self.assertLessEqual(values["median_near_range_m"], 3.)
        self.assertGreaterEqual(values["near_range_fraction"], .25)
        self.assertGreater(values["far_range_pixels"], 0)
        self.assertGreater(values["depth_supported_pixels"], 5)
        # The 3-D bounds must be computed from the near portion only.
        z_bounds = [values["bounds_xyz"][0][2], values["bounds_xyz"][1][2]]
        self.assertLess(max(abs(z) for z in z_bounds), 3.)
        self.assertEqual(w.sam31_range_report()["counts"],
                         {"accepted": 1, "accepted_partial_range": 1})

    def test_small_near_occluder_does_not_rescue_far_object(self):
        w = self.world()
        depth = np.full((100, 100), 5.)
        # Only about 19% of the mask has near returns: below the 25% support gate.
        depth[40:60, 40:44] = 1.7
        self.assertEqual(self.apply(w, depth)["rejected"][0]["reason"],
                         "insufficient_near_depth_support")
        self.assertFalse(w.entities)

    def test_off_axis_distance_is_not_optical_axis_depth(self):
        w = self.world()
        side = [[.88, .45], [.98, .45], [.98, .55], [.88, .55]]
        # Z=2.5, actual ray length >3 m.
        r = self.apply(w, 2.5, polygon=side)
        self.assertEqual(r["rejected"][0]["reason"], "out_of_range")
        self.assertGreater(r["rejected"][0]["median_range_m"], 3.)
        self.assertFalse(w.entities)

    def test_out_of_range_depth_is_excluded_from_position_and_bounds(self):
        w = self.world()
        depth = np.full((100,100), 2.8)
        depth[40:60, 54:60] = 3.15
        self.assertEqual(self.apply(w, depth)["accepted_categories"], ["chair"])
        row = next(iter(w.entities.values()))["attributes"][0]["values"]
        self.assertGreater(row["mask_pixels"], row["depth_supported_pixels"])
        self.assertGreaterEqual(row["bounds_xyz"][0][2], -2.8000001)
        cells=decode_surface(row[FIELD])
        self.assertTrue(cells)
        # Decode the signed Z voxel index; there must be no far 3.15m samples.
        z=[((cell & ((1<<21)-1))-(1<<20))*VOXEL_M for cell in cells]
        self.assertGreaterEqual(min(z),-2.85)

    def test_radius_is_configurable_and_validated(self):
        w = self.world(sam31_max_range_m=2.)
        self.assertEqual(self.apply(w, 2.4)["rejected"][0]["reason"], "out_of_range")
        for value in (0, -1, float("inf"), float("nan"), True, "3"):
            with self.assertRaises(ValueError):
                self.world(sam31_max_range_m=value)

    def test_live_visual_hints_and_non_sam_legacy_path_unchanged(self):
        w = self.world()
        self.assertEqual(self.apply(w, 0., near_range_only=False)["accepted_categories"], ["chair"])
        self.assertIsNone(next(iter(w.entities.values()))["position"])
        yolo = self.world()
        self.assertEqual(self.apply(yolo, 4., source="yoloe_rgbd")["accepted_categories"], ["chair"])
        self.assertEqual(yolo.sam31_range_report()["counts"], {})


if __name__ == "__main__":
    unittest.main()

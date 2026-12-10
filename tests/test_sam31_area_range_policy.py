"""Production RGB-mask area admission and uncapped metric localization."""
import unittest
from pathlib import Path

import numpy as np

from cognitive_vln.io import read_json
from cognitive_vln.pipeline.world import World, rgb_mask_area
from cognitive_vln.pipeline.surface_voxels import GRAPH_FIELD, GRAPH_VOXEL_M, decode_surface, encode_surface
from cognitive_vln.reasoning.semantic_keyframes import SemanticKeyframes

CAM = {"position": [0., 1.25, 0.], "rotation_xyzw": [0., 0., 0., 1.],
       "cx": 49.5, "cy": 49.5, "fx": 50., "fy": 50.}
CENTER = [[.4, .4], [.6, .4], [.6, .6], [.4, .6]]
RGB_SIZE = (648, 648)


def world(**overrides):
    mapping = read_json(Path("configs/main.json"))["mapping"]
    mapping["object_evidence"].update(overrides)
    return World("test", mapping, {"radius_m": .1, "depth_max_m": 10.})


def item(category="sofa", polygon=CENTER, **fields):
    return {"category": category, "confidence": .92, "polygon": polygon, **fields}


def detect(w, depth, *items, frame="f0", rgb_size=RGB_SIZE, **kw):
    if np.isscalar(depth):
        depth = np.full((100, 100), depth, dtype=float)
    return w.detect({"detections": list(items) or [item()]}, frame, depth, CAM, None,
                    rgb_size=rgb_size, **kw)


class AreaRangePolicy(unittest.TestCase):
    def test_formal_default_uncapped_and_area_filtered(self):
        w = world()
        p = w.object_policy
        self.assertIsNone(p["sam31_max_range_m"])
        self.assertEqual(p["min_mask_area_fraction"], .003)
        self.assertEqual(detect(w, 5.)["accepted_categories"], ["sofa"])
        obs = next(iter(w.entities.values()))["attributes"][0]["values"]
        self.assertGreater(obs["median_range_m"], 3.)
        self.assertFalse(obs["distance_limit_applied"])
        self.assertTrue(decode_surface(obs[GRAPH_FIELD]))
        self.assertAlmostEqual(obs["mask_rgb_area_fraction"],
                               rgb_mask_area(CENTER, RGB_SIZE)[1])
        self.assertIsNone(w.sam31_range_report()["max_range_m"])
        self.assertFalse(w.sam31_range_report()["distance_limit_applied"])
        self.assertNotIn("median_near_range_m", obs)

    def test_0_3_percent_hard_boundary_rgb_not_depth_or_box(self):
        # 30 x 10 foreground RGB pixels on 100 x 100 = 3%, use a 1000x100
        # image to get exactly 0.3%; no rounding on the fraction.
        size = (1000, 100)
        below = [[100/999, 20/99], [128/999, 20/99], [128/999, 29/99], [100/999, 29/99]]
        equal = [[100/999, 20/99], [129/999, 20/99], [129/999, 29/99], [100/999, 29/99]]
        self.assertEqual(rgb_mask_area(below, size)[0], 290)
        self.assertEqual(rgb_mask_area(equal, size)[0], 300)
        w = world(min_depth_pixels=3, min_depth_fraction=.25)
        result = detect(w, np.full((100,1000),2.), item("small", below), item("sofa", equal), rgb_size=size)
        self.assertEqual(result["accepted_categories"], ["sofa"])
        self.assertEqual(result["rejected"][0]["reason"], "mask_area_below_threshold")
        self.assertEqual(result["rejected"][0]["mask_rgb_area_fraction"], .0029)
        # A thin L contour has a large bounding box but small foreground area.
        thin_l = [[0,0], [.5,0], [.5,.001], [.001,.001], [.001,.5], [0,.5]]
        self.assertLess(rgb_mask_area(thin_l, (1000,1000))[1], .003)

    def test_far_small_rejected_near_small_also_rejected(self):
        tiny = [[.49,.49],[.51,.49],[.51,.51],[.49,.51]]
        for z in (1., 5.):
            w = world()
            result = detect(w,z,item("switch",tiny))
            self.assertEqual(result["rejected"][0]["reason"], "mask_area_below_threshold")
            self.assertFalse(w.entities)

    def test_sensor_validity_minimum_support_and_reflections_preserved(self):
        w = world()
        for val in (0., float("nan"), float("inf"), 10.):
            self.assertEqual(detect(w,val)["rejected"][0]["reason"], "no_valid_depth")
        depth = np.zeros((100,100))
        depth[49:51,49:51] = 5.
        self.assertEqual(detect(w,depth)["rejected"][0]["reason"], "insufficient_resolved_surface")
        result = detect(w,5.,item("mirror"),item("sofa"))
        self.assertEqual(result["accepted_categories"], ["mirror", "sofa"])
        obs = next(e for e in w.entities.values() if e["category"]=="sofa")["attributes"][0]["values"]
        self.assertTrue(obs["possible_reflection"])

    def test_cross_3m_surface_not_artificially_truncated(self):
        w = world()
        depth = np.full((100,100), 3.15)
        depth[40:60,40:49] = 2.8
        self.assertEqual(detect(w,depth)["accepted_categories"], ["sofa"])
        v = next(iter(w.entities.values()))["attributes"][0]["values"]
        self.assertLess(v["bounds_xyz"][0][2], -3.0)
        self.assertGreater(v["bounds_xyz"][1][2], -3.0)

    def test_old_config_cannot_restore_distance_cap_or_disable_area_and_live_hints(self):
        w = world(sam31_max_range_m=3.,min_mask_area_fraction=0.)
        self.assertEqual(detect(w,5.)["accepted_categories"], ["sofa"])
        self.assertEqual(w.object_policy["min_mask_area_fraction"],.003)
        self.assertIsNone(w.object_policy["sam31_max_range_m"])
        w = world()
        self.assertEqual(detect(w,0.,mapping_admission=False,rgb_size=None)["accepted_categories"], ["sofa"])
        self.assertIsNone(next(iter(w.entities.values()))["position"])

    def test_only_core_landmark_proposals_bypass_area_filter_with_valid_depth(self):
        w=world(min_depth_pixels=3)
        tiny=[[.48,.48],[.52,.48],[.52,.52],[.48,.52]]
        def proposal(label):
            return item("unlabeled_object",tiny,landmark_proposal=True,proposal_source="text",proposal_hint=label)
        result=detect(w,2.,proposal("sink"),proposal("painting"),proposal("pillow"))
        self.assertEqual(len(w.entities),2)
        self.assertTrue(all(row["attributes"][0]["values"]["core_small_mask"] for row in w.entities.values()))
        self.assertEqual(result["rejected"][0]["reason"],"mask_area_below_threshold")
        self.assertEqual(detect(w,0.,proposal("sink"))["rejected"][0]["reason"],"no_valid_depth")

    def test_core_alternative_preserves_small_mask_without_relabeling(self):
        tiny=[[.48,.48],[.52,.48],[.52,.52],[.48,.52]]
        for field in ("proposal_alternatives", "alternative_categories"):
            with self.subTest(field=field):
                w=world(min_depth_pixels=3)
                candidate=item("unlabeled_object",tiny,landmark_proposal=True,
                              proposal_source="text",proposal_hint="pillow",
                              **{field:[{"category":"chair","confidence":.6}]})
                result=detect(w,2.,candidate)
                self.assertEqual(result["accepted_categories"],["unlabeled_object"])
                value=next(iter(w.entities.values()))["attributes"][0]["values"]
                self.assertEqual(value["proposal_hint"],"pillow")
                self.assertEqual(value["core_small_categories"],["chair"])
                self.assertTrue(value["core_small_mask"])
                rejected=detect(w,2.,{**candidate,field:[{"category":"towel","confidence":.6}]})
                self.assertEqual(rejected["rejected"][0]["reason"],"mask_area_below_threshold")
                self.assertEqual(detect(w,0.,candidate)["rejected"][0]["reason"],"no_valid_depth")

    def test_small_and_normal_observations_share_graph_fusion(self):
        from copy import deepcopy
        from cognitive_vln.pipeline.mask_graph_fusion import consolidate_mask_graph
        w=world(min_depth_pixels=3)
        tiny=[[.48,.48],[.52,.48],[.52,.52],[.48,.52]]
        def proposal(poly):
            return item("unlabeled_object",poly,landmark_proposal=True,
                        proposal_source="text",proposal_hint="chair")
        # Same measured object from two views, one below the area threshold.
        detect(w,2.,proposal(CENTER),frame="whole")
        detect(w,2.,proposal(tiny),frame="part")
        # A distinct object with only one valid view must remain an ordinary
        # candidate; the normal review policy decides whether to confirm it.
        detect(w,2.,proposal(tiny),frame="distant")
        raw=list(w.entities.items())
        pts=np.array([[x*.025+.0125, .5125, z*.025+.0125] for x in range(8) for z in range(8)])
        for i,(_,row) in enumerate(raw):
            v=row["attributes"][0]["values"]
            p=pts if i==0 else pts[:32] if i==1 else pts[:32]+[3.,0.,0.]
            v.update({GRAPH_FIELD:encode_surface(p,GRAPH_VOXEL_M),
                      "camera_xyz":[i*.3,1.,0.]})
        control=deepcopy(w.entities)
        for row in control.values():
            row["attributes"][0]["values"].pop("core_small_mask",None)
        report=consolidate_mask_graph(w.entities,w.object_policy)
        normal_report=consolidate_mask_graph(control,w.object_policy)
        self.assertEqual(report["observations"],3)
        self.assertEqual(report["clusters"],normal_report["clusters"])
        self.assertNotIn("small_core_pool",report)
        self.assertEqual(len(w.entities),2)
        views={frozenset(r["views"]) for r in w.entities.values()}
        self.assertEqual(views,{frozenset({"whole","part"}),frozenset({"distant"})})
        markers=[o["values"].get("core_small_mask") for row in w.entities.values()
                 for o in row["attributes"]]
        self.assertEqual(markers.count(True),2)
        self.assertEqual(w.sam31_range_report()["counts"]["accepted_small_core"],2)

    def test_small_mirror_proposal_uses_normal_reflection_hint(self):
        w=world(min_depth_pixels=3)
        tiny=[[.48,.48],[.52,.48],[.52,.52],[.48,.52]]
        def proposal(label):
            return item("unlabeled_object",tiny,landmark_proposal=True,
                        proposal_source="text",proposal_hint=label)
        detect(w,2.,proposal("mirror"),proposal("chair"))
        obs={r["attributes"][0]["values"]["proposal_hint"]:r["attributes"][0]["values"]
             for r in w.entities.values()}
        self.assertTrue(obs["chair"]["possible_reflection_hint"])
        self.assertFalse(obs["chair"]["possible_reflection"])
        self.assertFalse(obs["mirror"]["possible_reflection_hint"])

    def test_full_view_keyframes_and_invalid_settings(self):
        mapping = read_json(Path("configs/main.json"))["mapping"]
        sampler = SemanticKeyframes.from_mapping(mapping)
        self.assertFalse(sampler.near_only)
        self.assertIsNone(sampler.range_m)
        d = np.full((256,256), 5.)
        rgb = np.zeros((32,32,3))
        self.assertTrue(sampler.keep(CAM,d,rgb))
        changed = rgb.copy()
        changed[4:6,4:6] = 1.
        self.assertTrue(sampler.keep(CAM,d,changed))
        # Even an inherited near_only=true cannot revive the removed cutoff.
        self.assertFalse(SemanticKeyframes.from_mapping({"object_evidence":{"sam31_max_range_m":None}}).near_only)
        for value in (0.,.001,.01):
            self.assertEqual(world(min_mask_area_fraction=value).object_policy["min_mask_area_fraction"],.003)
        with self.assertRaises(ValueError):
            detect(world(),2.,rgb_size=None)


if __name__ == "__main__":
    unittest.main()

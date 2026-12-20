"""Production RGB-mask area admission and uncapped metric localization."""
import unittest
from pathlib import Path

import numpy as np

from cognitive_vln.io import read_json
from cognitive_vln.pipeline.world import World, rgb_mask_area
from cognitive_vln.pipeline.surface_voxels import GRAPH_FIELD, decode_surface
from cognitive_vln.semantic.semantic_keyframes import SemanticKeyframes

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

    def test_sensor_validity_minimum_support_and_reflection_rejection(self):
        w = world()
        for val in (0., float("nan"), float("inf"), 10.):
            self.assertEqual(detect(w,val)["rejected"][0]["reason"], "no_valid_depth")
        depth = np.zeros((100,100))
        depth[49:51,49:51] = 5.
        self.assertEqual(detect(w,depth)["rejected"][0]["reason"], "insufficient_resolved_surface")
        result = detect(w,5.,item("mirror"),item("sofa"))
        self.assertEqual(result["accepted_categories"], ["mirror"])
        self.assertEqual(result["rejected"][0]["reason"], "reflection_mask_overlap")
        self.assertEqual(result["rejected"][0]["reflection_coverage"], 1.)
        self.assertEqual(w.sam31_range_report()["counts"]["reflection_mask_overlap"], 1)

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

    def test_core_landmarks_obey_area_filter_even_when_gpt_directed(self):
        w=world(min_depth_pixels=3)
        tiny=[[.48,.48],[.52,.48],[.52,.52],[.48,.52]]
        def proposal(label):
            return item("unlabeled_object",tiny,landmark_proposal=True,proposal_source="text",proposal_hint=label)
        result=detect(w,2.,proposal("sink"),proposal("painting"),proposal("pillow"))
        self.assertFalse(w.entities)
        self.assertEqual([r["reason"] for r in result["rejected"]], ["mask_area_below_threshold"]*3)
        directed = dict(proposal("sink"), gpt_navigation_point_categories=["sink"])
        for depth in (0., 2.):
            result = detect(w, depth, directed)
            self.assertEqual(result["rejected"][0]["reason"], "mask_area_below_threshold")
            self.assertFalse(w.entities)

    def test_core_alternative_cannot_bypass_area_filter(self):
        tiny=[[.48,.48],[.52,.48],[.52,.52],[.48,.52]]
        for field in ("proposal_alternatives", "alternative_categories"):
            with self.subTest(field=field):
                w=world(min_depth_pixels=3)
                candidate=item("unlabeled_object",tiny,landmark_proposal=True,
                              proposal_source="text",proposal_hint="pillow",
                              **{field:[{"category":"chair","confidence":.6}]})
                result=detect(w,2.,candidate)
                self.assertEqual(result["rejected"][0]["reason"],"mask_area_below_threshold")
                self.assertFalse(w.entities)

    def test_gpt_directed_only_admitted_views_reach_fusion(self):
        from cognitive_vln.pipeline.mask_graph_fusion import consolidate_mask_graph
        w = world(min_depth_pixels=3)
        def proposal(right):
            poly = [[100/999,20/99],[right/999,20/99],[right/999,29/99],[100/999,29/99]]
            return item("unlabeled_object", poly, landmark_proposal=True,
                        proposal_source="text", proposal_hint="chair", gpt_navigation_point_categories=["chair"])
        depth = np.full((100,1000),2.)
        for frame, right in (("equal",129), ("below",128)):
            result = detect(w, depth, proposal(right), frame=frame, rgb_size=(1000,100))
            if frame == "below":
                self.assertEqual(result["rejected"][0]["reason"], "mask_area_below_threshold")
            else:
                self.assertEqual(result["accepted_categories"], ["unlabeled_object"])
        report = consolidate_mask_graph(w.entities, w.object_policy)
        self.assertEqual(report["observations"], 1)
        self.assertEqual(set(next(iter(w.entities.values()))["views"]), {"equal"})

    def test_gpt_directed_target_cannot_bypass_reflection_filter(self):
        w=world(min_depth_pixels=3)
        def proposal(label):
            return item("unlabeled_object",CENTER,landmark_proposal=True,
                        proposal_source="text",proposal_hint=label,gpt_navigation_point_categories=[label])
        result=detect(w,2.,proposal("chair"),proposal("mirror"))
        self.assertEqual([r["proposal_hint"] for r in result["rejected"]], ["chair"])
        self.assertEqual([o["values"]["proposal_hint"] for r in w.entities.values()
                          for o in r["attributes"]], ["mirror"])

    def test_reflector_retains_suppressed_mirror_without_recreating_it(self):
        from cognitive_vln.sam31_detector import deduplicate, hybrid_proposals
        from cognitive_vln.semantic.landmark_mapping import mark_fixed_proposals

        outer = [[.1, .1], [.9, .1], [.9, .9], [.1, .9]]
        mask = np.ones((20, 20), dtype=bool)
        inner = np.zeros_like(mask)
        inner[7:13, 7:13] = True
        for name, sources in (("glass display cabinet", ["glass", "mirror"]), ("cabinet", ["mirror"])):
            kept, suppressed, _ = deduplicate([
                (item(name, outer, confidence=.6372), mask),
                (item("mirror", outer, confidence=.5674), mask),
                (item("cushion", raw_mask_id="target"), inner)])
            self.assertEqual([r["category"] for r in suppressed], ["mirror"])
            response = mark_fixed_proposals(hybrid_proposals(
                {"detections": kept, "same_mask_suppressed": suppressed}, {"detections": []}))
            w = world()
            result = w.detect(response, "f0", np.full((100, 100), 2.), CAM, None, rgb_size=RGB_SIZE)
            values = {o["values"]["proposal_hint"]: o["values"]
                      for row in w.entities.values() for o in row["attributes"]}
            self.assertEqual(set(values), {"cabinet"})
            self.assertEqual("localization_mode" in values["cabinet"], name.startswith("glass"))
            target, = result["rejected"]
            self.assertEqual(target["reason"], "reflection_mask_overlap")
            self.assertEqual(target["raw_mask_id"], "target")
            self.assertEqual(target["reflection_sources"], sources)

    def test_glass_material_alone_removes_target_without_mirror(self):
        outer = [[.1, .1], [.9, .1], [.9, .9], [.1, .9]]
        for material, expected in (("glass", True), ("unknown", False)):
            w = world()
            result = detect(w, 2., item("cabinet", outer, material_hint=material), item("vase"))
            self.assertIn("cabinet", result["accepted_categories"])
            self.assertEqual("vase" in result["accepted_categories"], not expected)
            self.assertEqual(bool(result["rejected"]), expected)

    def test_filter_precedes_point_localization_and_does_not_affect_live_hints(self):
        w = world()
        items = [item("television"), item("cup", landmark_proposal=True,
                      surface_risk_profile="compact", material_hint="glass")]
        outer = [[.1, .1], [.9, .1], [.9, .9], [.1, .9]]
        items[0]["polygon"] = outer
        result = detect(w, 0., *items)
        self.assertEqual([r["reason"] for r in result["rejected"]],
                         ["no_valid_depth", "reflection_mask_overlap"])
        self.assertFalse(w.entities)
        live = detect(w, 2., *items, mapping_admission=False)
        self.assertEqual(live["accepted_categories"], ["television", "cup"])

    def test_reflection_coverage_is_target_relative_and_view_local(self):
        for width, expected in ((16, True), (15, False)):
            # 100x100 grid, exactly 20 columns in the target and 16 or 15 covered.
            host = [[0, 0], [(39+width)/99, 0], [(39+width)/99, 1], [0, 1]]
            target = [[40/99, .4], [59/99, .4], [59/99, .6], [40/99, .6]]
            w = world()
            detect(w, 2., item("monitor", host), item("chair", target))
            detect(w, 2., item("chair", target), frame="f1")
            views = {o["frame"]: o["values"] for r in w.entities.values()
                     for o in r["attributes"] if o["values"]["raw_category"] == "chair"}
            self.assertEqual(set(views), {"f1"} if expected else {"f0", "f1"})
            self.assertTrue(decode_surface(views["f1"][GRAPH_FIELD]))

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

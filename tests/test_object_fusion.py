"""Pure CPU regression tests for current detector vocabulary and RGB-D association."""
import unittest

from cognitive_vln.pipeline.world import World
from cognitive_vln.v2.object_vocabulary import (
    BASE_OBJECTS, LEGACY_BASE_OBJECTS, KNOWN_OBJECTS, LEGACY_KNOWN_OBJECTS,
    COARSE_CATEGORY, mentioned_object_categories, object_category, filter_detections,
)
from cognitive_vln.pipeline.object_fusion import detector_status


class VocabularyTests(unittest.TestCase):
    def test_all_previous_language_forms(self):
        self.assertEqual(len(LEGACY_BASE_OBJECTS), 212)
        self.assertEqual(len(BASE_OBJECTS), 187)
        self.assertEqual(KNOWN_OBJECTS.keys(), LEGACY_KNOWN_OBJECTS.keys())
        for form in LEGACY_KNOWN_OBJECTS:
            sentence = "Walk past the " + form + " and turn left."
            old = list(mentioned_object_categories(sentence, legacy=True))
            new = list(mentioned_object_categories(sentence))
            self.assertEqual(new, [COARSE_CATEGORY.get(c, c) for c in old], form)

    def test_visual_categories_and_structure(self):
        for term, category in [("crib","bed"), ("stools","chair"),
                               ("backpack","bag"), ("mailbox","box"),
                               ("bathroom cabinet","cabinet"), ("guitar case","box")]:
            self.assertEqual(object_category(term), category)
        raw = {"detections": [{"category": x} for x in
                              ("floor","wall","door","stairs","bedroom","rug","backpack")]}
        active, excluded = filter_detections(raw, BASE_OBJECTS)
        self.assertEqual([o["category"] for o in active["detections"]], ["rug","bag"])
        self.assertEqual(len(excluded), 5)
        self.assertEqual(active["detections"][1]["raw_category"], "backpack")


class InstanceTests(unittest.TestCase):
    def setUp(self):
        self.world = World("test", {"cell_m": .1, "floor_bin_m": .5}, {"radius_m": .1})

    def add(self, frame, category, confidence, camera, x=0., size=.4, depth=90):
        pos = [x, 1., 0.]
        half = size/2
        return self.world.entity(category,"landmark",frame,pos,"yoloe_rgbd",confidence,
            {"center_xyz":pos, "bounds_xyz":[[x-half,1.-half,-half],[x+half,1.+half,half]],
             "camera_xyz":camera, "depth_supported_pixels":depth, "mask_pixels":100})

    def test_cross_category_same_object_and_consensus(self):
        first = self.add("f0","mirror",.95,[0,1,2])
        self.assertEqual(first,self.add("f1","picture",.75,[2,1,0],x=.01))
        self.assertEqual(first,self.add("f2","picture",.75,[-2,1,0],x=.01))
        self.assertEqual(first,self.add("f3","picture",.75,[0,1,-2],x=.01))
        row = self.world.entities[first]
        self.assertEqual(len(self.world.entities),1)
        self.assertEqual(row["category"],"picture")
        self.assertAlmostEqual(row["confidence"],.75)
        self.assertEqual(row["detector_evidence"]["max_confidence"],.95)
        self.assertEqual(row["detector_evidence"]["observed_labels"],["mirror","picture"])
        self.assertEqual(detector_status(row["detector_evidence"]),"multi_view_detection")

    def test_nested_or_separate_geometry_not_fused_across_classes(self):
        a = self.add("f0","table",.8,[0,1,2],size=1.)
        b = self.add("f1","cup",.8,[2,1,0],size=.1)
        c = self.add("f2","chair",.8,[2,1,0],x=1.)
        self.assertEqual(len({a,b,c}),3)

    def test_same_frame_keeps_distinct_instances(self):
        a = self.add("f0","chair",.8,[0,1,2],size=.2)
        b = self.add("f0","chair",.7,[0,1,2],x=.12,size=.2)
        self.assertNotEqual(a,b)
        self.assertEqual(self.add("f1","chair",.7,[2,1,0],x=.12,size=.2),b)

    def test_repeated_views_are_not_independent(self):
        first = self.add("f0","mirror",.95,[0,1,2])
        for i in range(1,7):
            self.assertEqual(first,self.add("f"+str(i),"mirror",.95,[.01*i,1,2]))
        evidence = self.world.entities[first]["detector_evidence"]
        self.assertEqual(evidence["independent_winner_views"],1)
        self.assertEqual(evidence["tier"],"candidate")

    def test_higher_risk_low_confidence_retained(self):
        first = self.add("f0","curtain",.55,[0,1,2])
        self.assertEqual(first,self.add("f1","curtain",.55,[2,1,0]))
        evidence = self.world.entities[first]["detector_evidence"]
        self.assertIn("low_confidence",evidence["reasons"])
        self.assertEqual(evidence["tier"],"candidate")

    def test_bad_depth_does_not_merge_conflicting_labels(self):
        a = self.add("f0","picture",.9,[0,1,2],depth=10)
        b = self.add("f1","mirror",.9,[2,1,0],depth=10)
        self.assertNotEqual(a,b)
        self.assertIn("insufficient_depth_support",self.world.entities[a]["detector_evidence"]["reasons"])

    def test_legacy_replay_keeps_original_class_and_max_score(self):
        self.world.legacy_fusion = True
        a = self.add("f0","chair",.7,[0,1,2])
        self.assertEqual(a,self.add("f1","chair",.95,[2,1,0]))
        self.assertNotEqual(a,self.add("f2","sofa",.8,[2,1,0]))
        self.assertEqual(self.world.entities[a]["confidence"],.95)
        self.assertNotIn("detector_evidence",self.world.entities[a])


if __name__ == "__main__":
    unittest.main()

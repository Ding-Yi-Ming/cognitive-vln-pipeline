"""Regression tests for the fixed 45/195 profiles and explicit review priority."""
import unittest

from cognitive_vln.mapping.landmark_tiers import (
    CORE_OBJECTS, CORE_REVIEW_SUBTYPES, is_core_review_category,
    core_risk_needs_visual_review,
)
from cognitive_vln.mapping.object_vocabulary import (
    BASE_OBJECTS, DETAIL_OBJECTS, object_category, object_category_relation,
    object_prompt_audit, detector_prompt_candidates, mentioned_object_categories,
    prompt_vocabulary,
)
from cognitive_vln.reasoning.mapping_review_priority import trusted_core_spatial
from cognitive_vln.reasoning.landmark_geometry import is_core


class LandmarkVocabularyExpansion(unittest.TestCase):
    def test_profiles_and_verified_provenance(self):
        promoted = {"oven", "clock", "chandelier", "table tennis table",
                    "fountain", "treadmill", "fire extinguisher", "water cooler"}
        added = {"locker", "christmas tree", "urn", "tapestry", "hammock", "easel", "unicycle"}
        self.assertEqual((len(CORE_OBJECTS), len(DETAIL_OBJECTS), len(BASE_OBJECTS)), (45, 195, 240))
        self.assertTrue(promoted <= set(CORE_OBJECTS))
        self.assertTrue(added <= set(DETAIL_OBJECTS))
        self.assertFalse(set(CORE_OBJECTS) & set(DETAIL_OBJECTS))
        self.assertEqual(set(CORE_OBJECTS) | set(DETAIL_OBJECTS), set(BASE_OBJECTS))
        self.assertEqual(prompt_vocabulary({"detector_vocabulary_tier":"core"}, [], {}), list(CORE_OBJECTS))
        self.assertEqual(prompt_vocabulary({"detector_vocabulary_tier":"full"}, [], {}), list(BASE_OBJECTS))
        audit = object_prompt_audit(BASE_OBJECTS)
        self.assertEqual(audit["non_official_count"], 0)
        self.assertEqual(set(audit["landmark_layers"]["review_priority_subtypes"]), CORE_REVIEW_SUBTYPES)
        for label in added:
            self.assertEqual(detector_prompt_candidates(label), [label])
            self.assertEqual(object_category(label), label)
            self.assertFalse(is_core_review_category(label))
        self.assertEqual(detector_prompt_candidates("clothes dryer"), [])

    def test_aliases_preserve_specificity_and_exclude_room(self):
        self.assertEqual(list(mentioned_object_categories(
            "Walk past the bookshelves, china hutch and lockers, then stop at the plaque."
        )), ["bookshelf", "cabinet", "locker", "sign"])
        self.assertEqual(list(mentioned_object_categories("Enter the locker room and walk to the locker area.")), [])
        self.assertIsNone(object_category("locker room"))
        self.assertIsNone(object_category_relation("locker", "cabinet"))
        self.assertIsNone(object_category_relation("urn", "vase"))
        self.assertIsNone(object_category_relation("clothes dryer", "washing machine"))

    def test_explicit_subtypes_get_review_priority_not_relabeling(self):
        for label in CORE_REVIEW_SUBTYPES:
            self.assertIn(label, DETAIL_OBJECTS)
            self.assertTrue(is_core_review_category(label))
            self.assertTrue(is_core(label))
            self.assertEqual(object_category(label), label)
            row = {"category": label, "position": [0, 0, 0], "status": "confirmed"}
            self.assertTrue(trusted_core_spatial(row))
            row["vlm_annotation"] = {"requires_external_review": True}
            self.assertTrue(core_risk_needs_visual_review(row, sam31=True))
        for label in ("pillow", "cushion", "alarm clock", "flowerpot", "exercise machine",
                      "box", "locker", "clothes dryer"):
            self.assertFalse(is_core_review_category(label), label)
        for label in ("rug","floor lamp","ceiling light","dining chair"):
            self.assertTrue(is_core_review_category(label),label)
        self.assertEqual(object_category("tv stand"),"tv stand")
        self.assertFalse(is_core_review_category("tv stand"))
        self.assertEqual(object_category_relation("painting", "picture"), "family_hint")
        self.assertEqual(object_category_relation("side table", "table"), "family_hint")


    def test_decision_graph_preserves_painting_role_but_not_attachment(self):
        from cognitive_vln.mapping.semantic import decision_graph
        for label,expected in (("picture","global_landmark"),("painting","global_landmark"),
                               ("dining chair","global_landmark"),("pillow","local_object"),
                               ("picture frame","local_object")):
            nodes={"g":{"roles":[],"adjacent":[],"position":[0,0,0],"regions":["room"],"floor":0}}
            objects={"s":{"category":label,"status":"confirmed","position":[0,0,0],
                          "targets":[{"node":"g","approach_quality":"near"}]}}
            graph=decision_graph(nodes,{},objects,region_anchors={},core_landmarks=True)
            self.assertEqual(objects["s"]["navigation_role"],expected,label)
            self.assertEqual(graph["object_nodes"],["g"] if expected=="global_landmark" else [])


if __name__ == "__main__":
    unittest.main()

import unittest
from cognitive_vln.reasoning.mapping_review_priority import low_value_weak
from cognitive_vln.reasoning.targeted_object_review import compact_label_context, review_candidates, settings

def row(category, views=1, tier="candidate", **extra):
    return {"category":category,"confidence":.85,"status":"unconfirmed_detection",
            "position":[1,0,1],"targets":[{"node":"n"}],
            "detections":[{"values":{"category":category}}],
            "detector_evidence":{"tier":tier,"independent_winner_views":views}, **extra}

class MappingReviewPriorityTest(unittest.TestCase):
    def test_weak_decor_deferred_but_stable_landmarks_retained(self):
        self.assertTrue(low_value_weak(row("lamp")))
        self.assertFalse(low_value_weak(row("sofa")))
        self.assertFalse(low_value_weak(row("lamp",2)))
        self.assertFalse(low_value_weak(row("lamp",status="confirmed")))

    def test_competing_major_label_preserved(self):
        item=row("lamp")
        item["detections"].append({"values":{"category":"chair"}})
        self.assertFalse(low_value_weak(item))

    def test_review_filter_switch_and_audit(self):
        entities={"a":row("lamp"),"b":row("sofa"),"c":row("lamp",2)}
        deferred={}
        selected,_=review_candidates(entities,"sam31",settings({}),deferred=deferred)
        self.assertEqual(set(selected),{"b","c"})
        self.assertEqual(deferred,{"a":"weak_secondary_landmark"})
        selected,_=review_candidates(entities,"sam31",settings({"targeted_object_review":{"navigation_focused":False}}))
        self.assertEqual(set(selected),set(entities))

    def test_compact_context_retains_label_evidence(self):
        original={"a":{"category":"lamp","views":["f:front"],"mask_labels":{"f:front":"lamp"},
            "observations":[{"view":"f:front","category":"lamp","center_xyz":[1,2,3],
                             "confidence":.8,"bounds_xyz":[[0,0,0],[1,1,1]]}]}}
        compact=compact_label_context(original)
        self.assertEqual(compact["a"]["mask_labels"],original["a"]["mask_labels"])
        self.assertEqual(compact["a"]["observations"][0]["view"],"f:front")
        self.assertNotIn("center_xyz",compact["a"]["observations"][0])
        self.assertIn("center_xyz",original["a"]["observations"][0])

if __name__=="__main__":
    unittest.main()

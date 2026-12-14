"""CPU contracts for deferring low-value details before SAM and retaining semantics."""
import unittest

from cognitive_vln.mapping.object_vocabulary import BASE_OBJECTS, object_category
from cognitive_vln.mapping.landmark_tiers import CORE_OBJECTS, CORE_REVIEW_SUBTYPES
from cognitive_vln.semantic.landmark_mapping import fixed_landmark_prompts, validate_batch, validate_visual_batch
from cognitive_vln.semantic.navigation_attachment_policy import ATTRIBUTE_ONLY_PROMPTS, validate_carrier_attributes


class CarrierAttributesTests(unittest.TestCase):
    def test_geometry_prompt_only_exclusion(self):
        current=set(fixed_landmark_prompts())
        old=set(fixed_landmark_prompts(include_attribute_only=True))
        self.assertEqual(old-current, ATTRIBUTE_ONLY_PROMPTS | {"glass picture frame"})
        self.assertTrue(ATTRIBUTE_ONLY_PROMPTS <= set(BASE_OBJECTS))
        self.assertFalse(ATTRIBUTE_ONLY_PROMPTS & (set(CORE_OBJECTS) | CORE_REVIEW_SUBTYPES))
        self.assertTrue(set(CORE_OBJECTS) <= current)
        self.assertEqual(object_category("throw pillow"), "pillow")
        for label in ("sofa","bed","armchair","picture","table","sink","faucet","shower head","flowerpot","towel"):
            self.assertIn(label,current)

    def test_evidence_bound_attributes(self):
        detail={"cushions":{"value":"gold cushions","evidence_ref":"a:front"}}
        self.assertEqual(validate_carrier_attributes(detail,"sofa",["a:front"]),detail)
        with self.assertRaises(ValueError):
            validate_carrier_attributes(detail,"cabinet",["a:front"])
        with self.assertRaises(ValueError):
            validate_carrier_attributes(detail,"sofa",["b:right"])
        with self.assertRaises(ValueError):
            validate_carrier_attributes({"cushions":{"value":"no cushions","evidence_ref":"a:front"}},"sofa",["a:front"])

    def test_gpt_and_local_verdicts_preserve_details(self):
        ref="a:front"; detail={"cushions":{"value":"gold cushions","evidence_ref":ref}}
        row={"status":"confirmed","category":"sofa","object_type":"independent_object",
             "alternative_categories":[],"evidence_refs":[ref],"visual_cues":{ref:"visible sofa"},
             "issues":[],"visual_attributes":detail}
        valid,errors=validate_batch({"objects":{"s":row}},{"s":[ref]})
        self.assertFalse(errors)
        self.assertEqual(valid["s"]["visual_attributes"],detail)
        row["visual_attributes"]={"cushions":{"value":"gold cushions","evidence_ref":"unseen"}}
        valid,errors=validate_batch({"objects":{"s":row}},{"s":[ref]})
        self.assertFalse(errors)
        self.assertEqual(valid["s"]["status"],"confirmed")
        self.assertNotIn("visual_attributes",valid["s"])
        local={"category":"sofa","mask_correct":True,"instance_consistent":True,
               "reason":"Recognizable sofa.","suspect_refs":[],"visual_attributes":detail}
        valid,errors=validate_visual_batch({"s":local},{"s":[ref]},{"s":"sofa"},require_reason=True)
        self.assertFalse(errors)
        self.assertEqual(valid["s"]["visual_attributes"],detail)

    def test_no_residual_detail_nodes_in_new_profile(self):
        from cognitive_vln.semantic.instance_labeler import apply_labels
        from test_instance_labeler import row
        from cognitive_vln.semantic.landmark_mapping import FIXED_DETECTION_PROTOCOL
        rows={"s":row("s"),"p":row("p")}
        detail={"cushions":{"value":"gold cushions","evidence_ref":"s:front"}}
        verdicts={"s":{"status":"confirmed","category":"sofa","evidence_refs":["s:front"],
                       "visual_attributes":detail},
                  "p":{"status":"confirmed","category":"pillow","evidence_refs":["p:front"]}}
        audit={"model":"test","objects":verdicts}
        frozen={"instances":rows,"metadata":{"detector":{"landmark_detection_protocol":FIXED_DETECTION_PROTOCOL},
                                              "prompt_classes":fixed_landmark_prompts()}}
        result=apply_labels(frozen,audit)
        self.assertEqual(set(result),{"s"})
        self.assertEqual(result["s"]["vlm_annotation"]["visual_attributes"],detail)
        self.assertIn("p",audit["objects"])
        frozen["metadata"]["prompt_classes"]=fixed_landmark_prompts(include_attribute_only=True)
        self.assertIn("p",apply_labels(frozen,audit))

"""Regression tests for conflict verification and local semantic sampling."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from cognitive_vln.reasoning import targeted_object_review as masks
from cognitive_vln.reasoning import review
from cognitive_vln.reasoning.annotation import GLOBAL_REGION_PROTOCOL
from cognitive_vln.reasoning.semantic_keyframes import SemanticKeyframes

def observation(ref, category, confidence=.85):
    return {"frame":ref, "values":{"category":category,"confidence":confidence,
        "polygon":[[.2,.2],[.4,.2],[.4,.4],[.2,.4]],
        "depth_supported_pixels":25,"mask_pixels":30}}

def entity(category, conflicting=None):
    detections=[observation("f:front",category)]
    if conflicting:
        detections.append(observation("g:front",conflicting))
    return {"category":category,"name":category,"status":"multi_view_detection",
        "confidence":.85,"position":[0.,1.,1.],"targets":[{"node":"n"}],
        "detector_evidence":{"tier":"reliable","reasons":[]},
        "detections":detections,"evidence_refs":[d["frame"] for d in detections]}

def scene(entities):
    return {"source":{"scene":"test","object_label_source":"sam31_fixed"},
        "semantic":{"entities":entities,"regions":{}},
        "frames":{f:{"views":{"front":{"rgb":f"{f}.jpg"}}} for f in ("f","g")},
        "geometry":{"nodes":{}}}

class MaskReview(unittest.TestCase):
    def test_even_reliable_nonrisk_conflict_first(self):
        rows={"desk":entity("desk"),"chair":entity("chair","armchair"),
              "picture":entity("picture"),"shelf":entity("shelf")}
        selected,reasons=masks.review_candidates(rows,"sam31",masks.DEFAULTS)
        self.assertEqual(selected[0],"chair")
        self.assertIn("credible_label_conflict",reasons["chair"])
        self.assertTrue(rows["chair"]["requires_gpt_confirmation"])
        self.assertIn("shelf",selected)
        self.assertIn("desk",selected)
        self.assertTrue(rows["desk"]["requires_gpt_confirmation"])
        self.assertTrue(rows["shelf"].get("requires_gpt_confirmation"))
        self.assertNotIn("picture",selected)
        self.assertEqual([label for _,_,label in masks.select_observations(rows["chair"],2)],
                         ["chair","armchair"])
        # Insufficient depth support is not a credible conflict.
        rows["chair"]["detections"][1]["values"]["depth_supported_pixels"]=1
        self.assertEqual(masks.conflicting_labels(rows["chair"],.5),[])

    def test_native_crops_and_apply_false(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for f in ("f","g"):
                Image.new("RGB",(224,224),"blue").save(root/f"{f}.jpg")
                native=root/"native"/f/"front.jpg"
                native.parent.mkdir(parents=True)
                Image.new("RGB",(648,648),"green").save(native)
            data=scene({"chair":entity("chair","armchair")})
            cfg={"review":{"max_output_tokens":1000}}
            def response(prompt,context,images):
                obj=context["entities"]["chair"]
                self.assertEqual([o["source_pixels"] for o in obj["observations"]], [[648,648]]*2)
                self.assertEqual([o["category"] for o in obj["observations"]],["chair","armchair"])
                with Image.open(images[0]) as im:
                    self.assertEqual(im.size,(832,1104))
                return {"entity_updates":{"chair":{"status":"rejected","evidence_refs":["g:front"]}}}
            with patch.object(masks,"MappingTeacher") as teacher:
                teacher.return_value.json_request.side_effect=response
                audit=masks.run_targeted_review(data,root,cfg,root/"review","sam31",
                      image_paths={f"{f}:front":root/"native"/f/"front.jpg" for f in ("f","g")},apply_updates=False)
                self.assertEqual(teacher.call_args.args[1]["image_detail"],"high")
            self.assertEqual(audit["conflict_reviewed_count"],1)
            self.assertEqual(audit["updates"]["chair"]["status"],"rejected")
            self.assertIn("chair",data["semantic"]["entities"])
            self.assertTrue(data["semantic"]["entities"]["chair"]["requires_gpt_confirmation"])

    def test_missing_rival_image_cannot_confirm(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            Image.new("RGB",(224,224)).save(root/"f.jpg")
            data=scene({"chair":entity("chair","armchair")})
            with patch.object(masks,"MappingTeacher") as teacher:
                audit=masks.run_targeted_review(data,root,{"review":{"max_output_tokens":1000}},root/"review","sam31")
                teacher.return_value.json_request.assert_not_called()
            self.assertEqual(audit["not_presented"],["chair"])
            self.assertEqual(audit["unreviewed"],["chair"])

    def test_full_map_dispatch_retains_mask_verdict_and_region(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            native={}
            for f in ("f","g"):
                native[f"{f}:front"]=root/f"{f}.jpg"
                Image.new("RGB",(648,648)).save(native[f"{f}:front"])
            data=scene({"chair":entity("chair","armchair")})
            data["source"]["region_partition_protocol"]=GLOBAL_REGION_PROTOCOL
            data["semantic"]["regions"]={"r":{"category":"bedroom"}}
            with patch.object(masks,"MappingTeacher") as teacher:
                teacher.return_value.json_request.return_value={"entity_updates":{
                    "chair":{"status":"rejected","evidence_refs":["g:front"]}}}
                out=review.run_review(data,root,[],root/"review",{"review":{"max_output_tokens":1000}},
                                      image_paths=native)
            self.assertEqual(out["entity_updates"]["chair"]["status"],"rejected")
            self.assertEqual(out["region_updates"],{})
            self.assertEqual(data["semantic"]["regions"],{"r":{"category":"bedroom"}})
            self.assertIn("chair",data["semantic"]["entities"])
            self.assertEqual(data["source"]["targeted_object_review"]["conflict_reviewed_count"],1)
            self.assertEqual(data["source"]["targeted_object_review"]["presented_count"],1)

class LocalSampling(unittest.TestCase):
    def setUp(self):
        self.camera={"position":[0.,1.,0.],"rotation_xyzw":[0.,0.,0.,1.]}
        self.depth=np.full((32,32),2.)
        self.rgb=np.zeros((32,32,3))

    def test_small_object_appearance_preserves_view(self):
        sampler=SemanticKeyframes()
        self.assertTrue(sampler.keep(self.camera,self.depth,self.rgb))
        rgb=self.rgb.copy();rgb[0:2,0:2,:]=1.
        self.assertLess(np.mean(np.max(abs(rgb-self.rgb),axis=-1)>.15),.01)
        self.assertTrue(sampler.keep(self.camera,self.depth,rgb))
        noisy=self.rgb.copy();noisy[0,0,:]=1.
        self.assertFalse(sampler.keep(self.camera,self.depth,noisy))

    def test_small_depth_change_preserves_view(self):
        sampler=SemanticKeyframes()
        self.assertTrue(sampler.keep(self.camera,self.depth,self.rgb))
        closer=self.depth.copy(); closer[0:8,0:8]=1.
        self.assertTrue(sampler.keep(self.camera,closer,self.rgb))

    def test_probe_budget_and_reason(self):
        sampler=SemanticKeyframes(probe_every=3,max_probes=2)
        self.assertTrue(sampler.keep(self.camera,self.depth,self.rgb))
        reasons=[]
        for _ in range(12):
            sampler.keep(self.camera,self.depth,self.rgb)
            reasons.append(sampler.last_reason)
        self.assertEqual([i for i,r in enumerate(reasons,1) if r=="coverage_probe"],[3,6])
        self.assertEqual(sampler.redundant_candidates,12)
        self.assertEqual(sampler.probe_views,2)
        self.assertEqual(sum(r=="redundant_view" for r in reasons),10)

if __name__=="__main__":
    unittest.main()

"""CPU regressions for text-priority hybrid SAM masks and independent labels."""
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

from PIL import Image
import numpy as np

from cognitive_vln.sam31_detector import (
    HybridSAM31Worker, UNLABELED, cached_sam_detection, hybrid_proposals,
    segmentation_mode, independent_labeling, detector_mode, prompt_policy,
)
from cognitive_vln.mapping.object_vocabulary import sam31_mapping_detections
from cognitive_vln.reasoning.instance_labeler import parse_response
from cognitive_vln.reasoning.targeted_object_review import panel


def mask(category, x0,y0,x1,y1,confidence=.8):
    return {"category":category, "confidence":confidence,
            "polygon":[[x0,y0],[x1,y0],[x1,y1],[x0,y1]]}


class HybridTests(unittest.TestCase):
    def test_keep_text_duplicate_suppress_auto_but_preserve_nested_and_overflow(self):
        whole=mask("sofa",.1,.1,.8,.8)
        same=mask(UNLABELED,.11,.1,.8,.8,.99)
        pillow=mask(UNLABELED,.2,.2,.38,.38)
        other=mask(UNLABELED,.81,.81,.98,.98)
        text={"detections":[whole], "max_detections_excluded":[mask("television",.02,.02,.08,.08)]}
        auto={"detections":[same,pillow], "max_detections_excluded":[other]}
        raw=hybrid_proposals(text,auto)
        self.assertEqual(raw["hybrid_counts"],{"hybrid_text_masks":2,"hybrid_auto_masks":3,
                         "hybrid_auto_duplicates":1,"hybrid_auto_added":2})
        active,excluded=sam31_mapping_detections(raw,["sofa","television"])
        self.assertEqual(excluded,[])
        self.assertEqual([x["category"] for x in active["detections"]],[UNLABELED]*4)
        self.assertEqual(active["detections"][0]["polygon"],whole["polygon"])
        self.assertEqual(active["detections"][0]["proposal_hint"],"sofa")
        self.assertEqual(active["detections"][0]["proposal_source"],"text")
        self.assertEqual(active["detections"][2]["polygon"],pillow["polygon"])
        self.assertTrue(active["detections"][3]["from_detection_cap"])
        self.assertEqual(whole["category"],"sofa") # no mutation of cached raw text
        self.assertEqual(raw["same_mask_suppressed"][0]["suppression_reason"],"hybrid_text_priority")

    def test_separate_cache_keys_and_correct_counters(self):
        class Fake:
            def __init__(self,automatic):
                self.meta={"prompt_free":automatic}
                self.calls=0
            def call(self,request):
                self.calls+=1
                self.request=request
                cat=UNLABELED if self.meta["prompt_free"] else "chair"
                return {"detections":[mask(cat,.1,.1,.8,.8)],"raw_proposal_count":1}
        hybrid=HybridSAM31Worker.__new__(HybridSAM31Worker)
        hybrid.text,hybrid.auto=Fake(False),Fake(True)
        with TemporaryDirectory() as tmp:
            root=Path(tmp); image=root/"image.jpg"; Image.new("RGB",(20,20)).save(image)
            req={"image":str(image),"classes":["chair"],"imgsz":1008}
            stats=Counter()
            # Historical text raw cache is compatible.
            cached_sam_detection(hybrid.text,req,root,stats)
            for _ in range(2):
                raw=cached_sam_detection(hybrid,req,root,stats)
                self.assertEqual(len(raw["detections"]),1)
            self.assertEqual(hybrid.text.calls,1)
            self.assertEqual(hybrid.auto.calls,1)
            self.assertEqual(hybrid.auto.request["classes"],[])
            self.assertEqual(stats["hybrid_auto_duplicates"],2)
            self.assertEqual(stats["cache_hits"],3)
            self.assertEqual(stats["model_calls"],2)

    def test_directed_detection_does_not_load_auto_or_segment_empty_inventory(self):
        class Fake:
            meta={"prompt_free":False}
            def __init__(self): self.calls=[]
            def call(self,request):
                self.calls.append(request)
                return {"detections":[mask("chair",.1,.1,.8,.8)],"raw_proposal_count":1}
        hybrid=HybridSAM31Worker.__new__(HybridSAM31Worker)
        hybrid.text,hybrid.auto=Fake(),None
        with TemporaryDirectory() as tmp:
            root=Path(tmp); image=root/"image.jpg"; Image.new("RGB",(20,20)).save(image)
            stats=Counter()
            req={"image":str(image),"classes":["chair"],"imgsz":1008,"hybrid_auto_policy":"never"}
            raw=cached_sam_detection(hybrid,req,root,stats)
            self.assertEqual([d["proposal_hint"] for d in raw["detections"]],["chair"])
            self.assertNotIn("hybrid_auto_policy",hybrid.text.calls[0])
            cached_sam_detection(hybrid,req,root,stats)
            empty=cached_sam_detection(hybrid,{**req,"classes":[]},root,stats)
            self.assertEqual(empty["detections"],[])
            self.assertEqual(len(hybrid.text.calls),1)
            self.assertEqual(stats["cache_hits"],1)
            self.assertEqual(stats["hybrid_auto_skipped_views"],3)
            self.assertEqual(stats["hybrid_text_skipped_views"],1)

    def test_modes(self):
        self.assertEqual(segmentation_mode({"sam31_mode":"hybrid"}),"hybrid")
        self.assertTrue(independent_labeling({"sam31_mode":"hybrid"}))
        self.assertTrue(independent_labeling({"sam31_mode":"automatic"}))
        self.assertFalse(independent_labeling({"sam31_mode":"text"}))
        self.assertEqual(detector_mode({"prompt_free":True}),"automatic")
        self.assertEqual(detector_mode({"prompt_free":False,"segmentation_mode":"hybrid"}),"hybrid")
        self.assertEqual(prompt_policy({"sam31_mode":"hybrid"}),"hybrid_instance_masks")

    def test_parse_real_qwen_style_and_structural_rejection(self):
        expected={"a":["f:front"],"b":["f:back"],"c":["f:left"]}
        payload={k:{"status":"confirmed","category":cat,"evidence_refs":expected[k]}
                 for k,cat in (("a","air vent"),("b","pillow"),("c","sofa armrest"))}
        ok,errors=parse_response("```json\n"+json.dumps(payload)+"\n```",expected)
        self.assertEqual(errors,{})
        self.assertEqual(ok["a"]["status"],"rejected")
        self.assertEqual(ok["a"]["raw_category"],"air vent")
        self.assertEqual(ok["b"]["category"],"pillow")
        self.assertEqual(ok["c"]["status"],"rejected")
        self.assertIsNone(ok["c"]["category"])

    def test_crop_dims_background_only(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"solid.png";Image.new("RGB",(100,100),(240,240,240)).save(path)
            poly=mask("chair",.35,.35,.65,.65)["polygon"]
            full,normal,_=panel(path,poly,100,100)
            context,dimmed,_=panel(path,poly,100,100,dim_crop_background=True)
            self.assertTrue(np.array_equal(np.asarray(full),np.asarray(context)))
            self.assertEqual(dimmed.getpixel((50,50)),normal.getpixel((50,50)))
            self.assertLess(dimmed.getpixel((15,15))[0],normal.getpixel((15,15))[0])

if __name__=="__main__":
    unittest.main()

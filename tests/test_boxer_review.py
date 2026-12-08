"""Box-only proposals, real pixel-depth evidence and independent review contract."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from cognitive_vln.io import read_json, write_json
from cognitive_vln.sam31_box_detector import native_box_rows
from cognitive_vln.v3.boxer_boxes import proposal_box2d, box2d, proposal
from cognitive_vln.v3 import boxer_review as br


class NativeBoxTests(unittest.TestCase):
    def test_no_masks_native_box_and_calibrated_conversion(self):
        rows = native_box_rows([[-.1,.2,.8,.9,.8,0],[.2,.2,.3,.3,.39,1],
                                [.1,.2,.1,.3,.8,0],[.2,.2,.6,.8,.6,1]],
                               ["chair","desk"], {0:"chair",1:"desk"})
        self.assertEqual([r["category"] for r in rows],["chair","desk"])
        self.assertNotIn("polygon",rows[0])
        p = proposal(rows[0])
        self.assertEqual(proposal_box2d(p,960,960),box2d([[0,.2],[.8,.2],[.8,.9]],960,960))
        self.assertEqual(p["label"],"chair")
        self.assertEqual(p["score2d"],.8)

    def test_bad_class_and_subpixel_edges(self):
        with self.assertRaises(ValueError):
            native_box_rows([[.1,.2,.4,.9,.8,1]],["chair"],{0:"chair"})
        self.assertEqual(native_box_rows([[0,.2,.0001,.4,.8,0]],["chair"],{0:"chair"},width=960,height=960), [])


class ReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ref = "f1:front"
        self.cam = dict(width=16,height=16,fx=8.,fy=8.,cx=7.5,cy=7.5,
                        position=[0,0,0],rotation_xyzw=[0,0,0,1])
        self.box = dict(id="box00000",category="desk",position=[0,0,-2],
                        corners_xyz=[[-.6,-.6,-1.7],[.6,-.6,-1.7],[.6,-.6,-2.3],[-.6,-.6,-2.3],
                                     [-.6,.6,-1.7],[.6,.6,-1.7],[.6,.6,-2.3],[-.6,.6,-2.3]],
                        support_count=1,evidence_refs=[self.ref],source_queries=[[self.ref,0,0]],
                        detector_label_votes={"desk":1})
        self.depth = np.full((16,16),2.,dtype=np.float32)
        np.save(self.root/"depth.npy",self.depth)
        Image.new("RGB",(16,16),"brown").save(self.root/"image.jpg")
        self.data = {"frames":{"f1":{"views":{"front":{"depth":"depth.npy","camera":self.cam}}}}}
        write_json(self.root/"fused_boxes.json",{"scene":"fixture","objects":[self.box]})
        self.rect = [.25,.25,.75,.75]
        write_json(self.root/"per_view_boxes.json",[{"view":self.ref,"job_index":0,"query_index":0,
                    "accepted":True,"confidence":.7,"box2d_xyxy_normalized":self.rect}])
        write_json(self.root/"inference.json",{"images":{self.ref:str(self.root/"image.jpg")}})
        self.cfg = {"mapping":{"boxer":{"review":{"enabled":True}}}}
        self.evidence = {"shown_refs":[self.ref],"views":{self.ref:{"best_inside_pixels":12}},
                         "independent_views":1,"detector_votes":{"desk":1}}

    def verdict(self, status="confirmed", category="desk", geometry="supported"):
        return {"status":status,"category":category,"geometry":geometry,"evidence_refs":[self.ref]}

    def test_depth_support_measured_not_fabricated(self):
        self.assertGreater(br.depth_support(self.depth,self.cam,self.rect,self.box)["inside_pixels"],3)
        self.assertEqual(br.depth_support(self.depth*0,self.cam,self.rect,self.box)["inside_pixels"],0)
        self.assertEqual(br.depth_support(self.depth*3,self.cam,self.rect,self.box)["inside_pixels"],0)

    def test_gpt_can_recover_qwen_rejection_and_correct_label(self):
        qwen = self.verdict("rejected",None,"not_applicable")
        self.assertTrue(br.needs_gpt(self.evidence,qwen,"core_and_uncertain"))
        gpt = self.verdict(category="tv stand")
        result = br.final_decision(self.evidence,qwen,gpt,True)
        self.assertEqual((result["status"],result["category"],result["review_stage"]),("confirmed","tv stand","gpt"))
        self.assertEqual(br.final_decision(self.evidence,gpt,qwen,True)["status"],"pending")
        self.evidence["views"][self.ref]["best_inside_pixels"] = 0
        self.assertEqual(br.final_decision(self.evidence,qwen,gpt,True)["reason"],"geometry_needs_recovery")

    def test_validate_response_rejects_fabricated_refs_and_nonobjects(self):
        response = {"objects":{"box00000":self.verdict(category="tv stand")}}
        evidence = {"box00000":self.evidence}
        self.assertEqual(br.validate_response(response,["box00000"],evidence)["box00000"]["category"],"tv stand")
        for invalid in ({"objects":{}},{"objects":{"box00000":self.verdict(category="reflection")}},
                        {"objects":{"box00000":{**self.verdict(),"evidence_refs":["made-up"]}}}):
            with self.assertRaises(ValueError):
                br.validate_response(invalid,["box00000"],evidence)

    def test_review_adapter_uses_real_evidence_blind_gpt_and_keeps_raw(self):
        owner = self
        class Worker:
            meta = {"model":"mock_qwen"}
            def __init__(self,*args,**kwargs): pass
            def __enter__(self): return self
            def __exit__(self,*args): pass
            def call(self,req):
                owner.assertTrue(Path(req["images"][0]).is_file())
                return {"text":json.dumps({"objects":{"box00000":owner.verdict()}})}
        class Teacher:
            model = "mock_gpt"
            calls = 1
            cache_hits = 0
            def __init__(self,*args): pass
            def json_request(self,prompt,context,images):
                owner.assertNotIn("qwen",context)
                owner.assertEqual(context["objects"]["box00000"]["detector_label"],"desk")
                owner.assertTrue(Path(images[0]).is_file())
                return {"objects":{"box00000":owner.verdict(category="tv stand")}}
            def reject_review(self,*args): pass
            def accept_review(self,*args): pass
        audit = br.run_box_review(self.data,self.root,self.cfg,self.root/"inference.json",
                                  self.root,self.root/"review",worker_factory=Worker,teacher_factory=Teacher)
        self.assertEqual(audit["status"],"completed")
        self.assertEqual(audit["counts"],{"confirmed":1,"pending":0,"rejected":0})
        self.assertEqual(audit["gpt_required"],["box00000"])
        self.assertEqual(read_json(self.root/"review/reviewed_boxes.json")["objects"][0]["category"],"tv stand")
        self.assertEqual(read_json(self.root/"fused_boxes.json")["objects"][0]["category"],"desk")


if __name__ == "__main__":
    unittest.main()

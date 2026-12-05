"""Boundary region GPT review uses actual spatial candidates and the same API budget."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from copy import deepcopy

from PIL import Image

from test_object_regions import fixture
from test_sam31_mapping_repairs import review_obj
from cognitive_vln.v3.object_regions import bind_object_regions, record_region_review
from cognitive_vln.v3 import targeted_object_review as review
from cognitive_vln.v3.review import run_review
from cognitive_vln.v3.annotation import GLOBAL_REGION_PROTOCOL
from cognitive_vln.pipeline.teacher import TeacherError


class BoundaryReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.image=self.root/"native.jpg"
        Image.new("RGB",(1008,1008),"#888888").save(self.image)
        self.f,self.regions=fixture()
        for rid,row in self.regions.items():
            row["category"]=rid
        near=review_obj("picture")
        near["position"]=[1.2,.7,.55]
        ordinary=review_obj("desk")
        ordinary["detector_evidence"]={"tier":"candidate"}
        ordinary["position"]=[.5,.7,.55]
        self.data={"source":{"scene":"test","object_label_source":"sam31_fixed",
                             "region_partition_protocol":GLOBAL_REGION_PROTOCOL},
                   "semantic":{"regions":self.regions,"entities":{"near":near,"ordinary":ordinary}},
                   "floor_maps":[self.f.dictionary()],
                   "frames":{"f":{"views":{"front":{"rgb":str(self.image)}}}}}
        self.cfg={"review":{"max_output_tokens":1000},
                  "targeted_object_review":{"max_calls":1,"batch_size":2}}
        bind_object_regions(self.data,[self.f])

    def run_targeted(self):
        return review.run_targeted_review(self.data,self.root,self.cfg,self.root/"review",
                        "sam31",image_paths={"f:front":self.image})

    def test_boundary_priority_even_for_low_risk_and_confirmed(self):
        rows=self.data["semantic"]["entities"]
        rows["near"]["status"]="confirmed"
        order,reasons=review.review_candidates(rows,"sam31",review.DEFAULTS)
        self.assertEqual(order,["near","ordinary"])
        self.assertIn("region_boundary_conflict",reasons["near"])

    def test_no_spatial_support_does_not_waste_review_budget(self):
        rows=self.data["semantic"]["entities"]
        rows["missing"]=review_obj("sofa")
        rows["missing"]["detector_evidence"]={"tier":"candidate"}
        rows["missing"]["position"]=None
        bind_object_regions(self.data,[self.f])
        order,_=review.review_candidates(rows,"sam31",review.DEFAULTS)
        self.assertNotIn("missing",order)

    def test_one_batch_reuses_budget_and_preserves_regions(self):
        before=deepcopy(self.regions)
        def respond(prompt,context,images):
            rows=context["entities"]
            self.assertEqual(set(rows["near"]["region_candidates"][i]["region"] for i in range(2)),
                             {"dining","bathroom"})
            self.assertNotIn("region_candidates",rows["ordinary"])
            self.assertEqual(rows["near"]["object_xyz"],[1.2,.7,.55])
            with Image.open(images[0]) as im:
                self.assertGreater(im.height,552)
            with Image.open(images[1]) as im:
                self.assertEqual(im.height,552)
            return {"entity_updates":{"near":{"status":"confirmed","evidence_refs":["f:front"],
                  "region_id":"bathroom"},"ordinary":{"status":"confirmed","evidence_refs":["f:front"]}}}
        with patch.object(review,"MappingTeacher") as teacher:
            teacher.return_value.json_request.side_effect=respond
            audit=self.run_targeted()
            self.assertEqual(teacher.return_value.json_request.call_count,1)
        self.assertEqual(audit["region_boundary_resolved"],1)
        bind_object_regions(self.data,[self.f],require_bound=True)
        self.assertEqual(self.data["semantic"]["entities"]["near"]["region"],"bathroom")
        self.assertEqual(self.data["semantic"]["entities"]["near"]["region_binding"]["method"],"gpt_boundary_review")
        self.assertEqual(self.regions,before)

    def test_full_mapping_propagates_region_selection(self):
        with patch.object(review,"MappingTeacher") as teacher:
            teacher.return_value.json_request.return_value={"entity_updates":{
                "near":{"status":"confirmed","region_id":"dining","evidence_refs":["f:front"]},
                "ordinary":{"status":"confirmed","evidence_refs":["f:front"]}}}
            result=run_review(self.data,self.root,[],self.root/"review",self.cfg,
                              image_paths={"f:front":self.image})
        row=self.data["semantic"]["entities"]["near"]
        record_region_review(row,result["entity_updates"]["near"])
        bind_object_regions(self.data,[self.f],require_bound=True)
        self.assertEqual(row["region"],"dining")
        self.assertEqual(result["region_updates"],{})

    def test_null_or_failed_review_not_published(self):
        with patch.object(review,"MappingTeacher") as teacher:
            teacher.return_value.json_request.return_value={"entity_updates":{
                "near":{"status":"confirmed","region_id":None,"evidence_refs":["f:front"]},
                "ordinary":{"status":"confirmed","evidence_refs":["f:front"]}}}
            self.assertEqual(self.run_targeted()["region_boundary_resolved"],0)
        bind_object_regions(self.data,[self.f],require_bound=True)
        self.assertNotIn("near",self.data["semantic"]["entities"])
        self.assertEqual(self.data["semantic_observation_audit"]["object_region_binding"]["unbound_retained"],0)

    def test_review_unavailable(self):
        with patch.object(review,"MappingTeacher",side_effect=TeacherError("no credentials")):
            self.assertEqual(self.run_targeted()["status"],"unavailable")
        bind_object_regions(self.data,[self.f],require_bound=True)
        self.assertNotIn("near",self.data["semantic"]["entities"])

    def test_strict_map_runtime_observation_never_creates_unknown_region(self):
        import numpy as np
        from types import SimpleNamespace
        from test_live_semantics import fixture as live_fixture
        from cognitive_vln.pipeline.world import Grid
        from cognitive_vln.v3.navigation import Planner
        from cognitive_vln.v3.live_semantics import LiveSemantic
        from cognitive_vln.v3.task_query import query
        from cognitive_vln.v3.object_regions import PROTOCOL
        cfg,floor,data=live_fixture()
        data["source"]={"object_region_binding_protocol":PROTOCOL}
        data["semantic_observation_audit"]={"object_region_binding":{"require_bound":True}}
        data["semantic"]["regions"]["r"]["cells"]=[[x,z] for x in range(30) for z in range(10)]
        data["semantic"]["regions"]["s"]={"category":"hallway","label":"hallway","floor":0,
                    "anchors":["b"],"cells":[[x,z] for x in range(30) for z in range(10,30)]}
        data["semantic"]["regions"]["r"]["floor"]=0
        planner=Planner(data,[floor],cfg)
        class Detector:
            def call(self,request):
                return {"detections":[{"category":"tissue box","confidence":.77,
                    "polygon":[[.43,.43],[.57,.43],[.57,.57],[.43,.57]]}]}
        live=SimpleNamespace(position=[1.55,0,2.05],local=Grid(.1,.7,.1),
            last_views={"front":{"rgb":np.zeros((24,24,3),dtype=np.uint8),"depth":np.ones((24,24)),
             "camera":{"position":[1.55,1.25,2.05],"rotation_xyzw":[0,0,0,1],
                       "cx":11.5,"cy":11.5,"fx":12,"fy":12}}})
        search=LiveSemantic(planner,cfg,Detector(),self.root/"live")
        search.set_queries([query({"kind":"object","category":"tissue box"})])
        self.assertFalse(search.inspect(live))
        self.assertFalse(planner.entities)
        self.assertEqual(search.log[0]["unanchored"][0]["reason"],"offline_region_review_required")

    def test_invalid_boundary_region_does_not_discard_valid_same_batch_review(self):
        context={"near":{"views":["f:front"],"region_candidates":[{"region":"r"}]},
                 "ordinary":{"views":["f:front"]}}
        result={"entity_updates":{"near":{"status":"confirmed","region_id":"nonexistent","evidence_refs":["f:front"]},
                                  "ordinary":{"status":"confirmed","evidence_refs":["f:front"]}}}
        valid,errors=review.validate_response_partial(result,context)
        self.assertEqual(set(valid),{"ordinary"})
        self.assertEqual(errors,{"near":"invalid candidate region"})

    def test_invalid_gpt_region_rejected(self):
        context={"near":{"views":["f:front"],"region_candidates":[{"region":"r"}]}}
        for value in ["invented",[],1]:
            with self.assertRaises(ValueError):
                review.validate_response({"entity_updates":{"near":{"status":"confirmed","region_id":value,
                                           "evidence_refs":["f:front"]}}},context)
        with self.assertRaises(ValueError):
            review.validate_response({"entity_updates":{"near":{"status":"confirmed",
                                       "evidence_refs":["f:front"]}}},context)


if __name__ == "__main__":
    unittest.main()

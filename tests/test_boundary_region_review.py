"""Region-level GPT verdicts establish shared, persistent physical ownership."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from copy import deepcopy
from PIL import Image

from test_object_regions import fixture
from test_sam31_mapping_repairs import review_obj
from cognitive_vln.v3.object_regions import bind_object_regions, ObjectRegionIndex
from cognitive_vln.v3 import targeted_object_review as review
from cognitive_vln.v3 import region_boundary_review as boundary
from cognitive_vln.v3.review import run_review
from cognitive_vln.v3.annotation import GLOBAL_REGION_PROTOCOL
from cognitive_vln.pipeline.teacher import TeacherError


class BoundaryReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.image=self.root/"native.jpg"
        Image.new("RGB",(640,480),"#888888").save(self.image)
        self.f,self.regions=fixture()
        for rid,row in self.regions.items():
            row.update(category=rid,evidence_refs=["f:front"])
        one=review_obj("picture");one["position"]=[1.2,.7,.55]
        one.update(status="confirmed")
        two=review_obj("lamp");two["position"]=[1.21,.7,.56]
        two.update(status="confirmed")
        ordinary=review_obj("desk")
        ordinary["detector_evidence"]={"tier":"candidate"}
        ordinary["position"]=[.5,.7,.55]
        self.data={"source":{"scene":"test","object_label_source":"sam31_fixed",
                             "region_partition_protocol":GLOBAL_REGION_PROTOCOL},
                   "semantic":{"regions":self.regions,"entities":{"one":one,"two":two,"ordinary":ordinary}},
                   "floor_maps":[self.f.dictionary()],
                   "frames":{"f":{"views":{"front":{"rgb":str(self.image),
                       "camera":{"position":[.5,1.2,.5],"rotation_xyzw":[0,0,0,1]}}}}}}
        self.cfg={"review":{"max_output_tokens":1000},
                  "targeted_object_review":{"max_calls":2,"batch_size":2},
                  "region_boundary_review":{"max_calls":1,"batch_size":4}}
        bind_object_regions(self.data,[self.f])

    def respond(self,prompt,context,images):
        self.assertNotIn("entities",context)
        updates={}
        for ident,row in context["boundaries"].items():
            self.assertIn("views",row)
            self.assertTrue(row["cells"])
            self.assertEqual(set(row["candidates"]),{"bathroom","dining"})
            updates[ident]={"assignments":{"bathroom":[[x,z,z] for x,z in row["cells"]]},
                            "evidence_refs":["f:front"]}
        return {"boundary_updates":updates}

    def test_one_boundary_resolves_multiple_and_future_objects(self):
        nav_before={k:deepcopy(r["cells"]) for k,r in self.regions.items()}
        floor_before=self.f.dictionary()
        with patch.object(boundary,"MappingTeacher") as teacher:
            teacher.return_value.json_request.side_effect=self.respond
            audit=boundary.run_region_boundary_review(self.data,self.root,self.cfg,self.root/"boundary")
            self.assertEqual(teacher.return_value.json_request.call_count,1)
        self.assertEqual(audit["affected_entities_before"],2)
        self.assertEqual(audit["affected_entities_after"],0)
        self.assertGreater(audit["resolved_cells"],1)
        entities=self.data["semantic"]["entities"]
        self.assertEqual(entities["one"]["region"],"bathroom")
        self.assertEqual(entities["two"]["region"],"bathroom")
        self.assertEqual(ObjectRegionIndex(self.regions,[self.f]).locate([1.22,.8,.55])[0],"bathroom")
        bind_object_regions(self.data,[self.f],require_bound=True)
        self.assertEqual(entities["two"]["region"],"bathroom")
        self.assertEqual({k:r["cells"] for k,r in self.regions.items()},nav_before)
        self.assertEqual(self.f.dictionary(),floor_before)
        with patch.object(boundary,"MappingTeacher") as teacher:
            audit=boundary.run_region_boundary_review(self.data,self.root,self.cfg,self.root/"again")
            teacher.assert_not_called()
        self.assertEqual(audit["requests"],0)

    def test_shared_budget_and_object_review_has_no_region_fields(self):
        with patch.object(boundary,"MappingTeacher") as region_teacher, patch.object(review,"MappingTeacher") as object_teacher:
            region_teacher.return_value.json_request.side_effect=self.respond
            def object_response(prompt,context,images):
                self.assertEqual(set(context["entities"]),{"ordinary"})
                self.assertNotIn("region_candidates",context["entities"]["ordinary"])
                return {"entity_updates":{"ordinary":{"status":"confirmed","evidence_refs":["f:front"]}}}
            object_teacher.return_value.json_request.side_effect=object_response
            result=run_review(self.data,self.root,[],self.root/"review",self.cfg,
                              image_paths={"f:front":self.image})
            self.assertEqual(region_teacher.return_value.json_request.call_count,1)
            self.assertEqual(object_teacher.return_value.json_request.call_count,1)
        self.assertEqual(set(result["entity_updates"]),{"ordinary"})
        self.assertEqual(result["region_updates"],{})
        self.assertEqual(self.data["source"]["targeted_object_review"]["object_max_calls"],1)

    def test_no_boundary_based_object_priority_and_no_unbound_review(self):
        order,reasons=review.review_candidates(self.data["semantic"]["entities"],"sam31",review.DEFAULTS)
        self.assertEqual(order,["ordinary"])
        self.assertNotIn("region_boundary_conflict",reasons["ordinary"])

    def test_unavailable_review_keeps_pending_out_of_final_map(self):
        with patch.object(boundary,"MappingTeacher",side_effect=TeacherError("no credentials")):
            audit=boundary.run_region_boundary_review(self.data,self.root,self.cfg,self.root/"review")
        self.assertEqual(audit["status"],"unavailable")
        bind_object_regions(self.data,[self.f],require_bound=True)
        self.assertEqual(set(self.data["semantic"]["entities"]),{"ordinary"})
        self.assertEqual(self.data["semantic_observation_audit"]["object_region_binding"]["unbound_retained"],0)

    def test_partial_boundary_and_invalid_geometry_are_not_guessed(self):
        def respond(prompt,context,images):
            return {"boundary_updates":{ident:{"assignments":{"bathroom":[[900,900,900]]},
                    "evidence_refs":["f:front"]} for ident in context["boundaries"]}}
        with patch.object(boundary,"MappingTeacher") as teacher:
            teacher.return_value.json_request.side_effect=respond
            audit=boundary.run_region_boundary_review(self.data,self.root,self.cfg,self.root/"review")
        self.assertTrue(audit["errors"])
        self.assertEqual(audit["resolved_cells"],0)
        self.assertEqual(audit["affected_entities_after"],2)

    def test_partition_change_invalidates_review(self):
        with patch.object(boundary,"MappingTeacher") as teacher:
            teacher.return_value.json_request.side_effect=self.respond
            boundary.run_region_boundary_review(self.data,self.root,self.cfg,self.root/"review")
        self.assertTrue(self.data["semantic"]["region_boundary_reviews"])
        self.regions["dining"]["cells"].remove([0,0])
        bind_object_regions(self.data,[self.f])
        self.assertFalse(self.data["semantic"]["region_boundary_reviews"])
        self.assertIsNone(self.data["semantic"]["entities"]["one"]["region"])

    def test_object_review_rejects_region_id(self):
        context={"ordinary":{"views":["f:front"]}}
        with self.assertRaises(ValueError):
            review.validate_response({"entity_updates":{"ordinary":{"status":"confirmed",
                "evidence_refs":["f:front"],"region_id":"dining"}}},context)

    def test_invalid_duplicate_or_non_candidate_cell(self):
        shown={"cells":[[2,3]],"candidates":["left","right"],"views":[{"ref":"f:front"}]}
        for assignments in ({"left":[[2,3,3]],"right":[[2,3,3]]},{"unknown":[[2,3,3]]}):
            with self.assertRaises(ValueError):
                boundary._validate({"assignments":assignments,"evidence_refs":["f:front"]},shown)
        with self.assertRaises(ValueError):
            boundary._validate({"assignments":{"left":[[2,3,3]]},"evidence_refs":["f:fake"]},shown)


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
                    "anchors":["b"],"cells":[[x,z] for x in range(30) for z in range(12,30)]}
        floor.nav[:,10:12]=False
        floor.free[:,10:12]=False
        floor.occupied[:,10:12]=True
        data["semantic"]["regions"]["r"]["floor"]=0
        bind_object_regions(data,[floor],require_bound=True)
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

if __name__ == "__main__":
    unittest.main()

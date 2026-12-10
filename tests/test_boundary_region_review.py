"""Region-level GPT verdicts establish shared, persistent physical ownership."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from copy import deepcopy
from PIL import Image

from test_object_regions import fixture
from test_sam31_mapping_repairs import review_obj
from cognitive_vln.reasoning.object_regions import bind_object_regions, ObjectRegionIndex
from cognitive_vln.reasoning import targeted_object_review as review
from cognitive_vln.reasoning import region_boundary_review as boundary
from cognitive_vln.reasoning.review import run_review
from cognitive_vln.reasoning.annotation import GLOBAL_REGION_PROTOCOL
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
        two.update(status="confirmed",review_evidence=two["evidence_refs"])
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

    def leave_boundary_pending(self,prompt,context,images):
        return {"boundary_updates":{ident:{"assignments":{},"evidence_refs":["f:front"]}
                for ident in context["boundaries"]}}

    def test_residual_only_can_resolve_opposite_sides_in_same_cell(self):
        self.cfg["targeted_object_review"]["max_calls"]=3
        entities=self.data["semantic"]["entities"]
        # Same ambiguous cell; independent visually supported objects may be
        # on opposite wall faces. Do not overwrite the global grid partition.
        entities["two"]["position"]=list(entities["one"]["position"])
        bind_object_regions(self.data,[self.f])
        original={k:deepcopy(v) for k,v in entities.items()}
        original_regions=deepcopy(self.regions)
        def respond(prompt,context,images):
            if context.get("phase")=="object_region_fallback":
                self.assertEqual(set(context["entities"]),{"one","two"})
                for row in context["entities"].values():
                    self.assertEqual({c["region"] for c in row["region_candidates"]},
                                     {"bathroom","dining"})
                    self.assertEqual(row["object_xyz"],original["one"]["position"])
                    self.assertIn("camera_pose",row["observations"][0])
                self.assertEqual(len(images),2)
                return {"region_updates":{"one":{"region_id":"bathroom","evidence_refs":["f:front"]},
                        "two":{"region_id":"dining","evidence_refs":["f:front"]}}}
            self.assertEqual(set(context["entities"]),{"ordinary"})
            self.assertNotIn("region_candidates",context["entities"]["ordinary"])
            return {"entity_updates":{"ordinary":{"status":"confirmed","evidence_refs":["f:front"]}}}
        with patch.object(boundary,"MappingTeacher") as region_teacher, patch.object(review,"MappingTeacher") as teacher:
            region_teacher.return_value.json_request.side_effect=self.leave_boundary_pending
            teacher.return_value.json_request.side_effect=respond
            result=run_review(self.data,self.root,[],self.root/"fallback",self.cfg,
                              image_paths={"f:front":self.image})
            self.assertEqual(region_teacher.return_value.json_request.call_count,1)
            self.assertEqual(teacher.return_value.json_request.call_count,2)
        self.assertEqual(set(result["entity_updates"]),{"ordinary"})
        self.assertEqual(entities["one"]["region"],"bathroom")
        self.assertEqual(entities["two"]["region"],"dining")
        self.assertEqual(self.regions,original_regions)
        bind_object_regions(self.data,[self.f],require_bound=True)
        for eid,rid in (("one","bathroom"),("two","dining")):
            self.assertEqual(entities[eid]["region"],rid)
            self.assertEqual(entities[eid]["region_binding"]["method"],"gpt_object_region_fallback")
            self.assertEqual(entities[eid]["status"],original[eid]["status"])
            self.assertEqual(entities[eid]["detector_evidence"],original[eid]["detector_evidence"])
            self.assertEqual(entities[eid]["position"],original[eid]["position"])
        self.assertIsNone(ObjectRegionIndex(self.regions,[self.f]).locate(original["one"]["position"])[0])
        summary=self.data["source"]["targeted_object_review"]
        self.assertEqual(summary["object_region_fallback"]["resolved_count"],2)
        self.assertEqual(summary["total_requests"],3)
        self.assertEqual(summary["object_max_calls"],1)
        # A later replay must not request a fallback for these same objects.
        self.assertFalse(review.region_fallback_choices(entities["one"]))

    def test_fallback_only_pending_and_invalid_regions_stay_unbound(self):
        def respond(prompt,context,images):
            self.assertEqual(context["phase"],"object_region_fallback")
            return {"region_updates":{"one":{"region_id":"invented","evidence_refs":["f:front"]},
                    "two":{"region_id":None,"evidence_refs":["f:front"]}}}
        with patch.object(boundary,"MappingTeacher") as region_teacher, patch.object(review,"MappingTeacher") as teacher:
            region_teacher.return_value.json_request.side_effect=self.leave_boundary_pending
            teacher.return_value.json_request.side_effect=respond
            audit=self.run_fallback()
        self.assertEqual(audit["object_region_fallback"]["resolved_count"],0)
        self.assertEqual(audit["object_region_fallback"]["unbound_after"],2)
        self.assertEqual(audit["total_requests"],3) # invalid and null verdicts retried together
        self.assertEqual(audit["object_region_fallback"]["mandatory_retry_ids"],["one","two"])
        self.assertEqual(audit["mandatory_spatial_review"]["pending_region_ids"],["one","two"])
        bind_object_regions(self.data,[self.f],require_bound=True)
        self.assertEqual(set(self.data["semantic"]["entities"]),{"one","two","ordinary"})
        binding=self.data["semantic_observation_audit"]["object_region_binding"]
        self.assertEqual(binding["excluded_count"],0)
        self.assertEqual(binding["pending_core_ids"],["one","two"])
        self.assertFalse(binding["core_region_binding_complete"])
        self.assertEqual(self.data["semantic"]["entities"]["one"]["status"],"confirmed")

    def run_fallback(self):
        return review.run_targeted_review(self.data,self.root,self.cfg,self.root/"fallback","sam31",
                              image_paths={"f:front":self.image})

    def test_mandatory_region_boundaries_exceed_fixed_call_cap(self):
        self.cfg["region_boundary_review"]["batch_size"]=1
        es={};groups={}
        for i in range(5):
            r=deepcopy(self.data["semantic"]["entities"]["one"])
            if i==4:
                r.update(category="pillow",status="unconfirmed_detection",
                         detector_evidence={"tier":"candidate"})
            r.update(region=None,region_binding={"method":"ambiguous",
                "review_candidates":[{"floor":self.f.id,"cell":[i,1]}]})
            es[str(i)]=r
            groups[f"g{i}"]={"floor":self.f.id,"cells":[[i,1]],
                             "candidates":["bathroom","dining"]}
        self.data["semantic"]["entities"]=es
        self.data["semantic_observation_audit"]={"region_physical_footprints":{"boundary_groups":groups}}
        shown_ids=[]
        def render(data,ident,group,floor,picked,path):
            return {"cells":group["cells"],"candidates":group["candidates"],"views":[{"ref":"f:front"}]}
        def respond(prompt,context,images):
            shown_ids.extend(context["boundaries"])
            return {"boundary_updates":{gid:{"assignments":{},"evidence_refs":["f:front"]}
                                        for gid in context["boundaries"]}}
        with patch.object(boundary,"bind_object_regions"), patch.object(boundary,"_view_info",return_value=[True]), \
                patch.object(boundary,"_render",side_effect=render), patch.object(boundary,"MappingTeacher") as teacher:
            teacher.return_value.json_request.side_effect=respond
            audit=boundary.run_region_boundary_review(self.data,self.root,self.cfg,self.root/"many",
                                                        max_calls=1,ensure_core=True)
        self.assertEqual(audit["mandatory_count"],4)
        self.assertEqual(audit["mandatory_unreviewed_ids"],[])
        self.assertEqual(audit["requests"],4)
        self.assertEqual(audit["additional_calls_used"],3)
        self.assertEqual(set(shown_ids),{"g0","g1","g2","g3"})

    def test_mandatory_residual_ownership_exceeds_cap_and_keeps_evidence(self):
        es=self.data["semantic"]["entities"]
        sample=deepcopy(es["one"])
        es.clear()
        for i in range(5):
            es[f"core{i}"]=deepcopy(sample)
        es["weak"]=deepcopy(sample)
        es["weak"].update(category="pillow",status="unconfirmed_detection",
                          detector_evidence={"tier":"candidate"})
        bind_object_regions(self.data,[self.f])
        self.assertEqual(sum(e["region"] is None for e in es.values()),6)
        before={eid:deepcopy(e) for eid,e in es.items()}
        calls=[]
        class Teacher:
            def __init__(self,mode,cfg,dest):
                self.calls=0;self.cache_hits=0;self.limit=cfg["max_calls_total"]
            def json_request(self,prompt,context,images):
                self.calls+=1
                assert self.calls<=self.limit
                ids=list(context["entities"]);calls.append(ids)
                if self.calls==1:
                    ids=ids[1:] # first core ID must be retried
                return {"region_updates":{eid:{"region_id":"bathroom","evidence_refs":["f:front"]}
                                           for eid in ids}}
            def accept_review(self,*args):pass
            def reject_review(self,*args):pass
        with patch.object(review,"MappingTeacher",Teacher):
            a=review.run_residual_region_fallback(self.data,self.root,self.cfg,self.root/"many_objects",
                    review.settings(self.cfg),lambda r:(self.image,"archived_rgb"),1,ensure_core=True)
        self.assertEqual(a["mandatory_count"],5)
        self.assertEqual(a["mandatory_unreviewed_ids"],[])
        self.assertEqual(a["mandatory_pending_ids"],[])
        self.assertEqual(a["requests"],3)
        self.assertEqual(a["additional_calls_used"],2)
        self.assertNotIn("weak",{k for batch in calls for k in batch})
        self.assertEqual(len(a["mandatory_retry_ids"]),1)
        for eid,e in es.items():
            self.assertEqual(e["position"],before[eid]["position"])
            self.assertEqual(e["category"],before[eid]["category"])
            self.assertEqual(e["region"],None if eid=="weak" else "bathroom")

    def test_fallback_invalidates_on_movement_and_grid_owner_wins(self):
        from cognitive_vln.reasoning.object_regions import record_region_fallback
        row=self.data["semantic"]["entities"]["one"]
        record_region_fallback(row,{"region_id":"dining","evidence_refs":["f:front"]})
        bind_object_regions(self.data,[self.f])
        self.assertEqual(row["region"],"dining")
        row["position"][0]+=.01
        bind_object_regions(self.data,[self.f])
        self.assertIsNone(row["region"])
        self.assertNotIn("object_region_fallback",row)
        record_region_fallback(row,{"region_id":"dining","evidence_refs":["f:front"]})
        with patch.object(boundary,"MappingTeacher") as region_teacher:
            region_teacher.return_value.json_request.side_effect=self.respond
            boundary.run_region_boundary_review(self.data,self.root,self.cfg,self.root/"boundary")
        self.assertEqual(row["region"],"bathroom")
        self.assertNotIn("object_region_fallback",row)

    def test_invalid_position_and_unobserved_region_never_fabricated(self):
        entities=self.data["semantic"]["entities"]
        missing=review_obj("sofa");missing["position"]=None
        entities["missing"]=missing
        far=review_obj("bed");far["position"]=[100.,.7,100.]
        entities["far"]=far
        bind_object_regions(self.data,[self.f])
        with patch.object(boundary,"MappingTeacher") as region_teacher, patch.object(review,"MappingTeacher") as teacher:
            region_teacher.return_value.json_request.side_effect=self.leave_boundary_pending
            def respond(prompt,context,images):
                self.assertNotIn("missing",context["entities"])
                if "far" in context["entities"]:
                    self.assertTrue(all(c["review_only"] for c in context["entities"]["far"]["region_candidates"]))
                return {"region_updates":{eid:{"region_id":None if eid=="far" else "dining","evidence_refs":["f:front"]}
                            for eid in context["entities"]}}
            teacher.return_value.json_request.side_effect=respond
            audit=self.run_fallback()
        self.assertEqual(audit["object_region_fallback"]["unbound_before"],4)
        self.assertEqual(audit["object_region_fallback"]["eligible"],3)
        self.assertEqual(audit["object_region_fallback"]["unbound_after"],2)
        self.assertIsNone(missing["region"])
        self.assertIsNone(far["region"])


    def test_final_priority_binding_without_ordinary_budget(self):
        entities=self.data["semantic"]["entities"]
        entities.clear()
        for eid,category,position in (
                ("important","bed",[2.55,.7,.55]),
                ("ordinary_failed","pillow",[2.55,.7,.55]),
                ("ordinary_bound","pillow",[.5,.7,.55])):
            row=review_obj(category)
            row.update(status="confirmed",position=position,detector_evidence={"tier":"reliable"})
            entities[eid]=row
        bind_object_regions(self.data,[self.f],require_bound=True)
        self.assertEqual(entities["important"]["region_binding"]["method"],"no_region_support")
        self.assertIsNone(entities["ordinary_failed"]["region"])
        self.assertEqual(entities["ordinary_bound"]["region"],"dining")
        before=deepcopy(entities)
        self.cfg["targeted_object_review"]["mandatory_spatial_review"]=False
        with patch.object(review,"MappingTeacher") as teacher:
            def respond(prompt,context,images):
                self.assertEqual(set(context["entities"]),{"important"})
                self.assertTrue(all(c["review_only"] for c in context["entities"]["important"]["region_candidates"]))
                return {"region_updates":{"important":{"region_id":"bathroom","evidence_refs":["f:front"]}}}
            teacher.return_value.json_request.side_effect=respond
            audit=review.ensure_final_core_regions(self.data,self.root,self.cfg,self.root/"final")
            self.assertEqual(teacher.return_value.json_request.call_count,1)
        self.assertEqual(audit["mandatory_ids"],["important"])
        self.assertEqual(audit["skipped_secondary_ids"],["ordinary_failed"])
        self.assertEqual(entities["important"]["region"],"bathroom")
        self.assertIsNone(entities["ordinary_failed"]["region"])
        binding=self.data["semantic_observation_audit"]["object_region_binding"]
        self.assertTrue(binding["core_region_binding_complete"])
        self.assertEqual(binding["unbound_secondary_ids"],["ordinary_failed"])
        self.assertEqual(binding["excluded_count"],0)
        for eid in before:
            for key in ("category","position","status","evidence_refs","detections","detector_evidence"):
                self.assertEqual(before[eid][key],entities[eid][key])
        with patch.object(review,"MappingTeacher") as teacher:
            review.ensure_final_core_regions(self.data,self.root,self.cfg,self.root/"reuse")
            teacher.assert_not_called()

    def test_secondary_only_does_not_trigger_boundary_or_fallback(self):
        entities=self.data["semantic"]["entities"]
        for row in entities.values():
            row["category"]="pillow"
            row["detector_evidence"]={"tier":"reliable"}
        bind_object_regions(self.data,[self.f],require_bound=True)
        with patch.object(boundary,"MappingTeacher") as bt, patch.object(review,"MappingTeacher") as rt:
            boundary.run_region_boundary_review(self.data,self.root,self.cfg,self.root/"boundary")
            audit=review.ensure_final_core_regions(self.data,self.root,self.cfg,self.root/"final")
            bt.assert_not_called()
            rt.assert_not_called()
        self.assertEqual(audit["skipped_secondary_ids"],["one","two"])
        binding=self.data["semantic_observation_audit"]["object_region_binding"]
        self.assertTrue(binding["core_region_binding_complete"])
        self.assertEqual(binding["unbound_retained"],2)
        self.assertEqual(binding["excluded_count"],0)

    def test_final_does_not_repeat_valid_null_but_keeps_core_pending(self):
        with patch.object(review,"MappingTeacher") as teacher:
            teacher.return_value.json_request.side_effect=lambda prompt,context,images:{
                "region_updates":{eid:{"region_id":None,"evidence_refs":["f:front"]}
                                    for eid in context["entities"]}}
            first=review.ensure_final_core_regions(self.data,self.root,self.cfg,self.root/"first")
            self.assertEqual(teacher.return_value.json_request.call_count,2)
        self.assertEqual(first["mandatory_retry_ids"],["one","two"])
        with patch.object(review,"MappingTeacher") as teacher:
            second=review.ensure_final_core_regions(self.data,self.root,self.cfg,self.root/"second",earlier=first)
            teacher.assert_not_called()
        self.assertEqual(second["already_attempted_ids"],["one","two"])
        self.assertEqual(second["mandatory_pending_ids"],["one","two"])
        binding=self.data["semantic_observation_audit"]["object_region_binding"]
        self.assertFalse(binding["core_region_binding_complete"])
        self.assertEqual(binding["excluded_count"],0)

    def test_fallback_requires_actual_evidence_and_disallows_extra_fields(self):
        presented={"one":{"region_candidates":[{"region":"dining"}],"views":["f:front"]}}
        for verdict in ({"region_id":"dining","evidence_refs":["f:fake"]},
                        {"region_id":"dining","evidence_refs":["f:front"],"status":"rejected"},
                        {"region_id":"bathroom","evidence_refs":["f:front"]}):
            updates,errors=review.validate_region_fallback({"region_updates":{"one":verdict}},presented)
            self.assertFalse(updates)
            self.assertIn("one",errors)

    def test_no_boundary_based_object_priority_and_no_unbound_review(self):
        order,reasons=review.review_candidates(self.data["semantic"]["entities"],"sam31",review.DEFAULTS)
        self.assertEqual(order,["ordinary"])
        self.assertNotIn("region_boundary_conflict",reasons["ordinary"])

    def test_unavailable_review_retains_pending_in_final_map(self):
        with patch.object(boundary,"MappingTeacher",side_effect=TeacherError("no credentials")):
            audit=boundary.run_region_boundary_review(self.data,self.root,self.cfg,self.root/"review")
        self.assertEqual(audit["status"],"unavailable")
        bind_object_regions(self.data,[self.f],require_bound=True)
        self.assertEqual(set(self.data["semantic"]["entities"]),{"one","two","ordinary"})
        binding=self.data["semantic_observation_audit"]["object_region_binding"]
        self.assertEqual(binding["unbound_retained"],2)
        self.assertFalse(binding["core_region_binding_complete"])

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
        from cognitive_vln.reasoning.navigation import Planner
        from cognitive_vln.reasoning.live_semantics import LiveSemantic
        from cognitive_vln.reasoning.task_query import query
        from cognitive_vln.reasoning.object_regions import PROTOCOL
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

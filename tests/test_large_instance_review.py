"""Validate group-level identity decisions without an external GPT service."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from copy import deepcopy
import numpy as np
from PIL import Image

from cognitive_vln.pipeline.surface_voxels import encode_surface, decode_surface, observed_voxels, FIELD
from cognitive_vln.reasoning import large_instance_review as ir
from cognitive_vln.reasoning.evidence_trust import object_trust
from cognitive_vln.reasoning.targeted_object_review import review_candidates, settings


def row(label, x, prefix, *, status="multi_view_detection"):
    refs=[f"{prefix}0:front",f"{prefix}1:front"]
    pos=[x+.5,.5,.4]
    return {"category":label,"name":label,"source":"sam31_depth","position":pos,
            "confidence":.85,"status":status,"region":"room","evidence_refs":refs,
            "views":[{"frame":ref,"node":"n"} for ref in refs],"targets":[],
            "detections":[{"frame":ref,"values":{"center_xyz":pos,
                "bounds_xyz":[[x,.1,0],[x+1,.8,.8]],
                "category":label,"confidence":.85,"depth_supported_pixels":100,
                "mask_pixels":120,"polygon":[[.1,.1],[.7,.1],[.7,.7],[.1,.7]],
                "camera_xyz":[x,1.5,2]}} for ref in refs],
            "detector_evidence":{"tier":"reliable"}}


def data():
    return {"source":{"scene":"synthetic"},"semantic":{"entities":{
        "a":row("sofa",0,"a",status="confirmed"),"b":row("sofa",1.1,"b"),
        "c":row("sofa",2.2,"c"),"d":row("sofa",3.3,"d"),
        "other":row("sofa",4.4,"o")},"regions":{"room":{"floor":"f"}}}}


class LargeInstanceTests(unittest.TestCase):
    def test_voxel_encoding_unique_fixed_world_grid_and_reflection(self):
        points=np.array([[-.025,.025,.025],[-.021,.021,.021],[.09,.025,.025]])
        encoded=encode_surface(points)
        self.assertEqual(len(decode_surface(encoded)),2)
        self.assertEqual(decode_surface(encoded),decode_surface(encode_surface(points[::-1])))
        self.assertFalse(observed_voxels({FIELD:encoded,"possible_reflection":True}))
        self.assertFalse(decode_surface("malformed"))

    def test_spatial_candidates_and_unreviewed_gate(self):
        m=data();groups=ir.mark_pending(m)
        self.assertEqual(len(groups),1)
        es=m["semantic"]["entities"]
        self.assertEqual(object_trust(es["a"]),"possible")
        self.assertEqual(set(review_candidates(es,"sam31",settings({}))[0]),set(es))

    def test_cross_floor_transitive_merge_rejected(self):
        ctx={"g":{"members":{"a":{"category":"sofa","views":["a:front"],"floor":"f0"},
                              "b":{"category":"sofa","views":["b:front"],"floor":None},
                              "c":{"category":"sofa","views":["c:front"],"floor":"f1"}},
                  "edges":[{"a":"a","b":"b"},{"a":"b","b":"c"}]}}
        with self.assertRaises(ValueError):
            ir.validate_partition({"groups":{"g":[{"action":"merge","members":["a","b","c"],
                "category":"sofa","evidence_refs":{k:[k+":front"] for k in "abc"}}]}},ctx)

    def test_review_with_mock_gpt_and_real_renderer(self):
        m=data()
        # The real object is longer than the old hard 4.8m cap (last fragment),
        # but a neighboring separate object must not be merged by chaining.
        es=m["semantic"]["entities"]
        es["d"]["detections"][0]["values"]["bounds_xyz"][1][0]=5.0
        es["d"]["detections"][1]["values"]["bounds_xyz"][1][0]=5.0
        class Mock:
            def __init__(self,*a,**k):self.calls=0;self.cache_hits=0
            def accept_review(self,*a):pass
            def reject_review(self,*a):pass
            def json_request(self,prompt,context,images):
                self.calls+=1
                gid,g=next(iter(context["groups"].items()))
                members=g["members"]
                # Current categories are hypotheses for partition validation;
                # prior model status and raw category votes are internal only.
                assert all(not {"status","observed_labels"}&set(v) for v in members.values())
                assert len(images)>=2 and all(Path(f).is_file() for f in images)
                def decision(ids,action):
                    return {"action":action,"category":"sofa","members":ids,
                            "evidence_refs":{k:members[k]["views"] for k in ids}}
                return {"groups":{gid:[decision(["a","b","c","d"],"merge"),decision(["other"],"keep")]}}
        with TemporaryDirectory() as tmp:
            image=Path(tmp)/"image.jpg";Image.new("RGB",(128,128),"white").save(image)
            with patch.object(ir,"MappingTeacher",Mock):
                audit=ir.run_large_instance_review(m,tmp,{"review":{"max_output_tokens":6000}},Path(tmp)/"audit",
                    lambda r:(image,"archived_rgb"),max_calls=1)
            self.assertEqual(audit["errors"],[])
            self.assertEqual(audit["requests"],1)
            self.assertEqual(set(es),{"a","other"})
            self.assertEqual(es["a"]["merged_entity_ids"],["a","b","c","d"])
            self.assertEqual(len(es["a"]["detections"]),8)
            self.assertEqual(object_trust(es["a"]),"verified")
            self.assertEqual(object_trust(es["other"]),"verified")
            self.assertEqual(audit["pending_entities"],[])

    def test_invalid_or_missing_evidence_no_mutation(self):
        m=data();before=deepcopy(m["semantic"]["entities"])
        class Mock:
            def __init__(self,*a,**k):self.calls=0;self.cache_hits=0
            def reject_review(self,*a):pass
            def json_request(self,*a):
                self.calls+=1
                return {"groups":{"g000":[]}}
        with TemporaryDirectory() as tmp:
            image=Path(tmp)/"img.jpg";Image.new("RGB",(100,100)).save(image)
            with patch.object(ir,"MappingTeacher",Mock):
                a=ir.run_large_instance_review(m,tmp,{"review":{"max_output_tokens":6000}},Path(tmp)/"audit",
                    lambda r:(image,"archived_rgb"),max_calls=1)
            self.assertTrue(a["errors"])
            self.assertEqual(len(a["pending_entities"]),5)
            self.assertEqual(set(m["semantic"]["entities"]),set(before))
            for k,r in m["semantic"]["entities"].items():
                self.assertEqual(r["detections"],before[k]["detections"])

    def test_pending_confirmed_object_cannot_add_high_node(self):
        from test_high_graph_base_anchors import fixture, obj
        from cognitive_vln.mapping.semantic import decision_graph
        nodes,edges,regions=fixture()
        opts=dict(region_anchors=regions,core_landmarks=True,events_builder=lambda *_:[])
        bare=decision_graph(deepcopy(nodes),edges,{},**opts)
        target=sorted(set(nodes)-set(bare["base_nodes"]))[0]
        es={"sofa":obj("sofa",target,nodes,requires_instance_review=True)}
        es["sofa"]["status"]="confirmed"
        graph=decision_graph(deepcopy(nodes),edges,es,**opts)
        self.assertEqual(graph["base_nodes"],bare["base_nodes"])
        self.assertEqual(graph["object_nodes"],[])
        self.assertIsNone(es["sofa"]["decision_anchor"])
        es["sofa"]["requires_instance_review"]=False
        graph=decision_graph(deepcopy(nodes),edges,es,**opts)
        self.assertEqual(graph["object_nodes"],[target])

    def test_shared_budget_accounts_for_attempts_and_preserves_region_stage(self):
        from cognitive_vln.reasoning import targeted_object_review as target
        m=data()
        cfg={"review":{"max_output_tokens":6000},"targeted_object_review":{"max_calls":12}}
        summary={"requests":2,"api_attempts":4,"cache_hits":0,"merged":[],
                 "presented_refs":[],"image_manifest":[],"reviewed_groups":[]}
        def instance(data,*args,**kwargs):
            self.assertEqual(kwargs["max_calls"],4)
            ir.mark_pending(data)
            return summary
        def boundary(*args,**kwargs):
            self.assertEqual(kwargs["max_calls"],2)
            return {"requests":1,"api_attempts":2}
        def fallback(*args,**kwargs):
            self.assertEqual(args[-1],2)
            return {"requests":2,"api_attempts":2}
        with TemporaryDirectory() as tmp, patch.object(target,"run_large_instance_review",side_effect=instance), \
                patch.object(target,"run_region_boundary_review",side_effect=boundary), \
                patch.object(target,"run_residual_region_fallback",side_effect=fallback), \
                patch.object(target,"run_portal_review",return_value={"requests":1,"api_attempts":1}):
            a=target.run_targeted_review(m,tmp,cfg,Path(tmp)/"audit","sam31")
        self.assertEqual(a["total_api_attempts"],9)
        self.assertEqual(a["object_max_calls"],3)

    def test_mandatory_groups_overflow_and_retry_without_weak_overflow(self):
        es={}
        for i in range(5):
            for j in range(2):
                r=row("sofa",i*5+j*1.1,f"g{i}_{j}")
                if i==4:
                    r.update(status="unconfirmed_detection",detector_evidence={"tier":"candidate"})
                es[f"{i}_{j}"]=r
        m={"source":{"scene":"overflow"},"semantic":{"entities":es,"regions":{"room":{"floor":"f"}}}}
        seen=[]
        class Teacher:
            def __init__(self,mode,cfg,dest):
                self.limit=cfg["max_calls_total"];self.calls=0;self.cache_hits=0
            def json_request(self,prompt,context,images):
                self.calls+=1
                assert self.calls<=self.limit
                seen.extend(context["groups"])
                if self.calls==1:
                    return {"groups":{}}
                return {"groups":{gid:[{"action":"keep","members":[eid],
                    "category":member["category"],"evidence_refs":{eid:member["views"]}}
                    for eid,member in g["members"].items()] for gid,g in context["groups"].items()}}
            def accept_review(self,*args):pass
            def reject_review(self,*args):pass
        with TemporaryDirectory() as tmp:
            im=Path(tmp)/"img.jpg";Image.new("RGB",(128,128)).save(im)
            with patch.object(ir,"MappingTeacher",Teacher):
                a=ir.run_large_instance_review(m,tmp,{"review":{"max_output_tokens":6000},
                     "large_instance_review":{"groups_per_call":1}},Path(tmp)/"audit",
                     lambda r:(im,"archived_rgb"),max_calls=1,ensure_core=True)
        self.assertEqual(a["mandatory_count"],4)
        self.assertEqual(len(a["mandatory_reviewed_ids"]),4)
        self.assertEqual(a["mandatory_unreviewed_ids"],[])
        self.assertEqual(len(a["mandatory_retry_ids"]),1)
        self.assertEqual(a["requests"],5)
        self.assertEqual(a["ordinary_budget_used"],1)
        self.assertEqual(a["additional_calls_used"],4)
        self.assertEqual(a["pending_entities"],["4_0","4_1"])
        self.assertEqual(a["mandatory_pending_entities"],[])
        self.assertEqual(len(set(seen)),4)

    def test_spatial_overflow_does_not_consume_later_stage_reserves(self):
        from cognitive_vln.reasoning import targeted_object_review as target
        m=data()
        cfg={"review":{"max_output_tokens":6000},"targeted_object_review":{"max_calls":12}}
        def instance(*args,**kwargs):
            self.assertTrue(kwargs["ensure_core"])
            self.assertEqual(kwargs["max_calls"],4)
            return {"requests":9,"api_attempts":9,"ordinary_budget_used":4,"additional_calls_used":5,
                    "ordinary_max_calls":4,"effective_max_calls":12,"merged":[],
                    "presented_refs":[],"image_manifest":[]}
        def boundary(*args,**kwargs):
            self.assertEqual(kwargs["max_calls"],2)
            return {"requests":6,"api_attempts":6,"ordinary_budget_used":2,"additional_calls_used":4,
                    "ordinary_max_calls":2,"effective_max_calls":8}
        def fallback(*args,**kwargs):
            self.assertEqual(args[-1],2)
            return {"requests":7,"api_attempts":7,"ordinary_budget_used":2,"additional_calls_used":5,
                    "ordinary_max_calls":2,"effective_max_calls":8}
        with TemporaryDirectory() as tmp, patch.object(target,"run_large_instance_review",side_effect=instance), \
                patch.object(target,"run_region_boundary_review",side_effect=boundary), \
                patch.object(target,"run_residual_region_fallback",side_effect=fallback), \
                patch.object(target,"run_portal_review",return_value={"requests":1,"api_attempts":1}) as portal:
            a=target.run_targeted_review(m,tmp,cfg,Path(tmp)/"audit","sam31")
        self.assertEqual(portal.call_args.kwargs["max_calls"],1)
        self.assertEqual(a["object_max_calls"],3)
        self.assertEqual(a["mandatory_spatial_review"]["additional_calls_used"],14)
        self.assertEqual(a["total_api_attempts"],23)

    def test_budget_zero_marks_pending_and_does_not_call_teacher(self):
        m=data()
        with TemporaryDirectory() as tmp, patch.object(ir,"MappingTeacher") as teacher:
            audit=ir.run_large_instance_review(m,tmp,{},Path(tmp)/"audit",lambda r:None,max_calls=0)
            teacher.assert_not_called()
            self.assertEqual(audit["requests"],0)
            self.assertEqual(len(audit["pending_entities"]),5)


if __name__=="__main__":
    unittest.main()

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from copy import deepcopy
import numpy as np
from PIL import Image

from cognitive_vln.pipeline.surface_voxels import GRAPH_FIELD, GRAPH_VOXEL_M, encode_surface
from cognitive_vln.sam31_detector import UNLABELED
from cognitive_vln.semantic.instance_labeler import freeze_instances,load_frozen,apply_labels
from cognitive_vln.semantic.landmark_mapping import annotate_landmarks, VALIDATION_PROMPT, landmark_extent
from cognitive_vln.semantic.observation_repair import repair_plan, observation_key


def make_row():
    base=np.array([[x*.025+.01,y*.025+.01,0.] for x in range(12) for y in range(12)])
    attrs=[]
    for i in range(8):
        pts=np.vstack([base,base+[0.,2.,0.]]) if i==0 else base
        attrs.append({"frame":f"f{i}:front","values":{
            "category":UNLABELED,"proposal_hint":"sofa","proposal_source":"text","discovery_category":"sofa","polygon":[[.1,.1],[.8,.1],[.8,.8],[.1,.8]],
            "depth_supported_pixels":len(pts),"mask_pixels":len(pts),"center_xyz":pts.mean(0).tolist(),
            "bounds_xyz":[pts.min(0).tolist(),pts.max(0).tolist()],"camera_xyz":[i*.1,1.,1.],
            "confidence":.95,GRAPH_FIELD:encode_surface(pts,GRAPH_VOXEL_M)}})
    return {"category":UNLABELED,"kind":"landmark","source":"sam31_rgbd","position":[.15,1.15,0.],
            "attributes":attrs,"views":[o["frame"] for o in attrs],"evidence_refs":[o["frame"] for o in attrs],
            "confidence":.95,"anchors":[]}


class ObservationRepairTests(unittest.TestCase):
    def test_qwen_survey_and_gpt_actual_geometry_correction(self):
        with TemporaryDirectory() as td:
            root=Path(td); photo=root/"photo.jpg"; Image.new("RGB",(128,128),"white").save(photo)
            row=make_row()
            cfg={"instance_labeling":{"strategy":"landmark","batch_size":1,"review_views":2,
                    "views_per_instance":5,"arbitration_views":5,"require_gpt_core_review":False}}
            path=freeze_instances({"s":row},lambda r:photo,root,cfg,identity={},metadata={})
            frozen=load_frozen(path)
            record=frozen["evidence"]["s"]
            self.assertIn("f0:front",record["views"][:2])
            extra=next(r for r in record["survey_views"] if r not in record["views"])
            class Local:
                def __init__(self,*a,**kw):self.meta={}
                def __enter__(self):return self
                def __exit__(self,*a):pass
                def call(self,req):
                    ctx=json.loads(req["prompt"][len(VALIDATION_PROMPT)+1:])
                    assert any(extra in page[1] for page in ctx["s"]["survey_pages"])
                    assert all(len(pair)==3 for pair in ctx["s"]["view_pairs"])
                    assert "observation_surface_evidence" not in ctx["s"]
                    return {"text":json.dumps({"objects":{"s":{"reason":"Outline extends onto nearby wall.","category":"sofa","mask_correct":False,"instance_consistent":True,
                                "suspect_refs":["f0:front",extra]}}})}
            class Teacher:
                def __init__(self,*a,**kw):self.calls=0;self.cache_hits=0
                def json_request(self,prompt,ctx,images):
                    self.calls+=1; info=ctx["entities"]["s"]
                    assert not {"qwen_suspect_refs","review_reasons","local_checks","proposed_category"} & set(info)
                    assert "Qwen suspect" not in prompt
                    assert {"f0:front",extra}<=set(info["allowed_refs"])
                    assert any(p.get("ref")==extra and p["role"]=="outlined_crop" for p in info["image_layout"])
                    evidence=next(r for r in info["allowed_refs"] if r not in {"f0:front",extra})
                    return {"objects":{"s":{"status":"confirmed","category":"sofa","object_type":"independent_object",
                              "alternative_categories":[],"evidence_refs":[evidence],
                              "visual_cues":{evidence:"visible sofa seat"},"issues":[],
                              "remove_refs":{"f0:front":"includes wall",extra:"wrong region"}}}}
                def accept_review(self,*a):pass
                def reject_review(self,*a):pass
            audit=annotate_landmarks(path,root/"review",cfg,worker_factory=Local,teacher_factory=Teacher)
            self.assertEqual(audit["removed_observation_count"],2,audit)
            labelled=apply_labels(frozen,audit)["s"]
            self.assertEqual(len(labelled["attributes"]),6)
            self.assertNotIn("f0:front",labelled["views"])
            self.assertNotIn(extra,labelled["views"])
            self.assertEqual(len(frozen["instances"]["s"]["attributes"]),8)
            self.assertLess(landmark_extent(labelled)["size_xyz_m"][1],.5)
            self.assertLess(labelled["position"][1],.5)
            self.assertEqual(labelled["gpt_object_review"],"confirmed")

    def test_point_mixed_repair_keeps_confirmed_physical_landmark(self):
        from cognitive_vln.pipeline.point_landmarks import POINT_MODE
        from cognitive_vln.semantic.observation_repair import point_mixed_repair_plan, trim_observations
        row=make_row()
        row["localization_mode"]=POINT_MODE
        row["glass_distance_supports"]=[{"points":[[0,9,0]]}]
        ref="f0:front"
        row["attributes"][0]["values"]["possible_reflection"]=True
        evidence={"view_images":{ref:{"observation_index":0,
                    "observation_key":observation_key(row["attributes"][0])}}}
        v={"status":"confirmed","category":"coffee table","object_type":"independent_object",
           "issues":["mixed_instances"],"suspect_refs":[],"repair_decision_present":True,
           "evidence_refs":row["views"][1:],"remove_refs":{ref:"reflection"}}
        plan=point_mixed_repair_plan(row,evidence,v,row["views"])
        self.assertEqual(plan["resolved_issues"],["mixed_instances"])
        repaired=trim_observations(row,plan["removed"])
        self.assertEqual(len(repaired["attributes"]),7)
        self.assertNotIn("glass_distance_supports",repaired)
        self.assertLess(repaired["position"][1],.5)
        self.assertEqual(len(row["attributes"]),8)
        for bad in ({**v,"object_type":"mixed"},{**v,"remove_refs":{}},
                    {**v,"issues":["mixed_instances","wrong_position"]},
                    {**v,"evidence_refs":v["evidence_refs"][:-1]}):
            self.assertIsNone(point_mixed_repair_plan(row,evidence,bad,row["views"]))

    def test_repair_cannot_remove_unseen_or_cited_support(self):
        row=make_row(); ref="f0:front"
        evidence={"view_images":{ref:{"observation_index":0,"observation_key":observation_key(row["attributes"][0])}}}
        v={"status":"confirmed","evidence_refs":["f1:front"],"remove_refs":{ref:"wrong mask"}}
        with self.assertRaisesRegex(ValueError,"unseen"):
            repair_plan(row,evidence,v,["f1:front"])
        with self.assertRaisesRegex(ValueError,"support"):
            repair_plan(row,evidence,{**v,"evidence_refs":[ref]},[ref])
        plan=repair_plan(row,evidence,v,[ref,"f1:front"])
        self.assertEqual(plan["after_count"],7)

    def test_repair_keeps_confirmed_disconnected_surface_and_recomputes_xyz(self):
        from unittest.mock import patch
        from cognitive_vln.semantic.observation_repair import trim_observations, REPAIR_PROTOCOL
        from cognitive_vln.pipeline.surface_voxels import decode_surface, voxel_centers
        row=make_row()
        # Separate two observed ends of a single sofa, leaving a visible gap.
        for o in row["attributes"][4:]:
            v=o["values"]
            pts=np.array([[x*.025+.01+1.2,y*.025+.01,0.] for x in range(12) for y in range(12)])
            v[GRAPH_FIELD]=encode_surface(pts,GRAPH_VOXEL_M)
            v["center_xyz"]=pts.mean(0).tolist()
        before=deepcopy(row)
        ref="f0:front"
        evidence={"view_images":{ref:{"observation_index":0,"observation_key":observation_key(row["attributes"][0])}}}
        verdict={"status":"confirmed","category":"sofa","object_type":"independent_object",
                 "issues":[],"evidence_refs":["f1:front","f4:front"],
                 "remove_refs":{ref:"bad bridge"}}
        with patch("cognitive_vln.pipeline.mask_graph_fusion.consolidate_mask_graph",
                   side_effect=AssertionError("repair must not recluster")):
            plan=repair_plan(row,evidence,verdict,[ref,"f1:front","f4:front"])
        self.assertEqual(plan["repair_protocol"],REPAIR_PROTOCOL)
        self.assertEqual(plan["position_method"],"retained_surface_quantile_center")
        self.assertEqual(plan["after_count"],7)
        repaired=trim_observations(row,plan["removed"])
        cells=set().union(*(decode_surface(o["values"][GRAPH_FIELD]) for o in row["attributes"][1:]))
        expected=np.quantile(voxel_centers(cells,GRAPH_VOXEL_M),[.05,.95],axis=0).mean(0)
        np.testing.assert_allclose(repaired["position"],expected)
        np.testing.assert_allclose(plan["after_position"],expected)
        self.assertGreater(repaired["position"][0],.5)
        self.assertLess(repaired["position"][0],1.)
        self.assertEqual(repaired["anchors"],[])
        self.assertEqual(row,before)
        with self.assertRaisesRegex(ValueError,"explicit mixed"):
            repair_plan(row,evidence,{**verdict,"issues":["mixed_instances"]},
                        [ref,"f1:front","f4:front"])

    def test_repair_rejects_no_surviving_measured_surface(self):
        row=make_row()
        ref="f0:front"
        evidence={"view_images":{ref:{"observation_index":0,
                    "observation_key":observation_key(row["attributes"][0])}}}
        for o in row["attributes"][1:]:
            o["values"]["possible_reflection"]=True
        with self.assertRaisesRegex(ValueError,"no remaining measured 3D surface"):
            repair_plan(row,evidence,{"status":"confirmed","category":"sofa",
                "evidence_refs":["f1:front"],"remove_refs":{ref:"bad mask"}},
                [ref,"f1:front"])

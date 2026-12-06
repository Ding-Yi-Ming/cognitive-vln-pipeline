import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from cognitive_vln.habitat import camera_points
from cognitive_vln.pipeline.experimental_rgbd import DepthQuality, SceneEvidence, project_visible
from cognitive_vln.pipeline.mask_graph_fusion import consolidate_mask_graph
from cognitive_vln.pipeline.world import World
from cognitive_vln.pipeline.surface_voxels import GRAPH_FIELD, decode_surface
from cognitive_vln.sam31_detector import UNLABELED
from cognitive_vln.v3 import object_experiment as exp
from cognitive_vln.v3 import landmark_mapping as lm
from cognitive_vln.v3.experimental_group_review import pair_gate_factory
from cognitive_vln.v3.large_instance_review import validate_partition
from cognitive_vln.v3.object_experiment_eval import metrics, evaluate
from cognitive_vln.io import write_json, read_json


def camera(x=0.,z=0.):
    return {"position":[x,1.,z],"rotation_xyzw":[0.,0.,0.,1.],
            "fx":64.,"fy":64.,"cx":63.5,"cy":63.5,"width":128,"height":128}


def mask(left,right,top=35,bottom=90,ident="mask",hint="sofa"):
    return {"category":UNLABELED,"confidence":.95,
            "polygon":[[left/127,top/127],[right/127,top/127],
                       [right/127,bottom/127],[left/127,bottom/127]],
            "proposal_source":"text","proposal_hint":hint,"discovery_category":hint,
            "landmark_proposal":True,"experiment_mask_id":ident}


def world():
    return World("test",{"cell_m":.1,"floor_bin_m":.48},{"radius_m":.1,"depth_max_m":10.})


class ExperimentTests(unittest.TestCase):
    def test_continuous_far_surface_and_depth_discontinuity(self):
        # A continuous sloping surface has no single narrow median depth.
        d=np.tile(np.linspace(2.,5.5,128),(128,1))
        d[35:90,105:]=8.0  # off-object background region, separated in depth
        m=mask(10,110)
        b,q=world(),world()
        b.detect({"detections":[m]},"f:front",d,camera(),None)
        q.detect({"detections":[m]},"f:front",d,camera(),None,depth_support=DepthQuality())
        a=next(iter(q.entities.values()))["attributes"][0]["values"]
        old_pixels=sum(o["values"]["depth_supported_pixels"] for r in b.entities.values() for o in r["attributes"])
        self.assertGreater(a["depth_supported_pixels"],old_pixels*2)
        self.assertGreater(a["depth_quality"]["rejected_depth_pixels"],0)
        self.assertGreater(a["depth_quality"]["median_range_m"],3)
        self.assertEqual(a["experiment_mask_id"],"mask")
        self.assertLess(a["bounds_xyz"][0][2]*-1,6.)

    def test_unresolved_tiny_far_mask_rejects_by_support_not_range(self):
        d=np.full((128,128),5.)
        w=world()
        small=mask(62,63,62,63,"tiny")
        big=mask(20,95,20,95,"big")
        result=w.detect({"detections":[small,big]},"f:front",d,camera(),None,depth_support=DepthQuality())
        self.assertEqual(result["rejected"][0]["experiment_mask_id"],"tiny")
        self.assertEqual(len(w.entities),1)

    def test_occlusion_check_and_scene_point_cloud(self):
        d=np.full((128,128),2.)
        cam=camera()
        xyz=camera_points(np.array([63,40]),np.array([63,40]),np.array([2.,3.]),cam)
        ids=project_visible(xyz,d,cam,DepthQuality())
        self.assertEqual(ids.tolist(),[0])
        # Multiple nearby captured poses, separate objects approx .2m gap.
        views={};w=world()
        for i,x in enumerate([0.,.125,.25]):
            c=camera(x);ref=f"f{i}:front";views[ref]=(d,c)
            offset=int(round(x/2*64))
            masks=[mask(25-offset,49-offset,35,80,f"a{i}",hint="sofa"),
                   mask(56-offset,80-offset,35,80,f"b{i}",hint="sofa")]
            w.detect({"detections":masks},ref,d,c,None,depth_support=DepthQuality())
        se=SceneEvidence(views,DepthQuality())
        stats=consolidate_mask_graph(w.entities,w.object_policy,scene_evidence=se)
        self.assertEqual(len(w.entities),2)
        self.assertEqual(sorted(len(r["attributes"]) for r in w.entities.values()),[3,3])
        self.assertGreater(stats["scene_evidence"]["scene_surface_voxels"],stats["scene_evidence"]["mask_surface_voxels"])

    def test_ambiguous_whole_mask_quarantined_not_deleted(self):
        d=np.full((128,128),2.);views={};w=world()
        for i,x in enumerate([0.,.125,.25,.375]):
            c=camera(x);ref=f"f{i}:front";views[ref]=(d,c)
            offset=int(round(x/2*64))
            masks=([mask(25-offset,80-offset,35,80,"whole")] if i==3 else
                   [mask(25-offset,50-offset,35,80,f"a{i}"),
                    mask(55-offset,80-offset,35,80,f"b{i}")])
            w.detect({"detections":masks},ref,d,c,None,depth_support=DepthQuality())
        stats=consolidate_mask_graph(w.entities,w.object_policy,scene_evidence=SceneEvidence(views,DepthQuality()))
        self.assertEqual(stats["undersegment_removed"],0)
        self.assertEqual(sum(len(r["attributes"]) for r in w.entities.values()),7)
        self.assertTrue(any(r.get("experimental_geometry_pending") for r in w.entities.values()))

    def test_empty_scene_has_no_invented_objects(self):
        w=world()
        se=SceneEvidence({"empty":(np.full((128,128),2.),camera())},DepthQuality())
        stats=consolidate_mask_graph(w.entities,w.object_policy,scene_evidence=se)
        self.assertEqual(stats["after"],0)
        self.assertEqual(stats["scene_evidence"]["mask_surface_voxels"],0)

    def test_pair_gate_no_proximity_only(self):
        d=np.full((128,128),2.);w=world()
        w.detect({"detections":[mask(25,49,35,80,"a")]},"f1:front",d,camera(),None,depth_support=DepthQuality())
        w.detect({"detections":[mask(56,80,35,80,"b")]},"f2:front",d,camera(),None,depth_support=DepthQuality())
        for row in w.entities.values():
            row["category"]="sofa"
        a,b=list(w.entities)
        self.assertIsNone(pair_gate_factory(w.entities,w.entities)(a,b))
        extra=world()
        for i in range(2):
            extra.detect({"detections":[mask(25,80,35,80,"bridge"+str(i))]},f"full{i}:front",
                         d,camera(),None,depth_support=DepthQuality())
        self.assertEqual(pair_gate_factory(w.entities,extra.entities)(a,b)["kind"],"repeated_whole_mask_witness")

    def test_evaluation_penalizes_dropped_and_wrongly_joined_masks(self):
        truth={"a":{"category":"sofa"},"b":{"category":"sofa"}}
        assignments={"a1":"a","a2":"a","a3":"a","b1":"b","b2":"b"}
        m=metrics({"x":["a1","a2","b1"],"y":["b2"]},assignments,truth)
        self.assertEqual(m["overmerged_clusters"],1)
        self.assertEqual(m["per_object"]["a"]["retention"],2/3)
        self.assertEqual(m["pair_recall_including_dropped"],1/4)
        self.assertEqual(m["pair_precision"],1/3)

    def test_group_review_uses_real_geometry_and_validated_partition(self):
        from cognitive_vln.v3.experimental_group_review import review_groups
        from cognitive_vln.v3 import large_instance_review as ir
        w=world();d=np.full((128,128),2.)
        for i,x in enumerate([0.,.25]):
            offset=int(x*32)
            w.detect({"detections":[mask(25-offset,75-offset,30,85,f"m{i}")]},
                     f"f{i}:front",d,camera(x),None,depth_support=DepthQuality())
        frozen={"instances":w.entities}
        verdicts={k:{"status":"confirmed","category":"sofa","requires_external_review":False}
                  for k in w.entities}
        audit={"objects":verdicts,"local_verdicts":verdicts}
        class Teacher:
            def __init__(self,*a,**kw):self.calls=0;self.cache_hits=0
            def json_request(self,prompt,context,images):
                self.calls+=1
                return {"groups":{gid:[{"action":"merge","members":list(g["members"]),
                    "category":"sofa","evidence_refs":{k:v["views"] for k,v in g["members"].items()}}]
                    for gid,g in context["groups"].items()}}
            def accept_review(self,*a):pass
            def reject_review(self,*a):pass
        conf=read_json(Path(__file__).resolve().parents[1]/"configs/main.json")
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp);photo=tmp/"img.jpg";Image.new("RGB",(128,128)).save(photo)
            with patch.object(ir,"MappingTeacher",Teacher):
                final,v,report=review_groups(frozen,w.entities,audit,tmp,conf,tmp/"review",
                     {f"f{i}:front":str(photo) for i in range(2)},"test")
            self.assertEqual(len(final),1,report)
            self.assertEqual(len(report["merged"]),1)
            self.assertEqual(len(next(iter(final.values()))["attributes"]),2)
            self.assertEqual(next(iter(v[k] for k in final))["review_stage"],"gpt_group")

    def test_gpt_partition_cannot_chain_without_measured_pair(self):
        ctx={"g":{"members":{k:{"category":"sofa","views":[k]} for k in "abc"},
                  "edges":[{"a":"a","b":"b"},{"a":"b","b":"c"}],
                  "require_all_pair_links":True}}
        res={"groups":{"g":[{"action":"merge","members":list("abc"),"category":"sofa",
                           "evidence_refs":{k:[k] for k in "abc"}}]}}
        with self.assertRaisesRegex(ValueError,"every pair"):
            validate_partition(res,ctx)

    def test_full_pipeline_with_mock_model_workers(self):
        # Exercises actual manifest, source bytes, raw geometry, freeze JPEGs,
        # local annotation parser, metrics and resume. No hardware/model claim.
        from contextlib import contextmanager
        class Discovery:
            def __init__(self,*a,**kw):self.meta={"model":"test-qwen"}
            def __enter__(self):return self
            def __exit__(self,*a):pass
            def call(self,request):return {"text":'["vase"]',"input_tokens":10,"output_tokens":3}
        class LocalAudit(Discovery):
            def call(self,request):
                context=json.loads(request["prompt"].splitlines()[-1])
                return {"text":json.dumps({"objects":{k:{"category":"vase","object_type":"independent_object","issues":[]} for k in context}})}
        class Detector:
            meta={"weights":"/test/sam3.1_multiplex.pt"}
        @contextmanager
        def open_mock(*a,**kw):yield Detector()
        def segment(detector,request,cache,stats):
            assert request["classes"]==["vase"]
            assert request["hybrid_auto_policy"]=="never"
            stats["model_calls"]+=1
            m=mask(20,80,30,85,hint="vase")
            m.pop("experiment_mask_id");m.pop("discovery_category")
            return {"class_agnostic":True,"detections":[m],"raw_proposal_count":1}
        def discover(*a,**kw):return lm.prepare_discovery(*a,**kw,worker_factory=Discovery)
        def annotate(*a,**kw):return lm.annotate_landmarks(*a,**kw,worker_factory=LocalAudit)
        with tempfile.TemporaryDirectory() as root:
            root=Path(root);capture=root/"capture";capture.mkdir();out=root/"out"
            conf=read_json(Path(__file__).resolve().parents[1]/"configs/main.json")
            conf["scene"]="test.glb"
            write_json(capture/"config.json",conf)
            write_json(capture/"split.json",{"mapping":[{"id":"1"}]})
            frames=[]
            for i,x in enumerate([0.,.25,.5]):
                ref=f"f{i}";rgb=f"{ref}.jpg";dep=f"{ref}.npy"
                Image.new("RGB",(128,128),(50+i,40,90)).save(capture/rgb)
                np.save(capture/dep,np.full((128,128),2.))
                c=camera(x)
                frames.append({"id":ref,"episode_id":"1","pose":{"position":c["position"],"rotation_xyzw":c["rotation_xyzw"]},
                               "views":{"front":{"rgb":rgb,"depth":dep,"camera":c}}})
            write_json(capture/"frames.json",frames)
            args=["--capture",str(capture),"--output",str(out),"--archived-rgb","--skip-gpt"]
            with patch.object(exp,"prepare_discovery",discover),patch.object(exp,"open_detector",open_mock),\
                 patch.object(exp,"cached_sam_detection",segment),patch.object(exp,"annotate",annotate):
                exp.main(args)
            summary=read_json(out/"summary.json")
            self.assertEqual(summary["raw_sam_masks"],3)
            self.assertEqual(set(summary["variants"]),set(exp.VARIANTS))
            for name in exp.VARIANTS:
                self.assertTrue((out/name/"objects-3d.json").is_file())
                self.assertTrue((out/name/"objects-3d.ply").read_bytes().startswith(b"ply\n"))
                self.assertTrue((out/name/"review/annotation_audit.json").is_file())
            idx=read_json(out/"shared/mask-index.json")
            report=evaluate(out,{"objects":{"v":{"category":"vase"}},"masks":{k:"v" for k in idx},
                                "view_objects":{v["ref"]:["v"] for v in idx.values()}})
            self.assertEqual(report["inventory_recall"],1.)
            self.assertEqual(report["sam_visible_object_recall"],1.)
            # A resumed geometry-only replay uses no Qwen/SAM worker.
            with patch.object(exp,"prepare_discovery",side_effect=AssertionError("reran Qwen")):
                exp.main(args+["--stage","geometry","--variants","quality"])


if __name__=="__main__":
    unittest.main()

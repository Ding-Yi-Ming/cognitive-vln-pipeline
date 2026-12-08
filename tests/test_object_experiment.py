import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from cognitive_vln.habitat import camera_points
from cognitive_vln.pipeline.depth_quality import DepthQuality
from cognitive_vln.pipeline.mask_graph_fusion import consolidate_mask_graph
from cognitive_vln.pipeline.world import World
from cognitive_vln.v2.landmark_tiers import CORE_OBJECTS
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
    def test_targeted_review_manifest_is_balanced_and_capture_locked(self):
        root=Path(__file__).resolve().parents[1]/"configs"/"experiments"
        path=root/"17DRP5sb8fy_objects_48views_review.json"
        manifest=json.loads(path.read_text())
        truth=json.loads((root/"17DRP5sb8fy_objects_48views_review_reference.json").read_text())
        refs=exp.read_refs(path,capture_frames_sha256=truth["capture_frames_sha256"])
        self.assertEqual(len(refs),48)
        self.assertEqual(set(refs),set(truth["view_provenance"]))
        self.assertFalse({"cases","physical_objects","far_or_occluded_views"}&set(manifest))
        self.assertEqual(len(truth["physical_objects"]),11)
        self.assertEqual(sum(c["old_visual_judgment"]=="correct" for c in truth["cases"]),10)
        self.assertEqual(sum(c["old_visual_judgment"]=="wrong" for c in truth["cases"]),10)
        self.assertEqual(len(truth["far_or_occluded_views"]),12)
        self.assertTrue({r for c in truth["cases"] for r in c["refs"]}<=set(refs))
        with self.assertRaisesRegex(ValueError,"different source capture"):
            exp.read_refs(path,capture_frames_sha256="other")

    def test_visual_admission_manifest_and_evaluation(self):
        from cognitive_vln.v3.discovery_quality_eval import evaluate
        root=Path(__file__).resolve().parents[1]/"configs"/"experiments"
        name="17DRP5sb8fy_discovery_quality_16views"
        manifest=read_json(root/(name+".json"))
        truth=read_json(root/(name+"_reference.json"))
        self.assertEqual(len(manifest["refs"]),16)
        self.assertEqual(set(manifest["refs"]),set(truth["cases"]))
        self.assertEqual(manifest["capture_frames_sha256"],truth["capture_frames_sha256"])
        self.assertNotIn("cases",manifest)
        self.assertEqual(sum(c["must_be_empty"] for c in truth["cases"].values()),3)
        recorded={r:c["historical_categories"] for r,c in truth["cases"].items()}
        baseline=evaluate({"categories":recorded},truth)["counts"]
        self.assertGreater(baseline["forbidden_found"],0)
        self.assertLess(baseline["required_retained"],baseline["required"])
        ideal={r:c["required_categories"] for r,c in truth["cases"].items()}
        self.assertEqual(evaluate({"categories":ideal},truth)["counts"]["cases_passed"],16)
        del ideal["f00060:front"]
        counts=evaluate({"categories":ideal},truth)["counts"]
        self.assertEqual(counts["invalid_views"],1)
        self.assertEqual(counts["empty_correct"],2)
        self.assertEqual(counts["cases_passed"],15)

    def test_inference_reuse_requires_fixed_full_sam_policy(self):
        conf={"mapping":{"detector_vocabulary_tier":"core"}}
        data={"discovery_audit":{"detection_protocol":lm.FIXED_DETECTION_PROTOCOL,"status":"disabled"},
              "inventory":{},
              "rows":{"a:front":{"classes":lm.fixed_landmark_prompts(),"response":{"detections":[]}},
                      "b:front":{"classes":lm.fixed_landmark_prompts(),"response":{"detections":[]}}}}
        exp.verify_inference_discovery_policy(data,conf)
        data["discovery_audit"]["detection_protocol"]=lm.DISCOVERY_PROTOCOL
        with self.assertRaisesRegex(ValueError,"recorded detection policy differs"):
            exp.verify_inference_discovery_policy(data,conf)
        data["discovery_audit"]["detection_protocol"]=lm.FIXED_DETECTION_PROTOCOL
        data["rows"]["b:front"]["classes"]=list(CORE_OBJECTS)
        with self.assertRaisesRegex(ValueError,"SAM prompt classes differ for b:front"):
            exp.verify_inference_discovery_policy(data,conf)

    def test_discovery_only_returns_before_sam(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)
            audit={"categories":{"a:front":[]}}
            def prepare_discovery(*args,**kwargs):
                write_json(output/"shared/vlm_discovery.json",audit)
                return {"a:front":"/same-image.jpg"},audit["categories"]
            class Images:
                def __init__(self,*args): pass
                def __enter__(self): return self
                def __exit__(self,*args): pass
            with patch.object(exp,"DetectorImages",Images), \
                 patch.object(exp,"prepare_discovery",side_effect=prepare_discovery), \
                 patch.object(exp,"open_detector",side_effect=AssertionError("unexpected SAM")):
                got=exp.run_inference(output,output,{"refs":["a:front"]},{},{},{"mapping":{}},
                                      discovery_only=True)
            self.assertEqual(got,audit)
            self.assertFalse((output/"shared/inference.json").exists())

    def test_current_manifest_includes_all_prior_and_added_views(self):
        root=Path(__file__).resolve().parents[1]/"configs"/"experiments"
        base="17DRP5sb8fy_objects_"
        old=json.loads((root/(base+"80views.json")).read_text())
        far=json.loads((root/(base+"100views_far.json")).read_text())
        path=root/(base+"120views.json")
        current=json.loads(path.read_text())
        refs=current["refs"]
        self.assertEqual(len(refs),120)
        self.assertEqual(len(set(refs)),120)
        self.assertEqual(exp.read_refs(path),refs)
        self.assertEqual(current["scene"],far["scene"])
        self.assertEqual(current["capture_hint"],far["capture_hint"])
        self.assertEqual(current["map_hint"],far["map_hint"])
        self.assertEqual(current["zones"],old["zones"])
        self.assertEqual(current["far_challenge"],far["far_challenge"])
        self.assertTrue(set(old["refs"]) <= set(far["refs"]) <= set(refs))
        groups=current["additional_objects"]
        self.assertEqual({k:len(v["views"]) for k,v in groups.items()},
                         {"dining":4,"kitchen":4,"vanity":4,"bathroom":4,
                          "west_sofa":2,"east_sofa":2})
        added=[v["ref"] for g in groups.values() for v in g["views"]]
        self.assertEqual(len(set(added)),20)
        self.assertEqual(set(refs)-set(far["refs"]),set(added))

    def test_continuous_far_surface_and_depth_discontinuity(self):
        d=np.tile(np.linspace(2.,5.5,128),(128,1))
        d[35:90,105:]=8.
        w=world()
        w.detect({"detections":[mask(10,110)]},"f:front",d,camera(),None,rgb_size=(128,128))
        a=next(iter(w.entities.values()))["attributes"][0]["values"]
        self.assertGreater(a["depth_quality"]["rejected_depth_pixels"],0)
        self.assertGreater(a["depth_quality"]["median_range_m"],3)
        self.assertEqual(a["experiment_mask_id"],"mask")
        self.assertLess(a["bounds_xyz"][0][2]*-1,6.)
        self.assertGreater(a["depth_supported_pixels"],4000)

    def test_quality_rejects_unresolved_surface(self):
        d=np.zeros((128,128))
        d[50:52,50:52]=5.
        w=world()
        r=w.detect({"detections":[mask(20,90)]},"f:front",d,camera(),None,rgb_size=(128,128))
        self.assertEqual(r["rejected"][0]["reason"],"insufficient_resolved_surface")
        self.assertFalse(w.entities)
        self.assertEqual(w.sam31_range_report()["min_depth_pixels"],9)

    def test_pair_gate_no_proximity_only(self):
        d=np.full((128,128),2.);w=world()
        w.detect({"detections":[mask(25,49,35,80,"a")]},"f1:front",d,camera(),None,rgb_size=(128,128))
        w.detect({"detections":[mask(56,80,35,80,"b")]},"f2:front",d,camera(),None,rgb_size=(128,128))
        for row in w.entities.values():
            row["category"]="sofa"
        a,b=list(w.entities)
        self.assertIsNone(pair_gate_factory(w.entities,w.entities)(a,b))
        extra=world()
        for i in range(2):
            extra.detect({"detections":[mask(25,80,35,80,"bridge"+str(i))]},f"full{i}:front",
                         d,camera(),None,rgb_size=(128,128))
        gate=pair_gate_factory(w.entities,extra.entities)
        expected={"kind":"repeated_whole_mask_witness","witness_refs":["full0:front","full1:front"]}
        self.assertEqual(gate(a,b),expected)
        self.assertEqual(gate(b,a),expected)
        self.assertEqual(gate(a,b),expected)  # cached support is identical

        # Both objects seen in the same frames, but in separate masks: this
        # is NOT a shared whole-object witness, even after memoization.
        separate=world()
        for i in range(2):
            separate.detect({"detections":[mask(25,49,35,80,"left"+str(i)),
                                            mask(56,80,35,80,"right"+str(i))]},
                            f"both{i}:front",d,camera(),None,rgb_size=(128,128))
        self.assertIsNone(pair_gate_factory(w.entities,separate.entities)(a,b))
        # A duplicate or reflective bridge may not satisfy the two-view gate.
        from copy import deepcopy
        same_view=deepcopy(extra.entities)
        for row in same_view.values():
            for obs in row["attributes"]:
                obs["frame"]="same:front"
        self.assertIsNone(pair_gate_factory(w.entities,same_view)(a,b))
        reflected=deepcopy(extra.entities)
        next(iter(reflected.values()))["attributes"][0]["values"]["possible_reflection_hint"]=True
        self.assertIsNone(pair_gate_factory(w.entities,reflected)(a,b))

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
                     f"f{i}:front",d,camera(x),None,rgb_size=(128,128))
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

    def test_selected_pipeline_cannot_be_switched_to_local_only(self):
        from argparse import Namespace
        conf=read_json(Path(__file__).resolve().parents[1]/"configs/main.json")
        conf["instance_labeling"].update(strategy="single_pass", review_model="Qwen3.5-9B",
                                         landmark_local_response="json", landmark_gpt_review=False,
                                         require_gpt_core_review=False)
        args=Namespace(archived_rgb=True, frozen_rgb=None, detector_python=None,
                       detector_weights=None, model=None, model_python=None, model_root=None)
        selected=exp.experiment_config(conf,conf,args)
        label=selected["instance_labeling"]
        self.assertEqual(label["strategy"],"landmark")
        self.assertEqual(label["landmark_local_response"],"validate")
        self.assertIsNone(label["review_model"])
        self.assertTrue(label["landmark_gpt_review"])
        self.assertTrue(label["require_gpt_core_review"])
        self.assertTrue(selected["object_experiment"]["group_review"])
        self.assertIsNone(selected["mapping"]["object_evidence"]["sam31_max_range_m"])
        self.assertEqual(selected["mapping"]["object_evidence"]["min_mask_area_fraction"],.003)

    def test_full_pipeline_with_mock_model_workers(self):
        # Exercises actual manifest, source bytes, raw geometry, freeze JPEGs,
        # local annotation parser, metrics and resume. No hardware/model claim.
        from contextlib import contextmanager
        events=[]
        class Qwen:
            def __init__(self,*a,**kw):
                self.meta={"model":"test-qwen"}
                events.append("load")
            def __enter__(self):return self
            def __exit__(self,*a):events.append("unload")
            def call(self,request):
                if request.get("control")=="release_cuda_cache":
                    events.append("park")
                    return {"control":"release_cuda_cache","allocated_mib":54000,"free_mib":24000}
                if request["prompt"].startswith(lm.DISCOVERY_PROMPT):
                    events.append("discover")
                    # One view deliberately misses a visible core vase.
                    text = "[]" if Path(request["images"][0]).stem == "f1" else '["vase"]'
                    return {"text":text,"input_tokens":10,"output_tokens":3}
                events.append("review")
                context=json.loads(request["prompt"].splitlines()[-1])
                return {"text":json.dumps({"objects":{k:{"reason":"Vase visible but coverage unclear.","category":"vase","mask_correct":None,"instance_consistent":True,"suspect_refs":[]} for k in context}})}
        class Detector:
            meta={"weights":"/test/sam3.1_multiplex.pt","imgsz":exp.IMAGE_SIZE,"directed_only":True}
        @contextmanager
        def open_mock(*a,**kw):
            events.append("sam_open")
            try:
                yield Detector()
            finally:
                events.append("sam_close")
        def segment(detector,request,cache,stats):
            assert request["classes"]==lm.fixed_landmark_prompts()
            assert len(request["classes"])==240
            assert request["hybrid_auto_policy"]=="never"
            stats["model_calls"]+=1
            m=mask(20,80,30,85,hint="vase")
            m.pop("experiment_mask_id");m.pop("discovery_category")
            return {"class_agnostic":True,"detections":[m],"raw_proposal_count":1}
        class GPT:
            calls=0
            cache_hits=0
            model="test-gpt"
            def __init__(self,*a,**kw):pass
            def json_request(self,prompt,context,images):
                self.calls+=1
                return {"objects":{k:{"status":"confirmed","category":"vase",
                    "object_type":"independent_object","alternative_categories":[],
                    "evidence_refs":v["allowed_refs"],"visual_cues":{r:"visible vase" for r in v["allowed_refs"]},
                    "issues":[],"remove_refs":{}} for k,v in context["entities"].items()}}
            def accept_review(self,*a):pass
            def reject_review(self,*a):pass
        def annotate(*a,**kw):return lm.annotate_landmarks(*a,**kw,teacher_factory=GPT)
        with tempfile.TemporaryDirectory() as root:
            root=Path(root);capture=root/"capture";capture.mkdir();out=root/"out"
            conf=read_json(Path(__file__).resolve().parents[1]/"configs/main.json")
            conf["scene"]="test.glb"
            write_json(capture/"config.json",conf)
            write_json(capture/"split.json",{"mapping":[{"id":"1"}]})
            frames=[]
            for i,x in enumerate([0.,.25,.5]):
                ref=f"f{i}";rgb=f"{ref}.jpg";dep=f"{ref}.npy"
                Image.new("RGB",(128,128),(50+i*40,40,90)).save(capture/rgb)
                np.save(capture/dep,np.full((128,128),2.))
                c=camera(x)
                frames.append({"id":ref,"episode_id":"1","pose":{"position":c["position"],"rotation_xyzw":c["rotation_xyzw"]},
                               "views":{"front":{"rgb":rgb,"depth":dep,"camera":c}}})
            write_json(capture/"frames.json",frames)
            args=["--capture",str(capture),"--output",str(out),"--archived-rgb"]
            with patch("cognitive_vln.worker.ModelWorker",Qwen),patch.object(exp,"open_detector",open_mock),\
                 patch.object(exp,"cached_sam_detection",segment),patch.object(exp,"annotate",annotate):
                exp.main(args)
            self.assertEqual(events.count("load"),1)
            self.assertEqual(events.count("unload"),1)
            self.assertNotIn("discover",events)
            self.assertNotIn("park",events)
            self.assertLess(events.index("sam_close"),events.index("load"))
            self.assertLess(events.index("sam_open"),events.index("sam_close"))
            self.assertLess(events.index("sam_close"),events.index("review"))
            self.assertLess(events.index("review"),events.index("unload"))
            lifecycle=[json.loads(line) for line in (out/"qwen-residency.jsonl").read_text().splitlines()]
            self.assertEqual([r["event"] for r in lifecycle], ["load","unload"])
            self.assertEqual(len({r["session"] for r in lifecycle}),1)
            summary=read_json(out/"summary.json")
            self.assertEqual(summary["raw_sam_masks"],3)
            self.assertEqual(summary["sam31_pipeline"]["completed"],3)
            self.assertEqual(summary["sam31_pipeline"]["failed"],0)
            self.assertEqual(set(summary["variants"]),{exp.RESULT_DIR})
            self.assertGreater(summary["variants"][exp.RESULT_DIR]["gpt_reviewed"],0)
            self.assertTrue((out/exp.RESULT_DIR/"group-review/audit.json").is_file())
            self.assertGreater(summary["pipeline_wall_seconds"],0)
            for name in (exp.RESULT_DIR,):
                self.assertTrue((out/name/"objects-3d.json").is_file())
                self.assertTrue((out/name/"objects-3d.ply").read_bytes().startswith(b"ply\n"))
                self.assertTrue((out/name/"review/annotation_audit.json").is_file())
            idx=read_json(out/"shared/mask-index.json")
            report=evaluate(out,{"objects":{"v":{"category":"vase"}},"masks":{k:"v" for k in idx},
                                "view_objects":{v["ref"]:["v"] for v in idx.values()}})
            self.assertIsNone(report["inventory_recall"])
            self.assertEqual(report["discovery_status"],"disabled")
            inferred=read_json(out/"shared/inference.json")
            self.assertEqual(inferred["inventory"],{})
            self.assertEqual(inferred["discovery_audit"]["status"],"disabled")
            self.assertEqual(inferred["rows"]["f1:front"]["classes"],lm.fixed_landmark_prompts())
            self.assertNotIn("discovery_category", inferred["rows"]["f1:front"]["response"]["detections"][0])
            self.assertEqual(report["sam_visible_object_recall"],1.)
            # Resume/reuse original vision inference but always complete all reviews.
            with patch("cognitive_vln.worker.ModelWorker",Qwen),\
                 patch.object(exp,"prepare_discovery",side_effect=AssertionError("reran Qwen")),\
                 patch.object(exp,"annotate",annotate):
                exp.main(args)
                dest=root/"reuse"
                replay_args=[*args,"--output",str(dest),"--reuse-inference",str(out)]
                exp.main(replay_args)
                replay=read_json(dest/"summary.json")
                self.assertEqual(replay["sam31_pipeline"]["submitted"],0)
                self.assertEqual(read_json(out/"quality/admissions.json"),read_json(dest/"quality/admissions.json"))
                self.assertEqual(replay["variants"]["quality"]["raw_instances"],3)
                self.assertEqual(replay["variants"]["quality"]["fused_instances"],1)
                self.assertEqual(replay["reused_inference"],str(out))
                self.assertGreater(replay["variants"][exp.RESULT_DIR]["gpt_reviewed"],0)
                self.assertTrue((dest/exp.RESULT_DIR/"group-review/audit.json").is_file())
                self.assertEqual(read_json(dest/"quality/admission-policy.json")["depth_quality"],"local_surface_quality_v1")

            # Both fresh SAM and a complete inference cache must trigger on
            # exactly the same class hypotheses. Do not rerun optical on views
            # that were deliberately skipped in the fresh callback.
            from cognitive_vln.pipeline.optical_branch import OpticalBranch
            optical_calls=[]
            class NoRiskWorker:
                def __init__(self,python,role,*a,**kw):
                    self.role=role
                    self.meta={"test":role}
                def __enter__(self):return self
                def __exit__(self,*a):pass
                def call(self,request):
                    if self.role!="optical-segmentation":
                        raise AssertionError("no-risk segment must not restore depth")
                    optical_calls.append(Path(request["image"]).resolve())
                    return {"regions":[],"foreground_pixels":0,"seconds":0.0}
            def optical_factory(*a,**kw):
                return OpticalBranch(*a,**kw,worker_factory=NoRiskWorker)
            def segment_mixed_hints(detector,request,cache,stats):
                if Path(request["image"]).parent.name=="f1":
                    stats["model_calls"]+=1
                    return {"class_agnostic":True,"detections":[],"raw_proposal_count":0}
                return segment(detector,request,cache,stats)
            opt_conf=copy.deepcopy(conf)
            opt_conf["mapping"]["optical_branch"]["enabled"]=True
            opt_path=root/"optical.json";write_json(opt_path,opt_conf)
            opt_fresh=root/"optical-fresh"
            opt_replay=root/"optical-replay"
            # Archived captures are 128px; the selected native/frozen RGB
            # is 648px and must reach BOTH the fresh and reused optical paths.
            frozen=root/"detector_rgb"
            for i in range(3):
                path=frozen/f"f{i}"/"front.jpg";path.parent.mkdir(parents=True)
                Image.new("RGB",(648,648),(30+i*40,100,120)).save(path)
            map_path=root/"map-dir"/"map.json";map_path.parent.mkdir()
            write_json(map_path,{"source":{"scene":conf["scene"],"scene_identity":{}},
                                 "frames":{f["id"]:f for f in frames}})
            expected=sorted((frozen/f"f{i}"/"front.jpg").resolve() for i in (0,2))
            opt_args=["--capture",str(capture),"--frozen-rgb",str(frozen),"--map",str(map_path),
                      "--config",str(opt_path),"--output",str(opt_fresh)]
            with patch("cognitive_vln.worker.ModelWorker",Qwen),patch.object(exp,"open_detector",open_mock),\
                 patch.object(exp,"cached_sam_detection",segment_mixed_hints),patch.object(exp,"annotate",annotate),\
                 patch.object(exp,"OpticalBranch",optical_factory):
                exp.main(opt_args)
                self.assertEqual(sorted(optical_calls),expected)
                optical_calls.clear()
                exp.main([*opt_args,"--output",str(opt_replay),"--reuse-inference",str(opt_fresh)])
                self.assertEqual(sorted(optical_calls),expected)
            for dest in (opt_fresh,opt_replay):
                opt=read_json(dest/"summary.json")["optical_branch"]
                self.assertEqual(opt["sam_views_considered"],3)
                self.assertEqual(opt["selected_views"],2)
                self.assertEqual(opt["skipped_no_core_views"],1)
                self.assertEqual(opt["risk_views"],0)
                rows=[json.loads(line) for line in (dest/"quality/optical_branch/views.jsonl").read_text().splitlines()]
                self.assertEqual([r["rgb_size"] for r in rows],[[648,648],[648,648]])
                self.assertEqual(sorted(Path(r["rgb_path"]) for r in rows),expected)
            fresh=(opt_fresh/"quality/optical_branch/triggers.jsonl").read_text()
            replay=(opt_replay/"quality/optical_branch/triggers.jsonl").read_text()
            self.assertEqual(fresh,replay)
            # Render-only must never run SAM, Qwen or optical restoration.
            def render_mock(imgs,frame,view,record):
                self.assertEqual(imgs.resolution,1008)
                path=imgs.output/"detector_rgb"/frame["id"]/f"{view}.jpg"
                path.parent.mkdir(parents=True,exist_ok=True)
                Image.new("RGB",(1008,1008)).save(path)
                return path
            render_out=root/"renders"
            with patch.object(exp.DetectorImages,"path",render_mock),\
                 patch.object(exp,"open_detector",side_effect=AssertionError("SAM started")),\
                 patch.object(exp,"OpticalBranch",side_effect=AssertionError("optical started")),\
                 patch("cognitive_vln.worker.ModelWorker",side_effect=AssertionError("Qwen started")):
                exp.main(["--capture",str(capture),"--map",str(map_path),"--output",str(render_out),
                          "--config",str(opt_path),"--render-only","--detector-rgb-resolution","1008"])
            rendered=read_json(render_out/"rendered-rgb.json")
            self.assertEqual(rendered["source"],"native_same_pose")
            self.assertEqual(len(rendered["views"]),3)
            self.assertTrue(all(r["width"]==r["height"]==1008 for r in rendered["views"].values()))
            self.assertFalse((render_out/"shared/inference.json").exists())



if __name__=="__main__":
    unittest.main()


"""Integration tests for the SAM -> Boxer -> frozen navigation map adapter."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
import json

from cognitive_vln.io import read_json, write_json
from cognitive_vln.v3 import boxer_mapping as bm
from cognitive_vln.v3.global_regions import apply_global_review
from math import dist
import numpy as np
from cognitive_vln.v2.geometry import Floor
from cognitive_vln.v2.semantic import LANDMARK_HIERARCHY_PROTOCOL
from cognitive_vln.v3.annotation import geometry_review_scopes

def fixture():
    # Four real navigable spaces, each with four geometry nodes. They share one
    # physical component; old arbitrary semantic borders are not constraints.
    nav=np.ones((16,4),dtype=bool)
    f=Floor(0,0.,.5,(0,0),nav,~nav,np.full(nav.shape,.5),nav)
    nodes={}; index={}; edges={}
    for x in (1,2,5,6,9,10,13,14):
        for z in (1,2):
            n=f"n{x:02}_{z}"
            nodes[n]=dict(cell=[x,z],position=f.xyz((x,z)),floor=0,clearance_m=.5,
                          adjacent=[],roles=["transit"],entities=[],evidence_refs=[])
            index[f"{n}:front"]=n
    for a,u in nodes.items():
        for b,v in nodes.items():
            x,z=u["cell"]; xx,zz=v["cell"]
            if a==b or not ((x==xx and abs(z-zz)==1) or (z==zz and abs(x-xx) in (1,3))):continue
            points=[u["position"],v["position"]]
            eid=f"{a}>{b}";u["adjacent"].append(eid)
            edges[eid]={"from":a,"to":b,"path":points,"length_m":dist(*points),"clearance_m":.5}
    scopes=geometry_review_scopes([f],nodes);sid=next(iter(scopes))
    scopes[sid]["evidence_refs"]=list(index)
    scoped={"source":{"scene":"fixture","landmark_hierarchy_protocol":LANDMARK_HIERARCHY_PROTOCOL},
            "geometry":{"nodes":nodes,"edges":edges},"floor_maps":[f.dictionary()],
            "settings":{"robot_clearance_m":.1},
            "semantic":{"regions":scopes,"entities":{},"relations":{}}}
    original=deepcopy(scoped)
    original["semantic"]["regions"]={"old_watershed_1":{},"old_watershed_2":{}}
    def leaf(name,smaller_x):
        return {"category":name,"features":[],"status":"confirmed",
                "evidence_refs":[r for r,n in index.items() if smaller_x<=nodes[n]["cell"][0]<=smaller_x+1]}
    children=[leaf("bedroom",1),leaf("bathroom",5),leaf("balcony",9)]
    suite={"category":"bedroom suite","features":[],"status":"confirmed",
           "evidence_refs":children[0]["evidence_refs"],"children":children}
    review={"scene":"fixture","scopes":{sid:{"regions":[suite,leaf("living room",13)]}}}
    return original,scoped,index,review,sid



class BoxerMappingTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        old, scoped, index, review, _=fixture()
        self.data=apply_global_review(old,scoped,review,list(index),index)
        self.data["frames"]={}
        for ref, node in index.items():
            fid, view=ref.split(":")
            pos=self.data["geometry"]["nodes"][node]["position"]
            cam={"position":[pos[0],pos[1]+1.25,pos[2]],"rotation_xyzw":[0,0,0,1],
                 "width":256,"height":256,"fx":128.,"fy":128.,"cx":127.5,"cy":127.5}
            self.data["frames"][fid]={"id":fid,"episode_id":"1","pose":{"position":pos},
               "views":{view:{"camera":cam,"depth":"not-present.npy","rgb":"not-present.jpg"}}}
        self.refs=list(index)[:2]
        self.data["source"]["scene_identity"]={"fixture":True}
        self.data["source"]["sam31_spatial_merge"]={"old":True}
        self.data["semantic"]["entities"]={"old":{"threshold":None,"status":"confirmed"}}
        self.detector={"backend":"sam31","prompt_classes":["piano"]}
        self.sampling={"selected_views":2,"detector_refs":self.refs}
        self.box={"id":"box00000","category":"piano","position":[.85,.5,.85],
                  "bounds_xyz":[[.6,0.,.6],[1.1,1.,1.1]],"confidence":.8,
                  "evidence_refs":sorted(self.refs),"support_count":2,
                  "source_queries":[[r,i,0] for i,r in enumerate(self.refs)],
                  "detector_label_votes":{"piano":2},
                  "size_xyz_obb_m":[.5,1.,.5],"corners_xyz":[[0.,0.,0.]]*8,
                  "rotation_xyzw":[0.,0.,0.,1.]}
        self.predictions=[{**self.box,"view":r,"job_index":i,"query_index":0,"accepted":True,
                          "box2d_xyxy_normalized":[.2,.2,.8,.8]} for i,r in enumerate(self.refs)]
        self.summary={"method":"official_boxer","runner":"run_boxer.py --cache2d --fuse","runner_executed":True,"upstream_revision":bm.REVISION,
                      "input":"raw_sam_rgbd","views":2,"view_refs":self.refs,"queries":2,"accepted_boxes":2,"fused_boxes":1}

    def write_results(self):
        write_json(self.root/"summary.json",self.summary)
        write_json(self.root/"fused_boxes.json",{"scene":"fixture","objects":[self.box]})
        write_json(self.root/"per_view_boxes.json",self.predictions)

    def test_replace_all_old_objects_preserve_physical_regions(self):
        self.write_results()
        old_regions={k:(v["category"],deepcopy(v["cells"])) for k,v in self.data["semantic"]["regions"].items()}
        old_nodes={k:deepcopy(v["position"]) for k,v in self.data["geometry"]["nodes"].items()}
        old_edges={k:deepcopy(v["path"]) for k,v in self.data["geometry"]["edges"].items()}
        result=bm.install_boxes(self.data,self.root,self.root,self.detector,self.sampling)
        self.assertEqual(set(result["semantic"]["entities"]),{"box00000"})
        obj=result["semantic"]["entities"]["box00000"]
        self.assertEqual(obj["boxer_obb"],self.box)
        self.assertEqual(obj["detector_evidence"]["tier"],"reliable")
        self.assertTrue(all("center_xyz" not in d["values"] and "polygon" not in d["values"] for d in obj["detections"]))
        self.assertNotIn("sam31_spatial_merge",result["source"])
        self.assertEqual(result["source"]["instance_fusion_protocol"],bm.PROTOCOL)
        self.assertEqual({k:(v["category"],v["cells"]) for k,v in result["semantic"]["regions"].items()},old_regions)
        self.assertTrue(all(result["geometry"]["nodes"][k]["position"]==v for k,v in old_nodes.items()))
        self.assertTrue(all(result["geometry"]["edges"][k]["path"]==v for k,v in old_edges.items()))
        self.assertTrue(result["region_connectivity_audit"]["connected"])

    def test_unreviewed_risk_and_single_view_are_not_promoted(self):
        self.box["category"]="chair"
        self.box["detector_label_votes"]={"chair":2}
        for pred in self.predictions:
            pred["category"]="chair"
        self.write_results()
        result=bm.install_boxes(self.data,self.root,self.root,self.detector,self.sampling)
        obj=result["semantic"]["entities"]["box00000"]
        self.assertEqual(obj["status"],"unconfirmed_detection")
        self.assertEqual(obj["detector_evidence"]["tier"],"candidate")

    def test_reviewed_single_view_label_correction_and_pending_retention(self):
        from cognitive_vln.v3.boxer_review import PROTOCOL
        from cognitive_vln.v2.landmark_tiers import gpt_visual_confirmation
        self.box.update(evidence_refs=[self.refs[0]], support_count=1,
                        source_queries=[self.box["source_queries"][0]],detector_label_votes={"piano":1})
        self.predictions=self.predictions[:1]
        self.summary.update(queries=1,accepted_boxes=1)
        self.write_results()
        verdict={"category":"tv stand","status":"confirmed","geometry":"supported",
                 "review_stage":"gpt","evidence_refs":[self.refs[0]]}
        audit={"protocol":PROTOCOL,"status":"completed","candidate_count":1,
               "counts":{"confirmed":1},"final":{"box00000":verdict}}
        result=bm.install_boxes(deepcopy(self.data),self.root,self.root,self.detector,self.sampling,review=audit)
        obj=result["semantic"]["entities"]["box00000"]
        self.assertEqual(obj["category"],"tv stand")
        self.assertEqual(obj["boxer_obb"]["category"],"piano")
        self.assertTrue(gpt_visual_confirmation(obj))
        self.assertEqual(result["source"]["object_review_mode"],"qwen_gpt")
        audit["final"]["box00000"]={**verdict,"status":"pending"}
        audit["counts"]={"pending":1}
        result=bm.install_boxes(deepcopy(self.data),self.root,self.root,self.detector,self.sampling,review=audit)
        self.assertFalse(result["semantic"]["entities"])
        self.assertEqual(result["semantic"]["boxer_nonadmitted_candidates"]["box00000"]["box"],self.box)

    def test_native_box_collection_without_masks(self):
        ref=self.refs[0]
        path=self.root/"native.jpg"
        cfg={"mapping":{"sam31_mode":"hybrid","boxer":{"sam_proposals":"boxes"}}}
        det={"category":"chair","confidence":.45,"box2d_xyxy_normalized":[.1,.2,.8,.9]}
        with patch.object(bm,"DetectorImages") as images, \
             patch.object(bm,"_prepare_detection_images",return_value={ref:str(path)}), \
             patch.object(bm,"open_detector") as workers, \
             patch.object(bm,"cached_sam_detection",return_value={"proposal_geometry":"box",
                    "segmentation_head_enabled":False,"detections":[det]}) as detect:
            images.return_value.__enter__.return_value.metadata.return_value={}
            images.return_value.__enter__.return_value.imgsz=1008
            workers.return_value.__enter__.return_value.meta={"weights":"sam3.1_multiplex.pt"}
            manifest, _, stats=bm.collect_sam(self.data,self.root,cfg,self.root,dense=False,cache=self.root/"cache")
        self.assertTrue(workers.call_args.kwargs["boxes_only"])
        self.assertNotIn("hybrid_auto_policy",detect.call_args.args[1])
        self.assertEqual(read_json(manifest)["rows"][ref]["response"]["detections"],[det])
        self.assertEqual(stats["proposals"],1)

    def test_invalid_provenance_rejected(self):
        self.box["source_queries"]=[self.box["source_queries"][0]]*2
        self.write_results()
        with self.assertRaisesRegex(ValueError,"provenance"):
            bm.install_boxes(self.data,self.root,self.root,self.detector,self.sampling)

    def test_rgb_only_never_becomes_production_map(self):
        self.summary["input"]="archived_raw_rgb_only"
        self.write_results()
        with self.assertRaisesRegex(ValueError,"native"):
            bm.install_boxes(self.data,self.root,self.root,self.detector,self.sampling)

    def test_sam_collection_keeps_unfiltered_proposals_and_rgb(self):
        from unittest.mock import patch
        from PIL import Image
        ref=self.refs[0]
        path=self.root/"exact-native.jpg"
        Image.new("RGB",(4,4)).save(path)
        cfg={"mapping":{"sam31_mode":"hybrid","detector_vocabulary_tier":"full"}}
        det={"category":"__sam_instance__","proposal_hint":"chair",
             "confidence":.9,"polygon":[[0,0],[1,0],[1,1]]}
        with patch.object(bm,"DetectorImages") as images, \
             patch.object(bm,"_prepare_detection_images",return_value={ref:str(path)}), \
             patch.object(bm,"open_detector") as workers, \
             patch.object(bm,"cached_sam_detection",return_value={"class_agnostic":True,
                 "detections":[det],"max_detections_excluded":[{**det,"confidence":.8}]}) as detect:
            images.return_value.__enter__.return_value.metadata.return_value={}
            images.return_value.__enter__.return_value.imgsz=1008
            workers.return_value.__enter__.return_value.meta={"weights":"sam3.1_multiplex.pt"}
            manifest, meta, stats=bm.collect_sam(self.data,self.root,cfg,self.root,dense=False,cache=self.root/"cache")
        actual=read_json(manifest)
        self.assertEqual(actual["images"][ref],str(path))
        self.assertEqual(len(actual["rows"][ref]["response"]["detections"]),2)
        self.assertEqual(bm.proposal(actual["rows"][ref]["response"]["detections"][0])["label"],"chair")
        self.assertIn("chair",meta["prompt_classes"])
        self.assertEqual(stats["proposals"],2)
        self.assertEqual(detect.call_args.args[1]["hybrid_auto_policy"],"never")

    def test_capture_split_gate(self):
        write_json(self.root/"frames.json",list(self.data["frames"].values()))
        write_json(self.root/"capture.json",{"scene":"fixture","scene_identity":{"fixture":True}})
        write_json(self.root/"split.json",{"mapping":[{"id":"1"}]})
        bm.validate_capture(self.data,self.root)
        write_json(self.root/"split.json",{"mapping":[{"id":"2"}]})
        with self.assertRaisesRegex(ValueError,"mapping-only"):
            bm.validate_capture(self.data,self.root)

    def test_stream_publish_happens_before_next_sam_inference(self):
        paths={ref:str(self.root/f"{i}.jpg") for i,ref in enumerate(self.refs)}
        cfg={"mapping":{"sam31_mode":"hybrid","detector_vocabulary_tier":"full"}}
        det={"category":"__sam_instance__","proposal_hint":"chair",
             "confidence":.9,"polygon":[[0,0],[1,0],[1,1]]}
        events=[]
        def detect(worker,request,cache,stats):
            events.append(("sam",request["image"]))
            return {"class_agnostic":True,"detections":[det]}
        with patch.object(bm,"DetectorImages") as images, \
             patch.object(bm,"_prepare_detection_images",return_value=paths), \
             patch.object(bm,"open_detector") as workers, \
             patch.object(bm,"cached_sam_detection",side_effect=detect):
            images.return_value.__enter__.return_value.metadata.return_value={}
            images.return_value.__enter__.return_value.imgsz=1008
            workers.return_value.__enter__.return_value.meta={"weights":"sam3.1_multiplex.pt"}
            bm.collect_sam(self.data,self.root,cfg,self.root,dense=False,cache=self.root/"cache",
                on_start=lambda paths,classes:events.append(("start",len(paths))),
                on_view=lambda ref,active:events.append(("publish",ref)))
        expected=[("start",2)]
        for ref,path in sorted(paths.items()):
            expected.extend([("sam",path),("publish",ref)])
        self.assertEqual(events,expected)

    def test_stream_worker_receives_each_row_and_waits_once(self):
        process=Mock()
        process.poll.return_value=None
        process.wait.side_effect=lambda *a,**kw: (setattr(process.poll,"return_value",0) or 0)
        process.stdin.closed=False
        process.stdin.close.side_effect=lambda: setattr(process.stdin,"closed",True)
        paths={ref:str(self.root/f"{i}.jpg") for i,ref in enumerate(self.refs)}
        def collect(*args, on_start, on_view, **kwargs):
            on_start(paths,["chair"])
            for ref in sorted(paths):
                on_view(ref,{"detections":[]})
            manifest=self.root/"inference.json"
            write_json(manifest,{"rows":{ref:{"response":{"detections":[]}} for ref in paths},"images":paths})
            return manifest,{"prompt_classes":["chair"]},{"selected_views":2,"sam_stage_seconds":.1}
        with patch.object(bm.subprocess,"Popen",return_value=process) as launch, \
             patch.object(bm,"collect_sam",side_effect=collect):
            bm.detection_and_boxes(self.data,self.root,{"mapping":{}},self.root,dense=False,cache=self.root/"cache")
        command = launch.call_args.args[0]
        self.assertIn("--stream-plan",command)
        for flag, expected in (("--thresh3d","0.25"),("--fusion-conf","0.4"),
                               ("--fusion-iou","0.3"),("--min-detections","1")):
            self.assertEqual(command[command.index(flag)+1],expected)
        self.assertEqual([json.loads(c.args[0])["ref"] for c in process.stdin.write.call_args_list],sorted(paths))
        process.wait.assert_called_once_with()
        process.terminate.assert_not_called()
        self.assertTrue(read_json(self.root/"pipeline_timing.json")["streaming"])

    def test_failed_sam_stops_boxer_without_serial_fallback(self):
        process=Mock()
        process.poll.return_value=None
        process.stdin.closed=False
        def collect(*args, on_start, **kwargs):
            on_start({self.refs[0]:"rgb.jpg"},["chair"])
            raise RuntimeError("SAM failed")
        with patch.object(bm.subprocess,"Popen",return_value=process), \
             patch.object(bm.subprocess,"run") as serial, \
             patch.object(bm,"collect_sam",side_effect=collect):
            with self.assertRaisesRegex(RuntimeError,"SAM failed"):
                bm.detection_and_boxes(self.data,self.root,{"mapping":{}},self.root,dense=False,cache=self.root/"cache")
        process.terminate.assert_called_once()
        process.wait.assert_called_once_with(timeout=5)
        serial.assert_not_called()
        self.assertFalse((self.root/"pipeline_timing.json").exists())

    def test_small_live_test_does_not_install_partial_map(self):
        capture=self.root/"capture"
        baseline=self.root/"baseline"/"map.json"
        output=self.root/"diagnostic"
        config=self.root/"config.json"
        ref_path=self.root/"refs.json"
        self.data["schema_version"]=7
        self.data["source"]["whole_map_review_mode"]="gpt"
        write_json(baseline,self.data)
        write_json(capture/"frames.json",list(self.data["frames"].values()))
        write_json(capture/"capture.json",{"scene":"fixture","scene_identity":{"fixture":True}})
        write_json(capture/"split.json",{"mapping":[{"id":"1"}]})
        write_json(capture/"config.json",{"mapping":{}})
        write_json(config,{"mapping":{"boxer":{"streaming":True}}})
        write_json(ref_path,self.refs)
        with patch.object(bm,"detection_and_boxes") as detect, \
             patch.object(bm,"run_and_install") as install:
            bm.replay_main(["--map",str(baseline),"--capture",str(capture),"--output",str(output),
                "--config",str(config),"--test-refs",str(ref_path),"--serial-boxer"])
        self.assertEqual(detect.call_args.kwargs["refs"],self.refs)
        self.assertEqual(detect.call_args.kwargs["cache"],output/"sam31-cache")
        self.assertFalse(detect.call_args.args[2]["mapping"]["boxer"]["streaming"])
        install.assert_not_called()
        self.assertFalse((output/"map.json").exists())

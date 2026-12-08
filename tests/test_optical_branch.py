"""CPU tests exercise real RGB-D projection/fusion with deterministic model stubs."""
import copy
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from cognitive_vln.pipeline.optical_branch import (OpticalBranch, OpticalBranchFailure,
    GEOMETRY_SOURCE, PROTOCOL, TRIGGER_POLICY, frozen_optical_path, publish_candidates, sam_core_hints, validate_config)
from cognitive_vln.pipeline.mask_graph_fusion import consolidate_mask_graph
from cognitive_vln.pipeline.world import World
from cognitive_vln.pipeline.surface_voxels import GRAPH_FIELD, GRAPH_VOXEL_M, decode_surface, voxel_centers
from cognitive_vln.sam31_detector import UNLABELED


def camera():
    return {"width":32,"height":32,"fx":32.,"fy":32.,"cx":15.5,"cy":15.5,
            "position":[0.,0.,0.],"rotation_xyzw":[0.,0.,0.,1.]}


class Worker:
    def __init__(self, role, calls, signal):
        self.role, self.calls, self.signal = role,calls,signal
        self.meta={"role":role}

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        pass

    def call(self, req):
        self.calls.append(self.role)
        if self.role=="optical-segmentation":
            self.signal.set()
            labels=np.zeros(req["depth_shape"],dtype=np.int32)
            if Path(req["image"]).name.startswith("empty"):
                np.save(req["mask_output"],labels)
                return {"regions":[],"foreground_pixels":0,"seconds":0.1}
            labels[4:28,4:28]=1
            labels[12:20,12:20]=0
            np.save(req["mask_output"],labels)
            return {"regions":[{"component":1,"polygon":[[4/31,4/31],[27/31,4/31],
                         [27/31,27/31],[4/31,27/31]],"confidence":.95,"pixels":int(labels.sum())}],
                    "foreground_pixels":int(labels.sum()),"seconds":.1}
        depth=np.load(req["raw_depth"],allow_pickle=False)
        np.save(req["depth_output"],np.full_like(depth,2))
        return {"seconds":.2}


class OpticalBranchTests(unittest.TestCase):
    def test_private_world_exact_mask_and_risk_only_restore(self):
        mapping={"cell_m":.20,"floor_bin_m":.7,"optical_branch":{"enabled":True,
            "segmentation":{"python":"fake","repo":"fake","weights":"fake"},
            "depth":{"python":"fake","repo":"fake","weights":"fake"}}}
        sensors={"radius_m":.1,"depth_max_m":10.}
        calls=[];signal=threading.Event()
        factory=lambda python,role,*args,**kwargs: Worker(role,calls,signal)
        with tempfile.TemporaryDirectory() as dest:
            root=Path(dest)
            image=root/"risk.png";empty=root/"empty.png"
            Image.new("RGB",(32,32)).save(image);Image.new("RGB",(32,32)).save(empty)
            original=np.full((32,32),4,dtype=np.float32)
            ordinary=World("scene",mapping,sensors)
            core_response={"detections":[{"category":UNLABELED,"proposal_hint":"table"}]}
            with OpticalBranch("scene",mapping,sensors,root,worker_factory=factory) as branch:
                self.assertFalse(branch.submit("f0:front",image,
                    lambda: self.fail("skipped view must not load depth"),camera(),
                    sam_response={"detections":[{"category":UNLABELED,"proposal_hint":"bottle"}]}))
                self.assertEqual(calls,[])
                self.assertTrue(branch.submit("f1:front",image,original,camera(),sam_response=core_response))
                self.assertTrue(signal.wait(2),"optical inference did not start independently")
                ordinary.detect({"detections":[{"category":UNLABELED,"confidence":.9,
                    "polygon":[[.1,.1],[.9,.1],[.9,.9],[.1,.9]]}]},
                    "f1:front",original,camera(),None,rgb_size=(32,32))
                branch.submit("f2:front",image,original,camera(),sam_response=core_response)
                branch.submit("f3:front",empty,original,camera(),sam_response=core_response)
                branch.drain()
                self.assertEqual(calls,["optical-segmentation","optical-depth",
                    "optical-segmentation","optical-depth","optical-segmentation"])
                self.assertTrue(np.all(original==4))
                self.assertEqual(len(ordinary.entities),1)
                self.assertEqual(len(branch.world.entities),2)
                for row in branch.world.entities.values():
                    obs=row["attributes"][0]["values"]
                    self.assertEqual(obs["mask_pixels"],24*24-8*8)
                    self.assertEqual(obs["geometry_source"],GEOMETRY_SOURCE)
                    xyz=voxel_centers(decode_surface(obs[GRAPH_FIELD]),GRAPH_VOXEL_M)
                    self.assertTrue(np.all(np.abs(xyz[:,2]+2)<.03))
                    self.assertTrue(np.all(np.linalg.norm(xyz[:,:2],axis=1)>.15))
                normal_copy=copy.deepcopy(ordinary.entities)
                manifest=branch.freeze({"mapping":{"semantic_evidence_workers":1}},
                    {"scene":"scene","identity":"test"})
                self.assertEqual(manifest["path"],"optical_branch/frozen_instances.json")
                from cognitive_vln.v3.instance_labeler import load_frozen
                frozen=load_frozen(root/manifest["path"],identity={"scene":"scene","identity":"test"})
                self.assertEqual(len(frozen["instances"]),1)
                self.assertEqual(frozen["metadata"]["geometry_source"],GEOMETRY_SOURCE)
                report=frozen["metadata"]["report"]
                self.assertEqual(report["trigger_policy"],TRIGGER_POLICY)
                self.assertEqual(report["sam_views_considered"],4)
                self.assertEqual(report["selected_views"],3)
                self.assertEqual(report["skipped_no_core_views"],1)
                decisions=[json.loads(line) for line in (root/"optical_branch/triggers.jsonl").read_text().splitlines()]
                self.assertEqual([r["status"] for r in decisions],["skipped_no_core","submitted","submitted","submitted"])
                self.assertEqual(decisions[1]["core_hints"],["table"])
                self.assertEqual(len(branch.world.entities),1)
                self.assertEqual(ordinary.entities,normal_copy)
                self.assertTrue(next(iter(branch.world.entities)).startswith("optical_s"))
                a=np.load(root/"optical_branch/risk_views/000000.npz")
                self.assertTrue(np.all(a["depth"][a["labels"]==0]==0))

    def test_sam_core_hints_cover_hybrid_alternatives_and_display_cap(self):
        from cognitive_vln.v2.object_vocabulary import sam31_mapping_detections
        # The glass/mirror mask could be depth-invalid; the optical gate only
        # sees 2D SAM hypotheses, including suppressed prompt alternatives.
        response={"class_agnostic":True,"detections":[
            {"category":UNLABELED,"proposal_hint":"bottle"},
            {"category":UNLABELED,"proposal_hint":"vase",
             "proposal_alternatives":[{"category":"mirror","confidence":.6}]},
            {"category":UNLABELED,"proposal_source":"automatic"}],
            "max_detections_excluded":[{"category":UNLABELED,"proposal_hint":"chair"}]}
        active,_=sam31_mapping_detections(response,[])
        self.assertEqual(sam_core_hints(active),["chair","mirror","vase"])
        self.assertEqual(sam_core_hints({"detections":[{"category":"bottle"},{"category":UNLABELED}]}),[])
        self.assertEqual(sam_core_hints({"detections":[{"category":"wall lamp"}]}),["wall lamp"])

    def test_no_core_views_freeze_without_optical_inference(self):
        mapping={"cell_m":.20,"floor_bin_m":.7,"optical_branch":{"enabled":True,
            "segmentation":{"python":"fake","repo":"fake","weights":"fake"},
            "depth":{"python":"fake","repo":"fake","weights":"fake"}}}
        sensors={"radius_m":.1,"depth_max_m":10.}
        calls=[];signal=threading.Event()
        factory=lambda python,role,*args,**kwargs: Worker(role,calls,signal)
        with tempfile.TemporaryDirectory() as dest:
            with OpticalBranch("scene",mapping,sensors,dest,worker_factory=factory) as branch:
                self.assertFalse(branch.submit("v",Path(dest)/"missing.png",
                    lambda: self.fail("must not load skipped depth"),camera(),sam_response={"detections":[]}))
                with self.assertRaises(OpticalBranchFailure):
                    branch.submit("v",Path(dest)/"missing.png",None,camera(),sam_response={"detections":[]})
                path=branch.freeze({"mapping":{"semantic_evidence_workers":1}},{"scene":"test"})
                frozen=json.loads((Path(dest)/path["path"]).read_text())
                self.assertEqual(frozen["instances"],{})
                self.assertEqual(frozen["metadata"]["report"]["skipped_no_core_views"],1)
                self.assertEqual(calls,[])

    def test_automatic_only_mode_rejected(self):
        mapping={"sam31_mode":"automatic","optical_branch":{"enabled":True}}
        with self.assertRaisesRegex(ValueError,"hybrid SAM"):
            validate_config(mapping,{"instance_labeling":{"strategy":"landmark"}},True)

    def test_publish_only_gpt_verified_core_and_never_change_normal(self):
        normal={"s00001":{"category":"mirror","position":[0,0,0]}}
        before=copy.deepcopy(normal)
        def reviewed(category, verified=True):
            return {"category":category,"views":["v"],"gpt_object_review":"confirmed" if verified else None,
                "vlm_annotation":{"status":"confirmed","review_stage":"gpt",
                    "evidence_refs":["v"],"requires_external_review":False,"issues":[],"suspect_refs":[]}}
        candidates={"optical_s00000":reviewed("mirror"),
            "optical_s00001":reviewed("table"),"optical_s00002":reviewed("bottle"),
            "optical_s00003":reviewed("table",False)}
        report=publish_candidates(normal,candidates,core=lambda c:c in {"mirror","table"},
            trusted=lambda r:True,covered=lambda eid,row,*args:["s00001"] if row["category"]=="mirror" else [])
        self.assertEqual(report["published"],["optical_s00001"])
        self.assertEqual(report["non_core"],["optical_s00002"])
        self.assertEqual(report["unverified"],["optical_s00003"])
        self.assertEqual(report["covered"][0]["normal_ids"],["s00001"])
        self.assertEqual(normal["s00001"],before["s00001"])

    def test_frozen_replay_requires_matching_optical_artifact(self):
        with self.assertRaises(ValueError):
            frozen_optical_path("frozen_instances.json",{"metadata":{}},True)
        manifest={"metadata":{"optical_branch":{"protocol":PROTOCOL,"path":"optical_branch/frozen_instances.json"}}}
        old={"metadata":{"optical_branch":{"protocol":"independent_optical_landmarks_v1","path":"optical_branch/frozen_instances.json"}}}
        with self.assertRaisesRegex(ValueError,"predates"):
            frozen_optical_path("frozen_instances.json",old,True)
        self.assertIsNone(frozen_optical_path("frozen_instances.json",manifest,False))
        self.assertEqual(frozen_optical_path("frozen_instances.json",manifest,True).name,"frozen_instances.json")

    def test_missing_optical_compatible_review_strategy_fails(self):
        with self.assertRaises(ValueError):
            validate_config({"optical_branch":{"enabled":True}},{"instance_labeling":{"strategy":"single_pass"}},True)

if __name__ == "__main__":
    unittest.main()

"""Acquisition is online, source-independent, sparse, replayable and unbounded."""
import tempfile
from collections import Counter
from pathlib import Path
from unittest import TestCase

import numpy as np
from PIL import Image

from cognitive_vln.io import read_json
from cognitive_vln.mapping.build import load_depth
from cognitive_vln.mapping.manual import Recorder
from cognitive_vln.mapping.fusion_checkpoint import validate_aliases
from cognitive_vln.mapping.original_photos import semantic_views, semantic_frames, OriginalPhotos
from cognitive_vln.semantic.adaptive_keyframes import AdaptiveCoverageAcquisition, PROTOCOL
from cognitive_vln.semantic.coverage_acquisition import acquisition_decision
from test_waypoint_navigation import Sim


class AdaptiveKeyframes(TestCase):
    def setUp(self):
        self.cfg=read_json("configs/main.json")
        self.cfg["mapping"]["coverage_acquisition"]["window_poses"]=3
        self.cfg["mapping"]["coverage_acquisition"]["independent_source_ledgers"]=False
        self.cfg["mapping"]["coverage_acquisition"]["native_supplement_min_gain"]=None
        self.depth=np.full((32,32),2.,np.float32)
        self.rgb=np.zeros((32,32,3),np.uint8)

    def test_window_removes_identical_views_no_forced_probe(self):
        sim=Sim([0,0,0])
        s=AdaptiveCoverageAcquisition(self.cfg["mapping"])
        panel=(sim.camera("front"),self.depth,self.rgb)
        decisions=s.select_panorama({str(i):panel for i in range(40)})
        self.assertEqual(sum(d["selected"] for d in decisions.values()),1)
        for _ in range(15):
            self.assertFalse(s.select(*panel)["selected"])
        self.assertEqual(s.report()["selected_views"],1)

    def test_more_than_300_novel_views_can_be_acquired(self):
        sim=Sim([0,0,0])
        s=AdaptiveCoverageAcquisition(self.cfg["mapping"])
        for i in range(305):
            sim.p[0]=i*10.
            self.assertTrue(s.select(sim.camera("front"),self.depth,self.rgb)["selected"])
        self.assertEqual(s.report()["selected_views"],305)

    def test_independent_direction_and_new_area(self):
        sim=Sim([0,0,0])
        s=AdaptiveCoverageAcquisition(self.cfg["mapping"])
        self.assertTrue(s.select(sim.camera("front"),self.depth,self.rgb)["selected"])
        # A new region cannot be suppressed by previous visits.
        sim.p[0]=10.
        self.assertTrue(s.select(sim.camera("front"),self.depth,self.rgb)["selected"])
        self.assertFalse(s.select(sim.camera("front"),self.depth,self.rgb)["selected"])
        self.assertEqual(s.report()["observed_surface_coverage"],1.)

    def test_invalid_depth_uses_rgb_only_evidence_no_fake_voxels(self):
        sim=Sim([0,0,0])
        s=AdaptiveCoverageAcquisition(self.cfg["mapping"])
        d=np.zeros_like(self.depth)
        self.assertTrue(s.select(sim.camera("front"),d,self.rgb)["selected"])
        self.assertFalse(s.select(sim.camera("front"),d,self.rgb)["selected"])
        self.assertTrue(s.select(sim.camera("front"),d,np.full_like(self.rgb,255))["selected"])
        self.assertEqual(s.report()["covered_surface_voxels"],0)

    def test_recorder_preserves_raw_rgb_but_h3_controls_semantic_selection_and_aliases(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            sim=Sim([0,0,0])
            rec=Recorder(root,sim,self.cfg)
            sim.obs={"rgb":self.rgb,"depth":self.depth}
            first=rec.save(sim.obs,"one","forward")
            self.assertEqual(len(list(root.rglob("*.jpg"))),1)
            # Simulate a second episode observing exactly the same pixels.
            second=rec.save(sim.obs,"two","forward")
            rec.flush_semantic_photos()
            self.assertEqual(len(list(root.rglob("*.npz"))),2)
            self.assertEqual(len(list(root.rglob("*.jpg"))),2)
            self.assertEqual(rec.capture_rgb_report()["semantic_rgb_views"],1)
            rejected=next(f for f in rec.frames if not f["semantic_acquisition"]["front"]["selected"])
            self.assertEqual(rejected["views"]["front"]["rgb_role"],"raw_observation")
            self.assertIsNone(acquisition_decision(rejected,"front",dense=True))
            self.assertEqual(list(semantic_views(rejected)),[])
            # If GPT later visits this exact pose, preserve its visual evidence
            # without changing the semantic acquisition result.
            rec.save(sim.obs,rejected["episode_id"],"decision")
            self.assertTrue((root/rejected["views"]["front"]["rgb"]).is_file())
            self.assertEqual(rejected["views"]["front"]["rgb_role"],"navigation_evidence")
            self.assertFalse(acquisition_decision(rejected,"front")["selected"])
            validate_aliases(rec.frames)
            restored=AdaptiveCoverageAcquisition(self.cfg["mapping"])
            restored.restore(rec.frames,root,load_depth)
            self.assertEqual(restored.report(),rec.photo_sampler.report())
            self.assertEqual(restored.select(sim.camera("front"),self.depth,self.rgb),
                             rec.photo_sampler.select(sim.camera("front"),self.depth,self.rgb))

    def test_independent_source_ledgers_preserve_simulator_baseline_and_resume(self):
        self.cfg["mapping"]["coverage_acquisition"]["independent_source_ledgers"]=True
        sampler=AdaptiveCoverageAcquisition(self.cfg["mapping"])
        sim=Sim([0,0,0])
        panel=(sim.camera("front"),self.depth,self.rgb)
        features=sampler._features(*panel)
        decisions=sampler.select_source_preserving({"sim":panel},{"real":features,"redundant":features})
        self.assertTrue(decisions["sim"]["selected"])
        originals=[key for key in ("real","redundant") if decisions[key]["selected"]]
        self.assertEqual(len(originals),1)
        self.assertEqual(sampler.report()["selected_views"],2)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            Image.fromarray(self.rgb).save(root/"rgb.jpg")
            np.savez_compressed(root/"depth.npz",depth=self.depth)
            record={"rgb":"rgb.jpg","depth":"depth.npz","camera":panel[0]}
            frame={"views":{"sim":record},"semantic_acquisition":{"sim":decisions["sim"]},
                   "original_acquisition":{k:decisions[k] for k in ("real","redundant")},
                   "original_views":{originals[0]:record}}
            restored=AdaptiveCoverageAcquisition(self.cfg["mapping"])
            restored.restore([frame],root,load_depth)
            self.assertEqual(restored.report(),sampler.report())
            self.assertEqual(restored.select_source_preserving({"sim":panel},{"real":features}),
                             sampler.select_source_preserving({"sim":panel},{"real":features}))

    def test_local_weak_depth_keeps_small_novel_patch_and_rejects_repeat(self):
        self.cfg["mapping"]["coverage_acquisition"]["protect_local_weak_depth"]=True
        s=AdaptiveCoverageAcquisition(self.cfg["mapping"])
        sim=Sim([0,0,0])
        d=self.depth.copy()
        d[:6,:6]=0.
        rgb=self.rgb.copy()
        self.assertTrue(s.select(sim.camera("front"),d,rgb)["selected"])
        self.assertFalse(s.select(sim.camera("front"),d,rgb)["selected"])
        changed=rgb.copy()
        changed[:6,:6]=255
        decision=s.select(sim.camera("front"),d,changed)
        self.assertTrue(decision["selected"])
        self.assertEqual(decision["reason"],"local_weak_depth_novel")
        self.assertGreater(decision["valid_depth_fraction"],.85)
        self.assertFalse(s.select(sim.camera("front"),d,changed)["selected"])

    def test_original_priority_then_simulator_complement(self):
        sim=Sim([0,0,0])
        sampler=AdaptiveCoverageAcquisition(self.cfg["mapping"])
        panel=(sim.camera("front"),self.depth,self.rgb)
        sim.p[0]=10.
        complementary=(sim.camera("front"),self.depth,self.rgb)
        decisions=sampler.select_panorama(
            {"a_simulator":panel,"b_complement":complementary},
            preferred={"z_original"},
            prepared_features={"z_original":sampler._features(*panel)})
        self.assertTrue(decisions["z_original"]["selected"])
        self.assertFalse(decisions["a_simulator"]["selected"])
        self.assertTrue(decisions["b_complement"]["selected"])
        self.assertLess(decisions["z_original"]["selection_order"],
                        decisions["b_complement"]["selection_order"])

    def test_original_lookup_before_pruning_unique_across_windows_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            sim=Sim([0,0,0])
            rec=Recorder(root,sim,self.cfg)
            native=root/"native.jpg"
            Image.fromarray(self.rgb).save(native)
            camera=sim.camera("front")
            depth=self.depth
            class Photos:
                def __init__(self):
                    self.calls=[]
                    self.saved={}
                    self.stats=Counter()
                    self.status="available"
                    self.rows=[{"rgb":native,"camera":camera}]
                def candidates(self,cam,dep,*,novel_only):
                    self.calls.append(cam)
                    return [] if "native" in self.saved else [
                        {"photo_id":"native","index":0,"rank":(1,)}]
                def depth(self,index):
                    return depth
                def materialize(self,match,*,replace):
                    self.assert_unused = not replace
                    dep=root/"native.npz"
                    np.savez_compressed(dep,depth=depth)
                    row={"photo_id":"native","source":"matterport3d_original_rgbd",
                         "rgb":"native.jpg","depth":"native.npz","camera":camera,
                         "replaces_simulator":False}
                    self.saved["native"]=row
                    return dict(row)
            photos=Photos()
            rec.original_photos=photos
            sim.obs={"rgb":self.rgb,"depth":self.depth}
            rec.save(sim.obs,"one","forward")
            rec.save(sim.obs,"two","forward")
            self.assertFalse(photos.calls)
            rec.flush_semantic_photos()
            self.assertEqual(len(photos.calls),2)
            self.assertEqual(photos.stats["online_original_window_duplicate_matches"],1)
            self.assertEqual(photos.stats["online_original_selected"],1)
            self.assertTrue(photos.assert_unused)
            self.assertFalse(any(f["semantic_acquisition"]["front"]["selected"]
                                 for f in rec.frames))
            self.assertEqual(rec.capture_rgb_report()["original_semantic_rgb_views"],1)
            rec.save(sim.obs,"three","forward")
            rec.flush_semantic_photos()
            self.assertEqual(len(photos.calls),3)
            self.assertEqual(photos.stats["online_original_selected"],1)
            self.assertEqual(sum(len(f.get("original_views",{})) for f in rec.frames),1)
            overlay=semantic_frames(rec.frames)
            originals=[v for frame in overlay.values() for v in frame["views"].values()
                       if v.get("source")=="matterport3d_original_rgbd"]
            self.assertEqual(len(originals),1)
            restored=AdaptiveCoverageAcquisition(self.cfg["mapping"])
            restored.restore(rec.frames,root,load_depth)
            self.assertEqual(restored.report(),rec.photo_sampler.report())
            catalog=OriginalPhotos({"original_photos":{"enabled":False}},root/"test.glb",root)
            catalog.restore(rec.frames)
            self.assertEqual(set(catalog.saved),{"native"})

    def test_rejected_original_observed_ledger_restores_without_rgb(self):
        sim=Sim([0,0,0])
        sampler=AdaptiveCoverageAcquisition(self.cfg["mapping"])
        panel=(sim.camera("front"),self.depth,self.rgb)
        decisions=sampler.select_panorama({"sim":panel,"a":panel,"b":panel},
                                          preferred={"a","b"})
        self.assertTrue(decisions["a"]["selected"])
        self.assertFalse(decisions["b"]["selected"])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            Image.fromarray(self.rgb).save(root/"native.jpg")
            np.savez_compressed(root/"native.npz",depth=self.depth)
            frame={"views":{"sim":{"depth":"native.npz","camera":panel[0]}},
                   "semantic_acquisition":{"sim":decisions["sim"]},
                   "original_acquisition":{k:decisions[k] for k in ("a","b")},
                   "original_views":{"a":{"rgb":"native.jpg","depth":"native.npz",
                                           "camera":panel[0]}}}
            restored=AdaptiveCoverageAcquisition(self.cfg["mapping"])
            restored.restore([frame],root,load_depth)
            self.assertEqual(restored.report(),sampler.report())



    def test_native_only_surface_cannot_expand_target(self):
        sampler=AdaptiveCoverageAcquisition(self.cfg["mapping"])
        def feat(keys):
            n=len(keys)
            return {"keys":keys,"weights":np.ones(n),"rays":np.tile([0.,0.,1.],(n,1)),
                    "position":np.zeros(3),"rotation":np.array([0.,0.,0.,1.]),
                    "valid_fraction":1.,"appearance":np.zeros((8,8,3))}
        target=[(i,0,0) for i in range(10)]
        outside=[(i,100,0) for i in range(100)]
        decisions=sampler.select_panorama({},preferred={"real"},
            prepared_features={"sim":feat(target),"real":feat(outside)})
        self.assertTrue(decisions["sim"]["selected"])
        self.assertFalse(decisions["real"]["selected"])
        self.assertEqual(decisions["real"]["target_observed_voxels"],0)
        self.assertEqual(decisions["real"]["outside_target_voxels"],100)
        self.assertEqual(len(sampler.first),10)

    def test_coverage_efficiency_beats_source_priority(self):
        sampler=AdaptiveCoverageAcquisition(self.cfg["mapping"])
        def feat(keys):
            n=len(keys)
            return {"keys":keys,"weights":np.ones(n),"rays":np.tile([0.,0.,1.],(n,1)),
                    "position":np.zeros(3),"rotation":np.array([0.,0.,0.,1.]),
                    "valid_fraction":1.,"appearance":np.zeros((8,8,3))}
        target=[(i,0,0) for i in range(10)]
        decisions=sampler.select_panorama({},preferred={"real_a","real_b"},
            prepared_features={"sim":feat(target),"real_a":feat(target[:5]),
                               "real_b":feat(target[5:])})
        self.assertTrue(decisions["sim"]["selected"])
        self.assertFalse(decisions["real_a"]["selected"])
        self.assertFalse(decisions["real_b"]["selected"])

    def test_native_supplement_does_not_force_outside_robot_target(self):
        mapping=self.cfg["mapping"]
        mapping["coverage_acquisition"].update(independent_source_ledgers=True,
            native_supplement_min_gain=.35)
        s=AdaptiveCoverageAcquisition(mapping)
        panel=(Sim([0,0,0]).camera("front"),self.depth,self.rgb)
        f=s._features(*panel)
        outside={**f,"keys":[(x,y+1000,z) for x,y,z in f["keys"]]}
        d=s.select_source_preserving({"sim":panel},{"real":f,"outside":outside})
        self.assertTrue(d["sim"]["selected"])
        self.assertTrue(d["real"]["selected"])
        self.assertFalse(d["outside"]["selected"])
        self.assertEqual(d["outside"]["target_observed_voxels"],0)
        self.assertFalse(s.select_source_preserving({"sim":panel},{"repeat":f})["repeat"]["selected"])

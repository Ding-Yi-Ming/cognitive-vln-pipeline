"""Regression tests for lossless caching/route fast paths; no GPU required."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from cognitive_vln.io import read_json, write_json
from cognitive_vln.mapping.geometry import Fusion
from cognitive_vln.mapping.fusion_checkpoint import (save_checkpoint, load_checkpoint,
                                               validate_aliases)
from cognitive_vln.mapping.manual import Recorder
from test_waypoint_navigation import Sim, points


class MappingPerformance(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.cfg=read_json("configs/main.json")
        self.cfg["mapping"]["robot_clearance_m"]=.1
        self.cfg["mapping"]["route_survey"]["enabled"]=False

    def test_dirty_layer_cache_matches_full_rebuild_and_invalidates_overlap(self):
        f=Fusion(.1,.1,0)
        f.observe_points(points(0,10,0,10),[.5,.6,.5],[.5,0,.5],source="ground_depth",raycast=False)
        f.observe_points(points(20,30,20,30,2.),[2.5,2.6,2.5],[2.5,2,2.5],
                         source="ground_depth",raycast=False)
        before=f.finalize(incremental=True)
        f.observe_points(points(1,5,1,5,.5),[.5,.6,.5],[.5,0,.5],source="lidar",raycast=False)
        after=f.finalize(incremental=True)
        self.assertIs(before[1],after[1])
        self.assertIsNot(before[0],after[0])
        reference=f.finalize()
        self.assertEqual([r.dictionary() for r in after],[r.dictionary() for r in reference])
        # New returns in a previously separate height layer may affect an
        # overlapping layer's support even when no pose in it was visited.
        f.observe_points(points(20,23,20,23,2.4),[2.5,.6,2.5],[2.5,0,2.5],
                         source="lidar",raycast=False)
        overlap=f.finalize(incremental=True)
        self.assertIsNot(reference[1],overlap[1])
        self.assertEqual([r.dictionary() for r in overlap],[r.dictionary() for r in f.finalize()])

    def test_checkpoint_roundtrip_and_changed_evidence_rejected(self):
        sim=Sim([.55,0,2.55])
        sim.obs["mapping_clouds"]=[{"source":"ground_depth","origin":[.55,.6,2.55],
                                   "points":points(0,11,0,30)}]
        rec=Recorder(self.root,sim,self.cfg)
        rec.integrate(sim.obs)
        rec.save(sim.obs,"task","decision")
        # Include collision, missing-ground and semantic hazard accumulators.
        rec.fusion.collision_target(sim.pose())
        row=rec.fusion.floor(0)
        row["missing_ground"].confirmed[(2,2)]=0.
        row["missing_ground"].first[(2,3)]=(np.array([.55,.6,2.55]),0.)
        row["missing_ground"].region[(3,2)].add(0.)
        rec.fusion.hazards.votes[0]["glass"][(3,5)]["f00000:front"]=(.55,1.25,2.55)
        rec.fusion.hazards._confirmed[0]["glass"].add((3,5))
        write_json(self.root/"frames.json",rec.frames)
        (self.root/"teacher_trajectories.jsonl").write_text(json.dumps({"steps":sim.steps})+"\n")
        identity={"scene_asset_sha256":"synthetic"}
        save_checkpoint(self.root,self.cfg,identity,rec.frames,rec.fusion)
        loaded=load_checkpoint(self.root,self.cfg,identity,rec.frames)
        self.assertIsNotNone(loaded)
        self.assertEqual([r.dictionary() for r in loaded.finalize()],
                         [r.dictionary() for r in rec.fusion.finalize()])
        self.assertEqual(loaded.elevation.columns,rec.fusion.elevation.columns)
        self.assertEqual(loaded.hazards.votes,rec.fusion.hazards.votes)
        self.assertIsNone(load_checkpoint(self.root,self.cfg,{"scene":"other"},rec.frames))
        raw=self.root/rec.frames[0]["views"]["front"]["depth"]
        raw.write_bytes(raw.read_bytes()+b"x")
        self.assertIsNone(load_checkpoint(self.root,self.cfg,identity,rec.frames))

    def test_same_pose_dedup_and_changed_depth_never_skipped(self):
        sim=Sim([.55,0,2.55]); rec=Recorder(self.root,sim,self.cfg)
        original=rec.save(sim.obs,"task","decision")
        self.assertEqual(rec.save(sim.obs,"task","task_end"),original)
        obs,done=rec.turn(sim.obs,"task",90)
        self.assertTrue(done)
        self.assertEqual(len(sim.steps),7)
        self.assertEqual(len(rec.frames),2)
        rec.turn(obs,"task",-90)
        alias=rec.frames[-1]
        self.assertEqual(alias["geometry_reused_from"],original)
        validate_aliases(rec.frames)
        sim.obs["depth"]=np.ones((32,32))
        updated=rec.save(sim.obs,"task","decision")
        self.assertNotEqual(updated,original)
        self.assertNotIn("geometry_reused_from",rec.frames[-1])
        bad=[*rec.frames[:-2],{**alias,"episode_id":"other"}]
        with self.assertRaises(ValueError):
            validate_aliases(bad)

    def test_flat_guard_skips_elevation_but_does_not_skip_obstacle(self):
        sim=Sim([.55,0,2.55]); rec=Recorder(self.root,sim,self.cfg)
        rec.fusion.observe_points(points(0,11,0,30),[.55,.6,2.55],sim.p,
                                  source="ground_depth",raycast=False)
        rec.sync_grid()
        target=sim.p+[0,0,-.25]
        with patch.object(rec,"elevated_step",side_effect=AssertionError("flat route used stair search")):
            self.assertIsNone(rec.forward_guard(sim.p,target))
        rec.fusion.observe_points(points(0,11,22,24,.5),[.55,.6,2.55],sim.p,
                                  source="lidar",raycast=False)
        rec.sync_grid()
        self.assertIsNotNone(rec.forward_guard(sim.p,target))


if __name__=="__main__":
    unittest.main()

"""Stair and drop regressions with measured XYZ and native action feedback."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from cognitive_vln.io import read_json
from cognitive_vln.mapping.elevation import ElevationEvidence, walked_transition
from cognitive_vln.mapping.geometry import Floor, Fusion
from cognitive_vln.mapping.coverage import assess
from cognitive_vln.mapping.frontier import automatic_global_choice
from cognitive_vln.mapping.manual import Recorder
from cognitive_vln.reasoning.navigation import Motor, Planner
from types import SimpleNamespace
from cognitive_vln.pipeline.world import Grid
from test_waypoint_navigation import Sim


def cloud(height):
    return np.array([[x*.1+.05,height(z*.1+.05),z*.1+.05]
                     for x in range(-6,7) for z in range(-26,13)])


class StairSim(Sim):
    def __init__(self,p,height):
        super().__init__(p)
        self.height=height

    def step(self,action):
        if action!="move_forward":
            return super().step(action)
        self.p+=self.forward()*.25
        self.p[1]=self.height(self.p[2])
        self.steps.append({**self.pose(),"action":action,"collided":False})
        return self.obs


class StairNavigation(unittest.TestCase):
    def setUp(self):
        self.folder=TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.cfg=read_json("configs/main.json")
        self.cfg["mapping"]["robot_clearance_m"]=.1
        self.cfg["mapping"]["route_survey"]["enabled"]=False

    def test_step_up_down_and_reject_large_or_unsupported_changes(self):
        for rise in (.15,-.15,.20,-.20,.35,-.65):
            evidence=ElevationEvidence(.1,.1,1.5)
            evidence.observe(cloud(lambda z: 0 if z>=0 else rise))
            path=evidence.step([.05,0,.15],[.05,0,-.10],lambda _:False)
            if abs(rise)<=.20:
                self.assertIsNotNone(path,rise)
                self.assertAlmostEqual(path[-1][1],rise)
            else:
                self.assertIsNone(path,rise)
        # An apparent wall line or missing floor is not a tread.
        terrain=ElevationEvidence(.1,.1,1.5)
        terrain.observe(cloud(lambda z:0)[cloud(lambda z:0)[:,2]>=0])
        terrain.observe(np.array([[x*.1+.05,.15,-.05] for x in range(-6,7)]))
        self.assertIsNone(terrain.step([.05,0,.15],[.05,0,-.10],lambda _:False))

    def recorder(self,height,start):
        sim=StairSim(start,height)
        root=Path(self.folder.name)/str(len(list(Path(self.folder.name).iterdir())))
        rec=Recorder(root,sim,self.cfg)
        rec.fusion.observe_points(cloud(height),[0,.6,0],start,raycast=False,source="ground_depth")
        rec.integrate(sim.obs)
        rec.save(sim.obs,"stairs","decision")
        return rec

    def test_hazards_and_lidar_obstacles_veto_stair_exception(self):
        rec=self.recorder(lambda z:.15 if z<0 else 0,[.05,0,.15])
        self.assertEqual(rec.options().get("+0"),1)
        # Explicit hazard from existing layer must veto even if elevated support exists.
        h=rec.fusion.hazards
        for key in [(0,-1),(0,-2)]:
            h.votes[0]["water"][key]["sample"]=(0,1,0)
        self.assertNotIn("+0",rec.options())
        rec=self.recorder(lambda z:.15 if z<0 else 0,[.05,0,.15])
        rec.fusion.observe_points(np.array([[x*.1+.05,.7,-.05] for x in range(-3,4)]),
                                  [0,.5,0],[.05,0,.15],source="lidar",raycast=False)
        rec.sync_grid()
        self.assertNotIn("+0",rec.options())

    def test_native_stair_action_records_and_reuses_real_cross_layer_links(self):
        def height(z):
            return min(.90,max(0.,.15*(int(np.floor((-z+1e-7)/.25))+1))) if z<0 else 0.
        rec=self.recorder(height,[.05,0,.15])
        for i in range(6):
            self.assertGreaterEqual(rec.options().get("+0",0),1,(i,rec.sim.p,rec.elevation_options))
            _,motion=rec.execute(0,1,"stairs",rec.sim.obs)
            self.assertEqual(motion["moves"],1,motion)
        self.assertGreater(rec.sim.p[1],.7)
        layers,audit,_=assess(rec.fusion.finalize(),[.05,0,.15],self.cfg["mapping"])
        self.assertGreaterEqual(audit["verified_cross_layer_links"],2)
        self.assertEqual(audit["observed_layers"],audit["connected_layers"])
        maps=[Floor.load(f.dictionary()) for f in layers]
        # Formal navigation can cross the same verified height transition.
        planner=Planner({"geometry":{"nodes":{},"edges":{}},
            "semantic":{"entities":{},"regions":{}},"decision_graph":{"nodes":[]},
            "settings":{"robot_clearance_m":.1}},maps,self.cfg)
        a,b=[s["position"] for s in rec.sim.steps[-2:]]
        grid=Grid(.1,.48,.1)
        self.assertIsNotNone(walked_transition(maps,b,a))
        self.assertTrue(planner.steerable(b,a,grid))
        planner.live_elevation=ElevationEvidence(.1,.1,1.5)
        planner.live_elevation.observe([[a[0],a[1]+.8,a[2]]])
        self.assertFalse(planner.steerable(b,a,grid))
        # Descend by one mapped destination command (not height teleport).
        _,motion=rec.navigate_to({"id":"P1","position":[.05,0,.15],"floor_id":0},"stairs",rec.sim.obs)
        self.assertTrue(motion["arrived"],motion)
        self.assertEqual(motion["moves"],6)
        self.assertAlmostEqual(rec.sim.p[1],0.)
        # The closed-loop motor can follow the frozen 3-D path in both directions.
        planner.live_elevation=ElevationEvidence(.1,.1,1.5)
        sim=StairSim([.05,0,.15],height)
        motor=Motor(sim,planner,SimpleNamespace(local=grid,capture=lambda *args:True),self.cfg)
        motor.steps=list(sim.steps)
        route=[s["position"] for s in rec.sim.steps[:7]]
        self.assertEqual(motor.execute({"path":route}),"arrived")
        self.assertGreater(sim.p[1],.7)
        self.assertEqual(motor.execute({"path":route[::-1]}),"arrived")
        self.assertAlmostEqual(sim.p[1],0.)

    def test_old_riser_becomes_measured_ground_without_removing_real_wall(self):
        f=Fusion(.1,.1,0)
        points=cloud(lambda z:.15 if z<0 else 0.)
        f.observe_points(points,[0,.6,0],[.05,0,.15],raycast=False)
        p=[.05,.15,-.35]
        layer=f.finalize()[0]
        self.assertTrue(layer.occupied[layer.index(p)])
        f.observe_points(points,[0,.75,-.35],p,raycast=False)
        layer=f.finalize()[0]
        self.assertTrue(layer.free[layer.index(p)])
        f.observe_points([[.05,.8,-.35]],[0,.75,-.35],p,raycast=False,source="lidar")
        layer=f.finalize()[0]
        self.assertTrue(layer.occupied[layer.index(p)])

    def test_reset_does_not_supply_a_walked_stair(self):
        f=Fusion(.1,.1,0)
        for i in range(6):
            f.visit([.05,.03*i,-.025-.04*i])
        self.assertIsNone(walked_transition(f.finalize(),[.05,0,-.025],[.05,.15,-.225]))

    def test_automatic_global_sweep_can_explore_supported_stair_without_gpt(self):
        req={"phase":"POST_TASK","exploration_scope":"global_completion",
             "global_geometry_ready":False,"max_forward_steps_by_yaw":{"+0":1},
             "observed_elevation_steps":{"+0":{"unvisited":True,"rise_m":.15}}}
        self.assertEqual(automatic_global_choice(req)["steps"],1)


if __name__=="__main__":
    unittest.main()

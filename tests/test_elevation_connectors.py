"""Frozen stair anchors, decision graph and small-model action interface."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from cognitive_vln.io import read_json
from cognitive_vln.pipeline.world import Grid
from cognitive_vln.v2.build import topology_audit
from cognitive_vln.v2.coverage import assess, assert_connected_graph
from cognitive_vln.v2.elevation import ElevationEvidence
from cognitive_vln.v2.geometry import Floor, Fusion, geometry
from cognitive_vln.v2.manual import Recorder
from cognitive_vln.v2.semantic import bind, decision_graph
from cognitive_vln.v2.stair_graph import connector_catalog, trace_runs
from cognitive_vln.v3.navigation import Motor, Planner, rank, record_history
from cognitive_vln.v3.retrieval import decision_input
from test_stair_navigation import StairSim, cloud


class ElevationConnectors(unittest.TestCase):
    def setUp(self):
        folder=TemporaryDirectory(); self.addCleanup(folder.cleanup)
        self.cfg=read_json("configs/main.json")
        self.cfg["mapping"]["robot_clearance_m"]=.1
        self.cfg["mapping"]["route_survey"]["enabled"]=False
        self.height=lambda z: min(.90,max(0.,.15*(int(np.floor((-z+1e-7)/.25))+1))) if z<0 else 0.
        self.lower=[.05,0,.15]
        sim=StairSim(self.lower,self.height)
        rec=Recorder(Path(folder.name),sim,self.cfg)
        rec.fusion.observe_points(cloud(self.height),[0,.6,0],self.lower,raycast=False,source="ground_depth")
        rec.integrate(sim.obs);rec.save(sim.obs,"stairs","decision")
        for _ in range(6):
            _,motion=rec.execute(0,1,"stairs",sim.obs)
            self.assertEqual(motion["moves"],1,motion)
        self.upper=sim.pose()["position"]
        self.trace={"episode_id":"stairs","steps":deepcopy(sim.steps)}
        self.floors,_,_=assess(rec.fusion.finalize(),self.lower,self.cfg["mapping"])
        nodes,edges=geometry(self.floors,[self.trace])
        bind(nodes,edges,{},[],{})
        self.data={"geometry":{"nodes":nodes,"edges":edges,"elevation_connectors":connector_catalog(nodes)},
                   "decision_graph":decision_graph(nodes,edges,{}),
                   "semantic":{"regions":{},"entities":{},"relations":{}},"settings":{"robot_clearance_m":.1}}
        self.connector=next(iter(self.data["geometry"]["elevation_connectors"].values()))

    def test_paired_anchors_are_actual_height_endpoints_with_reverse_route(self):
        nodes,edges=self.data["geometry"]["nodes"],self.data["geometry"]["edges"]
        high=self.data["decision_graph"]
        c=self.connector
        a,b=c["lower_node"],c["upper_node"]
        self.assertEqual(len(self.data["geometry"]["elevation_connectors"]),1)
        self.assertEqual(nodes[a]["position"],self.lower)
        np.testing.assert_allclose(nodes[b]["position"],self.upper)
        self.assertIn("lower_elevation_anchor",nodes[a]["roles"])
        self.assertIn("upper_elevation_anchor",nodes[b]["roles"])
        self.assertIn(a,high["nodes"]);self.assertIn(b,high["nodes"])
        self.assertEqual(high["edges"][f"{a}>{b}"]["geometry_edges"],c["up_geometry_edges"])
        self.assertEqual(high["edges"][f"{b}>{a}"]["geometry_edges"],c["down_geometry_edges"])
        self.assertEqual(c["down_geometry_edges"],[f"{edges[e]['to']}>{edges[e]['from']}" for e in c["up_geometry_edges"][::-1]])
        assert_connected_graph(nodes,edges,high)
        topology_audit(self.floors,nodes,edges)
        invalid=deepcopy(high);del invalid["edges"][f"{b}>{a}"]
        with self.assertRaisesRegex(ValueError,"elevation connector"):
            assert_connected_graph(nodes,edges,invalid)
        invalid=deepcopy(nodes);invalid[b]["elevation_connections"]=[]
        with self.assertRaisesRegex(ValueError,"reciprocal elevation"):
            assert_connected_graph(invalid,edges,high)
        # Repeated observations of the same flight do not duplicate pairs.
        n,_=geometry(self.floors,[self.trace,{**self.trace,"episode_id":"duplicate"}])
        self.assertEqual(len(connector_catalog(n)),1)

    def test_small_model_options_and_native_execution_in_both_directions(self):
        maps=[Floor.load(f.dictionary()) for f in self.floors]
        planner=Planner(json.loads(json.dumps(self.data)),maps,self.cfg)
        planner.live_elevation=ElevationEvidence(.1,.1,1.5)
        grid=Grid(.1,.48,.1)
        sim=StairSim(self.lower,self.height)
        motor=Motor(sim,planner,SimpleNamespace(local=grid,capture=lambda *args:True),self.cfg)
        motor.steps=list(sim.steps)
        history={"movements":[]}
        for direction,target in (("up",self.connector["upper_node"]),("down",self.connector["lower_node"])):
            p=sim.pose()["position"];forward=sim.forward()
            instruction="Go upstairs." if direction=="up" else "Go downstairs."
            anchor,options,level=planner.options(p,forward,grid,instruction,history,set())
            self.assertTrue(any(o["goal"]==target for o in options),options)
            for mode in ("full","compact"):
                payload=decision_input(planner,anchor,p,forward,options,history,instruction,mode,"region_topology")
                row=next(o for o in payload["candidates"] if o["goal"]==target)
                self.assertEqual(row["elevation"]["direction"],direction)
                self.assertTrue(any(e["type"]=="elevation_transition" for e in row["events"]))
                self.assertTrue(any(e.get("source")=="paired_elevation_connector" and e["node"]==target
                                    for e in payload["local_topology"]))
                if history["movements"]:
                    self.assertTrue(any(e["type"]=="elevation_transition" for e in payload["history"][-1]["events"]))
            # Exercise the actual Qwen rank protocol using deterministic test
            # scores, not a claim about real model accuracy.
            class Worker:
                def call(self,request):
                    offered=json.loads(request["prompt"].rsplit("\nBest letter:",1)[0])
                    selected=next(o["id"] for o in offered["candidates"] if o["goal"]==target
                                  and o.get("elevation",{}).get("direction")==direction)
                    return {"scores":{k:1. if k==selected else 0. for k in request["ids"]}}
            winner,score=rank(Worker(),payload,options)
            chosen=next(o for o in options if o["id"]==winner)
            self.assertEqual(chosen["goal"],target)
            begin=len(motor.steps)-1
            result=motor.execute(chosen)
            self.assertEqual(result,"arrived")
            receipt=record_history(planner.data,motor.steps[begin:],result,target)
            history["movements"].append(receipt)
            self.assertTrue(any(e["type"]=="elevation_transition" and e["direction"]==direction
                                and e["confidence"]=="executed_actions" for e in receipt["events"]))
            np.testing.assert_allclose(sim.p,self.data["geometry"]["nodes"][target]["position"],atol=.001)
        self.assertTrue(all(s.get("action") in {None,"move_forward","turn_left","turn_right"} for s in sim.steps))

    def test_mid_flight_has_both_endpoints_as_candidates(self):
        planner=Planner(self.data,[Floor.load(f.dictionary()) for f in self.floors],self.cfg)
        planner.live_elevation=ElevationEvidence(.1,.1,1.5)
        grid=Grid(.1,.48,.1)
        for p in [s["position"] for s in self.trace["steps"]][1:-1]:
            _,options,_=planner.options(p,[0,0,-1],grid,"Go up or down the stairs.",{"movements":[]},set())
            for key in ("lower_node","upper_node"):
                self.assertIn(self.connector[key],{o["goal"] for o in options},p)

    def test_no_fake_stair_from_reset_or_collision(self):
        trace={"episode_id":"bad","steps":[{"position":[0,0,0]},
              {"position":[0,2,0],"action":"move_forward","collided":False},
              {"position":[0,2.15,-.25],"action":"move_forward","collided":True}]}
        self.assertEqual(list(trace_runs([trace])),[])
        f=Fusion()
        f.visit([.05,0,.05]);f.visit([.05,2,.05])
        floors,_,_=assess(f.finalize(),[.05,0,.05],self.cfg["mapping"])
        nodes,_=geometry(floors,[trace])
        self.assertEqual(connector_catalog(nodes),{})


if __name__=="__main__":
    unittest.main()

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
from cognitive_vln.mapping.build import topology_audit
from cognitive_vln.mapping.coverage import assess, assert_connected_graph
from cognitive_vln.mapping.elevation import ElevationEvidence
from cognitive_vln.mapping.geometry import Floor, Fusion, geometry, graph_distances
from cognitive_vln.mapping.manual import Recorder
from cognitive_vln.mapping.semantic import bind, decision_graph
from cognitive_vln.mapping.stair_graph import connector_catalog, trace_runs, elevation_summary, route_elevation_summary
from cognitive_vln.reasoning.navigation import Motor, Planner, rank, record_history
from cognitive_vln.reasoning.retrieval import decision_input
from test_stair_navigation import StairSim, cloud


class ElevationCandidateRegression(unittest.TestCase):
    def make_planner(self, policy, multilevel=False, verified=True, short=False):
        nodes={}
        edges={}
        def add_node(name,position,floor):
            nodes[name]={"position":position,"floor":floor,"adjacent":[],
                         "roles":["topology"],"regions":[],"entities":[]}
        def connect(a,b,path,cross_layer=False):
            for start,end,points in ((a,b,path),(b,a,path[::-1])):
                eid=f"{start}>{end}"
                edge={"from":start,"to":end,"path":points,"length_m":sum(
                    float(np.linalg.norm(np.subtract(p,q))) for p,q in zip(points,points[1:])),
                    "status":"geometry_verified" if verified or not cross_layer else "unverified"}
                if cross_layer:
                    edge.update(from_floor=nodes[start]["floor"],to_floor=nodes[end]["floor"])
                edges[eid]=edge
                nodes[start]["adjacent"].append(eid)
        add_node("a",[0.,0.,0.],0)
        add_node("b",[0.,0.,-2.],0)
        connect("a","b",[[0.,0.,0.],[0.,.18,-1.],[0.,0.,-2.]])
        if multilevel:
            count=2 if short else 8
            rise=count*.15
            add_node("c",[0.,rise,-2.-count*.25],1)
            add_node("d",[0.,0.,-2.-2*count*.25],0)
            for a,b in (("b","c"),("c","d")):
                path=np.linspace(nodes[a]["position"],nodes[b]["position"],count+1).tolist()
                connect(a,b,path,True)
                # Include legacy short pairs deliberately: the runtime must
                # still refuse their special priority and stair annotation.
                for start,end in ((a,b),(b,a)):
                    nodes[start].setdefault("elevation_connections",[]).append(
                        {"id":f"flight:{a}:{b}","to":end,"geometry_edges":[f"{start}>{end}"],
                         "direction":"up" if nodes[end]["position"][1]>nodes[start]["position"][1] else "down",
                         "kind":"stairs_or_ramp","height_change_m":nodes[end]["position"][1]-nodes[start]["position"][1],
                         "episode_id":"walked","step_range":[0,count]})
        data={"geometry":{"nodes":nodes,"edges":edges},
              "decision_graph":{"nodes":list(nodes)},
              "semantic":{"regions":{},"entities":{},"relations":{}},
              "settings":{"robot_clearance_m":.1}}
        data["source"]={"multilevel":{"connected_floor_like_levels":
            [{"height_layer_ids":[0]},{"height_layer_ids":[1]}] if multilevel else [{"height_layer_ids":[0]}]}}
        planner=Planner(data,[],read_json("configs/main.json"),policy=policy)
        planner.steerable=lambda *args,**kwargs:True
        return planner

    def proposals(self,planner):
        costs,parents=graph_distances(planner.nodes,planner.edges,"a")
        goals={n:(cost,"a",parents) for n,cost in costs.items() if n!="a"}
        return planner.mapped_routes([0.,0.,0.],[0.,0.,-1.],None,"a",goals,set(),"topology")

    def test_single_floor_no_reserved_group_or_fake_stair_evidence(self):
        for policy in ("map_only","extended"):
            with self.subTest(policy=policy):
                planner=self.make_planner(policy)
                proposals,groups=self.proposals(planner)
                self.assertEqual(len(groups),6)
                row=proposals["b"]
                self.assertEqual(row["physical_elevation"]["direction"],"up_and_down")
                self.assertIsNone(row["elevation"])
                option=planner.candidate([0.,0.,0.],[0.,0.,-1.],"b",row["path"],row["route"],["a","b"],"known")
                self.assertIsNone(option["elevation"])
                self.assertFalse(any(e["type"]=="elevation_transition" for e in option["evidence"]))
                # Still a normal reachable topology candidate; the physical rise remains.
                self.assertIn("b",{r["node"] for group in groups for r in group})
                self.assertEqual(elevation_summary(option["path"]),row["physical_elevation"])
                receipt=record_history(planner.data,[{"position":p} for p in row["path"]],"arrived","b")
                self.assertFalse(any(e["type"]=="elevation_transition" for e in receipt["events"]))

    def test_only_actual_verified_cross_layer_routes_get_priority(self):
        for policy in ("map_only","extended"):
            with self.subTest(policy=policy):
                planner=self.make_planner(policy,multilevel=True)
                proposals,groups=self.proposals(planner)
                self.assertEqual(len(groups),8)
                self.assertIsNone(proposals["b"]["elevation"])
                self.assertEqual(proposals["c"]["elevation"]["direction"],"up")
                self.assertEqual(proposals["d"]["elevation"]["direction"],"up_and_down")
                self.assertEqual(route_elevation_summary(planner.nodes,planner.edges,["c>b"],
                                 planner.edges["c>b"]["path"])["direction"],"down")
                self.assertIn(["c"],[[r["node"] for r in group] for group in groups])
                self.assertIn(["d"],[[r["node"] for r in group] for group in groups])
                unverified=self.make_planner(policy,multilevel=True,verified=False)
                rejected,groups=self.proposals(unverified)
                self.assertEqual(len(groups),6)
                self.assertIsNone(rejected["c"]["elevation"])
                self.assertIsNone(rejected["d"]["elevation"])
                # Two height bands within one observed storey must not be
                # mistaken for two floors, despite a walked cross-band seam.
                planner.data["source"]["multilevel"]["connected_floor_like_levels"]=[{"height_layer_ids":[0,1]}]
                same_storey,groups=self.proposals(planner)
                self.assertEqual(len(groups),6)
                self.assertIsNone(same_storey["c"]["elevation"])
                self.assertIsNotNone(same_storey["c"]["physical_elevation"])
                # An unknown/unconfirmed extra storey is not a priority group.
                planner.data["source"]["multilevel"]["connected_floor_like_levels"]=[]
                _,groups=self.proposals(planner)
                self.assertEqual(len(groups),6)

    def test_short_verified_step_and_long_approach_do_not_become_a_stair(self):
        for policy in ("map_only","extended"):
            planner=self.make_planner(policy,multilevel=True,short=True)
            proposals,groups=self.proposals(planner)
            self.assertEqual(len(groups),6)
            self.assertGreater(sum(planner.edges[e]["length_m"] for e in proposals["c"]["route"]),2.)
            self.assertIsNone(proposals["c"]["elevation"])
            self.assertIsNone(proposals["d"]["elevation"])
            self.assertTrue(proposals["c"]["physical_elevation"])
            row=proposals["c"]
            option=planner.candidate([0.,0.,0.],[0.,0.,-1.],"c",row["path"],row["route"],["a","b","c"],"known")
            self.assertIsNone(option["elevation"])
            self.assertFalse(any(e["type"]=="elevation_transition" for e in option["evidence"]))
            self.assertIn("c",{r["node"] for group in groups for r in group})
            self.assertFalse(planner.flight_connections)

    def test_flight_trace_requires_both_continuous_length_and_net_rise(self):
        def trace(heights):
            return {"episode_id":"walked","steps":[{"position":[0.,y,-i*.25],
                **({"action":"move_forward","collided":False} if i else {})} for i,y in enumerate(heights)]}
        # .30m rise, and a long corridor with two isolated steps.
        self.assertFalse(list(trace_runs([trace([0.,.15,.30])])))
        self.assertFalse(list(trace_runs([trace([0.,.15]+[.15]*12+[.30])])))
        # A long shallow ramp below the total rise criterion.
        self.assertFalse(list(trace_runs([trace([i*.04 for i in range(13)])])))
        # Six steps have meaningful rise but less than 2m of flight travel.
        self.assertFalse(list(trace_runs([trace([i*.15 for i in range(7)])])))
        for heights in ([i*.15 for i in range(9)],[i*.15 for i in range(8,-1,-1)]):
            self.assertEqual(len(list(trace_runs([trace(heights)]))),1)


class ElevationConnectors(unittest.TestCase):
    def setUp(self):
        folder=TemporaryDirectory(); self.addCleanup(folder.cleanup)
        self.cfg=read_json("configs/main.json")
        self.cfg["mapping"]["robot_clearance_m"]=.1
        self.cfg["mapping"]["route_survey"]["enabled"]=False
        self.height=lambda z: min(1.20,max(0.,.15*(int(np.floor((-z+1e-7)/.25))+1))) if z<0 else 0.
        self.lower=[.05,0,.15]
        sim=StairSim(self.lower,self.height)
        rec=Recorder(Path(folder.name),sim,self.cfg)
        rec.fusion.observe_points(cloud(self.height),[0,.6,0],self.lower,raycast=False,source="ground_depth")
        rec.integrate(sim.obs);rec.save(sim.obs,"stairs","decision")
        for _ in range(8):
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

    def test_short_flight_keeps_verified_low_level_crossings(self):
        # Replaying only six rising actions (~1.75m) must not create a
        # staircase pair, but its walked geometry remains connected.
        short={**self.trace,"steps":self.trace["steps"][:7]}
        nodes,edges=geometry(self.floors,[short])
        bind(nodes,edges,{},[],{})
        high=decision_graph(nodes,edges,{})
        self.assertFalse(connector_catalog(nodes))
        self.assertTrue(any(e.get("from_floor")!=e.get("to_floor") for e in edges.values()))
        self.assertFalse(any(e.get("elevation") for e in high["edges"].values()))
        assert_connected_graph(nodes,edges,high)
        topology_audit(self.floors,nodes,edges)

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
        ids=sorted(f.id for f in self.floors)
        for bands in (None,[ids[:1],ids[1:]],[ids[:-1],ids[-1:]]):
            data=deepcopy(self.data)
            if bands is not None:
                data["source"]={"multilevel":{"connected_floor_like_levels":
                    [{"height_layer_ids":b} for b in bands]}}
            planner=Planner(data,[Floor.load(f.dictionary()) for f in self.floors],self.cfg)
            planner.live_elevation=ElevationEvidence(.1,.1,1.5)
            grid=Grid(.1,.48,.1)
            for p in [s["position"] for s in self.trace["steps"]][1:-1]:
                _,options,_=planner.options(p,[0,0,-1],grid,"Go up or down the stairs.",{"movements":[]},set())
                for key in ("lower_node","upper_node"):
                    self.assertIn(self.connector[key],{o["goal"] for o in options},(bands,p))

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

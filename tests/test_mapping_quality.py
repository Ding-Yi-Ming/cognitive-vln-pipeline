"""Regression tests for coverage, physical links and evidence-constrained GPT mapping."""
import copy
import unittest

import numpy as np

from cognitive_vln.io import read_json
from cognitive_vln.pipeline.world import Grid
from cognitive_vln.v2.coverage import assert_connected_graph, connected_floor, ExplorationMonitor, completion_status
from cognitive_vln.v2.reference_audit import audit_map
from scipy.ndimage import distance_transform_edt
from cognitive_vln.v2.geometry import Floor, Fusion, component_sets, geometry, extend_floor
from cognitive_vln.v2.semantic import bind, decision_graph
from cognitive_vln.v2.teacher_mapping import validate_action
from cognitive_vln.v3.navigation import Planner
from cognitive_vln.v3.review import validate_review


class Mesh:
    """Two physical islands, plus a thin blocked adjacency across the main island."""
    main={(x,z) for x in range(6) for z in range(4)}
    other={(8,0),(8,1)}
    blocked={frozenset(((2,0),(3,0)))}

    def cell(self,p): return tuple(np.floor(np.asarray(p)[[0,2]]/.1).astype(int))
    def get_bounds(self): return [0.,0.,0.],[.9,.1,.4]
    def is_navigable(self,p,*a): return self.cell(p) in self.main|self.other
    def get_island(self,p): return 0 if self.cell(p) in self.main else 1
    def snap_point(self,p): return np.asarray(p)
    def try_step_no_sliding(self,a,b):
        return np.asarray(a if (frozenset((self.cell(a),self.cell(b))) in self.blocked
                              or self.get_island(a)!=self.get_island(b)) else b)


def source(opening=False, visited_island=False):
    free=np.zeros((20,14),dtype=bool);occ=free.copy()
    free[2:12,2:12]=True;occ[1:13,1:13]=True;occ[free]=False
    # A visually observed patch has no observed free link to the starting room.
    free[15:18,4:8]=True;occ[14:19,3:9]=True;occ[free]=False
    if opening:
        free[11:15,6:9]=True;occ[11:15,6:9]=False
    clearance=distance_transform_edt(free)*.1-.05;nav=free&(clearance>=.1)
    f=Floor(0,0.,.1,[0,0],free,occ,clearance,nav)
    f.walk=np.zeros_like(nav);f.walk[2,3]=True;f.walk[3,3]=True
    f.walk_links={((2,3),(3,3))};f.walk_points={}
    if visited_island:f.walk[16,5]=True
    return f


class MappingQuality(unittest.TestCase):
    def test_exclude_unconnected_without_official_mesh(self):
        floor,audit,_=connected_floor(source(),[.25,0,.35],radius=.1)
        self.assertIsNone(audit["true_coverage"])
        self.assertFalse(audit["reference_used"])
        self.assertGreater(audit["unattached_candidate_cells"],0)
        self.assertEqual(audit["components"],1)
        self.assertEqual(audit["visited_cells_recovered_from_clearance"],1)
        self.assertTrue(floor.contains((2,3)))
        self.assertFalse(floor.contains((16,5)))
        self.assertTrue(floor.contains((16,5),floor.free))
        self.assertFalse(floor.contains((16,5),floor.occupied))
        self.assertIs(extend_floor(floor,{(16,5)},set(),.1),floor)
        reloaded=Floor.load(floor.dictionary())
        self.assertEqual(len(component_sets(reloaded)),1)
        nodes,edges=geometry([reloaded]);_,entities,_=bind(nodes,edges,{},[],{})
        assert_connected_graph(nodes,edges,decision_graph(nodes,edges,entities))

    def test_actionable_frontier_prevents_convergence(self):
        mapping={"robot_clearance_m":.1,"exploration_stop":{"frontier_min_width_m":.2,"frontier_approach_m":.5}}
        m=ExplorationMonitor(mapping)
        for n in (0,5,10,15,20):
            audit=m.observe([source(opening=True)],[.25,0,.35],n)
        self.assertGreater(audit["actionable_frontier_groups"],0)
        self.assertFalse(audit["ready"])
        self.assertIsNone(audit["true_coverage"])

    def test_stable_sensor_evidence_stops_without_claiming_completeness(self):
        mapping={"robot_clearance_m":.1}
        monitor=ExplorationMonitor(mapping)
        for _ in range(5):
            a=monitor.observe([source()],[.25,0,.35],0)
        self.assertFalse(a["ready"])
        for n in (5,10,15):
            a=monitor.observe([source()],[.25,0,.35],n)
        self.assertTrue(a["ready"])
        self.assertEqual(a["completion_claim"],"observable_frontier_convergence_only")
        self.assertIsNone(a["true_coverage"])
        self.assertFalse(a["reference_used"])
        # An actual visit to another unconnected area cannot be erased by excluding it from the graph.
        b=monitor.observe([source(visited_island=True)],[.25,0,.35],20)
        self.assertFalse(b["ready"]);self.assertGreater(b["unattached_visited_cells"],0)

    def test_actual_motion_rescues_narrow_walked_corridor(self):
        fusion=Fusion(.1,.1,0.)
        steps=[{"position":[.05,0,.05]}, {"position":[.30,0,.05],"action":"move_forward","collided":False},
               {"position":[.55,0,.05],"action":"move_forward","collided":False}]
        fusion.motion(steps)
        raw=fusion.finalize()[0];self.assertEqual(int(raw.nav.sum()),0)
        f,a,_=connected_floor(raw,steps[0]["position"],radius=.1)
        self.assertGreaterEqual(a["active_cells"],5)
        self.assertEqual(len(component_sets(f)),1)
        self.assertEqual(a["visited_cells_recovered_from_clearance"],a["active_cells"])

    def test_sensor_candidate_does_not_fall_back_to_live_free(self):
        floor,_,_=connected_floor(source(),[.25,0,.35],radius=.1)
        data={"geometry":{"nodes":{},"edges":{}},"semantic":{"entities":{},"regions":{}},
              "decision_graph":{"nodes":[]},"settings":{"robot_clearance_m":.1}}
        planner=Planner(data,[floor],read_json("configs/v3-r2r-official.json"))
        grid=Grid(.1,.7,.1);a=[1.05,0,.55];b=[1.65,0,.55]
        grid.traverse(a,b);planner.live_free=set(grid.traversed)
        self.assertFalse(planner.steerable(a,b,grid))

    def test_official_map_is_only_a_post_freeze_metric(self):
        raw=np.zeros((9,4),dtype=bool)
        for p in Mesh.main:raw[p]=True
        raw[0,0]=False;raw[8,0]=True
        f=Floor(0,0.,.1,[0,0],raw,np.zeros_like(raw),np.ones_like(raw,dtype=float),raw)
        data={"schema_version":3,"floor_maps":[f.dictionary()],"settings":{"geometry_mode":"sensor_connected"}}
        original=copy.deepcopy(data)
        report=audit_map(data,Mesh(),[.15,0,.15])
        self.assertEqual(report["reference_main_cells"],24)
        self.assertEqual(report["true_positive_cells"],23)
        self.assertEqual(report["false_negative_cells"],1)
        self.assertEqual(report["wrong_island_navigation_cells"],1)
        self.assertEqual(report["purpose"],"post_freeze_evaluation_only")
        self.assertEqual(data,original)

    def test_mapping_action_requires_safe_candidate_or_scan(self):
        request={"phase":"EXPLORE","views":["front"],"scan_yaws":[15],"max_forward_steps_by_yaw":{"+0":3}}
        for choice in ({"yaw":0,"steps":3},{"yaw":15,"steps":0},{"end":True}):
            self.assertEqual(validate_action(choice,request),choice)
        for choice in ({"stop":True},{"yaw":90,"steps":2},{"yaw":0,"steps":4},{"yaw":90,"steps":0},
                       {"yaw":0,"steps":1,"cues":{"back":["invisible landmark"]}}):
            with self.assertRaises(ValueError): validate_action(choice,request)

    def test_review_cannot_invent_evidence_or_nodes(self):
        data={"source":{"scene":"scene"},"frames":{"f1":{"views":{"front":{}}}},
              "geometry":{"nodes":{"g1":{}}}}
        traces=[{"decisions":[{"frame":"f1"}]}]
        review={"scene":"scene","review":"observed","regions":{"room":{"label":"hall","category":"hall",
            "seeds":["f1"],"radius_m":1.}},"entities":{"door":{"name":"door","category":"door","aliases":[],
            "region":"room","pins":[["f1:front",.3,.4]]}},"relations":[],"revisit_requests":[]}
        self.assertEqual(validate_review(review,data,traces),review)
        invalid=copy.deepcopy(review);invalid["entities"]["door"]["pins"][0][0]="f99:front"
        with self.assertRaises(ValueError):validate_review(invalid,data,traces)
        invalid=copy.deepcopy(review);invalid["revisit_requests"]=[{"node":"imaginary","reason":"test","evidence_refs":[]}]
        with self.assertRaises(ValueError):validate_review(invalid,data,traces)

    def test_disconnected_graph_is_rejected_even_if_nodes_have_degree(self):
        nodes={n:{"adjacent":[f"{n}>{q}"]} for n,q in [("a","b"),("b","a"),("c","d"),("d","c")]}
        edges={e:{"from":e[0],"to":e[-1],"length_m":1.} for n in nodes.values() for e in n["adjacent"]}
        with self.assertRaises(ValueError):assert_connected_graph(nodes,edges)

if __name__=="__main__":
    unittest.main()

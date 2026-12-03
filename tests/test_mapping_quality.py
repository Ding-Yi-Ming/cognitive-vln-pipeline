"""Regression tests for coverage, physical links and evidence-constrained GPT mapping."""
import copy
import unittest

import numpy as np

from cognitive_vln.io import read_json
from cognitive_vln.pipeline.world import Grid
from cognitive_vln.v2.coverage import assert_connected_graph, verified_floor
from cognitive_vln.v2.geometry import Floor, component_sets, geometry, extend_floor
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


def source(unknown=None):
    nav=np.zeros((9,4),dtype=bool); free=nav.copy(); occ=nav.copy()
    for c in Mesh.main|Mesh.other: free[c]=True
    for c in Mesh.main|Mesh.other: nav[c]=True
    nav[0,0]=False; free[7,3]=nav[7,3]=True  # twice-eroded cell and false free
    if unknown:
        free[unknown]=nav[unknown]=False
    return Floor(0,0.,.1,[0,0],free,occ,np.ones_like(free,dtype=float),nav)


class MappingQuality(unittest.TestCase):
    def test_filter_other_island_and_recover_clearance_without_relabeling(self):
        floor,audit=verified_floor(source(),Mesh(),[.15,0,.15],mode="observed_verified")
        self.assertEqual(audit["reference_cells"],24)
        self.assertEqual(audit["excluded_other_island_cells"],2)
        self.assertEqual(audit["legacy_false_positive_cells"],3)
        self.assertEqual(audit["legacy_reference_excluded_by_clearance"],1)
        self.assertTrue(audit["ready"])
        self.assertTrue(floor.contains((0,0)))
        self.assertFalse(floor.contains((8,0)))
        self.assertFalse(floor.contains((8,0),floor.occupied))
        self.assertNotIn((3,0),dict(floor.neighbors((2,0))))
        self.assertIs(extend_floor(floor,{(8,0)},set(),.1),floor)
        reloaded=Floor.load(floor.dictionary())
        self.assertEqual(len(component_sets(reloaded)),1)
        nodes,edges=geometry([reloaded]);_,entities,_=bind(nodes,edges,{},[],{})
        assert_connected_graph(nodes,edges,decision_graph(nodes,edges,entities))

    def test_insufficient_observation_is_not_frozen_and_oracle_is_labeled(self):
        observed,a=verified_floor(source((1,1)),Mesh(),[.15,0,.15],mode="observed_verified")
        oracle,b=verified_floor(source((1,1)),Mesh(),[.15,0,.15],mode="oracle_reference")
        self.assertFalse(a["ready"]);self.assertTrue(b["ready"])
        self.assertEqual(a["missing_observation_cells"],1)
        self.assertEqual(a["coverage"],b["coverage"])
        self.assertFalse(observed.contains((1,1)));self.assertTrue(oracle.contains((1,1)))
        self.assertEqual(oracle.reference["unobserved_reference"],[[1,1]])

    def test_reference_candidate_does_not_fall_back_to_live_free(self):
        floor,_=verified_floor(source(),Mesh(),[.15,0,.15],mode="observed_verified")
        data={"geometry":{"nodes":{},"edges":{}},"semantic":{"entities":{},"regions":{}},
              "decision_graph":{"nodes":[]},"settings":{"robot_clearance_m":.1}}
        planner=Planner(data,[floor],read_json("configs/v3-r2r-official.json"))
        grid=Grid(.1,.7,.1);a=[.55,0,.05];b=[.85,0,.05]
        grid.traverse(a,b)
        planner.live_free=set(grid.traversed)
        self.assertFalse(planner.steerable(a,b,grid))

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

"""Decision anchors follow semantics and genuine branches, not geometry spacing."""
import unittest
from copy import deepcopy
from math import dist
from types import SimpleNamespace
from cognitive_vln.semantic.map_only_policy import query_anchors

from cognitive_vln.mapping.coverage import assert_connected_graph
from cognitive_vln.mapping.geometry import graph_distances
from cognitive_vln.mapping.semantic import (articulation_branch_counts, decision_graph,
    previous_base_anchors, SPARSE_DECISION_ANCHOR_POLICY)


def graph(positions, links, regions=None):
    nodes={n:dict(position=p,roles=[],regions=[(regions or {}).get(n,"r")],
                  floor=0,clearance_m=.5,adjacent=[],entities=[],evidence_refs=[])
           for n,p in positions.items()}
    edges={}
    for a,b in links:
        for x,y in ((a,b),(b,a)):
            eid=f"{x}>{y}"
            nodes[x]["adjacent"].append(eid)
            edges[eid]={"from":x,"to":y,"path":[positions[x],positions[y]],
                        "length_m":dist(positions[x],positions[y]),"clearance_m":.5}
    for node in nodes.values():
        if len(node["adjacent"])==1: node["roles"].append("endpoint")
    return nodes,edges


class SparseDecisionAnchorsTests(unittest.TestCase):
    def test_long_corridor_has_no_distance_or_cut_promotions(self):
        nodes,edges=graph({str(i):[float(i),0.,0.] for i in range(7)},
                          [(str(i),str(i+1)) for i in range(6)])
        before=deepcopy(edges)
        high=decision_graph(nodes,edges,{},region_anchors={"r":["0","6"]},core_landmarks=True)
        self.assertEqual(high["nodes"],["0","6"])
        self.assertEqual(high["edges"]["0>6"]["geometry_edges"],[f"{i}>{i+1}" for i in range(6)])
        self.assertEqual(high["edges"]["0>6"]["length_m"],6.)
        self.assertEqual(edges,before)
        self.assertTrue(nodes["3"]["topology_attributes"]["articulation_point"])
        self.assertFalse(nodes["3"]["navigation_attributes"]["decision_anchor"])
        assert_connected_graph(nodes,edges,high)

    def test_genuine_three_way_junction_survives_but_dead_ends_do_not(self):
        points={"a":[0.,0.,0.],"b":[1.,0.,0.],"c":[2.,0.,0.],
                "d":[3.,0.,0.],"e":[2.,0.,1.],"f":[4.,0.,0.]}
        nodes,edges=graph(points,[("a","b"),("b","c"),("c","d"),("d","f"),("c","e")])
        self.assertEqual(articulation_branch_counts(nodes,edges),{"b":2,"c":3,"d":2})
        high=decision_graph(nodes,edges,{},region_anchors={"r":["a"]},core_landmarks=True)
        self.assertEqual(high["nodes"],["a","c"])
        self.assertTrue(nodes["c"]["topology_attributes"]["decision_junction"])
        assert_connected_graph(nodes,edges,high)

    def test_degree_three_with_alternate_route_is_not_a_branch(self):
        nodes,edges=graph({"a":[0.,0.,0.],"b":[1.,0.,0.],"c":[1.,0.,1.],
                           "d":[2.,0.,0.]},[("a","b"),("b","c"),("c","a"),("b","d")])
        self.assertEqual(articulation_branch_counts(nodes,edges),{"b":2})
        high=decision_graph(nodes,edges,{},region_anchors={"r":["a"]},core_landmarks=True)
        self.assertEqual(high["nodes"],["a"])
        assert_connected_graph(nodes,edges,high)

    def test_regions_portal_and_elevation_anchors_are_preserved(self):
        nodes,edges=graph({str(i):[float(i),float(i>=5),0.] for i in range(7)},
                          [(str(i),str(i+1)) for i in range(6)],
                          {str(i):"r1" if i<3 else "r2" for i in range(7)})
        nodes["1"]["roles"].append("portal")
        nodes["5"]["floor"]=nodes["6"]["floor"]=1
        high=decision_graph(nodes,edges,{},region_anchors={"r1":["0"],"r2":["6"]},core_landmarks=True)
        self.assertEqual(set(high["nodes"]),set(nodes))
        self.assertEqual(high["edges"]["4>5"]["geometry_edges"],["4>5"])
        assert_connected_graph(nodes,edges,high)

    def test_sparse_migration_keeps_explicit_portals_not_old_coverage(self):
        nodes,edges=graph({str(i):[float(i),0.,0.] for i in range(5)},
                          [(str(i),str(i+1)) for i in range(4)])
        nodes["2"]["roles"].append("portal")
        old={"nodes":list(nodes),"base_nodes":list(nodes)}
        self.assertEqual(previous_base_anchors(nodes,old,{}),{"2"})
        high=decision_graph(nodes,edges,{},region_anchors={"r":["0"]},core_landmarks=True,
                            retained_base_anchors=previous_base_anchors(nodes,old,{}))
        self.assertEqual(high["nodes"],["0","2"])
        self.assertEqual(high["anchor_policy"],SPARSE_DECISION_ANCHOR_POLICY)
        self.assertEqual(previous_base_anchors(nodes,high,{}),{"0","2"})

    def test_far_local_object_uses_existing_transit_not_new_high_anchor(self):
        nodes,edges=graph({str(i):[float(i),0.,0.] for i in range(7)},
                          [(str(i),str(i+1)) for i in range(6)])
        cup={"name":"cup","category":"cup","position":[6.,0.,0.],"region":"r",
             "status":"confirmed","navigation_role":"local_object","threshold":None,
             "targets":[{"node":"6","kind":"near_landmark","approach_role":"primary","approach_quality":"near"}]}
        high=decision_graph(nodes,edges,{"cup":cup},region_anchors={"r":["0"]},core_landmarks=True)
        self.assertEqual(high["nodes"],["0"])
        planner=SimpleNamespace(nodes=nodes,edges=edges,blocked=set(),high=set(high["nodes"]),
            data={"decision_graph":high},regions={"r":{"label":"room","category":"room","anchors":["0"]}},
            layered_landmarks=True,entities={"cup":cup},local_object_activation_m=2.3,
            decision_targets={})
        for start,expected in (("0","2"),("2","4")):
            costs,parents=graph_distances(nodes,edges,start)
            goals={n:(c,start,parents) for n,c in costs.items() if c>=.60}
            _,chosen=query_anchors(planner,"Wait by the cup.",goals=goals,distances=costs,current=start)
            self.assertEqual(chosen,{expected})
            self.assertIn("not an object approach",planner.coarse_object_hints[expected][0]["meaning"])
            self.assertNotIn(expected,planner.high)
        planner.decision_targets={"6":[("cup","near_landmark")]}
        costs,parents=graph_distances(nodes,edges,"4")
        _,chosen=query_anchors(planner,"Wait by the cup.",goals={"6":(2.,"4",parents)},distances=costs,current="4")
        self.assertEqual(chosen,{"6"})
        self.assertEqual(planner.coarse_object_hints,{})
        self.assertEqual(high["nodes"],["0"])

    def test_component_fallback_is_one_not_metric_coverage(self):
        nodes,edges=graph({str(i):[float(i),0.,0.] for i in range(8)},
                          [(str(i),str(i+1)) for i in range(7)])
        high=decision_graph(nodes,edges,{},core_landmarks=True)
        self.assertEqual(len(high["nodes"]),1)
        assert_connected_graph(nodes,edges,high)


if __name__=="__main__":
    unittest.main()


def test_directional_anchors_keep_object_provenance_and_primary():
    nodes, edges = graph({str(i): [float(i), 0., 0.] for i in range(4)},
                         [(str(i), str(i+1)) for i in range(3)])
    obj = {"status": "confirmed", "navigation_role": "global_landmark", "name": "chair",
           "position": [1., 0., .4], "targets": [{"node": "1"}, {"node": "2", "approach_role": "alternative"}]}
    high = decision_graph(nodes, edges, {"chair": obj}, region_anchors={"r": ["0"]},
                          additional_object_anchors={"2"})
    assert obj["decision_anchor"] == "1"
    assert high["object_nodes"] == ["1", "2"] and high["base_nodes"] == ["0"]
    assert_connected_graph(nodes, edges, high)

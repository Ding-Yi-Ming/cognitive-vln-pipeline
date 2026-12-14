"""Object replacement must not change the non-object high navigation graph."""
import unittest
from copy import deepcopy
from math import cos, sin, pi, dist
from cognitive_vln.mapping.semantic import decision_graph, previous_base_anchors, SPARSE_DECISION_ANCHOR_POLICY
from cognitive_vln.mapping.geometry import graph_distances
from cognitive_vln.mapping.coverage import assert_connected_graph


def fixture():
    nodes = {}
    edges = {}
    for i in range(20):
        nodes[str(i)] = {"position": [3*cos(i*pi/10), 0, 3*sin(i*pi/10)],
                         "adjacent": [], "roles": ["transit"], "regions": ["a" if i < 10 else "b"],
                         "floor": 0, "clearance_m": .6, "entities": []}
    nodes["3"]["roles"].append("portal")
    for i in range(20):
        for j in ((i-1)%20, (i+1)%20):
            a,b = str(i),str(j)
            path = [nodes[a]["position"], nodes[b]["position"]]
            eid = a+">"+b
            nodes[a]["adjacent"].append(eid)
            edges[eid] = {"from": a, "to": b, "path": path, "length_m": dist(*path), "clearance_m": .6}
    return nodes, edges, {"a": ["1"], "b": ["14"]}


def obj(category, target, nodes, **extra):
    return {"category": category, "position": nodes[target]["position"], "status": "multi_view_detection",
            "detector_evidence": {"tier": "reliable"}, "targets": [{"node": target}], **extra}


class HighGraphBaseTests(unittest.TestCase):
    def test_swap_objects_cannot_replace_base_anchors(self):
        nodes, edges, regions = fixture()
        geometry_before = deepcopy(edges)
        opts = dict(region_anchors=regions, core_landmarks=True, events_builder=lambda *_: [])
        bare = decision_graph(deepcopy(nodes), edges, {}, **opts)
        base = set(bare["base_nodes"])
        self.assertTrue({"1", "14", "3"} <= base)
        targets = sorted(set(nodes)-base)
        self.assertGreaterEqual(len(targets), 2)
        old = {"old": obj("sofa", targets[0], nodes)}
        graph1 = decision_graph(deepcopy(nodes), edges, old, **opts)
        new = {"new": obj("chair", targets[1], nodes),
               "cup": obj("cup", targets[0], nodes, navigation_role="global_landmark"),
               "risky": obj("desk", targets[0], nodes, requires_gpt_confirmation=True)}
        graph2 = decision_graph(deepcopy(nodes), edges, new,
                                retained_base_anchors=previous_base_anchors(nodes, graph1, old, layered=True), **opts)
        self.assertEqual(base, set(graph1["base_nodes"]))
        self.assertEqual(base, set(graph2["base_nodes"]))
        self.assertEqual(set(graph2["nodes"]) - base, {targets[1]})
        self.assertNotIn(targets[0], graph2["nodes"])
        self.assertEqual(graph2["object_nodes"], [targets[1]])
        self.assertIsNone(new["cup"]["decision_anchor"])
        self.assertIsNone(new["risky"]["decision_anchor"])
        self.assertEqual(edges, geometry_before)
        # The sparse policy uses region representatives, portals and one
        # gateway pair per neighboring region, independent of object density.
        self.assertEqual(graph2["anchor_policy"], SPARSE_DECISION_ANCHOR_POLICY)
        self.assertIn(base - {"1", "14", "3"}, ({"9", "10"}, {"19", "0"}))
        for n in nodes:
            costs, _ = graph_distances(nodes, edges, n)
            self.assertTrue(base <= costs.keys())
        assert_connected_graph(nodes, edges, graph2)

    def test_multi_landing_alternatives_do_not_change_high_graph(self):
        nodes, edges, regions = fixture()
        opts = dict(region_anchors=regions, core_landmarks=True, events_builder=lambda *_: [])
        bare = decision_graph(deepcopy(nodes), edges, {}, **opts)
        base = set(bare["base_nodes"])
        primary, alternative = sorted(set(nodes)-base)[:2]
        # An alternative can already be a base anchor, but it must not
        # displace the entity's original global target.
        base_alternative = next(iter(base))
        old = {"sofa": obj("sofa", primary, nodes), "cup": obj("cup", alternative, nodes)}
        old_graph = decision_graph(deepcopy(nodes), edges, old, **opts)
        multi = deepcopy(old)
        multi["sofa"]["targets"][0]["approach_role"]="primary"
        multi["sofa"]["targets"].extend([
            {"node":alternative,"approach_role":"alternative"},
            {"node":base_alternative,"approach_role":"alternative"}])
        multi["cup"]["targets"].append({"node":primary,"approach_role":"alternative"})
        high = decision_graph(deepcopy(nodes), edges, multi, **opts)
        self.assertEqual(old_graph, high)
        self.assertEqual(multi["sofa"]["decision_anchor"], primary)
        self.assertEqual(multi["cup"]["coarse_anchor"], old["cup"]["coarse_anchor"])
        self.assertEqual(len(multi["sofa"]["targets"]),3)
        self.assertNotIn(alternative, high["nodes"])
        assert_connected_graph(nodes, edges, high)

    def test_legacy_replay_retains_portals_and_rebuilds_sparse_base(self):
        nodes, edges, regions = fixture()
        # Legacy graph does not record provenance; old target 6 is an
        # object-only candidate, but threshold 7 remains a structural node.
        old = {"old": obj("sofa", "6", nodes), "door": obj("door", "7", nodes, threshold="7")}
        high = {"nodes": ["1", "3", "6", "7", "14", "15"], "edges": {}}
        retained = previous_base_anchors(nodes, high, old)
        self.assertEqual(retained, {"3", "7"})
        self.assertNotIn("6", retained)
        graph = decision_graph(nodes, edges, {}, region_anchors=regions, core_landmarks=True,
                               retained_base_anchors=retained, events_builder=lambda *_: [])
        self.assertTrue(retained | {"1", "14"} <= set(graph["base_nodes"]))
        self.assertNotIn("15", graph["nodes"])
        self.assertEqual(graph["object_nodes"], [])
        assert_connected_graph(nodes, edges, graph)

if __name__ == "__main__":
    unittest.main()

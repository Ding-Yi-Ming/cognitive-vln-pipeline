"""Test verified near landing generation, fallback trust and sparse hierarchy."""
import unittest
from copy import deepcopy
from math import dist

import numpy as np

from cognitive_vln.v2.coverage import assert_connected_graph
from cognitive_vln.v2.geometry import Floor
from cognitive_vln.v2.semantic import decision_graph, refresh_dimensions
from cognitive_vln.v3.approach_refine import refine_object_approaches


class Observer:
    def __init__(self, pose, visible=False):
        self.p = pose
        self.visible = visible

    def pose(self, ref):
        return self.p

    def depth_visible_at(self, ref, point, position):
        return self.visible


def fixture():
    nav = np.ones((30, 3), dtype=bool)
    f = Floor(0, 0., .1, (0, 0), nav.copy(), ~nav,
              np.ones_like(nav, dtype=float), nav)
    f.links = {tuple(sorted((p, q))) for p in np.ndindex(nav.shape)
               for q in ((p[0]+1, p[1]), (p[0], p[1]+1)) if f.contains(q)}
    nodes = {n: dict(position=f.xyz(c), cell=list(c), floor=0, regions=["r"],
                     clearance_m=1., adjacent=[], roles=["transit"], entities=[])
             for n, c in (("g00000", (0, 1)), ("g00001", (5, 1)))}
    edges = {}
    for a, b in (("g00000", "g00001"), ("g00001", "g00000")):
        key = a+">"+b
        nodes[a]["adjacent"].append(key)
        path = [nodes[a]["position"], nodes[b]["position"]]
        edges[key] = {"from": a, "to": b, "path": path, "length_m": dist(*path), "clearance_m": 1.}
    obj = dict(category="sink", position=[2.45, .8, .15], status="confirmed",
               targets=[{"node": "g00001", "kind": "near_landmark"}],
               views=[{"node": "g00001", "frame": "f:front"}], threshold=None)
    data = dict(source={}, geometry=dict(nodes=nodes, edges=edges),
                semantic=dict(entities={"a": obj}, regions={"r": {"floor": 0,
                    "cells": np.argwhere(nav).tolist(), "nodes": list(nodes), "anchors": ["g00000"]}},
                    region_groups={"suite": {"leaf_regions": ["r"], "nodes": list(nodes)}}))
    return data, f, obj


class NearApproaches(unittest.TestCase):
    def test_observed_cell_generates_connected_node_and_reuses_it(self):
        data, f, obj = fixture()
        data["semantic"]["entities"]["b"] = deepcopy(obj)
        old = deepcopy(data["geometry"])
        pose = f.xyz((16, 1))
        refine_object_approaches(data, [f], Observer(pose))
        nodes, edges = data["geometry"]["nodes"], data["geometry"]["edges"]
        self.assertEqual(len(nodes), 3)
        self.assertEqual(obj["targets"][0]["approach_quality"], "near")
        self.assertEqual(obj["targets"][0]["visibility_method"], "registered_observation")
        ident = obj["anchor"]
        self.assertEqual(nodes[ident]["position"], pose)
        self.assertEqual(data["semantic"]["entities"]["b"]["anchor"], ident)
        self.assertIn(ident, data["semantic"]["regions"]["r"]["nodes"])
        self.assertIn(ident, data["semantic"]["region_groups"]["suite"]["nodes"])
        for e, r in old["edges"].items():
            self.assertEqual(edges[e], r)
        assert_connected_graph(nodes, edges)
        for e in set(edges)-old["edges"].keys():
            chain = [tuple(x) for x in edges[e]["cells"]]
            self.assertTrue(all(b in dict(f.neighbors(a)) for a, b in zip(chain, chain[1:])))
        self.assertEqual(data["semantic_observation_audit"]["approach_refinement"]["generated_nodes"], 1)
        # A new low-level small-object spur must not force a high-level node.
        for o in data["semantic"]["entities"].values():
            o["category"] = "cup"
        refresh_dimensions(nodes, edges, data["semantic"]["entities"])
        high = decision_graph(nodes, edges, data["semantic"]["entities"], core_landmarks=True,
                              region_anchors={"r": ["g00000"]})
        self.assertNotIn(ident, high["nodes"])
        assert_connected_graph(nodes, edges, high)

    def test_no_visibility_stays_observation_and_never_promotes(self):
        data, f, obj = fixture()
        refine_object_approaches(data, [f], Observer(f.xyz((6, 1))))
        self.assertEqual(len(data["geometry"]["nodes"]), 2)
        self.assertEqual(obj["targets"][0]["kind"], "observe_landmark")
        self.assertEqual(obj["targets"][0]["approach_quality"], "observation_only")
        nodes, edges = data["geometry"]["nodes"], data["geometry"]["edges"]
        refresh_dimensions(nodes, edges, data["semantic"]["entities"])
        self.assertNotIn("semantic_goal", nodes["g00001"]["roles"])
        high = decision_graph(nodes, edges, data["semantic"]["entities"], core_landmarks=True,
                              region_anchors={"r": ["g00000"]})
        self.assertIsNone(obj["decision_anchor"])
        self.assertIsNotNone(obj["coarse_anchor"])

    def test_unverified_connectivity_never_creates_node(self):
        data, f, obj = fixture()
        f.links = {pair for pair in f.links if not (pair[0][0] == 10 and pair[1][0] == 11)}
        refine_object_approaches(data, [f], Observer(f.xyz((16, 1)), True))
        self.assertEqual(len(data["geometry"]["nodes"]), 2)
        self.assertEqual(obj["approach_state"], "observation_only")

    def test_candidate_does_not_generate(self):
        data, f, obj = fixture()
        obj["status"] = "unconfirmed_detection"
        refine_object_approaches(data, [f], Observer(f.xyz((16, 1))))
        self.assertEqual(len(data["geometry"]["nodes"]), 2)
        self.assertEqual(obj["approach_refinement_reason"], "unconfirmed_entity_no_new_node")

    def test_large_object_near_footprint_without_center_distance(self):
        data, f, obj = fixture()
        obj["position"] = [2.45, .8, .15]
        obj["detections"] = [{"values": {"bounds_xyz": [[1., .4, .1], [3., 1., .2]]}}]
        refine_object_approaches(data, [f], Observer(f.xyz((5, 1))))
        self.assertEqual(len(data["geometry"]["nodes"]), 2)
        self.assertEqual(obj["approach_state"], "near")
        self.assertAlmostEqual(obj["targets"][0]["approach_range_m"], .45)

    def test_rgbd_supported_candidate(self):
        data, f, obj = fixture()
        # Actual view is outside near range; an available ray from a new
        # station into the detected surface is sufficient.
        refine_object_approaches(data, [f], Observer(f.xyz((11, 1)), True))
        self.assertEqual(obj["targets"][0]["visibility_method"], "rgbd_sightline")
        self.assertEqual(obj["approach_state"], "near")
        assert_connected_graph(data["geometry"]["nodes"], data["geometry"]["edges"])

    def test_raw_reference_without_previous_view_can_generate(self):
        data, f, obj = fixture()
        obj["targets"] = []
        obj["views"] = []
        obj["evidence_refs"] = ["f:front"]
        refine_object_approaches(data, [f], Observer(f.xyz((16, 1))))
        self.assertEqual(obj["approach_state"], "near")
        self.assertEqual(len(data["geometry"]["nodes"]), 3)

    def test_remote_view_not_stop_evidence(self):
        from types import SimpleNamespace
        from cognitive_vln.v3.navigation import Planner
        data, f, obj = fixture()
        refine_object_approaches(data, [f], Observer(f.xyz((5, 1))))
        fake = SimpleNamespace(
            nodes=data["geometry"]["nodes"], edges=data["geometry"]["edges"],
            blocked=set(), cfg={"nearby_approach_m": 1.0}, policy="map_only",
            regions={"r": {"label": "bathroom"}}, entities={"a": obj},
            targets={"g00001": [("a", "observe_landmark")]}, possible_target_ids=set())
        facts = Planner.nearby_approaches(fake, f.xyz((5, 1)), "g00001")
        self.assertEqual(facts, [{"current_region": "r", "name": "bathroom"}])

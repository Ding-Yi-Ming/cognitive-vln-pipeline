"""Same-room proximity links are navigable hints, not arrival evidence."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

from cognitive_vln.v3.entity_proximity import complete_entity_proximity, restore_entity_approaches
from cognitive_vln.v3.navigation import Planner
from cognitive_vln.v3.blink_recall import _records, select_unified_goals
from cognitive_vln.v3.map_only_policy import query_anchors
from test_blink_recall import option


def fixture():
    nodes = {}
    for n, x, r, floor in (("a", 0., "room", 0), ("near", 1., "room", 0),
                           ("other", 1.1, "other", 0), ("floor1", 1.05, "upper", 1),
                           ("isolated", 1.02, "room", 0), ("far", 5., "room", 0)):
        nodes[n] = {"position": [x, float(floor)*3, 0.], "regions": [r], "floor": floor,
                    "adjacent": [], "roles": [], "entities": [],
                    "navigation_attributes": {"can_stop": True, "approach_entities": []}}
    edges = {}
    for a, b in (("a", "near"), ("near", "other"), ("near", "far")):
        for u, v in ((a,b), (b,a)):
            ident = u+">"+v
            nodes[u]["adjacent"].append(ident)
            edges[ident] = {"from": u, "to": v, "length_m": abs(nodes[u]["position"][0]-nodes[v]["position"][0])}
    regions = {r: {"label": r, "category": r, "floor": f, "anchors": anchors, "features":[]}
               for r, f, anchors in (("room", 0, ["a"]), ("other",0,["other"]), ("upper",1,["floor1"]))}
    old = {"node":"other", "kind":"observe_landmark", "approach_quality":"observation_only", "approach_role":"primary"}
    obj = {"name":"commode", "category":"commode", "region":"room", "position":[1.1,.5,0.],
           "status":"unconfirmed_detection", "targets":[old], "coarse_anchor":"other", "views":[], "threshold":None}
    return nodes, edges, regions, obj


class EntityProximityTests(unittest.TestCase):
    def test_unique_binding_with_shared_station_and_retained_observation(self):
        nodes, edges, regions, obj = fixture()
        original = deepcopy(nodes)
        old = deepcopy(obj["targets"])
        entities = {"x": obj, "covered": {**obj,"targets":[{"node":"near","kind":"near_landmark"}]},
                    "outside": {**obj,"position":[20.,.5,0.]},
                    "rejected": {**obj,"status":"rejected"},
                    "upper": {**obj,"region":"upper"}}
        audit = complete_entity_proximity(nodes, edges, entities, regions, {"a","other"})
        self.assertEqual((audit["localized"],audit["covered_before"],audit["covered_after"],audit["added"]),(4,1,2,1))
        self.assertEqual(obj["approach_evidence"], old)
        self.assertEqual(len(obj["targets"]), 1)
        self.assertEqual(obj["navigation_anchor"], "near")
        self.assertEqual(obj["anchor"], "near")
        self.assertEqual(obj["coarse_anchor"], "a")
        t=obj["targets"][-1]
        self.assertEqual((t["node"], t["coarse_proxy"], t["kind"]),("near","a","candidate_landmark"))
        self.assertTrue(t["requires_visual_confirmation"])
        self.assertEqual(nodes["near"]["entities"],["covered","x"])
        self.assertEqual(nodes["other"]["entities"],[])
        self.assertIn("x", nodes["other"]["observation_entities"])
        self.assertEqual(nodes["near"]["navigation_attributes"]["approach_entities"],["covered"])
        self.assertEqual(entities["outside"]["targets"],[])
        self.assertIsNone(entities["outside"]["navigation_anchor"])
        self.assertEqual(audit["shared_stations"],1)
        self.assertEqual(set(nodes),set(original))
        after=deepcopy((nodes,entities))
        self.assertEqual(complete_entity_proximity(nodes,edges,entities,regions,{"a","other"})["added"],0)
        self.assertEqual((nodes,entities),after)
        restore_entity_approaches(entities)
        self.assertEqual(obj["targets"],old)
        self.assertNotIn("navigation_anchor",obj)
        self.assertNotIn("approach_evidence",obj)

    def test_closest_supported_landing_wins_independent_of_old_primary(self):
        nodes, edges, regions, obj = fixture()
        obj.update(status="confirmed", anchor="a", targets=[
            {"node":"a","kind":"near_landmark","approach_role":"primary"},
            {"node":"near","kind":"near_landmark","approach_role":"alternative"},
            {"node":"other","kind":"observe_landmark","approach_role":"alternative"}])
        original=deepcopy(obj["targets"])
        complete_entity_proximity(nodes,edges,{"x":obj},regions,{"a","other"})
        self.assertEqual(obj["navigation_anchor"],"near")
        self.assertEqual(obj["targets"],[{**original[1],"approach_role":"primary"}])
        self.assertEqual(obj["approach_evidence"],original)
        self.assertEqual(nodes["near"]["entities"],["x"])
        self.assertEqual(nodes["a"]["entities"],[])
        self.assertEqual(nodes["a"]["observation_entities"],["x"])

    def test_supported_near_landing_preferred_to_unverified_guess(self):
        nodes, edges, regions, obj = fixture()
        obj.update(status="confirmed", anchor="a", targets=[
            {"node":"a","kind":"near_landmark","approach_role":"primary"}])
        complete_entity_proximity(nodes,edges,{"x":obj},regions,{"a","other"})
        self.assertEqual(obj["navigation_anchor"],"a")
        self.assertEqual(obj["targets"][0]["kind"],"near_landmark")

    def test_overlay_isolation_and_explicit_candidate_evidence_not_stop(self):
        nodes, edges, regions, obj = fixture()
        original = deepcopy((nodes,obj))
        overlay, entities = dict(nodes), {"x":dict(obj)}
        complete_entity_proximity(overlay,edges,entities,regions,{"a","other"})
        self.assertEqual((nodes,obj),original)
        planner = Planner.__new__(Planner)
        planner.nodes,planner.edges,planner.regions,planner.entities=overlay,edges,regions,entities
        planner.high={"a","other"};planner.layered_landmarks=True;planner.local_object_activation_m=2.3
        planner.policy="map_only";planner.cfg={"nearby_approach_m":1.0};planner.blocked=set()
        planner.targets={"near":[("x","candidate_landmark")]}
        planner.possible_target_ids={"x"};planner.flight_connections={}
        planner.update_target_scope({"a":0.,"near":2.8,"other":3.0},"a")
        self.assertIn(("x","candidate_landmark"),planner.decision_targets["near"])
        self.assertEqual(planner.place("other")["targets"],[])
        fact=planner.place("near")["targets"][0]
        self.assertEqual(fact["kind"],"candidate_landmark")
        self.assertTrue(fact["requires_visual_confirmation"])
        self.assertEqual(fact["approach_range_m"],.1)
        self.assertFalse(any(f.get("entity")=="x" for f in planner.nearby_approaches([1.,0.,0.],"near")))
        planner.possible_target_ids=set()
        planner.update_target_scope({"near":.1},"a")
        self.assertNotIn("near",planner.decision_targets)

    def test_blink_synonym_recalls_correct_proximity_and_coarse_proxy(self):
        nodes,edges,regions,obj=fixture()
        complete_entity_proximity(nodes,edges,{"x":obj},regions,{"a","other"})
        planner=Planner.__new__(Planner)
        planner.nodes,planner.edges,planner.regions,planner.entities=nodes,edges,regions,{"x":obj}
        planner.layered_landmarks=True;planner.local_object_activation_m=2.3
        planner.current_region_ids={"room"};planner.decision_targets={};planner.coarse_object_hints={}
        pool=[option("near","room",distance=2.8),option("a","room",distance=3.),option("other","other",distance=3.2)]
        direct=[f for f in _records(planner,pool)[1] if f.get("proximity_link")]
        self.assertEqual([(f["goal"],f["mode"]) for f in direct],[("near","destination")])
        # Already retained by the rule planner: add semantics, not a second node.
        base=[pool[0],{"goal":"STOP","kind":"stop"},{"goal":"REPLAN","kind":"replan"}]
        rows=[{"clause":"Find the toilet","eligible":[{**direct[0],"score":.9}],"matched_objects":[]}]
        added,audit=select_unified_goals(planner,"a","Find the toilet",{"movements":[]},pool,base,[],rows,1,(),gap=.15)
        self.assertNotIn("near",added)
        self.assertIn("near",audit["selected_evidence"])
        planner.recalled_targets(pool[0],audit["selected_evidence"]["near"])
        self.assertEqual(pool[0]["destination"]["targets"][0]["kind"],"candidate_landmark")
        self.assertTrue(pool[0]["destination"]["targets"][0]["requires_visual_confirmation"])
        planner.current_region_ids={"other"}
        coarse=[f for f in _records(planner,pool)[1] if f.get("proximity_link")]
        self.assertEqual([(f["goal"],f["mode"]) for f in coarse],[("a","coarse")])
        planner.recalled_targets(pool[1],coarse)
        self.assertIn("not an object approach or arrival",planner.coarse_object_hints["a"][0]["meaning"])
        self.assertEqual(pool[1]["destination"]["targets"],[])


if __name__ == "__main__":
    unittest.main()

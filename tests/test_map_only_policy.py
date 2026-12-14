"""Regression tests for the map-only controlled experiment (no model/GPU needed)."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from cognitive_vln.semantic import evaluate, navigation
from cognitive_vln.semantic.evaluate import policy_protocol, validate_frozen_map
from cognitive_vln.semantic.map_only_policy import query_anchors, rank


def minimal_map():
    return {
        "schema_version": 3,
        "source": {"uses_reference_geometry": False,
                   "task_mapping_protocol": "task_integrated_semantic_then_global_v3",
                   "whole_map_review_mode": "gpt"},
        "exploration_audit": {"ready": True, "reference_used": False,
                              "completion_claim": "task_integrated_then_global_sensor_evidence_only"},
        "floor_maps": [{"id": 0, "verified_links": []}],
        "geometry": {"nodes": {"a": {"position": [0., 0., 0.], "floor": 0,
                                     "roles": [], "regions": [], "entities": [], "adjacent": []}},
                     "edges": {}},
        "semantic": {"regions": {}, "entities": {}, "relations": {}},
        "decision_graph": {"nodes": ["a"], "edges": {}},
        "settings": {"geometry_mode": "sensor_connected", "robot_clearance_m": .1},
    }


class MapOnlyTests(unittest.TestCase):
    def test_stop_payload_omits_approach_node_distance_only(self):
        from cognitive_vln.semantic.map_only_retrieval import decision_input
        planner=navigation.Planner(minimal_map(),[],{"evidence":{
            "history_full":12,"history_compact":4}},policy="map_only")
        observations=[{"current_region":"bath","name":"bathroom"},
                      {"entity":"sink","name":"sink","near":"near_landmark",
                       "node":"a","distance_m":.17,"semantic_confidence":"verified"}]
        options=[{"id":"A","kind":"known","goal":"b","direction":"straight",
                  "distance_m":2.5,"regions":[],"destination":{"targets":[]},
                  "evidence":[],"onward":[],"path":[[0.,0.,0.],[0.,0.,-2.5]]},
                 {"id":"B","kind":"stop","goal":"STOP","evidence":[],
                  "stop_evidence":observations},
                 {"id":"C","kind":"replan","goal":"REPLAN","evidence":[]}]
        before=copy.deepcopy(options)
        expected=[observations[0],{k:v for k,v in observations[1].items()
                                   if k!="distance_m"}]
        for mode in ("full","compact"):
            for level in ("fine","topology","region_topology"):
                with self.subTest(mode=mode,level=level):
                    payload=decision_input(planner,None,[0.,0.,0.],np.array([0.,0.,-1.]),
                        options,{"movements":[]},"Wait by the sink.",mode,level)
                    self.assertEqual([c["id"] for c in payload["candidates"]],["A","B","C"])
                    self.assertEqual(payload["candidates"][0]["distance_m"],2.5)
                    self.assertEqual(payload["candidates"][1]["current_position_observations"],expected)
                    self.assertEqual(options,before)

    def test_frozen_entity_rows_isolated_and_extended_copies_nested_data(self):
        data=minimal_map()
        entity={"name":"sink","threshold":None,"targets":[],
                "views":[{"node":"a"}],"status":"confirmed","position":[0.,0.,0.]}
        data["semantic"]["entities"]["sink"]=entity
        cfg={"evidence":{}}
        simple=navigation.Planner(data,[],cfg,policy="map_only")
        self.assertIsNot(simple.entities["sink"],entity)
        self.assertIs(simple.entities["sink"]["views"],entity["views"])
        simple.entities["sink"]["name"]="temporary row label"
        self.assertEqual(entity["name"],"sink")
        extended=navigation.Planner(data,[],cfg,policy="extended")
        extended.entities["sink"]["views"][0]["node"]="other"
        self.assertEqual(entity["views"][0]["node"],"a")

    def test_history_map_gate_is_explicit_and_reference_free(self):
        data = minimal_map()
        self.assertEqual(validate_frozen_map(data, "map_only", True), "historical_single_layer")
        with self.assertRaises(ValueError):
            validate_frozen_map(data, "map_only")
        with self.assertRaises(ValueError):
            validate_frozen_map(data, "extended", True)
        for change in ("reference", "second_floor", "cross_link"):
            unsafe = copy.deepcopy(data)
            if change == "reference":
                unsafe["source"]["uses_reference_geometry"] = True
            elif change == "second_floor":
                unsafe["floor_maps"].append({"id": 1, "verified_links": []})
            else:
                unsafe["floor_maps"][0]["cross_layer_links"] = [True]
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_frozen_map(unsafe, "map_only", True)

    def test_coarse_handoff_map_has_an_explicit_map_only_gate(self):
        data = minimal_map()
        data["schema_version"] = 7
        source = data["source"]
        del source["whole_map_review_mode"]
        source.update(
            elevation_connector_protocol=evaluate.ELEVATION_CONNECTOR_PROTOCOL,
            region_partition_protocol=evaluate.GLOBAL_REGION_PROTOCOL,
            coarse_review_handoff={
                "mode": "experimental", "semantic_complete": False, "native_validation_errors": 0,
            },
            instance_labeling={"coarse_experimental": True},
        )
        data["region_refinement"] = {"protocol": evaluate.GLOBAL_REGION_PROTOCOL}
        with patch.object(evaluate, "audit_region_connectivity") as audit:
            self.assertEqual(
                validate_frozen_map(data, "map_only", allow_coarse=True), "coarse_experimental",
            )
            audit.assert_called_once_with(data)
        with self.assertRaises(ValueError):
            validate_frozen_map(data, "map_only")
        with self.assertRaises(ValueError):
            validate_frozen_map(data, "extended", allow_coarse=True)
        for field in ("region_review", "sensor_gate", "native_validation", "elevation"):
            invalid = copy.deepcopy(data)
            if field == "region_review":
                del invalid["region_refinement"]
            elif field == "sensor_gate":
                invalid["exploration_audit"]["reference_used"] = True
            elif field == "native_validation":
                invalid["source"]["coarse_review_handoff"]["native_validation_errors"] = 1
            else:
                del invalid["source"]["elevation_connector_protocol"]
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_frozen_map(invalid, "map_only", True, allow_coarse=True)

    def test_ordered_lexical_anchors_and_unmasked_rank(self):
        planner = SimpleNamespace(regions={}, entities={
            "sink": {"name": "sink", "aliases": ["basin"], "region": None,
                     "targets": [{"node": "a"}]},
            "bed": {"name": "bed", "aliases": [], "region": None,
                    "targets": [{"node": "b"}]},
        })
        self.assertEqual(query_anchors(planner, "Walk past the bed. Wait by the basin."), (set(), {"a", "b"}))
        self.assertEqual(planner.objective_node_priority,["b","a"])
        worker = SimpleNamespace(call=lambda req: {"scores": {"A": 0., "B": 1.}})
        picked, log = rank(worker, {"instruction": "wait by the basin"}, [{"id": "A"}, {"id": "B"}], "current.jpg")
        self.assertEqual(picked, "B")
        self.assertEqual(log["input"]["image"], "current.jpg")
        self.assertEqual(log["rule"], "raw_logit_argmax")

    def test_order_and_verified_reachable_distance(self):
        planner=SimpleNamespace(regions={"bath":{"category":"bathroom","anchors":["bath"]}},entities={
            "far":{"name":"bed","region":None,"targets":[{"node":"far"}]},
            "near":{"name":"bed","region":None,"targets":[{"node":"near"}]},
            "blocked":{"name":"bed","region":None,"targets":[{"node":"blocked"}]},
        })
        distances={"far":7.,"near":1.,"bath":4.}
        goals={n:(d,None,{}) for n,d in distances.items()}
        query_anchors(planner,"Walk past the bed. Enter the bathroom. Stop in the doorway.",
                      goals=goals,distances=distances)
        self.assertEqual(planner.objective_node_priority,["near","bath","far"])
        self.assertNotIn("blocked",planner.pending_objective_nodes)
        self.assertEqual([m["text"] for m in planner.target_retrieval["mentions"]],["bed","bathroom"])

    def test_text_and_distance_ranked_together_with_later_alternative(self):
        planner=SimpleNamespace(regions={
            "dining":{"category":"dining room","anchors":["dining"]},
            "bath":{"category":"bathroom","anchors":["bath"]}},entities={
            "sink":{"name":"sink","region":None,"targets":[{"node":"sink"}]}})
        distances={"dining":5.,"bath":9.,"sink":4.}
        goals={n:(d,None,{}) for n,d in distances.items()}
        query_anchors(planner,"Cross the dining room. Enter the bathroom. Stop by the sink.",
                      goals=goals,distances=distances)
        self.assertEqual(planner.objective_node_priority,["dining","sink","bath"])
        self.assertEqual(planner.late_mention_nodes,["sink"])

    def test_context_and_current_region(self):
        planner=SimpleNamespace(regions={"media":{"category":"media room","anchors":["m"]},
                                         "bath":{"category":"bathroom","anchors":["b"]}},
                                entities={},nodes={"m":{"regions":["media"]}})
        distances={"m":1.,"b":6.}
        goals={n:(d,None,{}) for n,d in distances.items()}
        regions,nodes=query_anchors(planner,"Exit the theater. Enter the bathroom. Stop in the doorway.",
                            goals=goals,distances=distances,current="m",history={"movements":[]})
        self.assertEqual(regions,{"media","bath"})
        self.assertEqual(nodes,{"m","b"})
        self.assertEqual(planner.objective_node_priority,["b","m"])
        self.assertEqual(planner.pending_objective_nodes,{"b"})

    def test_executed_history_deprioritizes_but_never_removes(self):
        planner=SimpleNamespace(regions={},entities={
            "bed":{"name":"bed","status":"confirmed","region":None,"targets":[{"node":"a"}]},
            "sink":{"name":"sink","status":"confirmed","region":None,"targets":[{"node":"b"}]},
        })
        instruction="Pass the bed. Wait by the sink."
        movement={"moved_m":1.,"events":[{"type":"pass_landmark","entity":"bed"}]}
        # A proposed or zero-motion action cannot advance retrieval progress.
        query_anchors(planner,instruction,history={"movements":[{**movement,"moved_m":0.}]})
        self.assertEqual(planner.objective_node_priority,["a","b"])
        query_anchors(planner,instruction,history={"movements":[movement]})
        self.assertEqual(planner.objective_node_priority,["b","a"])
        self.assertEqual(planner.pending_objective_nodes,{"b"})
        self.assertEqual(query_anchors(planner,instruction,history={"movements":[movement]})[1],{"a","b"})
        # Repeated words in instructions remain distinct mentions. A single
        # continuous encounter cannot mark both, even across two moves.
        query_anchors(planner,"Pass the bed. Walk back to the bed.",history={"movements":[movement,movement]})
        self.assertEqual([m["encountered_on_route"] for m in planner.target_retrieval["mentions"]],[True,False])
        planner.entities["bed"]["status"]="unconfirmed_detection"
        query_anchors(planner,instruction,history={"movements":[movement]})
        self.assertEqual(planner.objective_node_priority,["a","b"])

    def test_compound_mention_uses_whole_category_not_each_word(self):
        planner=SimpleNamespace(regions={},entities={name:{"name":name,"region":None,"targets":[{"node":name}]}
                                for name in ["chair","armchair","bar stool","stool","table","desk"]})
        query_anchors(planner,"Pass the bar stools. Wait here.")
        self.assertEqual(planner.objective_node_priority,["bar stool"])
        self.assertEqual([m["text"] for m in planner.target_retrieval["mentions"]],["bar stools"])
        self.assertEqual(query_anchors(planner,"Pass the table. Wait here.")[1],{"table"})

    def test_region_qualifier_soft_rank_never_discards_other_instances(self):
        regions={"bath":{"category":"bathroom","anchors":["bath_anchor"]},
                 "kitchen":{"category":"kitchen","anchors":["kitchen_anchor"]}}
        es={eid:{"name":"sink","category":"sink","region":region,"targets":[{"node":eid}]}
            for eid,region in [("bath_sink","bath"),("kitchen_sink","kitchen"),("unknown_sink",None)]}
        planner=SimpleNamespace(regions=regions,entities=es)
        distances={"kitchen_sink":1.,"bath_sink":2.,"unknown_sink":3.,"bath_anchor":4.,"kitchen_anchor":5.}
        goals={n:(d,None,{}) for n,d in distances.items()}
        _,plain=query_anchors(planner,"Walk to the sink",goals=goals,distances=distances)
        self.assertEqual(planner.objective_node_priority[0],"kitchen_sink")
        for instruction in ("Walk to the bathroom sink","Walk to the sink in the bathroom"):
            with self.subTest(instruction=instruction):
                _,qualified=query_anchors(planner,instruction,goals=goals,distances=distances)
                self.assertTrue(plain<=qualified)
                self.assertEqual(planner.objective_node_priority[0],"bath_sink")
                self.assertEqual(planner.region_hint_preferred,["bath_sink"])
                self.assertEqual(planner.region_hint_alternatives,["kitchen_sink","unknown_sink"])
                self.assertEqual(planner.target_retrieval["mentions"][0]["preferred_regions"],["bath"])
        # A separate navigation clause is not a room qualifier.
        query_anchors(planner,"Pass the sink and enter the bathroom",goals=goals,distances=distances)
        self.assertEqual(planner.region_hint_preferred,[])
        self.assertEqual(planner.region_hint_alternatives,[])
        # Even if the mapped bathroom association is wrong, every same-category
        # reachable instance remains available and no artificial distance is used.
        es["bath_sink"]["region"]="kitchen"
        query_anchors(planner,"Walk to the bathroom sink",goals=goals,distances=distances)
        self.assertTrue(plain<=planner.pending_objective_nodes)
        self.assertEqual(planner.region_hint_preferred,[])
        self.assertEqual(planner.target_retrieval["mentions"][0]["ranked_distance_m"],[1.,2.,3.,4.])

    def test_dynamic_coarse_approach_keeps_fixed_representative(self):
        def target(n, **overrides):
            return {"node":n,"kind":"near_landmark","approach_quality":"near",
                    "approach_range_m":.5,"status":"observation_supported_landing",
                    "visibility_method":"registered_observation","evidence_ref":"frame:front",
                    **overrides}
        obj={"name":"bed","category":"bed","region":"room","status":"confirmed",
             "navigation_role":"global_landmark","anchor":"fixed",
             "decision_anchor":"fixed","coarse_anchor":"fixed",
             "targets":[target("fixed"),target("west"),target("east"),
                        target("unverified",evidence_ref=None),target("unsafe"),target("local")]}
        planner=SimpleNamespace(entities={"bed":obj},regions={"room":{"category":"bedroom","label":"bedroom","anchors":[]}},
            nodes={n:{"regions":["room"],"navigation_attributes":{"can_stop":n!="unsafe"}}
                   for n in ("start","fixed","west","east","unverified","unsafe","local")},
            high={"fixed","west","east","unverified","unsafe"},layered_landmarks=True,
            decision_targets={"fixed":[("bed","near_landmark")]},local_object_activation_m=2.3)
        before=copy.deepcopy(obj)
        def query(costs):
            goals={n:(v,"start",{}) for n,v in costs.items()}
            return query_anchors(planner,"Walk to the bed.",goals=goals,distances=costs,current="start")[1]
        costs={"fixed":10.,"west":4.,"east":6.,"unverified":3.,"unsafe":3.,"local":3.}
        self.assertEqual(query(costs),{"fixed"})
        self.assertEqual(planner.objective_node_priority,["fixed"])
        self.assertEqual(planner.dynamic_coarse_candidates,["west"])
        self.assertIn("west",planner.coarse_object_hints)
        self.assertEqual(planner.decision_targets,{"fixed":[("bed","near_landmark")]})
        self.assertIn("not an object approach or arrival",planner.coarse_object_hints["west"][0]["meaning"])
        self.assertEqual(query({**costs,"east":3.5}),{"fixed"})
        self.assertEqual(planner.dynamic_coarse_candidates,["east"])
        self.assertEqual(query({k:v for k,v in costs.items() if k!="west"}),{"fixed"})
        self.assertEqual(planner.dynamic_coarse_candidates,["east"])
        self.assertEqual(query({k:v for k,v in costs.items() if k!="fixed"}),set())
        self.assertEqual(planner.dynamic_coarse_candidates,["west"])
        # Local retrieval, not the coarse heuristic, takes over on approach.
        planner.decision_targets["east"]=[("bed","near_landmark")]
        self.assertEqual(query({**costs,"east":1.}),{"fixed","east"})
        self.assertFalse(planner.coarse_object_hints)
        self.assertEqual(planner.dynamic_coarse_candidates,[])
        self.assertEqual(obj,before)

    def test_dynamic_coarse_compares_walked_route_not_straight_line(self):
        from cognitive_vln.mapping.geometry import graph_distances
        from cognitive_vln.semantic.map_only_policy import nearer_coarse_approach
        positions={"start":[0.,0.,0.],"near_across_wall":[1.,0.,0.],
                   "detour":[0.,0.,4.],"open_side":[4.,0.,0.],"fixed":[6.,0.,0.]}
        nodes={n:{"position":pos,"adjacent":[]} for n,pos in positions.items()}
        edges={}
        for a,b,d in (("start","detour",4.),("detour","near_across_wall",5.),
                      ("start","open_side",4.),("start","fixed",6.)):
            for x,y in ((a,b),(b,a)):
                e=x+">"+y
                edges[e]={"from":x,"to":y,"length_m":d}
                nodes[x]["adjacent"].append(e)
        obj={"category":"bed","status":"confirmed","navigation_role":"global_landmark",
             "decision_anchor":"fixed"}
        targets=[{"node":n,"kind":"near_landmark","approach_quality":"near",
                  "approach_range_m":.5,"status":"observation_supported_landing",
                  "visibility_method":"registered_observation","evidence_ref":"frame:front"}
                 for n in ("near_across_wall","open_side","fixed")]
        planner=SimpleNamespace(high={"fixed","near_across_wall","open_side"},
                                nodes=nodes,local_object_activation_m=2.3)
        distances,parents=graph_distances(nodes,edges,"start")
        goals={n:(d,"start",parents) for n,d in distances.items() if d>.6}
        self.assertEqual(distances["near_across_wall"],9.)
        self.assertEqual(distances["open_side"],4.)
        self.assertEqual(nearer_coarse_approach(planner,obj,targets,goals,distances,"start"),"open_side")
        # A now-blocked shortcut must not remain available in the next decision.
        distances,parents=graph_distances(nodes,edges,"start",{"start>open_side"})
        goals={n:(d,"start",parents) for n,d in distances.items() if d>.6}
        self.assertIsNone(nearer_coarse_approach(planner,obj,targets,goals,distances,"start"))

    def test_dynamic_coarse_rejects_untrusted_or_non_global_objects(self):
        from cognitive_vln.semantic.map_only_policy import nearer_coarse_approach
        target={"node":"alt","kind":"near_landmark","approach_quality":"near",
                "approach_range_m":.5,"status":"observation_supported_landing",
                "visibility_method":"registered_observation","evidence_ref":"frame:front"}
        planner=SimpleNamespace(high={"fixed","alt"},nodes={"alt":{}},local_object_activation_m=2.3)
        obj={"category":"bed","status":"unconfirmed_detection","navigation_role":"global_landmark",
             "decision_anchor":"fixed"}
        goals={"fixed":(8.,None,{}),"alt":(4.,None,{})}
        distances={"fixed":8.,"alt":4.}
        self.assertIsNone(nearer_coarse_approach(planner,obj,[target],goals,distances,None))
        self.assertIsNone(nearer_coarse_approach(planner,{**obj,"status":"confirmed","navigation_role":"local_object"},
                                               [target],goals,distances,None))

    def test_region_hint_both_sides_in_executable_candidate_groups(self):
        from cognitive_vln.mapping.geometry import graph_distances
        data=minimal_map();nodes=data["geometry"]["nodes"];edges=data["geometry"]["edges"]
        for i,n in enumerate(("a","kitchen_sink","bath_sink","unknown_sink")):
            nodes[n]={"position":[float(i),0.,0.],"floor":0,"roles":[],"regions":[],
                      "entities":[],"adjacent":[]}
        for x,y in zip(nodes,list(nodes)[1:]):
            for a,b in ((x,y),(y,x)):
                eid=f"{a}>{b}"
                edges[eid]={"from":a,"to":b,"path":[nodes[a]["position"],nodes[b]["position"]],"length_m":1.}
                nodes[a]["adjacent"].append(eid)
        data["decision_graph"]["nodes"]=list(nodes)
        data["semantic"]["regions"]={
            "bath":{"category":"bathroom","anchors":["bath_sink"]},
            "kitchen":{"category":"kitchen","anchors":["kitchen_sink"]}}
        data["semantic"]["entities"]={n:{"name":"sink","category":"sink","region":r,
                "threshold":None,"status":"confirmed","targets":[{"node":n,"kind":"near_landmark"}]}
                for n,r in [("bath_sink","bath"),("kitchen_sink","kitchen"),("unknown_sink",None)]}
        planner=navigation.Planner(data,[],{"evidence":{"allow_local_candidates":False}},policy="map_only")
        costs,parents=graph_distances(nodes,edges,"a")
        goals={n:(d,"a",parents) for n,d in costs.items() if d>=.6}
        _,objectives=query_anchors(planner,"Walk to the bathroom sink.",goals=goals,distances=costs,current="a")
        with patch.object(planner,"steerable",return_value=True):
            proposals,groups=planner.mapped_routes(nodes["a"]["position"],np.array([1.,0.,0.]),
                                                        None,"a",goals,objectives,"topology")
        self.assertEqual(set(proposals),{"bath_sink","kitchen_sink","unknown_sink"})
        self.assertEqual([r["node"] for r in groups[3]],["bath_sink"])
        self.assertEqual([r["node"] for r in groups[4]],["kitchen_sink","unknown_sink"])
        self.assertEqual(set(r["node"] for r in groups[2]),set(proposals))
        self.assertEqual(set(r["node"] for r in groups[1]),set(proposals))

    def test_ordered_retrieval_preserves_topology_candidate_group(self):
        from cognitive_vln.mapping.geometry import graph_distances
        data=minimal_map(); nodes=data["geometry"]["nodes"]; edges=data["geometry"]["edges"]
        for i,n in enumerate(("a","sink","near_bed","far_bed")):
            nodes[n]={"position":[float(i),0.,0.],"floor":0,"roles":[],"regions":[],"entities":[],"adjacent":[]}
        for x,y in zip(nodes,list(nodes)[1:]):
            for a,b in ((x,y),(y,x)):
                eid=f"{a}>{b}"
                edges[eid]={"from":a,"to":b,"path":[nodes[a]["position"],nodes[b]["position"]],"length_m":1.}
                nodes[a]["adjacent"].append(eid)
        data["decision_graph"]["nodes"]=list(nodes)
        data["semantic"]["entities"]={n:{"name":"sink" if n=="sink" else "bed","region":None,
                "threshold":None,"status":"confirmed","targets":[{"node":n,"kind":"near_landmark"}]}
                for n in nodes if n!="a"}
        planner=navigation.Planner(data,[],{"evidence":{"allow_local_candidates":False}},policy="map_only")
        costs,parents=graph_distances(nodes,edges,"a")
        goals={n:(d,"a",parents) for n,d in costs.items() if d>=.6}
        _,objectives=query_anchors(planner,"Pass the bed. Wait by the sink.",goals=goals,distances=costs,current="a")
        with patch.object(planner,"steerable",return_value=True):
            _,groups=planner.mapped_routes(nodes["a"]["position"],np.array([1.,0.,0.]),None,"a",goals,objectives,"topology")
        self.assertEqual([r["node"] for r in groups[2]],["near_bed","sink","far_bed"])
        self.assertIn("sink",[r["node"] for r in groups[1]])
        self.assertEqual([r["node"] for r in groups[3]],["sink"])

    def test_no_scan_even_if_flag_is_set(self):
        planner = navigation.Planner(minimal_map(), [], {"evidence": {
            "allow_local_candidates": False, "max_route_m": 18., "max_moves": 8}}, policy="map_only")
        planner.scan_available = True
        with patch.object(planner, "anchor_list", return_value=[]):
            _, options, _ = planner.options([0., 0., 0.], [0., 0., -1.], None, "Wait.",
                                              {"movements": []}, set())
        self.assertEqual([r["kind"] for r in options], ["stop", "replan"])

    def test_navigate_does_not_call_extended_runtime(self):
        data = minimal_map()
        before = copy.deepcopy(data)
        cfg = {"evidence": {"allow_local_candidates": False, "max_route_m": 18.,
                            "max_moves": 8, "arrival_m": .26, "history_full": 12,
                            "history_compact": 4},
               "execution": {"max_actions": 500, "max_travel_m": 125.},
               "decision": {"max_decisions": 3}}
        sim = SimpleNamespace(reset=lambda *a: {}, pose=lambda: {"position": [0., 0., 0.]},
                              forward=lambda: np.array([0., 0., -1.]))
        task = SimpleNamespace(start=[0., 0., 0.], rotation=[], instruction="Wait.")
        live = SimpleNamespace(local=None, capture=lambda *a: True,
                               last_views={"front":{"rgb":np.zeros((32,32,3),dtype=np.uint8)}})
        def choose_stop(req):
            self.assertTrue(Path(req["image"]).is_file())
            payload = json.loads(req["prompt"].rsplit("\nBest letter:", 1)[0])
            self.assertEqual(len(payload["environment"]["visual_evidence"]),1)
            self.assertEqual([c["action"] for c in payload["candidates"]], ["stop", "replan"])
            return {"scores": {req["ids"][0]: 1., req["ids"][1]: 0.},
                    "input_tokens": 20, "output_tokens": 0, "seconds": 0.}
        worker = SimpleNamespace(call=choose_stop)
        with tempfile.TemporaryDirectory() as root, \
                patch.object(navigation, "Live", return_value=live), \
                patch.object(navigation.Planner, "attach_start", autospec=True,
                             side_effect=lambda self, p, local: setattr(self, "start_attachment",
                                 {"kind": "mapped", "position": p, "node_position": p})), \
                patch.object(navigation.Planner, "anchor_list", return_value=[]), \
                patch.object(navigation, "LiveSemantic", side_effect=AssertionError("online detector")), \
                patch.object(navigation, "rank", side_effect=AssertionError("extended policy")):
            result = navigation.navigate(sim, task, data, [], cfg, worker, "full",
                                         live_dir=Path(root)/"full"/"live_semantics"/"episode", policy="map_only")
            self.assertEqual(len(list(Path(root).rglob("*.png"))), 1)
        self.assertEqual(result["terminal"], "stop")
        self.assertEqual(result["navigation_policy"], "map_only")
        self.assertEqual(result["embedding"]["calls"], 0)
        self.assertFalse(result["live_semantics"]["enabled"])
        self.assertIsNone(result["semantic_retrieval"])
        self.assertEqual(data, before)

    def test_evaluate_default_does_not_initialize_embedding_or_detector_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {"protocol": "test", "sensors": {}, "student": {"model_python": "python",
                   "weights": "qwen"}, "seed": 173, "gpu": 0, "evaluation_tasks": 0,
                   "annotation": "goals", "reference": "references", "scene": "fixture",
                   "live_semantics": {"enabled": True}}
            data = minimal_map()
            data["source"]["scene_identity"] = {"fixture": True}
            data["capture_root"] = str(root)
            for name, obj in (("config.json", cfg), ("split.json", {"evaluation": [], "scene": "fixture"}),
                              ("map.json", data)):
                (root/name).write_text(json.dumps(obj))
            assets = SimpleNamespace(path=root, identity=lambda: {"fixture": True})
            from contextlib import nullcontext
            kinds = []
            def create_worker(python, kind, weights, log, **kwargs):
                kinds.append(kind)
                self.assertEqual(kind, "qwen-rank")
                return nullcontext(SimpleNamespace(meta={"test": True}))
            with patch.object(evaluate, "scene", return_value=assets), \
                    patch.object(evaluate.Floor, "load", return_value=None), \
                    patch.object(evaluate, "ModelWorker", side_effect=create_worker), \
                    patch.object(evaluate, "Habitat", return_value=nullcontext(None)), \
                    patch.object(evaluate, "annotation", side_effect=[{"episodes": []}, {}]), \
                    patch.object(evaluate, "EmbeddingSearch", side_effect=AssertionError("embedding initialized")):
                evaluate.main(["--config", str(root/"config.json"), "--map", str(root/"map.json"),
                               "--output", str(root/"result"), "--allow-legacy-flat-map"])
            self.assertEqual(kinds, ["qwen-rank"])
            protocol = json.loads((root/"result"/"protocol.json").read_text())
            self.assertEqual(protocol["navigation_policy"], "map_only")
            self.assertFalse((root/"result"/"embedding.json").exists())

    def test_protocol_distinguishes_modes(self):
        simple, extended = policy_protocol("map_only"), policy_protocol("extended")
        self.assertEqual(simple["semantic_retrieval"],"ordered_instruction_mentions_reachable_region_soft_v3")
        self.assertFalse(simple["scan_action"])
        self.assertTrue(extended["scan_action"])
        self.assertEqual(simple["visual_decision"], "current_rgb_only")
        self.assertEqual(extended["visual_decision"], "current_rgb_only")
        self.assertNotEqual(simple["navigation_policy"], extended["navigation_policy"])


if __name__ == "__main__":
    unittest.main()

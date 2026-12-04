"""Regression tests for the map-only controlled experiment (no model/GPU needed)."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from cognitive_vln.v3 import evaluate, navigation
from cognitive_vln.v3.evaluate import policy_protocol, validate_frozen_map
from cognitive_vln.v3.map_only_policy import query_anchors, rank


def minimal_map():
    return {
        "schema_version": 3,
        "source": {"uses_reference_geometry": False,
                   "task_mapping_protocol": "random_task_semantic_local_then_global",
                   "whole_map_review_mode": "gpt"},
        "exploration_audit": {"ready": True, "reference_used": False,
                              "completion_claim": "local_then_global_sensor_evidence_only"},
        "floor_maps": [{"id": 0, "verified_links": []}],
        "geometry": {"nodes": {"a": {"position": [0., 0., 0.], "floor": 0,
                                     "roles": [], "regions": [], "entities": [], "adjacent": []}},
                     "edges": {}},
        "semantic": {"regions": {}, "entities": {}, "relations": {}},
        "decision_graph": {"nodes": ["a"], "edges": {}},
        "settings": {"geometry_mode": "sensor_connected", "robot_clearance_m": .1},
    }


class MapOnlyTests(unittest.TestCase):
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

    def test_original_lexical_anchor_and_unmasked_rank(self):
        planner = SimpleNamespace(regions={}, entities={
            "sink": {"name": "sink", "aliases": ["basin"], "region": None,
                     "targets": [{"node": "a"}]},
            "bed": {"name": "bed", "aliases": [], "region": None,
                    "targets": [{"node": "b"}]},
        })
        self.assertEqual(query_anchors(planner, "Walk past the bed. Wait by the basin."), (set(), {"a"}))
        worker = SimpleNamespace(call=lambda req: {"scores": {"A": 0., "B": 1.}})
        picked, log = rank(worker, {"instruction": "wait by the basin"}, [{"id": "A"}, {"id": "B"}])
        self.assertEqual(picked, "B")
        self.assertNotIn("image", log["input"])
        self.assertEqual(log["rule"], "raw_logit_argmax")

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
        live = SimpleNamespace(local=None, capture=lambda *a: True)
        def choose_stop(req):
            self.assertNotIn("image", req)
            payload = json.loads(req["prompt"].rsplit("\nBest letter:", 1)[0])
            self.assertNotIn("visual_evidence", payload["environment"])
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
                patch.object(navigation, "save_current", side_effect=AssertionError("save image")), \
                patch.object(navigation, "decision_visual", side_effect=AssertionError("visual decision")), \
                patch.object(navigation, "rank", side_effect=AssertionError("extended policy")):
            result = navigation.navigate(sim, task, data, [], cfg, worker, "full",
                                         live_dir=Path(root)/"live", policy="map_only")
            self.assertEqual(list(Path(root).iterdir()), [])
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
        self.assertFalse(simple["scan_action"])
        self.assertTrue(extended["scan_action"])
        self.assertEqual(simple["visual_decision"], "text_only")
        self.assertEqual(extended["visual_decision"], "current_rgb_only")
        self.assertNotEqual(simple["navigation_policy"], extended["navigation_policy"])


if __name__ == "__main__":
    unittest.main()

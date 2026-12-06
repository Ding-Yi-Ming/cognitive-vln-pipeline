"""Deterministic score fixtures test recall plumbing, not real model accuracy."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
import numpy as np

from cognitive_vln.v3.blink_recall import rank_atomic, merge_goals, distinct_goals
from cognitive_vln.v3.candidate_supplement import MODEL_ID, BlinkSupplement, propose
from cognitive_vln.v3.map_only_policy import rank
from cognitive_vln.v3.map_only_retrieval import decision_input
from cognitive_vln.v3.navigation import Planner


def option(goal, rid, targets=(), *, distance=1., kind="known"):
    return {"id": goal, "goal": goal, "kind": kind, "regions": [rid],
            "destination": {"roles": [], "targets": list(targets)}, "evidence": [],
            "onward": [], "direction": "straight", "distance_m": distance,
            "path": [[0., 0., 0.], [distance, 0., 0.]]}


def fixture():
    regions = {
        "bath1": {"label": "toilet", "category": "toilet", "features": [], "anchors": ["b1"]},
        "bath2": {"label": "washroom", "category": "washroom", "features": [], "anchors": ["b2"]},
        "dine": {"label": "dining room", "category": "dining room", "features": ["glass table"], "anchors": ["d"]},
    }
    def model_scores(qs, ls):
        # Route descriptions deliberately flat: only atomic recall can add
        # the two related rooms and actual mapped object destinations.
        return [[{"toilet": .9, "washroom": .89, "dining room": .1,
                  "commode": .88, "chair": .1, "glass table": .02}.get(label, .05)
                 for label in ls] for _ in qs]
    ranker = SimpleNamespace(meta={"model": MODEL_ID}, gap=.15, strategy="clauses",
                              score_many=model_scores)
    ranker.score = lambda q, ls: model_scores([q], ls)[0]
    planner = Planner.__new__(Planner)
    planner.regions = regions
    planner.nodes = {}
    planner.entities = {
        "t": {"name": "commode", "status": "unconfirmed_detection", "region": "bath1",
              "targets": [{"node": "t", "kind": "near_landmark", "approach_role": "primary"}],
              "coarse_anchor": "b1"},
        "bad": {"name": "toilet", "status": "rejected", "region": "dine",
                "targets": [{"node": "d", "kind": "near_landmark"}]},
        "chair": {"name": "chair", "status": "confirmed", "region": "dine",
                  "targets": [{"node": "d", "kind": "near_landmark"}]},
        "unreachable": {"name": "toilet", "status": "confirmed", "region": "bath1",
                        "targets": [{"node": "absent", "kind": "near_landmark"}]},
    }
    planner.layered_landmarks = True
    planner.local_object_activation_m = 3.
    planner.decision_targets = {}
    planner.coarse_object_hints = {}
    planner.data = {"source": {}, "semantic": {}}
    planner.cfg = {"history_compact": 4, "history_full": 12}
    pool = [option("d", "dine"), option("b1x", "bath1"), option("b1", "bath1"),
            option("b2", "bath2"), option("t", "bath1")]
    for i, o in enumerate(pool):
        o["path"][-1] = [float(i+1), 0., 0.]
    base = [pool[0], {"id": "STOP", "goal": "STOP", "kind": "stop", "evidence": [], "stop_evidence": []},
            {"id": "REPLAN", "goal": "REPLAN", "kind": "replan", "evidence": []}]
    return ranker, planner, pool, base


class BlinkRecallTests(unittest.TestCase):
    def test_semantically_related_nodes_added_before_truncation(self):
        model, planner, pool, base = fixture()
        snapshot = deepcopy(base)
        additions, log = propose(model, planner, None, "Go into the bathroom.", {"movements": []}, pool, base, ())
        self.assertEqual(base, snapshot)
        self.assertIn("b1", additions)
        self.assertIn("b2", additions)
        self.assertIn("t", additions)
        self.assertNotIn("d", additions)
        self.assertNotIn("absent", additions)
        self.assertEqual(log["clauses"][0]["eligible"], [])
        self.assertEqual(set(log["atomic_recall"]["selected_goals"]), set(additions))
        self.assertEqual(log["atomic_recall"]["scoring_calls"], 1)
        self.assertEqual(len(additions), len(set(additions)))
        self.assertLess(additions.index("b1"), additions.index("b1x"))
        # Same physical region labels do not erase distinct room instances.
        self.assertLess(additions.index("b2"), additions.index("b1x"))

    def test_real_map_record_only_no_similarity_or_synonym_in_qwen(self):
        model, planner, pool, base = fixture()
        extra, log = propose(model, planner, None, "Go into the bathroom.", {"movements": []}, pool, base, ())
        row = deepcopy(next(o for o in pool if o["goal"] == "t"))
        planner.recalled_targets(row, log["atomic_recall"]["selected_evidence"]["t"])
        self.assertEqual(row["destination"]["targets"], [
            {"entity": "t", "name": "commode", "kind": "near_landmark",
             "semantic_confidence": "possible", "status": "unconfirmed_detection",
             "requires_visual_confirmation": True}])
        self.assertEqual(planner.decision_targets, {})
        options = deepcopy(base) + [row]
        for i, o in enumerate(options):
            o["id"] = chr(65+i)
        payload = decision_input(planner, None, [0., 0., 0.], [0., 0., 1.],
                                 options, {"movements": []}, "Go into the bathroom.", "compact", "fine")
        self.assertNotIn("semantic_retrieval", payload)
        self.assertTrue(all("related_evidence" not in o for o in payload["candidates"]))
        self.assertNotIn("score", str(payload))
        worker = SimpleNamespace(call=lambda req: {"scores": {"A": 0., "B": 3., "C": 1., "D": 0.}})
        picked, scoring = rank(worker, payload, options, "current.jpg")
        self.assertEqual(picked, "B")
        self.assertNotIn("Blink", scoring["input"]["system"])

    def test_far_object_uses_coarse_anchor_not_unverified_approach(self):
        model, planner, pool, base = fixture()
        next(o for o in pool if o["goal"] == "t")["distance_m"] = 8.
        _, log = propose(model, planner, None, "Go into the bathroom.", {"movements": []}, pool, base, ())
        facts = log["atomic_recall"]["selected_evidence"]["b1"]
        self.assertTrue(any(f["mode"] == "coarse" and f["entity"] == "t" for f in facts))
        row = deepcopy(next(o for o in pool if o["goal"] == "b1"))
        planner.recalled_targets(row, facts)
        self.assertEqual(row["destination"]["targets"], [])
        hint = planner.coarse_object_hints["b1"][0]
        self.assertEqual(hint["object"], "commode")
        self.assertEqual(hint["semantic_confidence"], "possible")
        self.assertIn("not an object approach or arrival",hint["meaning"])

    def test_flat_scores_abstain_and_excluded_goals_preserved(self):
        model, planner, pool, base = fixture()
        model.score_many = lambda qs, ls: [[.2]*len(ls) for q in qs]
        additions, log = propose(model, planner, None, "Go into the bathroom.", {"movements": []}, pool, base, ())
        self.assertEqual(additions, [])
        self.assertEqual(log["atomic_recall"]["eligible_goals"], 0)
        model, planner, pool, base = fixture()
        additions, log = propose(model, planner, None, "Go into the bathroom.", {"movements": []}, pool, base, ("b1","t"))
        self.assertNotIn("b1", additions)
        self.assertNotIn("t", additions)

    def test_atomic_error_falls_back_to_route_recall(self):
        model, planner, pool, base = fixture()
        def scores(qs, ls):
            if ls[0].startswith("Start moving"):
                return [[.05,.05,.8,.05,.05] for q in qs]
            raise RuntimeError("atomic call failed")
        model.score_many = scores
        added, log = propose(model, planner, None, "Go into the bathroom.", {"movements": []}, pool, base, ())
        self.assertEqual(added, ["b1"])
        self.assertEqual(log["atomic_recall"]["status"], "error")

    def test_budget_and_route_channel(self):
        self.assertEqual(merge_goals(["a","b","c"],["d","b","e"],4),
                         {"a":"atomic","d":"route","b":"atomic","e":"route"})
        self.assertEqual(merge_goals(["a"],["b"],0), {})

    def test_duplicate_location_does_not_consume_extra_slot(self):
        model, planner, pool, base = fixture()
        b1 = next(o for o in pool if o["goal"] == "b1")
        alias = deepcopy(b1)
        alias.update(id="alias", goal="alias")
        alias["path"][-1][0] += .2
        other = deepcopy(alias)
        other.update(id="other", goal="other", regions=["bath2"])
        other["path"][-1][0] += .04
        accept, skipped = distinct_goals(planner, pool+[alias,other], base+[b1], [])
        self.assertEqual(merge_goals(["alias", "other", "t"],[],2,accept=accept),
                         {"other":"atomic", "t":"atomic"})
        self.assertEqual(skipped["alias"]["representative"], "b1")

    def test_distant_clustering_uses_graph_and_preserves_near_fine_options(self):
        model, planner, pool, base = fixture()
        planner.local_object_activation_m = 2.3
        representative = option("rep", "bath1", distance=8.)
        candidate = option("near_rep", "bath1", distance=8.8)
        planner.nodes = {"rep":{"floor":0,"adjacent":["e"]},
                         "near_rep":{"floor":0,"adjacent":[]}}
        planner.edges = {"e":{"to":"near_rep","length_m":.9}}
        planner.blocked = set()
        accept, skipped = distinct_goals(planner, [representative,candidate], [representative], [])
        self.assertFalse(accept("near_rep", {}))
        self.assertEqual(skipped["near_rep"]["reason"], "coarse_cluster")
        planner.blocked = {"e"}
        accept, _ = distinct_goals(planner, [representative,candidate], [representative], [])
        self.assertTrue(accept("near_rep", {}))  # close across blocked route
        planner.blocked = set()
        representative["distance_m"] = 2.
        accept, _ = distinct_goals(planner, [representative,candidate], [representative], [])
        self.assertTrue(accept("near_rep", {}))  # near robot: keep finer options
        representative["distance_m"] = 8.
        candidate["destination"]["targets"] = [{"entity":"t","name":"commode","kind":"near_landmark"}]
        accept, _ = distinct_goals(planner, [representative,candidate], [representative], [])
        self.assertTrue(accept("near_rep", {}))  # do not erase new target information
        candidate["destination"]["targets"] = []
        candidate["regions"] = ["bath2"]
        accept, _ = distinct_goals(planner, [representative,candidate], [representative], [])
        self.assertTrue(accept("near_rep", {}))  # distinct mapped rooms

    def test_score_many_equals_single_calls(self):
        model = BlinkSupplement.__new__(BlinkSupplement)
        vectors = {"q1":[1.,0.],"q2":[0.,1.],"a":[1.,0.],"b":[0.,1.]}
        model.model = SimpleNamespace(encode=lambda texts, normalize: np.array([vectors[t] for t in texts]))
        np.testing.assert_array_equal(model.score_many(["q1","q2"],["a","b"]),
                                      [model.score(q,["a","b"]) for q in ["q1","q2"]])


if __name__ == "__main__":
    unittest.main()

"""No model weights/GPU needed: validate retrieval plumbing and invariants."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import numpy as np

from cognitive_vln.v3.blink_evidence import retrieve, enrich
from cognitive_vln.v3.candidate_supplement import MODEL_ID, BlinkSupplement
from cognitive_vln.v3.map_only_policy import rank
from cognitive_vln.v3.map_only_retrieval import decision_input


def option(oid, rid, targets=(), events=(), onward=()):
    return {"id": oid, "goal": oid, "kind": "known", "regions": [rid],
            "destination": {"roles": [], "targets": list(targets)},
            "evidence": list(events), "onward": list(onward), "direction": "straight",
            "distance_m": 1., "path": [[0., 0., 0.], [1., 0., 0.]]}


def fixture():
    regions = {
        "bath1": {"label": "bathroom", "features": []},
        "bath2": {"label": "bathroom", "features": []},
        "dine": {"label": "dining room", "features": []},
    }
    ranker = SimpleNamespace(meta={"model": MODEL_ID}, gap=.15)
    ranker.score_many = lambda qs, ls: [[{"bathroom": .8, "toilet": .9, "sink": .2,
                                         "dining room": .1, "chair": .1}.get(label, .05)
                                        for label in ls] for q in qs]
    planner = SimpleNamespace(regions=regions, entities={}, candidate_supplement=ranker,
                              candidate_ranking={}, data={"source": {}, "semantic": {}},
                              nodes={}, cfg={"history_compact": 4, "history_full": 12})
    options = [option("A", "bath1", [{"name": "sink", "kind": "near_landmark", "semantic_confidence": "verified"}]),
               {"id": "B", "goal": "STOP", "kind": "stop", "evidence": [], "stop_evidence": []},
               {"id": "C", "goal": "REPLAN", "kind": "replan", "evidence": []},
               option("D", "bath2", [{"name": "toilet", "kind": "observe_landmark", "semantic_confidence": "possible"}]),
               option("E", "dine", [{"name": "chair", "kind": "near_landmark", "semantic_confidence": "verified"}])]
    return planner, options


class BlinkEvidenceTests(unittest.TestCase):
    def test_related_region_does_not_create_toilet(self):
        planner, options = fixture()
        snapshot = deepcopy(options)
        clauses, hits, stats = retrieve(planner.candidate_supplement, planner, options,
                                        "Go into the toilet.", {}, limit=2)
        self.assertEqual(clauses, ["Go into the toilet"])
        self.assertEqual(stats["scoring_calls"], 1)
        self.assertIn({"scope": "destination_region", "label": "bathroom",
                       "region_id": "bath1", "clause": 0, "score": .8}, hits["A"])
        self.assertNotIn("toilet", [h["label"] for h in hits["A"]])
        self.assertIn("toilet", [h["label"] for h in hits["D"]])
        toilet = next(h for h in hits["D"] if h["label"] == "toilet")
        self.assertEqual(toilet["kind"], "observe_landmark")
        self.assertEqual(toilet["semantic_confidence"], "possible")
        self.assertNotIn("B", hits)
        self.assertNotIn("C", hits)
        self.assertEqual(options, snapshot)

    def test_real_prompt_keeps_base_options_and_qwen_authority(self):
        planner, options = fixture()
        snapshot = deepcopy(options)
        history = {"movements": []}
        def pack():
            return decision_input(planner, None, [0., 0., 0.], [0., 0., 1.],
                                  options, history, "Go into the toilet.", "compact", "fine")
        ranker = planner.candidate_supplement
        planner.candidate_supplement = None
        baseline = pack()
        planner.candidate_supplement = ranker
        enriched = pack()
        self.assertEqual(options, snapshot)
        self.assertEqual([r["id"] for r in enriched["candidates"]], list("ABCDE"))
        self.assertNotIn("related_evidence", enriched["candidates"][1])
        self.assertNotIn("related_evidence", enriched["candidates"][2])
        self.assertIn("related_evidence", enriched["candidates"][0])
        self.assertTrue(all("score" not in h for row in enriched["candidates"]
                            for h in row.get("related_evidence", [])))
        clean = deepcopy(enriched)
        clean.pop("semantic_retrieval")
        for row in clean["candidates"]:
            row.pop("related_evidence", None)
        self.assertEqual(clean, baseline)
        self.assertEqual(planner.candidate_ranking["semantic_evidence"]["status"], "ok")
        worker = SimpleNamespace(call=lambda request: {"scores": {"A": 0., "B": 3., "C": 1., "D": 2., "E": 0.}})
        picked, log = rank(worker, enriched, options, "current.jpg")
        self.assertEqual(picked, "B")  # Blink is never allowed to veto STOP.
        self.assertIn("text relevance only", log["input"]["system"])
        self.assertEqual(log["rule"], "raw_logit_argmax")

    def test_flat_and_failure_leave_payload_unchanged(self):
        planner, options = fixture()
        payload = {"candidates": [{"id": o["id"]} for o in options]}
        baseline = deepcopy(payload)
        planner.candidate_supplement.score_many = lambda qs, ls: [[.5]*len(ls) for q in qs]
        enrich(planner, options, payload, "go into the toilet", {}, compact=True)
        self.assertEqual(payload, baseline)
        self.assertEqual(planner.candidate_ranking["semantic_evidence"]["hint_count"], 0)
        planner.candidate_supplement.score_many = lambda qs, ls: [[float("nan")]*len(ls) for q in qs]
        enrich(planner, options, payload, "go into the toilet", {}, compact=True)
        self.assertEqual(payload, baseline)
        self.assertEqual(planner.candidate_ranking["semantic_evidence"]["status"], "error")

    def test_worker_compatibility_and_scoped_route_evidence(self):
        planner, options = fixture()
        ranker = planner.candidate_supplement
        del ranker.score_many
        ranker.score = lambda q, ls: [.9 if label == "bathroom" else .1 for label in ls]
        events = {"E": [{"type": "enter_region", "label": "bathroom", "region": "bath1", "s_m": 1.2}]}
        _, hits, stats = retrieve(ranker, planner, options, "enter the toilet", events)
        self.assertEqual(stats["scoring_calls"], 1)
        route = next(h for h in hits["E"] if h["scope"] == "route_event")
        self.assertEqual(route["region_id"], "bath1")
        self.assertEqual(route["s_m"], 1.2)
        self.assertEqual(route["kind"], "enter_region")

    def test_non_blink_never_scores(self):
        planner, options = fixture()
        planner.candidate_supplement.meta["model"] = "other-model"
        planner.candidate_supplement.score_many = lambda *a: self.fail("must not score")
        payload = {"candidates": [{"id": o["id"]} for o in options]}
        baseline = deepcopy(payload)
        enrich(planner, options, payload, "go into the toilet", {}, compact=True)
        self.assertEqual(payload, baseline)
        self.assertEqual(planner.candidate_ranking, {})

    def test_proposal_error_does_not_retry_encoder(self):
        planner, options = fixture()
        planner.candidate_ranking["error"] = "worker unavailable"
        planner.candidate_supplement.score_many = lambda *a: self.fail("must not retry")
        payload = {"candidates": [{"id": o["id"]} for o in options]}
        baseline = deepcopy(payload)
        enrich(planner, options, payload, "go into the toilet", {}, compact=True)
        self.assertEqual(payload, baseline)
        self.assertEqual(planner.candidate_ranking["semantic_evidence"]["status"], "skipped")

    def test_score_many_is_equivalent_to_individual_calls(self):
        model = BlinkSupplement.__new__(BlinkSupplement)
        vectors = {"q1": [1., 0.], "q2": [0., 1.], "a": [1., 0.], "b": [0., 1.]}
        model.model = SimpleNamespace(encode=lambda texts, normalize: np.array([vectors[t] for t in texts]))
        result = model.score_many(["q1", "q2"], ["a", "b"])
        expected = np.asarray([model.score(q, ["a", "b"]) for q in ["q1", "q2"]])
        np.testing.assert_array_equal(result, expected)


if __name__ == "__main__":
    unittest.main()

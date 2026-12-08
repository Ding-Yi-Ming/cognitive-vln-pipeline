import unittest
from contextlib import nullcontext
from types import SimpleNamespace
import numpy as np

from cognitive_vln.model_worker import Qwen3Reranker

from cognitive_vln.v3.candidate_supplement import (
    RERANKER_SUPPLEMENT, RerankerSupplement, load_supplement,
)
from scripts.compare_reranker_candidate_replay import matched_budget_ids, replay_decision, summarize


class FakeWorker:
    meta = {"model": "Qwen3-Reranker-4B"}

    def __init__(self, scores, output_tokens=0):
        self.scores = scores
        self.output_tokens = output_tokens
        self.requests = []

    def call(self, request):
        self.requests.append(request)
        return {"scores": self.scores, "input_tokens": 100, "output_tokens": self.output_tokens,
                "seconds": .5}


def fixture():
    instruction = "walk to the bed"
    query = "Navigation instruction: walk to the bed Current region: bedroom. Already travelled: start of instruction."
    trace = {
        "current_node": "start", "pool": [{"goal": name} for name in "abcd"],
        "base_goals": ["a", "STOP", "REPLAN"], "previous_blink_goals": [],
        "added_goals": ["b"],
        "blink_calls": [{"query": query, "passages": ["a route", "b route", "c route", "d route"],
                         "scores": [.1, .9, .1, .1]}],
    }
    return instruction, trace


class RerankerCandidateComparisonTest(unittest.TestCase):
    def test_worker_batches_preserve_order_and_use_last_logits(self):
        class Tensor(np.ndarray):
            def float(self):
                return self
            def cpu(self):
                return self

        class Inputs(dict):
            def to(self, device):
                self.device = device
                return self

        class Tokenizer:
            def __call__(self, prompts, **kwargs):
                self.calls = getattr(self, "calls", []) + prompts
                self.kwargs = kwargs
                return {"input_ids": [[int(p.split("route ")[1])] for p in prompts]}

            def pad(self, inputs, **kwargs):
                self.padded = inputs["input_ids"]
                return Inputs(input_ids=np.array(self.padded),
                              attention_mask=np.ones((len(self.padded), 3), dtype=int))

        sizes = []
        def model(input_ids, attention_mask, use_cache, logits_to_keep):
            self.assertFalse(use_cache)
            self.assertEqual(logits_to_keep, 1)
            sizes.append(len(input_ids))
            logits = np.zeros((len(input_ids), 1, 3)).view(Tensor)
            logits[:, -1, 0] = 2.
            logits[:, -1, 1] = input_ids[:, 1]
            return SimpleNamespace(logits=logits)

        worker = Qwen3Reranker.__new__(Qwen3Reranker)
        tokenizer = Tokenizer()
        worker.tokenizer = tokenizer
        worker.prefix_ids = [100]
        worker.suffix_ids = [101]
        worker.max_length = 100
        worker.model = model
        worker.answer_ids = [0, 1]
        worker.torch = SimpleNamespace(cuda=SimpleNamespace(reset_peak_memory_stats=lambda: None,
            max_memory_allocated=lambda: 0), inference_mode=nullcontext,
            sigmoid=lambda v: (1/(1+np.exp(-v))).view(Tensor))
        result = worker.infer({"query": "walk to bed", "passages": [f"route {i}" for i in range(18)]})
        self.assertEqual(sizes, [16, 2])
        self.assertEqual(result["scores"], [float(i-2) for i in range(18)])
        self.assertEqual(result["input_tokens"], 54)
        self.assertEqual(result["output_tokens"], 0)
        self.assertTrue(all("<Instruct>:" in p and "<Query>: walk to bed" in p
                            and "<Document>: route " in p for p in tokenizer.calls))
        self.assertEqual(tokenizer.padded, [[100, 16, 101], [100, 17, 101]])
        self.assertNotIn("truncation", tokenizer.kwargs)
        self.assertAlmostEqual(result["probabilities"][2], .5)
        worker.max_length = 2
        with self.assertRaises(ValueError):
            worker.infer({"query": "walk to bed", "passages": ["route 0"]})

    def test_adapter_and_exact_input(self):
        worker = FakeWorker([.1, .2, .3])
        model = load_supplement(RERANKER_SUPPLEMENT, "weights", worker=worker)
        self.assertEqual(model.score("query", ["a", "b", "c"]).tolist(), [.1, .2, .3])
        self.assertEqual(worker.requests, [{"query": "query", "passages": ["a", "b", "c"]}])
        self.assertEqual((model.calls, model.input_tokens, model.seconds), (1, 100, .5))

    def test_model_required_and_invalid_score_fails(self):
        with self.assertRaises(ValueError):
            load_supplement(RERANKER_SUPPLEMENT, "weights")
        for bad in ([.1], [.1, float("nan")]):
            with self.assertRaises(ValueError):
                RerankerSupplement(FakeWorker(bad)).score("q", ["a", "b"])
        with self.assertRaises(ValueError):
            RerankerSupplement(FakeWorker([.1, .2], 1)).score("q", ["a", "b"])

    def test_comparison_keeps_baseline_and_uses_same_input(self):
        instruction, trace = fixture()
        worker = FakeWorker([-.5, -.5, 2., -.5])
        model = RerankerSupplement(worker)
        row = replay_decision(instruction, trace, "a", "c", model)
        self.assertEqual(row["blink_added"], ["b"])
        self.assertEqual(row["reranker_added"], ["c"])
        self.assertFalse(row["historical_in_blink"])
        self.assertTrue(row["historical_in_reranker"])
        self.assertTrue(row["historical_in_reranker_same_budget"])
        self.assertTrue(row["prior_action_in_reranker"])
        self.assertEqual(row["blink_options"], row["reranker_options"])
        self.assertEqual(worker.requests[0]["query"], trace["blink_calls"][0]["query"])
        self.assertEqual(worker.requests[0]["passages"], trace["blink_calls"][0]["passages"])
        self.assertEqual(summarize([row], True)["reranker_historical_first_covered"], 1)

    def test_goal_diagnostics_distinguish_coverage_from_success(self):
        import sys
        from pathlib import Path
        from unittest.mock import patch
        with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]/"scripts"), *sys.path]):
            from run_candidate_ablation import goal_coverage_summary
        rows = {"a":{"threshold_metrics":{"3":{"sr":1,"osr":1}},
                     "goal_candidate_coverage_3m":{"goal_endpoint_offered":1,"goal_endpoint_selected":1}},
                "b":{"threshold_metrics":{"3":{"sr":0,"osr":1}},
                     "goal_candidate_coverage_3m":{"goal_endpoint_offered":1,"goal_endpoint_selected":0}}}
        summary = goal_coverage_summary(rows)
        self.assertEqual((summary["successes"], summary["oracle_successes"],
                          summary["failed_with_goal_endpoint_offered"]), (1,2,1))

    def test_matched_budget_ignores_gap_but_not_exclusions(self):
        self.assertEqual(matched_budget_ids([[5, 4, 3, 2], [2, 3, 4, 5]],
                                           list("abcd"), ["a"], ["d"], 2),
                         ["b", "c"])
        self.assertEqual(matched_budget_ids([[5, 4, 3, 2]],
                                           list("abcd"), ["a"], ["d"], 0), [])

    def test_previous_nodes_are_not_reintroduced(self):
        instruction, trace = fixture()
        trace["previous_blink_goals"] = ["c"]
        row = replay_decision(instruction, trace, "a", "c",
                              RerankerSupplement(FakeWorker([-.5, -.5, 2., -.5])))
        self.assertEqual(row["reranker_added"], [])

    def test_replay_checks_actual_blink_additions(self):
        instruction, trace = fixture()
        trace["added_goals"] = ["d"]
        with self.assertRaises(ValueError):
            replay_decision(instruction, trace, "a", "c")


if __name__ == "__main__":
    unittest.main()

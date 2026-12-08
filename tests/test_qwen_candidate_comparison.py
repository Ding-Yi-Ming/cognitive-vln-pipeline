import unittest
from contextlib import nullcontext
from types import SimpleNamespace
import numpy as np

from cognitive_vln.model_worker import QwenCandidateScorer

from cognitive_vln.v3.candidate_supplement import (
    QWEN_SUPPLEMENT, QwenSupplement, load_supplement,
)
from scripts.compare_qwen_candidate_replay import replay_decision, summarize


class FakeWorker:
    meta = {"model": "Qwen3.5-0.8B"}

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


class QwenCandidateComparisonTest(unittest.TestCase):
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
            def apply_chat_template(self, messages, **kwargs):
                self.kwargs = kwargs
                return messages[1]["content"]

            def __call__(self, prompts, **kwargs):
                self.padding = kwargs
                return Inputs(input_ids=np.array([int(p.split("route ")[1].split("\n")[0]) for p in prompts]),
                              attention_mask=np.ones((len(prompts), 4), dtype=int))

        sizes = []
        def model(input_ids, attention_mask, use_cache, logits_to_keep):
            self.assertFalse(use_cache)
            self.assertEqual(logits_to_keep, 1)
            sizes.append(len(input_ids))
            logits = np.zeros((len(input_ids), 1, 3)).view(Tensor)
            logits[:, -1, 0] = 2.
            logits[:, -1, 1] = input_ids
            return SimpleNamespace(logits=logits)

        worker = QwenCandidateScorer.__new__(QwenCandidateScorer)
        tokenizer = Tokenizer()
        worker.processor = SimpleNamespace(tokenizer=tokenizer)
        worker.model = model
        worker.answer_ids = [0, 1]
        worker.torch = SimpleNamespace(cuda=SimpleNamespace(reset_peak_memory_stats=lambda: None,
            max_memory_allocated=lambda: 0), inference_mode=nullcontext)
        result = worker.infer({"query": "walk to bed", "passages": [f"route {i}" for i in range(18)]})
        self.assertEqual(sizes, [16, 2])
        self.assertEqual(result["scores"], [float(i-2) for i in range(18)])
        self.assertEqual(result["input_tokens"], 72)
        self.assertEqual(result["output_tokens"], 0)
        self.assertFalse(tokenizer.kwargs["enable_thinking"])
        self.assertNotIn("truncation", tokenizer.padding)

    def test_adapter_and_exact_input(self):
        worker = FakeWorker([.1, .2, .3])
        model = load_supplement(QWEN_SUPPLEMENT, "weights", worker=worker)
        self.assertEqual(model.score("query", ["a", "b", "c"]).tolist(), [.1, .2, .3])
        self.assertEqual(worker.requests, [{"query": "query", "passages": ["a", "b", "c"]}])
        self.assertEqual((model.calls, model.input_tokens, model.seconds), (1, 100, .5))

    def test_model_required_and_invalid_score_fails(self):
        with self.assertRaises(ValueError):
            load_supplement(QWEN_SUPPLEMENT, "weights")
        for bad in ([.1], [.1, float("nan")]):
            with self.assertRaises(ValueError):
                QwenSupplement(FakeWorker(bad)).score("q", ["a", "b"])
        with self.assertRaises(ValueError):
            QwenSupplement(FakeWorker([.1, .2], 1)).score("q", ["a", "b"])

    def test_comparison_keeps_baseline_and_uses_same_input(self):
        instruction, trace = fixture()
        worker = FakeWorker([-.5, -.5, 2., -.5])
        model = QwenSupplement(worker)
        row = replay_decision(instruction, trace, "a", "c", model)
        self.assertEqual(row["blink_added"], ["b"])
        self.assertEqual(row["qwen_added"], ["c"])
        self.assertFalse(row["historical_in_blink"])
        self.assertTrue(row["historical_in_qwen"])
        self.assertTrue(row["prior_action_in_qwen"])
        self.assertEqual(row["blink_options"], row["qwen_options"])
        self.assertEqual(worker.requests[0]["query"], trace["blink_calls"][0]["query"])
        self.assertEqual(worker.requests[0]["passages"], trace["blink_calls"][0]["passages"])
        self.assertEqual(summarize([row], True)["qwen_historical_first_covered"], 1)

    def test_previous_nodes_are_not_reintroduced(self):
        instruction, trace = fixture()
        trace["previous_blink_goals"] = ["c"]
        row = replay_decision(instruction, trace, "a", "c",
                              QwenSupplement(FakeWorker([-.5, -.5, 2., -.5])))
        self.assertEqual(row["qwen_added"], [])

    def test_replay_checks_actual_blink_additions(self):
        instruction, trace = fixture()
        trace["added_goals"] = ["d"]
        with self.assertRaises(ValueError):
            replay_decision(instruction, trace, "a", "c")


if __name__ == "__main__":
    unittest.main()

"""CPU-only regression coverage for mapping timing and token accounting."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cognitive_vln.io import read_json
from cognitive_vln.performance import run_metrics, stage, record_gpt, normalize_usage
from cognitive_vln.mapping.teacher_mapping import MappingTeacher

class TestPerformanceLogging(unittest.TestCase):
    def test_actual_usage_cache_and_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with run_metrics(root, "map"):
                with stage("capture"):
                    record_gpt({"event":"response","phase":"TASK","mode":"api","status":"ok",
                                "seconds":2,"usage":{"prompt_tokens":100,"completion_tokens":20,
                                "prompt_tokens_details":{"cached_tokens":80},
                                "completion_tokens_details":{"reasoning_tokens":9}}})
                    with stage("child"):
                        record_gpt({"event":"cache_hit","phase":"TASK","mode":"local_cache","seconds":.1})
                        record_gpt({"event":"response","phase":"TASK","mode":"interactive","status":"ok",
                                    "seconds":3,"usage":None})
            report=read_json(root/"performance.json")
            self.assertEqual(report["status"],"completed")
            gpt=report["gpt"]
            self.assertEqual(gpt["attempts"],2)
            self.assertEqual(gpt["cache_hits"],1)
            self.assertIsNone(gpt["total_tokens"])
            self.assertEqual(gpt["known_total_tokens"],120)
            self.assertEqual(gpt["known_uncached_input_tokens"],20)
            self.assertEqual(gpt["known_reasoning_tokens"],9)
            self.assertEqual(gpt["token_usage_missing_attempts"],1)
            self.assertEqual(gpt["api_seconds"],2)
            self.assertEqual(gpt["interactive_wait_seconds"],3)
            self.assertEqual(report["gpt_by_phase"]["TASK"]["attempts"],2)
            self.assertEqual(len(report["stages"]),2)
            self.assertTrue(all(r["exclusive_seconds"]<=r["wall_seconds"] for r in report["stages"]))
            first=report["run_id"]
            with run_metrics(root, "map"):
                pass
            report=read_json(root/"performance.json")
            self.assertNotEqual(first,report["run_id"])
            self.assertEqual(report["gpt"]["attempts"],0)
            self.assertEqual(len((root/"performance_runs.jsonl").read_text().splitlines()),2)

    def test_failed_run_keeps_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError), run_metrics(tmp,"map"):
                with stage("review"):
                    raise ValueError("invalid")
            report=read_json(Path(tmp)/"performance.json")
            self.assertEqual(report["status"],"failed")
            self.assertEqual(report["stages"][0]["status"],"failed")

    def test_provider_usage_preserved_when_model_json_invalid(self):
        import io
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
                "MAP_LLM_MODEL":"test","MAP_LLM_API_KEY":"test","MAP_LLM_INTERACTIVE_DIR":""}):
            root=Path(tmp)
            teacher=MappingTeacher("gpt",{"max_calls_total":2,"max_output_tokens":50,"timeout_s":5},root)
            raw={"choices":[{"message":{"content":"not JSON"}}],
                 "usage":{"prompt_tokens":30,"completion_tokens":4,"total_tokens":34}}
            with run_metrics(root,"map"):
                with patch("urllib.request.urlopen",return_value=io.BytesIO(json.dumps(raw).encode())):
                    with self.assertRaises(ValueError):
                        teacher.json_request("test",{"phase":"review"},[])
            gpt=read_json(root/"performance.json")["gpt"]
            self.assertEqual(gpt["failed_attempts"],1)
            self.assertEqual(gpt["total_tokens"],34)
            self.assertIsNone(gpt["cached_input_tokens"])

    def test_teacher_model_defaults_and_overrides(self):
        cfg = {"max_calls_total": 1}
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {"MAP_LLM_API_KEY": "fixture"}, clear=True):
            self.assertEqual(MappingTeacher("gpt", cfg, root).model, "gpt-6.1-terra")
            configured = {**cfg, "default_model": "config-default"}
            self.assertEqual(MappingTeacher("gpt", configured, root).model, "config-default")
            with patch.dict(os.environ, {"MAP_LLM_MODEL": "custom-endpoint-model"}):
                self.assertEqual(MappingTeacher("gpt", configured, root).model, "custom-endpoint-model")
                explicit = {**configured, "model": "per-stage-model"}
                self.assertEqual(MappingTeacher("gpt", explicit, root).model, "per-stage-model")

    def test_actual_api_cache_hit_not_charged_again(self):
        import io
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
                "MAP_LLM_MODEL":"test","MAP_LLM_API_KEY":"test","MAP_LLM_INTERACTIVE_DIR":""}):
            root=Path(tmp)
            teacher=MappingTeacher("gpt",{"max_calls_total":2,"max_output_tokens":50,"timeout_s":5},root)
            raw={"choices":[{"message":{"content":"{}"}}],
                 "usage":{"prompt_tokens":30,"completion_tokens":4,"total_tokens":34,
                          "prompt_tokens_details":{"cached_tokens":20}}}
            with run_metrics(root,"map"), stage("review"):
                with patch("urllib.request.urlopen",return_value=io.BytesIO(json.dumps(raw).encode())) as api:
                    self.assertEqual(teacher.json_request("test",{"phase":"review"},[]),{})
                    self.assertEqual(teacher.json_request("test",{"phase":"review"},[]),{})
                    self.assertEqual(api.call_count,1)
            gpt=read_json(root/"performance.json")["gpt"]
            self.assertEqual(gpt["total_tokens"],34)
            self.assertEqual(gpt["cache_hits"],1)
            self.assertAlmostEqual(gpt["input_cache_hit_rate"],2/3)

    def test_usage_invalid_cached_value(self):
        self.assertIsNone(normalize_usage({"input_tokens":2,"output_tokens":1,
                                         "cached_input_tokens":3})["cached_input_tokens"])

if __name__=="__main__":
    unittest.main()

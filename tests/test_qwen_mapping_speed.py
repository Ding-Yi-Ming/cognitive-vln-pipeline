"""CPU regression for the speed-only replay and its evidence/semantic checks."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cognitive_vln.io import file_digest
from scripts.benchmark_qwen_mapping_speed import read_requests, normalize, compare_runs


class SpeedReplayTests(unittest.TestCase):
    def test_exact_archive_image_and_subsets(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            img = root / "sample.jpg"
            img.write_bytes(b"image bytes")
            record = {"images": [img.name], "image_sha256": [file_digest(img)],
                      "request": {"prompt": "inventory", "max_new_tokens": 128},
                      "response": {"text": '["chair"]', "seconds": 2.0}}
            (root / "qwen-discovery-requests.jsonl").write_text((json.dumps(record)+"\n")*5)
            rows = list(read_requests(root, "discovery", 3))
            self.assertEqual([r["index"] for r in rows], [0, 2, 4])
            self.assertEqual(rows[0]["request"]["images"], [str(img.resolve())])
            img.write_bytes(b"changed evidence")
            with self.assertRaisesRegex(ValueError, "changed image evidence"):
                list(read_requests(root, "discovery"))

    def test_compare_categories_not_formatting_and_review_refs(self):
        a = normalize("discovery", {}, {"text": '["chair","sofa"]'})
        b = normalize("discovery", {}, {"text": '```json\n["sofa", "chair"]\n```'})
        self.assertEqual(a, b)
        context = {"id": {"allowed_refs": ["f:front"]}}
        request = {"prompt": "Review\n" + json.dumps(context) + "\nReturn the ID."}
        record = {"id": {"category": "chair", "object_type": "independent_object", "issues": []}}
        self.assertEqual(normalize("review", request, {"text": json.dumps(record)}),
                         normalize("review", request, {"text": json.dumps({"objects": record})}))
        record["id"]["suspect_refs"] = ["other:front"]
        self.assertFalse(normalize("review", request, {"text": json.dumps(record)})["valid"])

    def test_compare_rejects_different_inputs_and_models(self):
        def run(seconds, sha="same", weight="w", category="chair"):
            return {"model": {"weights": {"w": weight}, "config_sha256": "config"}, "rows": [
                {"stage": "discovery", "index": 0, "request_sha256": sha,
                 "replay": {"seconds": seconds}, "replay_normalized": {"valid": True, "categories": [category]}}]}
        self.assertEqual(compare_runs(run(4), run(2))["discovery"]["speedup"], 2)
        self.assertEqual(compare_runs(run(4), run(2,category="sofa"))["discovery"]["changed_requests"], [0])
        for altered in (run(2, sha="different"), run(2, weight="different")):
            with self.assertRaises(ValueError):
                compare_runs(run(4), altered)


if __name__ == "__main__":
    unittest.main()

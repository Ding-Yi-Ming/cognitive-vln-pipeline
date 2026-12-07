"""CPU-only lifecycle tests; no CUDA or checkpoint needed."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from cognitive_vln.instance_label_worker import InstanceLabelWorker
from cognitive_vln.worker import ResidentLabelWorker


class ResidentTests(unittest.TestCase):
    def test_switch_models_and_cleanup_on_error(self):
        events = []

        class Fake:
            def __init__(self, python, kind, path, log, timeout):
                self.model = str(path)
                self.process = SimpleNamespace(pid=len(events)+100)
                events.append(("load", self.model))

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                events.append(("unload", self.model))

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            audit = root/"lifecycle.jsonl"
            with self.assertRaisesRegex(RuntimeError, "simulated error"):
                with ResidentLabelWorker(audit, factory=Fake) as resident:
                    with resident.acquire("python", "instance-label", "model-a", root/"discovery.log") as first:
                        pass
                    with resident.acquire("python", "instance-label", "model-a", root/"review.log") as second:
                        self.assertIs(first, second)
                    with resident.acquire("python", "instance-label", "model-b", root/"review-b.log") as third:
                        self.assertIsNot(first, third)
                        raise RuntimeError("simulated error")
            self.assertEqual(events, [("load", "model-a"), ("unload", "model-a"),
                                      ("load", "model-b"), ("unload", "model-b")])
            rows = [json.loads(line) for line in audit.read_text().splitlines()]
            self.assertEqual([r["event"] for r in rows], ["load", "reuse", "unload", "load", "unload"])
            self.assertEqual(rows[0]["pid"], rows[1]["pid"])
            self.assertEqual(rows[-1]["reason"], "mapping_error")

    def test_cuda_cache_control_keeps_model_and_processor(self):
        worker = InstanceLabelWorker.__new__(InstanceLabelWorker)
        cuda = Mock()
        cuda.memory_allocated.return_value = 50*2**20
        cuda.memory_reserved.side_effect = [100*2**20, 50*2**20]
        cuda.mem_get_info.return_value = (30*2**20, 80*2**20)
        worker.torch = SimpleNamespace(cuda=cuda)
        model, processor = Mock(), Mock()
        worker.model, worker.processor = model, processor
        reply = worker.infer({"control": "release_cuda_cache"})
        self.assertEqual(reply["allocated_mib"], 50)
        self.assertEqual(reply["reserved_before_mib"], 100)
        self.assertEqual(reply["reserved_mib"], 50)
        self.assertEqual(reply["free_mib"], 30)
        cuda.empty_cache.assert_called_once_with()
        self.assertIs(worker.model, model)
        self.assertIs(worker.processor, processor)
        model.assert_not_called()
        self.assertEqual(model.mock_calls, [])
        self.assertEqual(processor.mock_calls, [])


if __name__ == "__main__":
    unittest.main()

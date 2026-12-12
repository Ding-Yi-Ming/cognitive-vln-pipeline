"""Only model loading is entitled to the extended startup deadline."""
from unittest.mock import Mock, patch

import pytest

from cognitive_vln.worker import ModelWorker


@pytest.mark.parametrize("startup, expected", [(None, 180), (900, 900)])
def test_load_and_request_have_separate_deadlines(tmp_path, startup, expected):
    proc = Mock()
    proc.poll.return_value = None
    proc.stdin.closed = False
    with patch("cognitive_vln.worker.subprocess.Popen", return_value=proc), \
         patch("cognitive_vln.worker.os.set_blocking"), \
         patch("cognitive_vln.worker.monotonic", return_value=100), \
         patch("cognitive_vln.worker.select.select", return_value=([], [proc.stdin], [])), \
         patch("cognitive_vln.worker.os.write", side_effect=lambda fd, data: len(data)), \
         patch.object(ModelWorker, "_read", side_effect=[{"meta":{}}, {"scores":{}}]) as read:
        with ModelWorker("python", "qwen-rank", "model", tmp_path/"log",
                         timeout=120, startup_timeout=startup) as worker:
            read.assert_called_once_with(100 + expected)
            assert worker.call({}) == {"scores":{}}
            read.assert_called_with(220)
    proc.terminate.assert_called_once()


def test_timeout_includes_startup_phase_and_closes_child(tmp_path):
    proc = Mock()
    proc.poll.return_value = None
    proc.stdin.closed = False
    with patch("cognitive_vln.worker.subprocess.Popen", return_value=proc), \
         patch("cognitive_vln.worker.os.set_blocking"), \
         patch.object(ModelWorker, "_read", side_effect=TimeoutError), \
         pytest.raises(TimeoutError, match="qwen-rank did not report ready within 900s"):
        ModelWorker("python", "qwen-rank", "model", tmp_path/"worker.log", startup_timeout=900)
    proc.terminate.assert_called_once()
    proc.stdout.close.assert_called_once()

"""Offline tests of the single current public entry and mandatory stages."""
import io
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import patch, call
from cognitive_vln import cli
from cognitive_vln.io import read_json

class MainCLI(unittest.TestCase):
    def test_single_config(self):
        self.assertEqual(list(Path("configs").glob("*.json")), [Path("configs/main.json")])
        cfg=read_json(cli.CONFIG)
        self.assertNotIn("local_route_radius_m",cfg["mapping"]["post_task_exploration"])
        self.assertEqual(cfg["mapping"]["geometry_mode"],"sensor_connected")
        self.assertEqual(cfg["mapping_tasks"],5)
        self.assertEqual(cfg["evaluation_tasks"],20)

    def test_mapping_always_collects_builds_and_reviews(self):
        with tempfile.TemporaryDirectory() as root:
            stages=[]
            with patch.object(cli.manual,"main",side_effect=lambda args:stages.append(("collect",args))), patch.object(cli.build,"main",side_effect=lambda args:stages.append(("build",args))), patch.object(cli.review,"main",side_effect=lambda args:stages.append(("review",args))):
                cli.main(["map","--output",root])
            self.assertEqual([s[0] for s in stages],["collect","build","review"])
            self.assertTrue(all("configs/main.json" in s[1] for s in stages))
            self.assertNotIn("--teacher",stages[0][1])
            self.assertNotIn("--review-mode",stages[-1][1])

    def test_legacy_entries_are_rejected(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli.main(["pipeline","build-map"])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli.main(["evaluate","--baseline","old"])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli.main(["map","--teacher","interactive"])

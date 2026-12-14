"""Offline tests of the single current public entry and mandatory stages."""
import io
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from unittest.mock import Mock, patch
from cognitive_vln import cli
from cognitive_vln.io import read_json

class MainCLI(unittest.TestCase):
    def test_default_config(self):
        self.assertEqual(cli.CONFIG, "configs/main.json")
        cfg=read_json(cli.CONFIG)
        self.assertNotIn("local_route_radius_m",cfg["mapping"]["post_task_exploration"])
        self.assertEqual(cfg["mapping"]["geometry_mode"],"sensor_connected")
        self.assertEqual(cfg["mapping_tasks"],5)
        self.assertEqual(cfg["evaluation_tasks"],20)

    def test_mapping_always_collects_builds_and_reviews(self):
        for config in (None, "configs/gpt_only.json"):
            with self.subTest(config=config), tempfile.TemporaryDirectory() as root:
                options = ["--config", config] if config else []
                stages = Mock()
                with patch.object(cli.manual, "main", stages.collect), \
                     patch.object(cli.build, "main", stages.build), \
                     patch.object(cli.review, "main", stages.review):
                    cli.main(["map", "--output", root, *options])
                self.assertEqual([call[0] for call in stages.method_calls], ["collect", "build", "review"])
                for stage in stages.method_calls:
                    self.assertIn(config or cli.CONFIG, stage.args[0])
                self.assertNotIn("--teacher", stages.collect.call_args.args[0])
                self.assertNotIn("--review-mode", stages.review.call_args.args[0])

    def test_legacy_entries_are_rejected(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli.main(["pipeline","build-map"])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli.main(["evaluate","--baseline","old"])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli.main(["map","--teacher","interactive"])

    def test_official_training_converter_is_separate(self):
        from cognitive_vln.semantic import official_training_map
        with patch.object(official_training_map, "main") as convert:
            cli.main(["convert-training-map", "--help"])
        convert.assert_called_once_with(["--help"])

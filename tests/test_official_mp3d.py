import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from scripts import prepare_official_mp3d as assets


class OfficialMP3D(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.archive = self.root / "mp3d_habitat.zip"
        self.config = b'{"stages": {}}'
        self.scenes = [assets.EXAMPLE_SCENE, "VVfe2KiqLaN"]
        with ZipFile(self.archive, "w") as z:
            for scene in self.scenes:
                for suffix in assets.SUFFIXES:
                    z.writestr(f"mp3d/{scene}/{scene}{suffix}", (scene + suffix).encode())
            z.writestr(assets.CONFIG_NAME, self.config)
            z.writestr("../../unrelated.txt", b"ignored")

    def config_download(self, url, path):
        self.assertEqual(url, assets.CONFIG_URL)
        path.write_bytes(self.config)

    def test_import_selected_scene_and_reuse(self):
        target = self.root / "data"
        with patch.object(assets, "download", side_effect=self.config_download):
            report = assets.prepare(target, official_archive=self.archive, scenes=[self.scenes[1]])
            again = assets.prepare(target, official_archive=self.archive, scenes=[self.scenes[1]])
        self.assertEqual(report, again)
        self.assertEqual(report["scenes"], [self.scenes[1]])
        self.assertFalse(report["example_archive_sha256_verified"])
        self.assertFalse((target / "mp3d" / self.scenes[0]).exists())
        self.assertFalse((self.root / "unrelated.txt").exists())
        for name, h in report["sha256"].items():
            self.assertEqual(hashlib.sha256((target / "mp3d" / name).read_bytes()).hexdigest(), h)

    def test_existing_different_asset_refused(self):
        target = self.root / "data"
        scene = self.scenes[0]
        dst = target / "mp3d" / scene / (scene + ".glb")
        dst.parent.mkdir(parents=True)
        dst.write_bytes(b"different")
        with patch.object(assets, "download", side_effect=self.config_download), self.assertRaises(FileExistsError):
            assets.prepare(target, official_archive=self.archive)
        self.assertEqual(dst.read_bytes(), b"different")
        self.assertFalse((target / "mp3d" / self.scenes[1]).exists())

    def test_public_example_checksum(self):
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            assets.prepare(self.root / "bad", example_archive=self.archive)
        with patch.object(assets, "EXAMPLE_SHA256", assets.sha256(self.archive)):
            report = assets.prepare(self.root / "example", example_archive=self.archive)
        self.assertTrue(report["example_archive_sha256_verified"])
        self.assertEqual(report["scenes"], [assets.EXAMPLE_SCENE])

    def test_missing_scene_rejected(self):
        with self.assertRaisesRegex(ValueError, "public example contains only"):
            assets.prepare(self.root / "absent", scenes=[self.scenes[1]])
        with self.assertRaisesRegex(ValueError, "Missing official scene member"):
            assets.prepare(self.root / "absent", official_archive=self.archive, scenes=["AAAAAAAAAAA"])

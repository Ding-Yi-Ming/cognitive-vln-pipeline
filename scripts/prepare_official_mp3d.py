#!/usr/bin/env python3
"""Prepare unmodified Matterport3D assets from the official Habitat release only."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

EXAMPLE_URL = "https://dl.fbaipublicfiles.com/habitat/mp3d/mp3d_example_v1.1.zip"
EXAMPLE_SHA256 = "5a628b32c7c9f0bb84d46c76130c9f01fabf471a8dc28cb6d2089f87a9aacf2c"
CONFIG_URL = "https://dl.fbaipublicfiles.com/habitat/mp3d/config_v1/mp3d.scene_dataset_config.json"
CONFIG_NAME = "mp3d.scene_dataset_config.json"
EXAMPLE_SCENE = "17DRP5sb8fy"
EXAMPLE_ROOT = Path("data/mp3d_example/scenes")
FULL_ROOT = Path("data/scene_datasets")
SUFFIXES = (".glb", ".navmesh", ".house", "_semantic.ply")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download(url, path):
    # The only network locations are the fixed upstream Habitat URLs above.
    with urlopen(url, timeout=120) as src, path.open("xb") as dst:
        shutil.copyfileobj(src, dst)


def scene_members(z, requested):
    files = {}
    for member in z.infolist():
        p = PurePosixPath(member.filename)
        if member.is_dir() or len(p.parts) < 2:
            continue
        scene = p.parent.name
        if not re.fullmatch(r"[A-Za-z0-9]{11}", scene):
            continue
        if p.name not in {scene + suffix for suffix in SUFFIXES}:
            continue
        key = (scene, p.name)
        if key in files:
            raise ValueError(f"Duplicate scene file in archive: {key}")
        files[key] = member
    ids = sorted(set(requested or (scene for scene, _ in files)))
    if not ids:
        raise ValueError("No Matterport3D scenes found in archive")
    for scene in ids:
        for suffix in SUFFIXES:
            if (scene, scene + suffix) not in files:
                raise ValueError(f"Missing official scene member: {scene}/{scene}{suffix}")
    return {key: member for key, member in files.items() if key[0] in ids}


def prepare(scene_root, *, example_archive=None, official_archive=None, scenes=None):
    if example_archive is not None and official_archive is not None:
        raise ValueError("Choose the public example or the authorized full archive, not both")
    example = official_archive is None
    if example and scenes and set(scenes) != {EXAMPLE_SCENE}:
        raise ValueError("The upstream public example contains only 17DRP5sb8fy; obtain the full authorized archive")
    root = Path(scene_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".mp3d-prepare-", dir=root) as tmp:
        work = Path(tmp)
        if example:
            archive = Path(example_archive) if example_archive else work / "mp3d_example_v1.1.zip"
            if example_archive is None:
                download(EXAMPLE_URL, archive)
            if sha256(archive) != EXAMPLE_SHA256:
                raise ValueError("Public Habitat example archive SHA-256 mismatch; do not install")
            requested = [EXAMPLE_SCENE]
            source = EXAMPLE_URL
        else:
            # This archive is obtained using Matterport3D's licensed download_mp.py.
            # A local archive's origin cannot independently be authenticated here.
            archive = Path(official_archive)
            requested = scenes
            source = "user-supplied authorized Matterport3D Habitat archive"
        staged = work / "staged"
        staged.mkdir()
        config = staged / CONFIG_NAME
        with ZipFile(archive) as z:
            members = scene_members(z, requested)
            for (scene, name), member in members.items():
                dst = staged / scene / name
                dst.parent.mkdir(exist_ok=True)
                # Extract only expected names, never arbitrary archive paths.
                with z.open(member) as src, dst.open("xb") as out:
                    shutil.copyfileobj(src, out)
            if example:
                config.write_bytes(z.read(CONFIG_NAME))
            else:
                download(CONFIG_URL, config)
        if not isinstance(json.loads(config.read_text(encoding="utf-8")).get("stages"), dict):
            raise ValueError("Invalid official Habitat scene dataset config")
        manifest = {str(p.relative_to(staged)): sha256(p) for p in sorted(staged.rglob("*")) if p.is_file()}
        # Refuse to mix different versions, even when scene IDs are the same.
        output = root / "mp3d"
        for name, h in manifest.items():
            dst = output / name
            if dst.exists() and (not dst.is_file() or sha256(dst) != h):
                raise FileExistsError(f"Different asset already exists: {dst}; use a separate --scene-root")
        for name in manifest:
            dst = output / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                # Atomic no-overwrite installation on the same filesystem.
                os.link(staged / name, dst)
        return {"source": source, "scene_root": str(root), "scenes": sorted({scene for scene, _ in members}),
                "example_archive_sha256_verified": example, "sha256": manifest}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--example-archive", type=Path, help="Reuse the official public example ZIP (pinned SHA-256)")
    source.add_argument("--official-archive", type=Path, help="mp3d_habitat.zip obtained via the authorized official downloader")
    parser.add_argument("--scene-root", type=Path, help="Directory containing mp3d/; defaults to the existing example root or the full dataset root")
    parser.add_argument("--scene", action="append", help="Select a scene ID from the authorized full archive (repeatable; default all)")
    args = parser.parse_args(argv)
    root = args.scene_root or (FULL_ROOT if args.official_archive else EXAMPLE_ROOT)
    print(json.dumps(prepare(root, example_archive=args.example_archive, official_archive=args.official_archive,
                             scenes=args.scene), indent=2))


if __name__ == "__main__":
    main()

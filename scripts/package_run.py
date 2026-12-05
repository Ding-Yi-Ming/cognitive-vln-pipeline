#!/usr/bin/env python3
"""Archive run maps, RGB evidence and logs without raw depth or range images."""
import argparse
from io import BytesIO
from pathlib import Path
import re
import tempfile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from PIL import Image


IMAGES = {".jpg", ".jpeg", ".png", ".webp"}
DEPTH_SUFFIXES = {".npz", ".npy", ".pfm", ".exr"}
DEPTH_NAME = re.compile(r"(?:^|[-_])(?:depth|range)(?:[-_0-9]|$)", re.I)
IMAGE_REFERENCE = re.compile(rb'([^"\s]+)\.(?:png|webp|jpeg)(?="|\s|$)', re.I)


def entries(root, selected):
    for name in selected:
        path = (root / name).resolve(strict=True)
        if root not in path.parents:
            raise ValueError(f"entry must be inside the run directory: {name}")
        paths = sorted(path.rglob("*")) if path.is_dir() else [path]
        for source in paths:
            if source.is_symlink() or not source.is_file():
                continue
            relative = source.relative_to(root)
            suffix = source.suffix.lower()
            if suffix in DEPTH_SUFFIXES or suffix == ".lock" or source.name.startswith("."):
                continue
            if suffix in IMAGES:
                if DEPTH_NAME.search(source.stem):
                    continue
                yield source, relative.with_suffix(".jpg"), True
            else:
                yield source, relative, False


def package(root, output, selected, quality):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".zip", delete=False) as handle:
        temporary = Path(handle.name)
    # The performance files live at the run root, while callers commonly
    # select only capture/geometry/map. Include these lightweight logs once.
    selected = list(dict.fromkeys([*selected, *(name for name in (
        "performance.json", "performance.jsonl", "performance_runs.jsonl")
        if (root / name).is_file() and name not in selected)]))
    names = set()
    images = 0
    try:
        with ZipFile(temporary, "w", ZIP_DEFLATED, compresslevel=4) as archive:
            for source, relative, is_image in entries(root, selected):
                name = relative.as_posix()
                if name in names:
                    raise ValueError(f"duplicate archive entry: {name}")
                names.add(name)
                if is_image:
                    with Image.open(source) as original:
                        if original.mode in {"I", "I;16", "F"}:
                            continue
                        buffer = BytesIO()
                        original.convert("RGB").save(buffer, "JPEG", quality=quality, optimize=True)
                    archive.writestr(name, buffer.getvalue(), compress_type=ZIP_STORED)
                    images += 1
                elif source.suffix in {".json", ".jsonl", ".csv"}:
                    # Keep existing metadata and update RGB paths to match the archive.
                    data = IMAGE_REFERENCE.sub(rb'\1.jpg', source.read_bytes())
                    archive.writestr(name, data)
                else:
                    archive.write(source, name)
        with ZipFile(temporary) as archive:
            if bad := archive.testzip():
                raise ValueError(f"ZIP checksum failed for {bad}")
        temporary.rename(output)
    finally:
        temporary.unlink(missing_ok=True)
    return images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("entries", nargs="+", help="Paths inside the run directory to include")
    parser.add_argument("--quality", type=int, choices=range(1, 101), default=75, metavar="1-100")
    args = parser.parse_args()
    count = package(args.run.resolve(), args.output.resolve(), args.entries, args.quality)
    print(f"{args.output}: {count} JPEG images")


if __name__ == "__main__":
    main()

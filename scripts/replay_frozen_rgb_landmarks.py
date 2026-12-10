"""Replay the standard object pipeline using previously saved detector RGB bytes."""

import argparse
from collections import Counter
from functools import partial
from pathlib import Path
import shutil

from cognitive_vln.io import relpath
from cognitive_vln.mapping.detector_images import DetectorImages
from cognitive_vln.reasoning import replay_objects


class FrozenDetectorImages(DetectorImages):
    def __init__(self, *args, frozen_rgb, allow_capture_rgb, **kwargs):
        super().__init__(*args, **kwargs)
        self.frozen_rgb = frozen_rgb
        self.allow_capture_rgb = allow_capture_rgb
        self.sources = {}

    def path(self, frame, view, record):
        name = f"{frame['id']}/{view}.jpg"
        source = relpath(self.frozen_rgb, name)
        kind = "original_frozen_detector_rgb"
        if self.allow_capture_rgb and not source.is_file():
            source = relpath(self.capture, record["rgb"])
            kind = "archived_capture_rgb"
        target = relpath(self.output, f"detector_rgb/{name}")
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        self.sources[name] = kind
        return target

    def metadata(self):
        counts = Counter(self.sources.values())
        metadata = {**super().metadata(), "source": "original_frozen_detector_rgb",
                    "image_source_counts": dict(counts)}
        if counts["archived_capture_rgb"]:
            metadata.update(source="frozen_detector_and_archived_capture_rgb",
                            native_detector_rgb_resolution=self.resolution, rgb_resolution=None)
        return metadata


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--frozen-rgb", required=True, type=Path)
    parser.add_argument("--allow-capture-rgb", action="store_true")
    args, replay_args = parser.parse_known_args()
    replay_objects.DetectorImages = partial(FrozenDetectorImages, frozen_rgb=args.frozen_rgb.resolve(),
                                           allow_capture_rgb=args.allow_capture_rgb)
    replay_objects.main(replay_args)


if __name__ == "__main__":
    main()

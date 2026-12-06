"""Replay the standard object pipeline using previously saved detector RGB bytes."""

import argparse
from collections import Counter
from functools import partial
import os
from pathlib import Path
import shutil

from cognitive_vln.io import relpath
from cognitive_vln.v2.detector_images import DetectorImages
from cognitive_vln.v3 import replay_objects
from cognitive_vln.worker import ModelWorker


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


def discovery_worker(python, kind, model, log, *, timeout):
    os.environ["CVLN_DISCOVERY_PYTHON"] = os.path.abspath(python)
    launcher = Path(__file__).with_name("run_qwen_discovery_worker.sh")
    return ModelWorker(launcher, kind, model, log, timeout=timeout)


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--frozen-rgb", required=True, type=Path)
    parser.add_argument("--allow-capture-rgb", action="store_true")
    parser.add_argument("--stop-invalid-discovery-array", action="store_true")
    args, replay_args = parser.parse_known_args()
    replay_objects.DetectorImages = partial(FrozenDetectorImages, frozen_rgb=args.frozen_rgb.resolve(),
                                           allow_capture_rgb=args.allow_capture_rgb)
    if args.stop_invalid_discovery_array:
        replay_objects.prepare_discovery = partial(replay_objects.prepare_discovery,
                                                   worker_factory=discovery_worker)
    replay_objects.main(replay_args)


if __name__ == "__main__":
    main()

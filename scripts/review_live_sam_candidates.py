"""Review new depth-backed SAM candidates while a frozen-map replay is segmenting."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import sleep
from PIL import Image

from cognitive_vln.io import append_jsonl, file_digest, read_json, relpath, write_json
from cognitive_vln.pipeline.world import World
from cognitive_vln.mapping.build import load_depth
from cognitive_vln.mapping.object_vocabulary import prompt_vocabulary, sam31_mapping_detections
from cognitive_vln.reasoning.instance_labeler import freeze_instances, settings
from cognitive_vln.reasoning.landmark_mapping import attach_discovery, decode_json, prompts_for_view
from cognitive_vln.worker import ModelWorker


MASK_PROMPT = (
    "The two images show the same mask, first in the room and then close up. "
    "Judge only what is outlined in red. Confirm one recognizable physical object, "
    "even when its mask is partial. Reject a surface, object part, or reflection. "
    "Use uncertain when the target is ambiguous or mixes distinct objects. "
    'Return compact JSON only with keys "status", "category", and "reason". '
    'Use "confirmed", "rejected", or "uncertain" as status. '
    "Give a short English category for confirmed, otherwise null. Give a brief visual reason."
)


def latest_complete_offset(stream):
    """Return the start of the newest complete line, keeping concurrent appends safe."""
    last = stream.tell()
    length = stream.seek(0, 2)
    stream.seek(0)
    while stream.tell() < length:
        offset = stream.tell()
        line = stream.readline(length - offset)
        if line.endswith(b"\n"):
            last = offset
    return last


def live_views(run):
    log = run / "map/detections.jsonl"
    with log.open("rb") as stream:
        stream.seek(latest_complete_offset(stream))
        while not ((run / "exit").exists() or (run / "map/frozen_instances.json").exists()):
            offset = stream.tell()
            line = stream.readline()
            if line.endswith(b"\n"):
                yield json.loads(line)
            else:
                stream.seek(offset)
                sleep(1)


def parse_mask_review(text):
    result = decode_json(text)
    if not isinstance(result, dict) or set(result) != {"status", "category", "reason"}:
        raise ValueError("expected status, category, and reason")
    status, category, reason = (result[key] for key in ("status", "category", "reason"))
    if status not in ("confirmed", "rejected", "uncertain") or not isinstance(reason, str) or not reason.strip():
        raise ValueError("invalid status or visual reason")
    if status == "confirmed":
        if not isinstance(category, str) or not category.strip():
            raise ValueError("confirmed requires an object category")
    elif category is not None:
        raise ValueError("only confirmed has an object category")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run, capture, output = (path.resolve() for path in (args.run, args.capture, args.output))
    output.mkdir(parents=True, exist_ok=True)
    config = read_json(run / "config_used.json")
    config["instance_labeling"].update(
        model="Qwen3.5-9B", review_model=None, views_per_instance=1,
        landmark_gpt_review=False, max_new_tokens=96,
    )
    cfg = settings(config)
    capture_cfg = read_json(capture / "config.json")
    mapping = {
        **capture_cfg["mapping"],
        "object_evidence": config["mapping"].get("object_evidence", {}),
        "sam31_mode": "hybrid",
        "detector_expand_observed_cues": False,
        "detector_vocabulary_tier": config["mapping"]["detector_vocabulary_tier"],
    }
    mapping.pop("detector_classes", None)
    frames_file = capture / "frames.json"
    frames = {frame["id"]: frame for frame in read_json(frames_file)}
    categories = read_json(run / "map/vlm_discovery.json")["categories"]
    vocabulary = prompt_vocabulary(mapping, [], {})
    world = World(capture_cfg["scene"], mapping, capture_cfg["sensors"])
    identity = {"scene": capture_cfg["scene"], "frames_sha256": file_digest(frames_file)}
    write_json(output / "config_used.json", config)
    write_json(output / "source.json", {"run": str(run), "mode": "provisional_per_candidate",
                                        "start": "newest completed SAM view at startup"})
    print("Loading 9B for concurrent review of newly completing SAM views", flush=True)
    images = {}
    counters = Counter()
    with ModelWorker(cfg["model_python"], "instance-label", Path(cfg["model_root"]) / cfg["model"],
                     output / "model.log", timeout=cfg["timeout_s"]) as worker:
        if "A100" not in worker.meta["device"]:
            raise ValueError("Expected an NVIDIA A100")
        write_json(output / "model_metadata.json", worker.meta)
        for raw in live_views(run):
            ref = raw["view"]
            frame, view = ref.split(":")
            record = frames[frame]["views"][view]
            images[ref] = relpath(run / "map/detector_rgb", f"{frame}/{view}.jpg")
            discovered = categories.get(ref, [])
            active, _ = sam31_mapping_detections(raw, prompts_for_view(vocabulary, discovered))
            active, _ = attach_discovery(active, discovered)
            previous = set(world.entities)
            with Image.open(images[ref]) as rgb_image:
                rgb_size=rgb_image.size
            world.detect(active, ref, load_depth(relpath(capture, record["depth"])), record["camera"], None, rgb_size=rgb_size)
            ids = sorted(world.entities.keys() - previous)
            if not ids:
                continue
            frozen_path = freeze_instances({eid: world.entities[eid] for eid in ids}, images.__getitem__,
                                           output / "batches" / frame / view, config,
                                           identity=identity, metadata={"provisional": True, "view": ref})
            frozen = read_json(frozen_path)
            for eid in ids:
                if (run / "exit").exists() or (run / "map/frozen_instances.json").exists():
                    break
                evidence = frozen["evidence"][eid]
                if not evidence["views"]:
                    continue
                roles = evidence["view_images"][evidence["views"][0]]["images"]
                request = {
                    "images": [str(frozen_path.parent / roles[role]["path"])
                               for role in ("context", "outlined_crop")],
                    "prompt": MASK_PROMPT, "enable_thinking": False,
                    "max_new_tokens": cfg["max_new_tokens"],
                }
                print(f"Reviewing {eid} from {ref}", flush=True)
                response = worker.call(request)
                verdict, error = None, None
                try:
                    verdict = parse_mask_review(response["text"])
                except (TypeError, ValueError) as exc:
                    error = str(exc)
                counters["reviewed"] += 1
                counters[verdict["status"] if verdict else "invalid"] += 1
                append_jsonl(output / "requests.jsonl", {
                    "view": ref, "instance_id": eid, "request": request, "response": response,
                    "verdict": verdict, "validation_error": error,
                })
                write_json(output / "progress.json", dict(counters))
    print(f"Concurrent tentative review ended: {dict(counters)}", flush=True)


if __name__ == "__main__":
    main()

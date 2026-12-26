"""Extend saved training probes without competing with parameter updates."""

import argparse
import copy
from datetime import datetime, timezone
import json
import random
import time
from pathlib import Path
from unittest.mock import patch

import torch
import train_k4
from rxr_fit_pool import POOL, SEED, read
from rxr_scratch_batches import load_training


def expanded_manifest(info, roster, samples):
    result = copy.deepcopy(info)
    allowed = set(info["train"])
    if allowed & set(info["unseen"]):
        raise ValueError("Training and validation buildings overlap")
    for source, original in info["diagnostic"].items():
        old = list(map(tuple, original))
        available = {
            (scene, eid)
            for src, scene, eid in roster["online"]
            if src == source and scene in allowed
        }
        if len(set(old)) != len(old) or not set(old) <= available:
            raise ValueError("Invalid original training sample")
        if not len(old) <= samples <= len(available):
            raise ValueError("Requested sample count is outside the available pool")
        rng = random.Random(f"{SEED}/{source}/training-probes")
        selected = list(old)
        seen = set(old)
        covered = {scene for scene, _ in seen}
        for scene in sorted({scene for scene, _ in available} - covered):
            candidates = sorted(row for row in available if row[0] == scene)
            row = rng.choice(candidates)
            selected.append(row)
            seen.add(row)
        if len(selected) > samples:
            raise ValueError("Sample count cannot retain originals and cover buildings")
        selected.extend(rng.sample(sorted(available - seen), samples - len(selected)))
        result["diagnostic"][source] = selected
    return result


def status(path):
    text = path.read_text().strip() if path.exists() else ""
    return int(text) if text else None


def tags(run_dir):
    return sorted(
        (
            p.name
            for prefix in ("rxr", "r2r")
            for p in run_dir.glob(prefix + "-[0-9][0-9]")
            if p.is_dir()
        ),
        key=lambda tag: (tag.startswith("r2r"), int(tag.split("-")[1])),
    )


def wait_for_training_window(run_dir):
    started = time.perf_counter()
    waiting = False
    while True:
        code = status(run_dir / "runner.exit")
        if code not in (None, 0):
            raise RuntimeError(f"Training runner failed with {code}")
        active = []
        for tag in tags(run_dir):
            code = status(run_dir / f"fit-{tag}.exit")
            if code not in (None, 0):
                raise RuntimeError(f"Training stage {tag} failed with {code}")
            if code is None:
                active.append(tag)
        if not active and not (run_dir / "user-paused.json").exists():
            return time.perf_counter() - started if waiting else 0.0
        if not waiting:
            print("Waiting for training window", active, flush=True)
            waiting = True
        time.sleep(1)


def validate_result(result, samples, sources=("rxr", "r2r")):
    if set(result) != set(sources) or any(
        v["n"] != samples for v in result.values()
    ):
        raise ValueError("Incomplete expanded training assessment")


def assessment_row(run_dir, tag, result, seconds, waited, counts, sources=("rxr", "r2r")):
    return {
        "tag": tag,
        "checkpoint": str(run_dir / tag / "weights.pt"),
        "training_sources": ["rxr"] if tag.startswith("rxr-") else list(sources),
        "seconds": seconds,
        "wait_seconds": waited,
        "evaluation_counts": counts,
        "training_probe": {
            src: {
                **values,
                "success_count": round(values["n"] * values["success"]),
            }
            for src, values in result.items()
        },
    }


def completed_tags(run_dir, destination, samples, sources=("rxr", "r2r")):
    completed = set()
    records = destination / "epochs.jsonl"
    if records.exists():
        with records.open() as stream:
            for line in stream:
                row = json.loads(line)
                tag = row["tag"]
                if tag in completed or status(destination / f"{tag}.exit") != 0:
                    raise ValueError("Invalid completed training assessment")
                validate_result(row["training_probe"], samples, sources)
                completed.add(tag)
    for tag in tags(run_dir):
        if tag in completed or status(destination / f"{tag}.exit") != 0:
            continue
        result = read(destination / tag / "result.json")
        validate_result(result, samples, sources)
        counts_path = destination / tag / "evaluation-counts.json"
        counts = read(counts_path) if counts_path.exists() else None
        row = assessment_row(run_dir, tag, result, None, None, counts, sources)
        row["recovered_existing_result"] = True
        train_k4.record(destination, "epochs.jsonl", row)
        completed.add(tag)
    return completed


def original_paths(run_dir, tag, original):
    sources = ("rxr",) if tag.startswith("rxr-") else tuple(original["diagnostic"])
    expected = {
        tuple(row) for src in sources for row in original["diagnostic"][src]
    }
    path = run_dir / tag / "train/paths.jsonl"
    with path.open() as stream:
        rows = [json.loads(line) for line in stream]
    keys = [(row["scene"], row["episode"]) for row in rows]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Original diagnostic trajectory coverage mismatch")
    return path


def preserve_partial(destination, tag):
    path = destination / tag
    if not path.exists():
        return []
    folder = destination / "interrupted"
    folder.mkdir(exist_ok=True)
    saved = folder / f"{tag}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')}"
    path.rename(saved)
    source = saved / "paths.jsonl"
    if not source.exists():
        return []
    valid = saved / "valid-paths.jsonl"
    with source.open() as stream, valid.open("w") as output:
        for line in stream:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if line.endswith("\n"):
                    raise
                break
            print(json.dumps(row, allow_nan=False), file=output)
    return [valid]


def run(run_dir, destination, samples):
    destination.mkdir(exist_ok=True)
    c = read(run_dir / "data/config.json")
    original = read(run_dir / "english.json")
    sources = tuple(original["diagnostic"])
    info = expanded_manifest(original, read(POOL / "roster.json"), samples)
    info = json.loads(json.dumps(info))
    manifest = destination / "english.json"
    if manifest.exists():
        if read(manifest) != info:
            raise ValueError("Expanded sample changed during resume")
    else:
        train_k4.write(manifest, info)
    folder = train_k4.FOLDER
    data = destination / "data"
    expected_data = (folder / "data").resolve(strict=True)
    if data.exists():
        if data.resolve(strict=True) != expected_data:
            raise ValueError("Training feature directory changed during resume")
    else:
        data.symlink_to(expected_data)
    completed = completed_tags(run_dir, destination, samples, sources)
    print("Resuming training assessments", sorted(completed), flush=True)
    net = maps = pools = None
    waited = 0.0

    def wait():
        nonlocal waited
        waited += wait_for_training_window(run_dir)

    while True:
        if (run_dir / "user-paused.json").exists():
            time.sleep(10)
            continue
        pending = [tag for tag in tags(run_dir) if tag not in completed]
        for tag in pending:
            code = status(run_dir / f"probes-{tag}.exit")
            if code is None:
                continue
            if code != 0:
                raise RuntimeError(f"Original assessment {tag} failed with {code}")
            reuse = original_paths(run_dir, tag, original)
            before_wait = waited
            started = time.perf_counter()
            wait()
            if net is None:
                train_k4.seed_all(SEED)
                net, maps, provenance = train_k4.initialize(c, info, "cuda")
                net.eval()
                maps.eval()
                pools = load_training(destination, info, c)
                train_k4.write(destination / "merged-initialization.json", provenance)
            wait()
            train_k4.restore(run_dir, tag, net, maps)
            reuse_paths = [reuse, *preserve_partial(destination, tag)]
            try:
                with patch.object(train_k4, "FOLDER", destination):
                    result = train_k4.probes(
                        c,
                        net,
                        maps,
                        pools.values(),
                        destination / tag,
                        reuse_paths=reuse_paths,
                        wait=wait,
                    )
                validate_result(result, samples, sources)
                train_k4.write(destination / f"{tag}.exit", 0)
            except BaseException:
                train_k4.write(destination / f"{tag}.exit", 1)
                raise
            counts = read(destination / tag / "evaluation-counts.json")
            row = assessment_row(
                run_dir,
                tag,
                result,
                time.perf_counter() - started,
                waited - before_wait,
                counts,
                sources,
            )
            train_k4.record(destination, "epochs.jsonl", row)
            print("Merged training results", json.dumps(row), flush=True)
            completed.add(tag)
        code = status(run_dir / "runner.exit")
        if code is not None:
            if code != 0:
                raise RuntimeError(f"Training runner failed with {code}")
            remaining = set(tags(run_dir)) - completed
            if not remaining:
                return
            if any(status(run_dir / f"probes-{tag}.exit") != 0 for tag in remaining):
                raise RuntimeError("Training finished without all original assessments")
        time.sleep(10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--samples", type=int, default=1024)
    args = parser.parse_args()
    with torch.inference_mode():
        run(args.run.resolve(strict=True), args.destination.resolve(), args.samples)

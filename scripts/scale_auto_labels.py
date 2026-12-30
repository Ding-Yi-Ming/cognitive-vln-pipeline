"""Stream isolated, train-only landmark hypotheses. No captions, answers or teacher paths."""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np

from scale_landmark_confidence import features, predict, TAGS
from scale_landmark_observations import detect, detector
from scale_provisional_objects import clusters, room_votes
from scale_restore_geometry import fetch


def read(path):
    return json.loads(path.read_text())


def publish(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)


def unlabelled(geometry, counts, training):
    if geometry.keys() != counts.keys() or geometry.keys() != training:
        raise ValueError("Training geometry and verified routes disagree")
    return [k for k in sorted(geometry) if not geometry[k]["semantics"] and counts[k].get("usable_geometry")]


def input_attributes(path):
    info = path.stat()
    return dict(path=str(path.resolve()), bytes=info.st_size, mtime_ns=info.st_mtime_ns)


def verify_sample(sample, key, record, rev):
    source = sample["source"]
    if (sample["scene"] != key or sample["hard_targets"] or not sample["cameras"]
            or source["k"] != key or source["file"] != record["path"]
            or source["sha"] != rev or sample["bytes"] != record["size"]):
        raise ValueError("Provisional output mismatch")


def annotate(args, key, stage, record, rev, model, calibration, rooms, render_env):
    mesh = fetch("bingCS/hm3d", rev, record, stage/"assets")
    meta = dict(k=key, file=record["path"], sha=rev, bytes=record["size"])
    publish(stage/"manifest.json", [meta])
    images = stage/"rgbd"
    images.mkdir()
    subprocess.run([str(args.sim), str(Path(__file__).with_name("scale_view_sample.py")),
                    str(stage), str(args.archive), str(images), "--sites", str(args.sites),
                    "--surfaces", str(args.geometry/"train")], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=render_env)
    observations = stage/"observations"
    observations.mkdir()
    detect(images, observations, args.weights, model=model)
    rows = read(observations/(key+".json"))
    masks = {r["mask"]:r for r in rows}
    objects = clusters(rows)
    inputs = [features(obj, masks[obj["mask"]]) for obj in objects]
    scores = predict(inputs, calibration) if inputs else []
    cameras = read(images/key/"cameras.json")
    for obj, value in zip(objects, scores, strict=True):
        sample = masks[obj.pop("mask")]
        obj.update(reliability=float(value), low=sample["low"], high=sample["high"], box=sample["box"],
                   room_hypothesis=room_votes(obj, objects, rooms))
        if not np.isfinite(obj["position"]).all() or not 0 <= value <= 1:
            raise ValueError("Invalid provisional landmark")
    # Keep only two example views for later visual spot checks. Full poses and
    # the pinned dataset revision allow independent re-rendering.
    if objects:
        ranked = sorted(objects, key=lambda o:-o["reliability"])
        for obj in (ranked[0], ranked[len(ranked)//2]):
            view = obj["evidence"][0]
            shutil.copyfile(images/key/(view+".jpg"), args.out/"examples"/(key+"-"+view+".jpg"))
    return dict(scene=key, source=meta, bytes=mesh.stat().st_size, status="provisional",
                hard_targets=False, cameras=cameras, observations=len(rows), objects=objects)


def run(args):
    geometry = read(args.geometry/"geometry.json")
    counts = read(args.physical/"result.json")["scenes"]
    with args.official.open(encoding="utf-8-sig") as f:
        train = {r["scene"] for r in csv.DictReader(f) if r["split"] == "train"}
    pending = unlabelled(geometry, counts, train)
    if len(pending) != 655:
        raise ValueError("Unexpected HM3D training coverage")
    rev = read(args.meta/"bingCS-info.json")["sha"]
    textures = {x["path"].split("/")[1]:x for x in read(args.meta/"bingCS.json")
                if x["path"].startswith("train/") and x["path"].endswith(".basis.glb")}
    if set(textures) != train:
        raise ValueError("Unexpected texture collection")
    rooms = read(args.rooms)
    calibration = read(args.calibration)
    if (tuple(calibration["categories"]) != TAGS or set(calibration["training"]) & set(pending)
            or set(rooms["buildings"]) & set(pending)):
        raise ValueError("Calibration or room vocabulary mismatch")
    meta = dict(revision=rev, sites=args.sites, scenes=pending,
                inputs={name: input_attributes(getattr(args, name)) for name in
                        ("weights", "rooms", "calibration", "official", "archive")})
    manifest = args.out/"settings.json"
    if manifest.exists() and meta != read(manifest):
        raise ValueError("Cannot resume with different sources")
    publish(manifest, meta)
    (args.out/"examples").mkdir(exist_ok=True)
    dest = args.out/"provisional"
    dest.mkdir(exist_ok=True)
    # CPU inference can clear CUDA_VISIBLE_DEVICES in this interpreter.
    # Keep the renderer's original assignment unchanged across buildings.
    render_env = os.environ.copy()
    net = detector(args.weights)
    totals, errors = Counter(), {}
    for key in pending[:args.limit]:
        if (args.out/"user-paused.json").exists():
            raise RuntimeError("Paused")
        if shutil.disk_usage(args.out).free < 3*2**30:
            raise RuntimeError("Low disk space")
        target = dest/(key+".json")
        if not target.exists():
            for attempt in range(3):
                try:
                    with tempfile.TemporaryDirectory(dir=args.out) as folder:
                        result = annotate(args, key, Path(folder), textures[key], rev, net, calibration,
                                          rooms, render_env)
                        publish(target, result)
                    break
                except subprocess.CalledProcessError as exc:
                    print("Worker failed", key, exc.returncode, str(exc.stderr)[-400:], flush=True)
                    if attempt == 2:
                        errors[key] = exc.returncode
                    else:
                        time.sleep(5)
        if target.exists():
            sample = read(target)
            verify_sample(sample, key, textures[key], rev)
            totals.update(scenes=1, frames=len(sample["cameras"]), landmarks=len(sample["objects"]),
                          high=sum(o["reliability"] >= .8 for o in sample["objects"]))
        publish(args.out/"progress.json", dict(totals=totals, failed=errors, last=key))
        print("Completed", key, totals, flush=True)
    if errors:
        raise RuntimeError(f"Incomplete scenes {len(errors)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sim","weights","meta","geometry","physical","official","archive","rooms","calibration","out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--sites", type=int, default=32)
    parser.add_argument("--limit", type=int)
    run(parser.parse_args())

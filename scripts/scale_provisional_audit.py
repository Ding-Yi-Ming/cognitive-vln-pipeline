"""Check the actual ScaleVLN export against camera poses and separate labelled scenes."""
import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from scale_auto_labels import input_attributes, publish, read, unlabelled
from scale_provisional_objects import room_votes


def inspect_scene(sample, key, revision):
    if (sample["scene"] != key or sample["source"]["k"] != key or sample["source"]["sha"] != revision
            or sample["status"] != "provisional" or sample["hard_targets"] is not False):
        raise ValueError(f"{key}: invalid provisional record")
    cameras = {c["id"]: c for c in sample["cameras"]}
    if not cameras or len(cameras) != len(sample["cameras"]):
        raise ValueError(f"{key}: missing or duplicate view")
    poses = {}
    for view, c in cameras.items():
        expected = np.add(c["ground"], [0., 1.25, 0.])
        position = np.array(c["position"])
        if (not np.allclose(position, expected, atol=1e-5, rtol=0)
                or min(c["fx"], c["fy"]) <= 0
                or not np.isclose(np.linalg.norm(c["rotation_xyzw"]), 1.)):
            raise ValueError(f"{key}/{view}: invalid pose")
        poses[view] = position, Rotation.from_quat(c["rotation_xyzw"]).as_matrix()
    out = Counter(frames=len(cameras), landmarks=0, high=0, high_multi=0, outside_box=0)
    types = Counter()
    for obj in sample["objects"]:
        views = obj["evidence"]
        if (not views or any(v not in cameras for v in views)
                or sorted({cameras[v]["site"] for v in views}) != sorted(obj["sites"])
                or not 0 <= obj["reliability"] <= 1):
            raise ValueError(f"{key}: invalid evidence")
        # The representative is a depth pixel from the first detection.
        # A second view in this cluster may have a different surface point.
        view = views[0]
        c = cameras[view]
        position, matrix = poses[view]
        x, y, z = (obj["position"] - position) @ matrix
        if not .15 < -z < 6.:
            raise ValueError(f"{key}/{view}: invalid camera depth")
        uv = np.array([c["cx"] - x*c["fx"]/z, c["cy"] + y*c["fy"]/z])
        if (not np.allclose(uv, np.round(uv), atol=.001, rtol=0)
                or np.any(np.round(uv) < 0) or np.any(np.round(uv) > [2*c["cx"], 2*c["cy"]])):
            raise ValueError(f"{key}/{view}: anchor does not project to an image pixel")
        box = np.array(obj["box"])
        if box.shape != (4,) or not np.isfinite(box).all() or (box[:2] > box[2:]).any():
            raise ValueError(f"{key}/{view}: malformed detection")
        # A detector's continuous box and rasterized mask may differ at an edge.
        outside = bool((uv < box[:2]-1).any() or (uv > box[2:]+1).any())
        high = obj["reliability"] >= .8
        out.update(landmarks=1, high=high, high_multi=high and len(obj["sites"]) > 1, outside_box=outside)
        if high:
            types[obj["category"]] += 1
    return dict(counts=out, high_categories=types)


def labelled_audit(trial, predictions, calibration, rooms):
    """Keep the published strict placement labels. Replay the room model used in production."""
    if not predictions:
        raise ValueError("Missing reference split")
    if set(predictions) & (set(calibration["training"]) | set(rooms["buildings"])):
        raise ValueError("Reference buildings overlap calibration or room training")
    rows = read(trial/"mask-rows.json")
    truth = {(r["scene"], r["mask"]): r for r in rows}
    if not truth or len(truth) != len(rows):
        raise ValueError("Empty or repeated reference")
    totals, scenes = Counter(), {}
    for key, scores in predictions.items():
        record = read(trial/"hypotheses"/(key+".json"))
        if record["scene"] != key:
            raise ValueError(f"{key}: unexpected reference building")
        objects = record["objects"]
        if {obj["mask"] for obj in objects} != set(scores):
            raise ValueError(f"{key}: candidate scores do not match saved masks")
        scene = Counter()
        for obj in objects:
            row = truth.pop((key, obj["mask"]))
            score = scores[obj["mask"]]
            if (row["category"] != obj["category"] or row["image"] != obj["evidence"][0]
                    or not 0 <= score <= 1):
                raise ValueError(f"{key}: reference mismatch")
            if score < .8:
                continue
            vote = room_votes(obj, objects, rooms) or {}
            eligible = bool(row["placed"] and row["room"])
            scene.update(high=1, placed=row["placed"], room_known=eligible,
                         room_correct=eligible and vote.get("name") == row["room"])
        totals.update(scene)
        scenes[key] = scene
    if truth:
        raise ValueError("Missing predictions for labelled scenes")
    return dict(counts=totals, scenes=scenes)


def run(source, geometry, physical, trial, predictions, out, limit=None):
    cfg = read(source/"settings.json")
    paths = {}
    for name in ("official", "calibration", "rooms"):
        record = cfg["inputs"][name]
        paths[name] = Path(record["path"])
        if input_attributes(paths[name]) != record:
            raise ValueError(f"Changed input: {name}")
    with paths["official"].open(encoding="utf-8-sig") as f:
        train = {r["scene"] for r in csv.DictReader(f) if r["split"] == "train"}
    expected = unlabelled(read(geometry), read(physical)["scenes"], train)
    if expected != cfg["scenes"] or (limit is not None and not 0 < limit <= len(expected)):
        raise ValueError("Wrong training scenes or subset")
    scenes = expected[:limit]
    scores = read(predictions)
    if set(scores) & set(expected) or not scores.keys() <= train:
        raise ValueError("Calibration check needs separate labelled training buildings")
    calibration, rooms = read(paths["calibration"]), read(paths["rooms"])
    fitted = set(calibration["training"]) | set(rooms["buildings"])
    if not fitted <= train - set(expected):
        raise ValueError("Unexpected calibration or room training split")
    check = labelled_audit(trial, scores, calibration, rooms)
    results, counts, categories = {}, Counter(), Counter()
    for key in scenes:
        if (source/"user-paused.json").exists() or (out/"user-paused.json").exists():
            raise RuntimeError("Paused")
        result = inspect_scene(read(source/"provisional"/(key+".json")), key, cfg["revision"])
        results[key] = result
        counts.update(result["counts"])
        categories.update(result["high_categories"])
    if limit is None:
        progress = read(source/"progress.json")
        if (progress["failed"] or progress["totals"]["scenes"] != len(results)
                or any(progress["totals"].get(k, 0) != counts[k] for k in ("frames", "landmarks", "high"))):
            raise ValueError("Incomplete export or different counts")
    summary = dict(scenes=len(results), expected=len(expected), counts=counts, high_categories=categories,
                   no_high=sum(not s["counts"]["high"] for s in results.values()))
    publish(out/"audit.json", dict(geometry=summary, per_scene=results, labelled=check))
    print(summary, check["counts"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "geometry", "physical", "trial", "predictions", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--limit", type=int)
    run(**vars(parser.parse_args()))

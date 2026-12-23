import gzip
import json
import math
import re
from collections import defaultdict
from pathlib import Path

from .config import SPLITS, read


def check_pairing(eps, processed, gt, split):
    """Compare annotations by split and ID, never by file order or legacy token IDs."""
    index = {str(e["episode_id"]): e for e in processed}
    if len(index) != len(processed) or index.keys() != gt.keys():
        raise ValueError(f"Preprocessed episode IDs disagree on {split}")
    routes = {}
    inputs = set()
    fields = ("scene_id", "start_position", "start_rotation", "reference_path", "goals")
    for e in eps:
        key = str(e["episode_id"])
        other = index[key]
        route = e["trajectory_id"]
        text = e["instruction"]["instruction_text"]
        tokens = tuple(re.findall(r"[a-z0-9]+", text.lower()))
        if (
            not tokens
            or text != other["instruction"]["instruction_text"]
            or route != other["trajectory_id"]
            or any(e[k] != other[k] for k in fields)
        ):
            raise ValueError(
                f"Instruction and route metadata disagree on {split}/{key}"
            )
        signature = (
            e["scene_id"],
            tuple(e["start_position"]),
            tuple(e["start_rotation"]),
            tokens,
        )
        if signature in inputs:
            raise ValueError(f"Repeated instruction at the same pose on {split}/{key}")
        inputs.add(signature)
        first = routes.setdefault(route, e)
        truth = gt[key]
        previous = gt[str(first["episode_id"])]
        if any(first[k] != e[k] for k in fields) or any(
            truth[k] != previous[k] for k in ("actions", "locations")
        ):
            raise ValueError(
                f"Paraphrases disagree on the demonstration on {split}/{key}"
            )
        anchors, locations = e["reference_path"], truth["locations"]
        goal = e["goals"][0]["position"]
        if (
            len(anchors) < 2
            or len(locations) < 2
            or not e["start_position"] == anchors[0] == locations[0]
            or goal != anchors[-1]
            or not math.dist(locations[-1], goal) <= 0.5
        ):
            raise ValueError(f"Demonstration endpoints disagree on {split}/{key}")


def episodes(c, split):
    if split not in SPLITS:
        raise ValueError(split)
    root = c["data"]
    with gzip.open(Path(root["episode_root"]) / split / (split + ".json.gz")) as f:
        eps = json.load(f)["episodes"]
    with gzip.open(Path(root["gt_root"]) / split / (split + "_gt.json.gz")) as f:
        gt = json.load(f)
    if len(eps) != len(gt) or {str(e["episode_id"]) for e in eps} != gt.keys():
        raise ValueError("GT count mismatch")
    with gzip.open(Path(root["gt_root"]) / split / (split + ".json.gz")) as f:
        check_pairing(eps, json.load(f)["episodes"], gt, split)
    return group_episodes(eps, gt, split)


def group_episodes(eps, gt, split):
    groups = defaultdict(list)
    for e in eps:
        key = str(e["episode_id"])
        truth = gt.pop(key)
        actions = truth["actions"]
        if (
            not actions
            or actions[-1] != 0
            or set(actions[:-1]) - {1, 2, 3}
            or len(truth["locations"]) != 1 + actions.count(1)
        ):
            raise ValueError(f"Unexpected action/location indexing {split}/{key}")
        scene = Path(e["scene_id"]).stem
        groups[scene].append(
            dict(
                id=key,
                trajectory=e["trajectory_id"],
                text=e["instruction"]["instruction_text"],
                scene=scene,
                asset=e["scene_id"],
                start=e["start_position"],
                rotation=e["start_rotation"],
                anchors=e["reference_path"],
                goal=e["goals"][0]["position"],
                locations=truth["locations"],
            )
        )
    return dict(groups)


def corpus(c):
    groups = {s: episodes(c, s) for s in SPLITS}
    previous = set()
    for scenes in groups.values():
        paths = {(scene, e["trajectory"]) for scene, eps in scenes.items() for e in eps}
        if paths & previous:
            raise ValueError("Trajectory shared across splits")
        previous.update(paths)
    manifest = read(Path(c["data"]["memory_root"]).parent / "split_manifest.json")
    if (
        set(groups["train"]) != set(manifest["train"])
        or not set(groups["val_seen"]) <= set(manifest["train"])
        or set(groups["val_unseen"]) != set(manifest["val_unseen"])
        or set(groups["val_unseen"]) & set(manifest["train"])
        or set(manifest["test"]) & (set(groups["train"]) | set(groups["val_unseen"]))
    ):
        raise ValueError("Navigation and static building splits disagree")
    return groups

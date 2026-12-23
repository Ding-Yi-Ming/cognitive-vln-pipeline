import gzip
import json
from collections import defaultdict
from pathlib import Path

from .config import SPLITS, read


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

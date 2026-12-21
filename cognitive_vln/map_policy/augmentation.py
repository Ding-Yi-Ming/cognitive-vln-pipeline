"""Prepare an isolated training-only subset of VLN-CE's EnvDrop routes."""

import gzip
import json
import random
from pathlib import Path

from .ce_data import group_episodes
from .config import directory, parser, read, write
from .replay import run


def endpoints(e):
    return (
        Path(e["scene_id"]).stem,
        tuple(e["start_position"]),
        tuple(e["goals"][0]["position"]),
    )


def select(episodes, buildings, count, seed):
    """Keep distinct utterances and physical start-goal pairs in a fixed random order."""
    order = list(episodes)
    random.Random(seed).shuffle(order)
    phrases, pairs, selected = set(), set(), []
    for e in order:
        pair = endpoints(e)
        text = " ".join(e["instruction"]["instruction_text"].casefold().split())
        if pair[0] not in buildings or not text or text in phrases or pair in pairs:
            continue
        phrases.add(text)
        pairs.add(pair)
        selected.append(e)
        if len(selected) == count:
            return selected
    raise ValueError("Not enough distinct training routes")


def prepare(c):
    d = directory(c)
    original = read(d / "jobs.json")
    train = {s for s, g in original.items() if "train" in g}
    manifest = read(Path(c["data"]["memory_root"]).parent / "split_manifest.json")
    if not train.issubset(manifest["train"]) or train.intersection(
        manifest["val_unseen"]
    ):
        raise ValueError("Unexpected training building")
    folder = Path(c["data"]["gt_root"]) / "envdrop"
    with gzip.open(folder / "envdrop.json.gz") as f:
        episodes = json.load(f)["episodes"]
    selected = select(episodes, train, c["training"]["envdrop_examples"], c["seed"])
    del episodes
    # Verify separation after sampling. No validation outcome is used to choose routes.
    original_pairs = {
        (scene, tuple(e["start"]), tuple(e["goal"]))
        for scene, g in original.items()
        for rows in g.values()
        for e in rows
    }
    if any(endpoints(e) in original_pairs for e in selected):
        raise ValueError("EnvDrop route overlaps original episodes")
    del original
    with gzip.open(folder / "envdrop_gt.json.gz") as f:
        gt = json.load(f)
    groups = group_episodes(selected, gt, "envdrop")
    del gt
    write(d / "envdrop-jobs.json", groups)
    print(
        "EnvDrop training routes", len(selected), "buildings", len(groups), flush=True
    )
    run(c, {scene: {"envdrop": rows} for scene, rows in groups.items()})


if __name__ == "__main__":
    prepare(read(Path(parser().parse_args().config)))

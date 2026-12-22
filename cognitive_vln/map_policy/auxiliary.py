"""Index only English training demonstrations on buildings with real training maps."""

import gzip
import json
import math
import pickle
import random
from collections import Counter, defaultdict
from pathlib import Path

from .config import config, directory, parser, read, write

SOURCES = ("envdrop", "rxr")


def route_key(scene, start, end):
    return (scene, *[round(float(x), 2) for p in (start, end) for x in p])


def select(episodes, scenes, excluded, source, cap, seed):
    """Bound exact template frequency, preferring distinct buildings per template."""
    rng = random.Random(seed)
    stats = Counter(raw=len(episodes))
    buckets = defaultdict(list)
    for e in episodes:
        info = e["instruction"]
        if source == "rxr" and not info["language"].startswith("en-"):
            stats["non_english"] += 1
            continue
        scene = Path(e["scene_id"]).stem
        if scene not in scenes or e["scene_id"] != scenes[scene]:
            stats["outside_training"] += 1
            continue
        start, end = e["start_position"], e["goals"][0]["position"]
        if route_key(scene, start, end) in excluded:
            stats["held_out_pair"] += 1
            continue
        text = " ".join(info["instruction_text"].split())
        words = text.lower().split()
        if not 5 <= len(words) <= 200 or "<unk>" in words or len(set(words)) < 4:
            stats["text_filter"] += 1
            continue
        anchors = e["reference_path"]
        if (
            len(anchors) < 2
            or math.dist(start, anchors[0]) > 1e-3
            or math.dist(end, anchors[-1]) > 1e-3
        ):
            stats["inconsistent_anchors"] += 1
            continue
        key = str(e["episode_id"])
        buckets[text.casefold()].append(
            dict(
                id=source + "/" + key,
                key=key,
                text=text,
                scene=scene,
                asset=e["scene_id"],
                start=start,
                goal=end,
                rotation=e["start_rotation"],
                anchors=anchors,
            )
        )
    kept = []
    for values in buckets.values():
        rng.shuffle(values)
        different, other = {}, []
        for row in values:
            if row["scene"] in different:
                other.append(row)
            else:
                different[row["scene"]] = row
        rows = list(different.values()) + other
        kept.extend(rows[:cap])
        stats["duplicate_template"] += max(0, len(rows) - cap)
    return kept, stats


def index_source(root, base, scenes, excluded, source, settings, seed):
    with gzip.open(str(base) + ".json.gz") as f:
        kept, stats = select(
            json.load(f)["episodes"],
            scenes,
            excluded,
            source,
            settings["max_per_text"],
            seed,
        )
    with gzip.open(str(base) + "_gt.json.gz") as f:
        gt = json.load(f)
    if stats["raw"] != len(gt):
        raise ValueError(f"{source} episode count mismatch")
    by_scene = defaultdict(list)
    for e in kept:
        label = gt.pop(e.pop("key"))
        actions, loc = label["actions"], label["locations"]
        if (
            not actions
            or actions[-1] != 0
            or set(actions[:-1]) - {1, 2, 3}
            or len(loc) != 1 + actions.count(1)
            or math.dist(e["start"], loc[0]) > 0.01
        ):
            stats["bad_demonstration"] += 1
            continue
        e["locations"] = loc
        by_scene[e["scene"]].append(e)
    stats["selected"] = sum(map(len, by_scene.values()))
    if not stats["selected"] or sum(stats.values()) != 2 * stats["raw"]:
        raise ValueError(f"Verify {source} filters: {stats}")
    for scene, rows in by_scene.items():
        with (root / f"{source}-{scene}.job").open("wb") as f:
            pickle.dump(rows, f, protocol=5)
    print(source, stats, flush=True)
    return dict(counts=dict(stats), scenes={s: len(v) for s, v in by_scene.items()})


def index(c):
    root = directory(c) / "auxiliary"
    root.mkdir(exist_ok=True)
    jobs = read(directory(c) / "jobs.json")
    scenes = {s: g["train"][0]["asset"] for s, g in jobs.items() if "train" in g}
    manifest = read(Path(c["data"]["memory_root"]).parent / "split_manifest.json")
    if set(scenes) != set(manifest["train"]) or set(scenes).intersection(
        manifest["val_unseen"]
    ):
        raise ValueError("Training buildings disagree with static split")
    # Only use validation identifiers here for duplicate exclusion.
    excluded = {
        route_key(s, e["start"], e["goal"])
        for s, group in jobs.items()
        for e in group.get("val_seen", [])
    }
    settings = c["training"]["auxiliary"]
    bases = {
        "envdrop": Path(c["data"]["gt_root"]) / "envdrop/envdrop",
        "rxr": Path(settings["rxr_root"]) / "train_guide",
    }
    sources = {
        k: index_source(root, bases[k], scenes, excluded, k, settings, c["seed"])
        for k in SOURCES
    }
    write(
        root / "sources.json", dict(sources=sources, settings=settings, seed=c["seed"])
    )


if __name__ == "__main__":
    index(config(parser().parse_args().config))

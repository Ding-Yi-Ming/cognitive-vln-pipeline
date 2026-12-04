"""Shared I/O, scene identity and fixed random task selection for the current protocol."""
import fcntl
import gzip
import json
import random
import sys
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from ..io import digest, file_digest, read_json, relpath, write_json
from ..scene_assets import resolve_scene_assets
from .navigation import Task

def annotation(path):
    with gzip.open(path, "rt") as handle:
        return json.load(handle)


def select(cfg):
    groups = defaultdict(list)
    for row in annotation(cfg["annotation"])["episodes"]:
        if row["scene_id"].removeprefix("data/scene_datasets/") == cfg["scene"]:
            groups[str(row["trajectory_id"])].append(row)
    rng = random.Random(cfg["seed"])
    ids = sorted(groups)
    rng.shuffle(ids)
    count = cfg["mapping_tasks"] + cfg["evaluation_tasks"]
    if len(ids) < count:
        raise ValueError(f"scene has {len(ids)} distinct annotated trajectories; requested {count}")

    def manifest(keys):
        result = []
        for tid in keys:
            row = rng.choice(sorted(groups[tid], key=lambda r: str(r["episode_id"])))
            result.append({"id": str(row["episode_id"]), "trajectory_id": tid,
                           "start": row["start_position"], "rotation": row["start_rotation"],
                           "instruction": row["instruction"]["instruction_text"]})
        return result

    n = cfg["mapping_tasks"]
    return {"dataset": "R2R-CE-v1-3", "split": cfg["dataset_split"], "seed": cfg["seed"], "scene": cfg["scene"],
            "available_route_groups": len(groups), "annotation_sha256": file_digest(cfg["annotation"]),
            "selection": "fixed random shuffle of distinct official trajectory IDs; never adapt tasks to the map",
            "mapping": manifest(ids[:n]), "evaluation": manifest(ids[n:count])}


def runtime():
    src = Path(__file__).resolve().parents[1]
    return {"python": sys.version.split()[0], "source_sha256": digest({
        str(path.relative_to(src)): file_digest(path) for path in sorted(src.rglob("*.py"))})}


def scene(cfg):
    return resolve_scene_assets(relpath(cfg["scene_root"], cfg["scene"]))


@contextmanager
def locked(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".run.lock").open("a") as run_lock:
        try:
            fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"run directory is already in use: {root}") from None
        yield


def immutable(path, value):
    if path.is_file() and read_json(path) != value:
        raise ValueError(f"run config differs; choose a new output directory: {path.parent}")
    if not path.is_file():
        write_json(path, value)


def task_from(row):
    return Task(row["start"], row["rotation"], row["instruction"])


def write_jsonl(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)

"""Isolate each preparation run from previous policy protocols."""

import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from ..static_map.common import file_info, load, read
from .ce_data import corpus
from .config import config, directory, parser, protocol, write
from .memory_adapter import MemoryAdapter
from .series import EPISODES


def require_complete(report):
    """Keep failures visible in coverage.json and never publish a partial corpus."""
    for name, expected in (
        ("train", 10819),
        ("val_unseen", EPISODES),
        ("val_seen", 778),
    ):
        row = report[name]
        if (
            row["episodes"] != expected
            or row["aligned"] != expected
            or row["covered"] != row["move"]
        ):
            raise ValueError(f"Unresolved demonstrations on {name}: {row}")


def main():
    p = parser()
    p.add_argument("--reuse-words", action="store_true")
    p.add_argument(
        "--pilot", type=int, help="train-only trajectories per pilot building"
    )
    args = p.parse_args()
    c = config(args.config)
    if args.pilot:
        c["run"] += "/pilot"
    out = directory(c)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ready.json").unlink(missing_ok=True)
    jobs = defaultdict(dict)
    for split, scenes in corpus(c).items():
        for scene, eps in scenes.items():
            if args.pilot:
                if split != "train" or scene not in (
                    "17DRP5sb8fy",
                    "7y3sRwLe3Va",
                    "1LXtFkjw3qL",
                    "V2XKFyX4ASd",
                    "rPc6DW4iMge",
                ):
                    continue
                eps = list({e["trajectory"]: e for e in eps}.values())[: args.pilot]
            jobs[scene][split] = eps
    for scene in jobs:
        MemoryAdapter(c, scene).geometry(c)
    write(out / "jobs.json", jobs)
    write(out / "config.json", c)
    subprocess.run(
        [
            c["data"]["simulator"],
            "-m",
            "cognitive_vln.map_policy.replay",
            str(out / "config.json"),
        ],
        check=True,
        env={
            **os.environ,
            "PYTHONPATH": str(Path.cwd()),
            "HABITAT_SIM_LOG": "quiet",
            "MAGNUM_LOG": "quiet",
        },
    )
    if not args.pilot:
        subprocess.run(
            [
                c["data"]["simulator"],
                "-m",
                "cognitive_vln.map_policy.finish",
                str(out / "config.json"),
            ],
            check=True,
        )
        if not args.reuse_words:
            subprocess.run(
                [
                    os.getenv("MAP_TEXT_PYTHON", sys.executable),
                    "-m",
                    "cognitive_vln.map_policy.language",
                    "--config",
                    args.config,
                ],
                check=True,
            )
        words = out / "words"
        if read(words / "metadata.json")["weights"] != file_info(
            Path(c["data"]["text_root"]) / "model.safetensors"
        ):
            raise ValueError("Changed NeoBERT weights")
        for scene, groups in jobs.items():
            for split, eps in groups.items():
                cache = load(words / f"{split}-{scene}.pt")
                if {e["id"]: e["text"] for e in eps} != {
                    i: v[0] for i, v in cache.items()
                }:
                    raise ValueError("Stale instruction cache")
    from .inspect import inspect

    report = inspect(c, jobs)
    if not args.pilot:
        require_complete(report)
    write(out / "ready.json", protocol(c))
    print(report, flush=True)


if __name__ == "__main__":
    main()

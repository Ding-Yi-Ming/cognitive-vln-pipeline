"""Materialize deployment inputs and isolated labels by scene."""

import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from .ce_data import corpus
from .config import config, directory, parser, protocol, write
from .memory_adapter import MemoryAdapter


def main():
    p = parser()
    p.add_argument("--reuse-words", action="store_true")
    p.add_argument(
        "--pilot", type=int, help="train-only trajectories per pilot building"
    )
    p.add_argument(
        "--defaults", action="store_true", help="use proposal tolerances in the pilot"
    )
    args = p.parse_args()
    c = config(args.config)
    if args.defaults and not args.pilot:
        p.error("--defaults requires --pilot")
    if args.pilot:
        c["run"] += "/pilot" + ("-defaults" if args.defaults else "")
        if args.defaults:
            c["labels"].update(equivalent_distance_m=0.35, route_corridor_m=0.5)
            c["candidate"]["attach_max_distance_m"] = 0.75
    out = directory(c)
    out.mkdir(parents=True, exist_ok=True)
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
    (out / "ready.json").unlink(missing_ok=True)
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
    if not args.pilot and not args.reuse_words:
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
    if not args.pilot:
        from ..static_map.common import file_info, load, read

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
    write(out / "ready.json", protocol(c))
    print(report, flush=True)


if __name__ == "__main__":
    main()

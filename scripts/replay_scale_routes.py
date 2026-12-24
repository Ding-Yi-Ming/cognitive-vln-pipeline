"""Prepare supervised navigation tasks. Run under the simulator Python."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from cognitive_vln.map_policy.config import directory, read, write
from cognitive_vln.map_policy.scale_navigation import process


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("config", type=Path)
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--cap", type=int, default=480)
    cli.add_argument("--pilot", action="store_true")
    args = cli.parse_args()
    c = read(args.config)
    root = Path(c["run"]) / "source"
    idx = read(root / "index.json")
    scenes = sorted(idx["scenes"], key=idx["scenes"].get, reverse=True)
    if args.pilot:
        scenes = [scenes[0], scenes[len(scenes) // 2], scenes[-1]]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(process, [(c, root, s, args.cap) for s in scenes]))
    for row in rows:
        if (
            "excluded" not in row
            and row["routes"] + sum(row["skipped"].values())
            != idx["scenes"][row["scene"]]
        ):
            raise ValueError("Lost episodes")
    totals = {k: sum(r.get(k, 0) for r in rows) for k in ("routes", "states")}
    write(
        directory(c) / "scale" / ("pilot.json" if args.pilot else "replay.json"),
        dict(cap=args.cap, scenes=rows, **totals),
    )
    print(totals, flush=True)


if __name__ == "__main__":
    main()

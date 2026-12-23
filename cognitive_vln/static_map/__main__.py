"""Only the indexed clean protocol is supported."""

import argparse
from pathlib import Path
from .config import read_config


def main():
    cli = argparse.ArgumentParser()
    sub = cli.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--maps", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("cache-text")
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p = sub.add_parser("train")
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("runs/static_map_spatial_c9"))
    p.add_argument("--config", default="configs/static_map_indexed.json")
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--initialize",
        type=Path,
        help="Nav2 best_preservation.pt with its data contract",
    )
    p.add_argument("--scalevln", type=Path, help="Prepared ScaleVLN train geometry")
    p.add_argument(
        "--hm3dsem",
        type=Path,
        help="Verified semantic memberships and boxes for ScaleVLN train scenes",
    )
    p.add_argument(
        "--extend-from",
        type=Path,
        help="Finished run directory. Preserve optimizer and start a new cosine cycle up to the configured total epochs.",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--export-only", action="store_true")
    p.add_argument("--train-only", action="store_true")
    a = cli.parse_args()
    if a.stage == "prepare":
        from .data import prepare

        prepare(a.maps, a.out)
    elif a.stage == "cache-text":
        from .text import cache
        import torch

        cache(a.prepared, a.models, torch.device(a.device))
    else:
        from .training import run

        cfg = read_config(a.config)
        run(
            a.prepared,
            a.out / f"seed_{cfg['training']['seed']}" / "neobert",
            cfg,
            a.device,
            a.resume,
            a.train_only,
            a.export_only,
            a.initialize,
            a.scalevln,
            a.extend_from,
            a.hm3dsem,
        )


if __name__ == "__main__":
    main()

"""Collate teacher comparisons and closed-loop evidence, without inferring causality."""

import zipfile
from pathlib import Path

from .config import config, directory, parser, read, write


def comparison(root, split):
    reports = {
        name: read(path / f"{split}-{kind}.json")
        for name, path, kind in (
            ("map", root, "teacher"),
            ("no_semantics", root / "no_semantics", "teacher"),
            ("direction", root, "direction"),
        )
    }
    result = {}
    for group in ("all", "branch", "cross_region", "straight", "turn", "final"):
        rows = {
            k: v if group == "all" else v["group"][group] for k, v in reports.items()
        }
        if len({(v["nonstop"], v["states"]) for v in rows.values()}) != 1:
            raise ValueError("Control denominator mismatch")
        result[group] = {
            name: {
                k: r[k]
                for k in (
                    "states",
                    "nonstop",
                    "hits",
                    "coverage",
                    "hit1",
                    "hit3",
                    "overall_hit1",
                    "stop_f1",
                    "nll",
                )
            }
            for name, r in rows.items()
        }
        result[group]["hit1_delta"] = {
            k: rows["map"]["hit1"] - rows[k]["hit1"]
            for k in ("no_semantics", "direction")
        }
    return result


def main():
    p = parser()
    p.add_argument("--zip", type=Path)
    args = p.parse_args()
    c = config(args.config)
    root = Path(c["run"])
    report = dict(
        coverage=read(directory(c) / "coverage.json"),
        comparisons={s: comparison(root, s) for s in ("val_seen", "val_unseen")},
        continuous=read(root / "rollout-selection.json"),
    )
    write(root / "report.json", report)
    if args.zip:
        with zipfile.ZipFile(
            args.zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4
        ) as z:
            for name in (
                "report.json",
                "training.json",
                "fit.json",
                "epochs.jsonl",
                "no_semantics/epochs.jsonl",
                "no_semantics/training.json",
                "data/coverage.json",
                "data/words/metadata.json",
                "best_supervised.pt",
                "best_rollout.pt",
                "no_semantics/best_supervised.pt",
                "rollout-selection.json",
            ):
                z.write(root / name, name)
            for pattern in (
                "val*.json",
                "no_semantics/val*.json",
                "data/*-episodes.json",
                "data/replay.png",
                "rollouts/val_unseen/*/rollout.json*",
                "revision.txt",
                "pilot*/data/coverage.json",
            ):
                for file in root.glob(pattern):
                    z.write(file, file.relative_to(root))
            for file in [
                Path(args.config),
                Path("docs/map_point_policy.md"),
                *Path("cognitive_vln/map_policy").glob("*.py"),
            ]:
                z.write(file, "source/" + str(file))
    print(report["comparisons"]["val_unseen"], flush=True)


if __name__ == "__main__":
    main()

"""Run a single resumable stage from the project root."""
import argparse
from pathlib import Path

import torch

from . import data, experiment, report, text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["audit", "cache", "train", "test", "export", "report", "archive"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--maps", type=Path)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--name", choices=text.CHECKPOINTS)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--device", type=torch.device, default=torch.device("cuda"))
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--seed", type=int, default=173)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.stage == "audit":
        if not a.maps:
            parser.error("audit requires --maps")
        data.prepare(a.maps, a.out)
    elif a.stage == "cache":
        text.cache(a.out, a.models, a.device)
    elif a.stage == "report":
        report.report(a.out)
    elif a.stage == "archive":
        if not a.archive:
            parser.error("archive requires --archive")
        report.archive(a.out, a.archive)
    elif not a.name:
        parser.error("model stage requires --name")
    elif a.stage == "train":
        experiment.train(a.out, a.name, a.device, a.epochs, a.seed)
    elif a.stage == "test":
        experiment.test(a.out, a.name, a.device)
    elif a.stage == "export":
        experiment.export(a.out, a.name, a.device)


if __name__ == "__main__":
    main()

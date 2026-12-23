"""Learn a directed-route policy from demonstrations and supervised recovery."""

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from ..static_map.common import load, save
from .config import config, directory, parser, protocol, read, static_source, write
from .corrections import collect
from .dataset import Dataset
from .diagnostics import starts
from .export import bundle, restore
from .losses import losses, outcome_loss, path_supervision
from .mixing import TrainingMix
from .policy import Policy
from .rollout import ValidationRollout
from .series import validation_rank


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def schedule(i, total, warmup):
    if i < warmup:
        return (i + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (i - warmup) / max(1, total - warmup)))


def update(net, m, batch, settings, optimizer, weight):
    batch.to(m.xyz.device)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(m.xyz.device.type, dtype=torch.bfloat16, enabled=m.xyz.is_cuda):
        y = net(m, batch.inputs)
    stop, move = losses(y, batch, settings)
    if stop is None:
        raise ValueError("No supervised states")
    if move is None:
        move = stop.new_zeros(())
    path = path_supervision(m, y.diagnostics, batch, settings)
    outcome = outcome_loss(y.diagnostics, batch, settings)
    loss = (
        stop
        + move
        + settings["path_weight"] * path
        + settings["outcome_weight"] * outcome
    )
    (weight * loss).backward()
    norm = torch.nn.utils.clip_grad_norm_(
        net.parameters(), settings["clip_grad_norm"] * weight, error_if_nonfinite=True
    )
    optimizer.step()
    return torch.stack(
        [stop.detach(), move.detach(), path.detach(), outcome.detach(), norm]
    )


def train(c):
    root = Path(c["run"])
    settings = c["training"]
    net = Policy(c).cuda()
    threshold = c["policy"]["stop_threshold"]
    info = {
        "source": None,
        "inherited_tensors": 0,
        "threshold": threshold,
        "parameters": net.parameter_counts(),
    }
    print("initialization", info, flush=True)
    valid = Dataset(c, "val_unseen", "cuda")
    monitor = ValidationRollout(c, valid)
    training = Dataset(c, "train", "cuda")
    if set(training.segments) & set(valid.segments):
        raise ValueError("Training building in held-out navigation split")
    mix = TrainingMix(training)
    size = settings["segments_per_batch"]
    batches = sum(math.ceil(len(v) / size) for v in training.segments.values())
    counts = [
        batches + mix.batch_count(i) for i in range(1, settings["max_epochs"] + 1)
    ]
    total = sum(counts)
    warmup = max(1, int(total * settings["warmup_fraction"]))
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"]
    )
    sched = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda i: schedule(i, total, warmup)
    )
    coverage = read(directory(c) / "coverage.json")["train"]
    write(
        root / "training.json",
        {
            "initialization": info,
            "parameters": net.parameter_counts(),
            "static_source": static_source(c),
            "settings": settings,
            "batches": counts,
            "frozen": ["NeoBERT", "Nav2"],
            "reinforcement_learning": False,
            "auxiliary_routes": dict(mix.totals),
            "trainable": sum(p.numel() for p in net.parameters()),
            "selection": ["success", "spl", "ndtw"],
            "protocol": protocol(c),
        },
    )
    print("schedule", counts, "auxiliary", dict(mix.totals), flush=True)
    best = None
    best_epoch = 0
    with (root / "epochs.jsonl").open("x") as output:
        for epoch, expected in enumerate(counts, 1):
            start = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            extra, stats_online = {}, {}
            if epoch >= settings["correction_start"]:
                extra, stats_online = collect(net.eval(), training, epoch, threshold)
                print("recoveries", epoch, stats_online, flush=True)
            net.train()
            corrective = 0
            stats = []
            seen = {}
            for step, (source, m, b) in enumerate(mix.batches(epoch, extra), 1):
                weight = (
                    1.0
                    if source == "r2r"
                    else settings["auxiliary"][source + "_weight"]
                )
                values = update(net, m, b, settings, optimizer, weight)
                sched.step()
                stats.append(values)
                item = seen.setdefault(source, {"routes": 0, "states": 0})
                for _, r in b.records:
                    if r["label"].get("correction"):
                        corrective += 1
                    else:
                        item["routes"] += int(r["t"] == 0)
                        item["states"] += 1
                if step == 1 or step % 200 == 0:
                    print(
                        "epoch",
                        epoch,
                        "batch",
                        step,
                        "/",
                        expected,
                        "stop move path outcome gradient",
                        torch.stack(stats[-100:]).mean(0).tolist(),
                        flush=True,
                    )
            target = {
                "r2r": {
                    "routes": coverage["aligned"],
                    "states": coverage["stop"] + coverage["move"],
                }
            }
            for source, _, shard in mix.shards_for(epoch):
                count = target.setdefault(source, {"routes": 0, "states": 0})
                for k in count:
                    count[k] += shard[k]
            values = torch.stack(stats)
            if (
                seen != target
                or corrective != stats_online.get("labels", 0)
                or len(stats) != expected
                or not values.isfinite().all()
                or values[:, -1].max() <= 0
            ):
                raise ValueError(
                    f"Unexpected epoch coverage or gradients: {seen} {target}"
                )
            loop = monitor.run(net, info["threshold"], epoch)
            rank = validation_rank(loop)
            diagnostic = starts(net, valid, threshold)
            print("first decisions", epoch, diagnostic, flush=True)
            checkpoint = bundle(net, c, epoch, {"threshold": info["threshold"]}, loop)
            if best is None or rank > best:
                best = rank
                best_epoch = epoch
                save(root / "best_rollout.pt", checkpoint)
            save(root / "last.pt", checkpoint)
            row = {
                "epoch": epoch,
                "rollout": loop,
                "samples": seen,
                "first_decisions": diagnostic,
                "corrections": stats_online,
                "peak_bytes": torch.cuda.max_memory_allocated(),
                "batches": len(stats),
                "means": values.mean(0).tolist(),
                "seconds": time.monotonic() - start,
            }
            print(json.dumps(row, allow_nan=False), file=output, flush=True)
            print(
                "epoch",
                epoch,
                "rollout",
                rank,
                "seconds",
                round(row["seconds"], 1),
                flush=True,
            )
            if (
                epoch >= settings["min_epochs"]
                and epoch - best_epoch >= settings["patience"]
            ):
                print(
                    "Early stop after full validation. Best epoch",
                    best_epoch,
                    flush=True,
                )
                break


def replay(c):
    root = Path(c["run"])
    path = root / "best_rollout.pt"
    net, resolved = restore(path, c, "cuda")
    state = load(path)
    if resolved["training"] != c["training"]:
        raise ValueError("Inconsistent training settings")
    result = ValidationRollout(c).run(
        net,
        resolved["policy"]["stop_threshold"],
        state["epoch"],
        out=root / "rollouts" / "val_unseen" / "best_rollout",
    )
    if validation_rank(result) != validation_rank(state["closed_loop"]):
        raise ValueError("Best checkpoint failed to reproduce the full rollout")
    print("replay", result["epoch"], validation_rank(result), flush=True)


if __name__ == "__main__":
    p = parser()
    p.add_argument("--stage", choices=["train", "replay"], required=True)
    args = p.parse_args()
    cfg = config(args.config)
    seed_all(cfg["seed"])
    {"train": train, "replay": replay}[args.stage](cfg)

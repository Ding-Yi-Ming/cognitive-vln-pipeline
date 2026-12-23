"""Learn a directed-route policy from demonstrations and supervised recovery."""

import json
import math
import random
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from ..static_map.common import load, save
from .config import config, directory, parser, protocol, read, static_source, write
from .corrections import collect
from .dataset import Dataset
from .diagnostics import starts
from .export import bundle, restore
from .initialization import initialize
from .losses import (
    losses,
    outcome_loss,
    path_supervision,
    progress_loss,
    retention_loss,
)
from .maps import MapTraining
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


def make_optimizer(net, maps, settings):
    # The merged decoder and route-conditioned history have new connections.
    # Inherited features and offline region encoding move more slowly.
    trunk, joint = [], []
    for name, param in net.named_parameters():
        group = (
            joint
            if name.startswith(("places.mix.", "places.score.", "history.fusion."))
            else trunk
        )
        group.append(param)
    regions = [p for p in maps.model.parameters() if p.requires_grad]
    return torch.optim.AdamW(
        [
            {"params": trunk, "lr": settings["backbone_lr"]},
            {"params": joint, "lr": settings["lr"]},
            {"params": regions, "lr": settings["map_lr"]},
        ],
        weight_decay=settings["weight_decay"],
    )


def update(net, maps, reference, m, batch, c, optimizer):
    settings = c["training"]
    batch.to(m.xyz.device)
    optimizer.zero_grad(set_to_none=True)
    old, original = reference
    with torch.no_grad():
        fixed = old(original[m.scene], batch.inputs)
    m = maps.encode(m)
    with torch.autocast(m.xyz.device.type, dtype=torch.bfloat16, enabled=m.xyz.is_cuda):
        y = net(m, batch.inputs)
    keep = retention_loss(y, fixed, batch, settings, c["policy"]["stop_threshold"])
    stop, move = losses(y, batch, settings)
    if stop is None:
        raise ValueError("No supervised states")
    if move is None:
        move = stop.new_zeros(())
    path = path_supervision(m, y.diagnostics, batch, settings)
    progress = progress_loss(y.diagnostics, batch, settings)
    outcome = outcome_loss(y.diagnostics, batch, settings)
    loss = (
        stop
        + move
        + settings["path_weight"] * path
        + settings["progress_weight"] * progress
        + settings["outcome_weight"] * outcome
        + settings["retention_weight"] * keep
    )
    loss.backward()
    clip = settings["clip_grad_norm"]
    norm = torch.nn.utils.clip_grad_norm_(
        net.parameters(), clip, error_if_nonfinite=True
    )
    map_norm = torch.nn.utils.clip_grad_norm_(
        maps.model.parameters(), clip, error_if_nonfinite=True
    )
    optimizer.step()
    return torch.stack(
        [
            stop.detach(),
            move.detach(),
            path.detach(),
            progress.detach(),
            outcome.detach(),
            keep.detach(),
            norm,
            map_norm,
        ]
    )


def train(c):
    root = Path(c["run"])
    settings = c["training"]
    maps = MapTraining(c, "cuda")
    net = Policy(c)
    info = initialize(net, c, maps.align)
    net.cuda().eval()
    threshold = info["threshold"]
    print("initialization", info, flush=True)
    valid = Dataset(c, "val_unseen", "cuda")
    training = Dataset(c, "train", "cuda")
    if (
        set(training.segments) != maps.allowed
        or set(valid.segments) != maps.valid
        or set(training.segments) & set(valid.segments)
    ):
        raise ValueError(
            "Training and held-out navigation buildings do not match the map split"
        )
    print("encoding maps", len(training.memories), len(valid.memories), flush=True)
    maps.refresh(training)
    maps.refresh(valid)
    monitor = ValidationRollout(c, valid)
    # The initial policy is a fixed training-only reference. Its map tensors
    # remain separate from the new maps generated after each parameter update.
    reference = deepcopy(net).eval().requires_grad_(False), training.memories.copy()
    reference[0].history.gru.flatten_parameters()
    print("validating before updates", flush=True)
    control = monitor.run(net, threshold, 0)
    initial = validation_rank(control)
    print("control", initial, flush=True)
    save(
        root / "baseline.pt",
        bundle(net, c, 0, {"threshold": threshold}, maps.snapshot(), control),
    )
    size = settings["segments_per_batch"]
    batches = sum(math.ceil(len(v) / size) for v in training.segments.values())
    counts = [batches] * settings["max_epochs"]
    total = sum(counts)
    warmup = max(1, int(total * settings["warmup_fraction"]))
    optimizer = make_optimizer(net, maps, settings)
    static_count = sum(p.numel() for p in maps.model.parameters() if p.requires_grad)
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
            "control": control,
            "frozen": ["NeoBERT"],
            "map_trainable": static_count,
            "map_layers": [
                name
                for name, layer in maps.model.named_children()
                if any(p.requires_grad for p in layer.parameters())
            ],
            "reinforcement_learning": False,
            "auxiliary_routes": {},
            "trainable": static_count + net.parameter_counts()["total"],
            "selection": ["success", "spl", "ndtw"],
            "protocol": protocol(c),
        },
    )
    print("schedule", counts, "region parameters", static_count, flush=True)
    best = None
    best_epoch = 0
    with (root / "epochs.jsonl").open("x") as output:
        for epoch, expected in enumerate(counts, 1):
            start = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            extra, stats_online = {}, {}
            if epoch >= settings["correction_start"]:
                print("collecting training corrections", epoch, flush=True)
                extra, stats_online = collect(net.eval(), training, epoch, threshold)
                print("recoveries", epoch, stats_online, flush=True)
            net.train()
            corrective = 0
            stats = []
            seen = {}
            for step, (m, b) in enumerate(training.batches(True, extra), 1):
                values = update(net, maps, reference, m, b, c, optimizer)
                sched.step()
                stats.append(values)
                item = seen.setdefault("r2r", {"routes": 0, "states": 0})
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
                        "stop move path progress arrival retention grad_policy grad_map",
                        torch.stack(stats[-100:]).mean(0).tolist(),
                        flush=True,
                    )
            target = {
                "r2r": {
                    "routes": coverage["aligned"],
                    "states": coverage["stop"] + coverage["move"],
                }
            }
            values = torch.stack(stats)
            if (
                seen != target
                or corrective != stats_online.get("labels", 0)
                or len(stats) != expected
                or not values.isfinite().all()
                or (values[:, -2:].amax(0) <= 0).any()
            ):
                raise ValueError(
                    f"Unexpected epoch coverage or gradients: {seen} {target}"
                )
            maps.refresh(training)
            maps.refresh(valid)
            loop = monitor.run(net, info["threshold"], epoch)
            rank = validation_rank(loop)
            diagnostic = starts(net, valid, threshold)
            print("first decisions", epoch, diagnostic, flush=True)
            checkpoint = bundle(
                net, c, epoch, {"threshold": threshold}, maps.snapshot(), loop
            )
            if best is None or rank > best:
                best = rank
                best_epoch = epoch
                save(root / "best_rollout.pt", checkpoint)
            save(root / "last.pt", checkpoint)
            write(
                root / "selection.json",
                {
                    "control": initial,
                    "trained": best,
                    "epoch": best_epoch,
                    "recommended": "best_rollout.pt"
                    if best > initial
                    else "baseline.pt",
                },
            )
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

"""P0 checks, frozen P1 and explicit opt-in differentiable P2."""

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from ..static_map.common import file_info, save
from .config import config, directory, parser, read, write
from .dataset import Dataset
from .evaluate import evaluate, headline
from .export import bundle, restore
from .losses import losses
from .policy import Policy


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def grad(module):
    grads = [
        p.grad.detach().float().norm()
        for p in module.parameters()
        if p.grad is not None
    ]
    return torch.stack(grads).norm()


def step(net, adapt, m, batch, optimizer, c):
    optimizer.zero_grad(set_to_none=True)
    device = m.xyz.device
    batch.to(device)
    with torch.autocast(
        device.type,
        dtype=torch.bfloat16,
        enabled=c["precision"] == "bf16" and device.type == "cuda",
    ):
        if adapt:
            m, keep = adapt(m)
        y = net(m, batch.inputs)
    select, region = losses(y, batch)
    if select is None:
        return None
    loss = select
    if region is not None:
        loss = loss + c["loss_region"] * region
    if adapt:
        loss = loss + c["loss_keep"] * keep
    y.map_token.retain_grad()
    loss.backward()
    norms = [grad(mod) for mod in (net.reader, net.reader.fuse, net.head, net.history)]
    total = torch.nn.utils.clip_grad_norm_(
        [p for g in optimizer.param_groups for p in g["params"]],
        c["clip_grad_norm"],
        error_if_nonfinite=True,
    )
    optimizer.step()
    pos = batch.targets["positive"]
    return (
        torch.stack(
            [
                select.detach(),
                region.detach() if region is not None else select.new_zeros(()),
                *norms,
                y.map_token.grad.float().norm(),
                total,
                pos.any(1).sum(),
                batch.targets["region"].any(1).sum(),
            ]
        )
        .cpu()
        .tolist()
    )


def fit(c):
    data = Dataset(c, "train", "cuda", small=True)
    net = Policy(c).cuda()
    optimizer = torch.optim.AdamW(net.parameters(), lr=3e-4)
    m, batch = next(data.batches())
    rows = []
    for i in range(301):
        if i % 25 == 0:
            metrics, _ = evaluate(net, data)
            rows.append(dict(step=i, **headline(metrics)))
            print("fit", rows[-1], flush=True)
            if metrics["hit1"] > 0.90 and metrics["stop_f1"] > 0.8:
                break
        net.train()
        stats = step(net, None, m, batch, optimizer, c["training"])
        if not i:
            if not stats or min(stats[2:7]) <= 0 or m.local.requires_grad:
                raise RuntimeError("Broken policy gradients")
            rows[0]["gradients"] = stats[2:7]
    out = Path(c["run"])
    write(out / "fit.json", rows)
    if metrics["hit1"] <= 0.9 or metrics["stop_f1"] <= 0.8:
        raise RuntimeError("Small-sample fit failed")
    save(out / "fit.pt", bundle(net, c, i, headline(metrics)))
    rebuilt, _ = restore(out / "fit.pt", c, "cuda")
    with torch.inference_mode():
        torch.testing.assert_close(
            net(m, batch.inputs).logits, rebuilt(m, batch.inputs).logits
        )


def train(c, stage, init, semantic):
    settings = {**c["training"], **c["adaptation"]}
    out = Path(c["run"]) / (
        "adapt" if stage == "adapt" else ("" if semantic else "no_semantics")
    )
    out.mkdir(exist_ok=True, parents=True)
    cov = read(directory(c) / "coverage.json")["train"]
    if not cov["valid_nonstop"] or not cov["valid_stop"]:
        raise ValueError("Missing training supervision")
    adapt = None
    if stage == "adapt":
        from .adaptation import Adaptation

        net, old = restore(init, c, "cuda")
        if old or not net.semantic:
            raise ValueError("Expected frozen semantic checkpoint")
        adapt = Adaptation(c, "cuda")
    else:
        net = Policy(c, semantic).cuda()
    groups = [dict(params=net.parameters(), lr=settings["lr"])]
    if adapt:
        groups.append(
            dict(
                params=[p for p in adapt.model.parameters() if p.requires_grad],
                lr=settings["map_lr"],
            )
        )
    optimizer = torch.optim.AdamW(groups, weight_decay=settings["weight_decay"])
    write(
        out / "training.json",
        dict(
            config=c,
            stage=stage,
            semantic=semantic,
            static_encoder=file_info(
                Path(c["data"]["memory_root"]).parent / "encoder_only.pt"
            ),
            text=read(directory(c) / "words" / "metadata.json"),
            frozen=["NeoBERT"] + ([] if adapt else ["IndexedMapEncoder"]),
            trained=[k for k, p in net.named_parameters() if p.requires_grad],
            map_trainable=[
                k for k, p in adapt.model.named_parameters() if p.requires_grad
            ]
            if adapt
            else [],
        ),
    )
    train_data = Dataset(c, "train", "cuda")
    valid_data = Dataset(c, "val_unseen", "cuda")
    count = sum(
        math.ceil(len(s) / settings["segments_per_batch"])
        for s in train_data.segments.values()
    )
    total = count * settings["max_epochs"]
    warmup = max(1, int(total * settings["warmup_fraction"]))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda i: min(1, (i + 1) / warmup)
    )
    best = None
    stale = updates = 0
    print(
        "Starting",
        stage,
        "semantic",
        semantic,
        "batches/epoch",
        count,
        "warmup",
        warmup,
        flush=True,
    )
    with (out / "epochs.jsonl").open("w") as log:
        for epoch in range(1, settings["max_epochs"] + 1):
            start = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            net.train()
            if adapt:
                adapt.model.eval()  # frozen blocks stay deterministic, gradients still enabled
            samples = skipped = 0
            values = []
            for index, (m, b) in enumerate(train_data.batches(True), 1):
                samples += len(b.records)
                stats = step(net, adapt, m, b, optimizer, settings)
                if stats is None:
                    skipped += 1
                    continue
                scheduler.step()
                updates += 1
                values.append(stats)
                if index == 1 or index % 200 == 0:
                    print(
                        "epoch",
                        epoch,
                        "batch",
                        index,
                        "/",
                        count,
                        "recent selection",
                        np.mean(values[-100:], axis=0)[0],
                        "updates",
                        updates,
                        flush=True,
                    )
            if not values:
                raise RuntimeError("No valid training batch")
            metrics, _ = evaluate(net, valid_data, adapt)
            if not metrics["stop"] or not metrics["nonstop"]:
                raise ValueError("Selection needs supervised STOP and movement")
            write(out / f"epoch-{epoch:02d}.json", metrics)
            a = np.asarray(values)
            row = dict(
                epoch=epoch,
                updates=updates,
                samples=samples,
                skipped=skipped,
                lr=scheduler.get_last_lr(),
                selection_loss=float(np.average(a[:, 0], weights=a[:, 8])),
                region_loss=float(a[:, 1] @ a[:, 9] / max(1, a[:, 9].sum())),
                supervised=float(a[:, 8].sum() / samples),
                gradients=dict(
                    zip(
                        ("reader", "fusion", "head", "history", "token", "total"),
                        a[:, 2:8].mean(0).tolist(),
                    )
                ),
                seconds=time.monotonic() - start,
                peak_bytes=torch.cuda.max_memory_allocated(),
                val_unseen=headline(metrics),
                groups=metrics["group"],
            )
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            print(
                "epoch",
                epoch,
                "selection",
                row["selection_loss"],
                "val",
                row["val_unseen"],
                flush=True,
            )
            rank = metrics["score"], -metrics["nll"]
            state = bundle(net, c, epoch, headline(metrics), adapt)
            save(out / "last.pt", state)
            if best is None or rank > best:
                best = rank
                stale = 0
                save(out / "best_supervised.pt", state)
            else:
                stale += 1
            if (
                epoch >= settings["min_epochs_before_early_stop"]
                and stale >= settings["early_stop_patience"]
            ):
                break


if __name__ == "__main__":
    p = parser()
    p.add_argument("--stage", choices=("fit", "frozen", "adapt"), required=True)
    p.add_argument("--init", type=Path)
    p.add_argument("--no-semantics", action="store_true")
    args = p.parse_args()
    if (args.stage == "adapt") != (args.init is not None) or (
        args.no_semantics and args.stage != "frozen"
    ):
        p.error(
            "Only adapt takes and requires --init. The control uses frozen training."
        )
    c = config(args.config)
    seed_all(c["seed"])
    if args.stage == "fit":
        fit(c)
    else:
        train(c, args.stage, args.init, not args.no_semantics)

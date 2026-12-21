"""One frozen-backbone run, fresh optimizer, validation-only STOP calibration."""

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from ..static_map.common import file_info, save
from .config import config, directory, parser, read, static_source, write
from .dataset import Dataset
from .evaluate import evaluate, headline
from .export import bundle, restore
from .losses import losses
from .policy import Policy
from .recovery import Recovery


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def grad(modules):
    values = [
        p.grad.detach().float().norm()
        for module in modules
        for p in module.parameters()
        if p.grad is not None
    ]
    if not values:
        return next(modules[0].parameters()).new_zeros(())
    return torch.stack(values).norm()


def step(net, m, batch, optimizer, c):
    optimizer.zero_grad(set_to_none=True)
    device = m.xyz.device
    batch.to(device)
    with torch.autocast(
        device.type,
        dtype=torch.bfloat16,
        enabled=c["precision"] == "bf16" and device.type == "cuda",
    ):
        y = net(m, batch.inputs)
    stop, move = losses(y, batch)
    if stop is None:
        raise ValueError("No reliable states in training batch")
    loss = c["stop_loss_weight"] * stop
    if move is not None:
        loss = loss + c["move_loss_weight"] * move
    y.map_token.retain_grad()
    loss.backward()
    norms = [grad(group) for group in net.groups().values()]
    total = torch.nn.utils.clip_grad_norm_(
        net.parameters(), c["clip_grad_norm"], error_if_nonfinite=True
    )
    optimizer.step()
    return (
        torch.stack(
            [
                stop.detach(),
                move.detach() if move is not None else stop.new_zeros(()),
                *norms,
                y.map_token.grad.float().norm(),
                total,
                batch.targets["positive"].any(-1).sum(),
                batch.targets["stop"].sum(),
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
    for i in range(401):
        if i % 25 == 0:
            metrics = evaluate(net, data, threshold=0.5)
            rows.append(dict(step=i, **headline(metrics)))
            print("fit", rows[-1], flush=True)
            if metrics["move_top1"] > 0.90 and metrics["stop_f1"] > 0.90:
                break
        net.train()
        stats = step(net, m, batch, optimizer, c["training"])
        if not i:
            if min(stats[2:-2]) <= 0 or any(
                t.requires_grad for t in (m.local, m.content, m.topology)
            ):
                raise RuntimeError("Broken policy gradients")
            rows[0]["gradients"] = dict(
                zip((*net.groups(), "token", "total"), stats[2:-2], strict=True)
            )
    out = Path(c["run"])
    write(out / "fit.json", rows)
    if metrics["move_top1"] <= 0.9 or metrics["stop_f1"] <= 0.9:
        raise RuntimeError("Small-sample fit failed")
    net.eval()
    save(out / "fit.pt", bundle(net, c, i, headline(metrics)))
    rebuilt, _ = restore(out / "fit.pt", c, "cuda")
    with torch.inference_mode():
        a, b = net(m, batch.inputs), rebuilt(m, batch.inputs)
        torch.testing.assert_close(a.move_logits, b.move_logits)
        torch.testing.assert_close(a.stop_logit, b.stop_logit)


def schedule(i, total, warmup):
    if i < warmup:
        return (i + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (i - warmup) / max(1, total - warmup)))


def train(c):
    from .rollout import ValidationRollout

    settings = c["training"]
    out = Path(c["run"])
    cov = read(directory(c) / "coverage.json")["train"]
    if not cov["covered"] or not cov["stop"]:
        raise ValueError("Check supervision")
    net = Policy(c).cuda()
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"]
    )
    training = Dataset(c, "train", "cuda")
    valid = Dataset(c, "val_unseen", "cuda")
    monitor = ValidationRollout(c, valid)
    recovery = Recovery(training)
    counts = [recovery.batch_count(e) for e in range(1, settings["max_epochs"] + 1)]
    total = sum(counts)
    warmup = max(1, int(total * settings["warmup_fraction"]))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda i: schedule(i, total, warmup)
    )
    write(
        out / "training.json",
        dict(
            config=c,
            optimizer="AdamW",
            schedule="linear_warmup_cosine",
            warmup=warmup,
            total_steps=total,
            batches_per_epoch=counts,
            initialization="fresh",
            selection=["success", "spl", "ndtw"],
            early_stop="epochs_since_validation_rollout_improvement",
            parameters=net.parameter_counts(),
            device=torch.cuda.get_device_name(),
            static_source=static_source(c),
            static_encoder=file_info(
                Path(c["data"]["memory_root"]).parent / "encoder_only.pt"
            ),
            text=read(directory(c) / "words" / "metadata.json"),
            frozen=["NeoBERT", "IndexedMapEncoder"],
            trainable=[k for k, p in net.named_parameters() if p.requires_grad],
        ),
    )
    best = best_closed = None
    last_improvement = updates = 0
    print(
        "Starting frozen multi-hop waypoint training. batches/epoch",
        counts,
        "warmup",
        warmup,
        flush=True,
    )
    with (out / "epochs.jsonl").open("w") as log:
        for epoch in range(1, settings["max_epochs"] + 1):
            start = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            count = counts[epoch - 1]
            if epoch > 1:
                print(
                    "epoch", epoch, "sampling mixed training trajectories", flush=True
                )
            extra, rollin = recovery.sample(net, epoch)
            if rollin:
                rollin["seconds"] = time.monotonic() - start
                print("epoch", epoch, "recovery", rollin, flush=True)
            net.train()
            values = []
            for i, (m, b) in enumerate(training.batches(True, extra), 1):
                stats = step(net, m, b, optimizer, settings)
                scheduler.step()
                updates += 1
                values.append(stats + [len(b.records)])
                if i == 1 or i % 200 == 0:
                    print(
                        "epoch",
                        epoch,
                        "batch",
                        i,
                        "/",
                        count,
                        "recent stop/move",
                        np.mean(values[-100:], axis=0)[:2],
                        "updates",
                        updates,
                        flush=True,
                    )
            del extra
            a = np.asarray(values)
            n = a[:, -1]
            covered = a[:, -3]
            positives = a[:, -2]
            if (
                len(values) != count
                or n.sum() != cov["move"] + cov["stop"] + rollin.get("states", 0)
                or positives.sum() != cov["stop"] + rollin.get("stop", 0)
                or covered.sum() != cov["covered"] + rollin.get("covered", 0)
            ):
                raise ValueError("Epoch samples differ from preparation")
            metrics = evaluate(net, valid)
            if not metrics["stop"] or not metrics["move"]:
                raise ValueError("Invalid selection split")
            write(out / f"epoch-{epoch:02d}.json", metrics)
            val = headline(metrics)
            rank = val["score"], -val["move_nll"] - val["stop_bce"]
            if best is None or rank > best:
                best = rank
                save(out / "best_supervised.pt", bundle(net, c, epoch, val))
            # A patience boundary always gets a fresh closed-loop evaluation.
            due = (
                epoch >= settings["min_epochs_before_early_stop"]
                and epoch - last_improvement >= settings["early_stop_patience"]
            )
            finish = epoch == settings["max_epochs"]
            loop = None
            if epoch == 1 or epoch % settings["rollout_interval"] == 0 or finish or due:
                loop = monitor.run(net, val["threshold"], epoch)
                rank_loop = tuple(loop[k] for k in ("success", "spl", "ndtw"))
                if best_closed is None or rank_loop > best_closed:
                    best_closed = rank_loop
                    last_improvement = epoch
                    save(out / "best_rollout.pt", bundle(net, c, epoch, val, loop))
                elif due:
                    finish = True
            row = dict(
                epoch=epoch,
                updates=updates,
                samples=int(n.sum()),
                recovery=rollin,
                stop_positive=int(positives.sum()),
                stop_negative=int((n - positives).sum()),
                lr=scheduler.get_last_lr()[0],
                stop_loss=float(np.average(a[:, 0], weights=n)),
                move_supervised=int(covered.sum()),
                move_loss=float(np.average(a[:, 1], weights=covered)),
                gradients=dict(
                    zip(
                        (*net.groups(), "token", "total"),
                        a[:, 2:-3].mean(0).tolist(),
                        strict=True,
                    )
                ),
                seconds=time.monotonic() - start,
                peak_bytes=torch.cuda.max_memory_allocated(),
                val_unseen=val,
                groups=metrics["group"],
                rollout=loop,
            )
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            print("epoch", epoch, "val", val, "rollout", loop, flush=True)
            save(out / "last.pt", bundle(net, c, epoch, val, loop))
            if finish:
                break


if __name__ == "__main__":
    p = parser()
    p.add_argument("--stage", choices=("fit", "frozen"), required=True)
    args = p.parse_args()
    c = config(args.config)
    seed_all(c["seed"])
    if args.stage == "fit":
        fit(c)
    else:
        train(c)

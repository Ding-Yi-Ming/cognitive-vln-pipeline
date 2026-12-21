"""EnvDrop pretraining and human instruction fine-tuning with frozen backbones."""

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from ..static_map.common import file_info, load, save
from .config import config, directory, parser, protocol, read, static_source, write
from .dataset import Dataset
from .evaluate import evaluate, headline
from .export import bundle, restore
from .losses import losses
from .policy import Policy
from .waypoints import path_losses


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


class ProgressMonitor(torch.nn.Linear):
    """CMA-style auxiliary supervision, kept outside the deployment policy."""

    def __init__(self, width):
        super().__init__(width, 1)
        torch.nn.init.kaiming_normal_(self.weight, nonlinearity="tanh")
        torch.nn.init.zeros_(self.bias)

    def loss(self, token, records):
        prediction = self(token[:, 0].float()).squeeze(-1).tanh()
        target = prediction.new_tensor([x["label"]["progress"] for _, x in records])
        return torch.nn.functional.mse_loss(prediction, target)


def parameters(net, progress):
    return [*net.parameters(), *progress.parameters()]


def step(net, progress, m, batch, optimizer, c):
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
    auxiliary = progress.loss(y.map_token, batch.records)
    loss = loss + c["progress_weight"] * auxiliary
    location, traversal, ranking = path_losses(y.diagnostics, m.travel, batch.records)
    loss = loss + c["waypoint_weight"] * location + c["traversal_weight"] * traversal
    loss = loss + c["ranking_weight"] * ranking
    y.map_token.retain_grad()
    loss.backward()
    norms = [grad(group) for group in net.groups().values()]
    total = torch.nn.utils.clip_grad_norm_(
        parameters(net, progress), c["clip_grad_norm"], error_if_nonfinite=True
    )
    optimizer.step()
    return (
        torch.stack(
            [
                stop.detach(),
                move.detach() if move is not None else stop.new_zeros(()),
                auxiliary.detach(),
                location.detach(),
                traversal.detach(),
                ranking.detach(),
                *norms,
                grad([progress]),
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
    progress = ProgressMonitor(c["model"]["hidden_dim"]).cuda()
    optimizer = torch.optim.AdamW(parameters(net, progress), lr=3e-4)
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
        stats = step(net, progress, m, batch, optimizer, c["training"])
        if not i:
            if min(stats[6:-2]) <= 0 or any(
                t.requires_grad for t in (m.local, m.content, m.topology)
            ):
                raise RuntimeError("Broken policy gradients")
            rows[0]["gradients"] = dict(
                zip(
                    (*net.groups(), "progress", "token", "total"),
                    stats[6:-2],
                    strict=True,
                )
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


def train_epoch(net, progress, data, optimizer, scheduler, epoch, count):
    settings = data.c["training"]
    net.train()
    values = []
    for i, (m, b) in enumerate(data.batches(True), 1):
        stats = step(net, progress, m, b, optimizer, settings)
        scheduler.step()
        values.append(stats + [len(b.records)])
        if i == 1 or i % 200 == 0:
            print(
                "epoch",
                epoch,
                "batch",
                i,
                "/",
                count,
                "recent stop/move/progress/waypoint/traversal/ranking",
                np.mean(values[-100:], axis=0)[:6],
                flush=True,
            )
    if len(values) != count:
        raise ValueError("Incorrect batch count")
    a = np.asarray(values)
    n, covered, positives = a[:, -1], a[:, -3], a[:, -2]
    return dict(
        samples=int(n.sum()),
        stop_positive=int(positives.sum()),
        stop_negative=int((n - positives).sum()),
        move_supervised=int(covered.sum()),
        stop_loss=float(np.average(a[:, 0], weights=n)),
        move_loss=float(np.average(a[:, 1], weights=covered)),
        progress_mse=float(np.average(a[:, 2], weights=n)),
        waypoint_kl=float(np.average(a[:, 3], weights=n)),
        traversal_bce=float(np.average(a[:, 4], weights=n)),
        ranking_kl=float(np.average(a[:, 5], weights=n)),
        gradients=dict(
            zip(
                (*net.groups(), "progress", "token", "total"),
                a[:, 6:-3].mean(0).tolist(),
                strict=True,
            )
        ),
    )


def setup(net, progress, data, epochs):
    settings = data.c["training"]
    optimizer = torch.optim.AdamW(
        parameters(net, progress),
        lr=settings["lr"],
        weight_decay=settings["weight_decay"],
    )
    count = sum(
        math.ceil(len(rows) / settings["segments_per_batch"])
        for rows in data.segments.values()
    )
    total = count * epochs
    warmup = max(1, int(total * settings["warmup_fraction"]))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda i: schedule(i, total, warmup)
    )
    return optimizer, scheduler, count, total, warmup


def pretrain(c):
    start = time.monotonic()
    out = Path(c["run"])
    expected = c["training"]["envdrop_examples"]
    words = directory(c) / "words"
    metadata = read(words / "envdrop-metadata.json")
    original = read(words / "metadata.json")
    if metadata["count"] != expected or any(
        metadata[k] != original[k] for k in ("weights", "repo", "revision")
    ):
        raise ValueError("EnvDrop text features do not match the original corpus")
    data = Dataset(c, "envdrop", "cuda")
    if data.episodes != expected:
        raise ValueError("Incorrect number of augmentation examples")
    net = Policy(c).cuda()
    progress = ProgressMonitor(c["model"]["hidden_dim"]).cuda()
    opt, scheduler, count, _, warmup = setup(net, progress, data, 1)
    stats = train_epoch(net, progress, data, opt, scheduler, "envdrop", count)
    result = dict(
        requested=expected,
        aligned=data.aligned,
        buildings=len(data.segments),
        batches=count,
        warmup=warmup,
        seconds=time.monotonic() - start,
        **stats,
    )
    write(out / "pretrain.json", result)
    save(
        out / "pretrain.pt",
        dict(
            policy=net.state_dict(),
            progress=progress.state_dict(),
            protocol=protocol(c),
            settings=c["training"],
        ),
    )
    print("EnvDrop pretraining", result, flush=True)


def train(c):
    from .rollout import ValidationRollout

    settings = c["training"]
    out = Path(c["run"])
    cov = read(directory(c) / "coverage.json")["train"]
    if not cov["covered"] or not cov["stop"]:
        raise ValueError("Check supervision")
    net = Policy(c).cuda()
    progress = ProgressMonitor(c["model"]["hidden_dim"]).cuda()
    initial = load(out / "pretrain.pt")
    if initial["protocol"] != protocol(c) or initial["settings"] != settings:
        raise ValueError("Mismatched pretraining checkpoint")
    net.load_state_dict(initial["policy"])
    progress.load_state_dict(initial["progress"])
    del initial
    training = Dataset(c, "train", "cuda")
    valid = Dataset(c, "val_unseen", "cuda")
    monitor = ValidationRollout(c, valid)
    optimizer, scheduler, count, total, warmup = setup(
        net, progress, training, settings["max_epochs"]
    )
    write(
        out / "training.json",
        dict(
            config=c,
            optimizer="AdamW",
            schedule="linear_warmup_cosine",
            warmup=warmup,
            total_steps=total,
            batches_per_epoch=count,
            initialization="envdrop",
            pretraining=read(out / "pretrain.json"),
            training_only_progress_parameters=sum(
                p.numel() for p in progress.parameters()
            ),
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
        count,
        "warmup",
        warmup,
        flush=True,
    )
    with (out / "epochs.jsonl").open("w") as log:
        for epoch in range(1, settings["max_epochs"] + 1):
            start = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            stats = train_epoch(
                net, progress, training, optimizer, scheduler, epoch, count
            )
            updates += count
            if (
                stats["samples"] != cov["move"] + cov["stop"]
                or stats["stop_positive"] != cov["stop"]
                or stats["move_supervised"] != cov["covered"]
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
                lr=scheduler.get_last_lr()[0],
                **stats,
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
    p.add_argument("--stage", choices=("fit", "pretrain", "frozen"), required=True)
    args = p.parse_args()
    c = config(args.config)
    seed_all(c["seed"])
    if args.stage == "fit":
        fit(c)
    elif args.stage == "pretrain":
        pretrain(c)
    else:
        train(c)

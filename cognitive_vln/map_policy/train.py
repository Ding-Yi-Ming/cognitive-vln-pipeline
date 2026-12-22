"""Joint training on demonstrations and policy-induced correction states."""

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from ..static_map.common import file_info, load, save
from .augmentation import augmented_view
from .corrections import collect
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


def step(net, m, batch, optimizer, c, *, augment=False):
    optimizer.zero_grad(set_to_none=True)
    device = m.xyz.device
    batch.to(device)
    x = batch.inputs
    if augment:
        if not net.training:
            raise ValueError("Augmentation is confined to training")
        m, x = augmented_view(m, x, random.randrange(4), c["feature_dropout"])
    with torch.autocast(
        device.type,
        dtype=torch.bfloat16,
        enabled=c["precision"] == "bf16" and device.type == "cuda",
    ):
        y = net(m, x)
    stop, move = losses(y, batch, c)
    if stop is None:
        raise ValueError("No reliable states in training batch")
    loss = c["stop_loss_weight"] * stop
    if move is not None:
        loss = loss + c["move_loss_weight"] * move
    location, traversal, goal = path_losses(
        y.diagnostics,
        m.travel,
        batch.records,
        c["route_prior_weight"] / c["start_goal_weight"],
    )
    loss = loss + c["waypoint_weight"] * location + c["traversal_weight"] * traversal
    loss = loss + c["start_goal_weight"] * goal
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
                location.detach(),
                traversal.detach(),
                goal.detach(),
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
            if min(stats[5:-2]) <= 0 or m.local.requires_grad:
                raise RuntimeError("Broken policy gradients")
            rows[0]["gradients"] = dict(
                zip(
                    (*net.groups(), "token", "total"),
                    stats[5:-2],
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


def train_epoch(net, data, optimizer, scheduler, epoch, count, corrections):
    settings = data.c["training"]
    net.train()
    values = []
    starts = []
    extra = 0
    for i, (m, b) in enumerate(data.batches(True, corrections), 1):
        stats = step(net, m, b, optimizer, settings, augment=True)
        scheduler.step()
        values.append(stats + [len(b.records)])
        starts.append(
            sum(
                row["t"] == 0 and not row["label"].get("correction")
                for _, row in b.records
            )
        )
        extra += sum(bool(row["label"].get("correction")) for _, row in b.records)
        if i == 1 or i % 200 == 0:
            print(
                "epoch",
                epoch,
                "batch",
                i,
                "/",
                count,
                "recent stop/move/waypoint/traversal/start_goal",
                np.mean(values[-100:], axis=0)[:5],
                flush=True,
            )
    if len(values) != count:
        raise ValueError("Incorrect batch count")
    a = np.asarray(values)
    n, covered, positives = a[:, -1], a[:, -3], a[:, -2]
    return dict(
        samples=int(n.sum()),
        corrective_samples=extra,
        stop_positive=int(positives.sum()),
        stop_negative=int((n - positives).sum()),
        move_supervised=int(covered.sum()),
        stop_loss=float(np.average(a[:, 0], weights=n)),
        move_loss=float(np.average(a[:, 1], weights=covered)),
        waypoint_kl=float(np.average(a[:, 2], weights=n)),
        traversal_bce=float(np.average(a[:, 3], weights=n)),
        start_goals=sum(starts),
        start_goal_kl=float(np.average(a[:, 4], weights=starts)),
        gradients=dict(
            zip(
                (*net.groups(), "token", "total"),
                a[:, 5:-3].mean(0).tolist(),
                strict=True,
            )
        ),
    )


def setup(net, data, epochs):
    settings = data.c["training"]
    optimizer = torch.optim.AdamW(
        [
            {"params": net.joint.parameters(), "lr": settings["lr"]},
            {
                "params": [
                    p
                    for name, p in net.named_parameters()
                    if not name.startswith("joint.")
                ],
                "lr": settings["backbone_lr"],
            },
        ],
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


def initialize(net, c):
    path = Path(c["training"]["initialize"])
    state = load(path)
    if state["protocol"] != protocol(c):
        raise ValueError("Pretrained policy protocol differs from the current data")
    net.load_state_dict(state["policy"], strict=True)
    return dict(
        path=str(path),
        source=file_info(path),
        epoch=state["epoch"],
        tensors=len(state["policy"]),
        stop_threshold=state["config"]["policy"]["stop_threshold"],
    )


def train(c):
    from .rollout import ValidationRollout

    settings = c["training"]
    out = Path(c["run"])
    cov = read(directory(c) / "coverage.json")["train"]
    if not cov["covered"] or not cov["stop"]:
        raise ValueError("Check supervision")
    net = Policy(c)
    initial = initialize(net, c)
    net = net.cuda()
    training = Dataset(c, "train", "cuda")
    valid = Dataset(c, "val_unseen", "cuda")
    monitor = ValidationRollout(c, valid)
    optimizer, scheduler, count, total, warmup = setup(
        net, training, settings["max_epochs"]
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
            initialization=initial,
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
    corrections = {}
    best = best_closed = None
    last_improvement = updates = 0
    print(
        "Starting joint graph and navigation training. batches/epoch",
        count,
        "warmup",
        warmup,
        flush=True,
    )
    with (out / "epochs.jsonl").open("w") as log:
        for epoch in range(1, settings["max_epochs"] + 1):
            start = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            collection = {}
            since = epoch - settings["correction_start"]
            if since >= 0 and since % settings["correction_interval"] == 0:
                net.eval()
                corrections, collection = collect(
                    net, training, epoch, initial["stop_threshold"]
                )
                collection["seconds"] = time.monotonic() - start
                print("corrections", epoch, collection, flush=True)
            stats = train_epoch(
                net, training, optimizer, scheduler, epoch, count, corrections
            )
            stats["collection"] = collection
            updates += count
            added = [
                r
                for segments in corrections.values()
                for seg in segments
                for r in seg.samples
            ]
            if (
                stats["samples"] != cov["move"] + cov["stop"] + len(added)
                or stats["corrective_samples"] != len(added)
                or stats["start_goals"] != cov["aligned"]
                or stats["stop_positive"]
                != cov["stop"] + sum(r["label"]["stop"] for r in added)
                or stats["move_supervised"]
                != cov["covered"] + sum(bool(r["label"]["positive"]) for r in added)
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
    p.add_argument("--stage", choices=("fit", "joint"), required=True)
    args = p.parse_args()
    c = config(args.config)
    seed_all(c["seed"])
    if args.stage == "fit":
        fit(c)
    else:
        train(c)

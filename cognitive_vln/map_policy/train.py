"""Learn regional route features through a fixed, pretrained navigation policy."""

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from ..static_map.common import file_info, load, save
from .augmentation import augmented_view
from .config import config, directory, parser, read, static_source, write
from .dataset import Dataset
from .distillation import alignment_loss, decision_distillation
from .evaluate import evaluate, headline
from .export import bundle, restore
from .joint_map import MapTraining, check_parent
from .landmarks import landmark_loss
from .losses import losses
from .mixing import TrainingMix
from .policy import Policy
from .proposals import proposal_loss
from .region_route import region_objective
from .series import EPISODES, validation_rank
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


def step(
    net,
    m,
    batch,
    optimizer,
    c,
    *,
    augment=False,
    source_weight=1.0,
    teacher=None,
    epoch=1,
    maps=None,
):
    optimizer.zero_grad(set_to_none=True)
    device = m.xyz.device
    batch.to(device)
    x = batch.inputs
    if maps is not None and not maps.frozen:
        m = maps.encode(m)
    clean = m
    if augment:
        if not net.training:
            raise ValueError("Augmentation is confined to training")
        m, x = augmented_view(m, x, random.randrange(4), c["feature_dropout"])
    with torch.autocast(
        device.type,
        dtype=torch.bfloat16,
        enabled=c["precision"] == "bf16" and device.type == "cuda",
    ):
        alternate = (
            teacher.predict(clean, batch, epoch) if teacher is not None else None
        )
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
    routes, heat, landmarks = proposal_loss(
        y.diagnostics, m, batch.records, net.success_radius, c["proposal_sigma"]
    )
    loss = loss + c["proposal_weight"] * routes
    local = landmark_loss(y.diagnostics, m, landmarks)
    loss = loss + c["landmark_weight"] * local
    matched = alignment_loss(
        y.diagnostics,
        None if alternate is None else alternate.diagnostics,
        x,
        heat,
        landmarks,
    )
    policy_kl = (
        routes.new_zeros(())
        if alternate is None
        else decision_distillation(y, alternate, batch, teacher.threshold)
    )
    loss = loss + c["alignment_weight"] * matched + c["distillation_weight"] * policy_kl
    y.map_token.retain_grad()
    (source_weight * loss).backward()
    norms = [grad(group) for group in net.groups().values()]
    total = torch.nn.utils.clip_grad_norm_(
        net.parameters(), c["clip_grad_norm"] * source_weight, error_if_nonfinite=True
    )
    if maps is not None and not maps.frozen:
        # Clip separately so the frozen arm uses exactly the same policy update rule.
        map_norm = torch.nn.utils.clip_grad_norm_(
            maps.model.parameters(),
            c["clip_grad_norm"] * source_weight,
            error_if_nonfinite=True,
        )
        maps.norms.append(float(map_norm))
    optimizer.step()
    return (
        torch.stack(
            [
                stop.detach(),
                move.detach() if move is not None else stop.new_zeros(()),
                location.detach(),
                traversal.detach(),
                goal.detach(),
                routes.detach(),
                matched.detach(),
                policy_kl.detach(),
                local.detach(),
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
            if min(stats[9:-2]) <= 0 or m.local.requires_grad:
                raise RuntimeError("Broken policy gradients")
            rows[0]["gradients"] = dict(
                zip(
                    (*net.groups(), "token", "total"),
                    stats[9:-2],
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


def tune_regions(net):
    """Freeze the inherited policy, including its dropout and the STOP head."""
    net.requires_grad_(False).eval()
    return net.joint.ground.region_route.requires_grad_(True).train()


def deployment_eval(net):
    # Match the parameter flags in export.restore. Even in inference_mode these
    # flags can change GPU rounding. Neither validation pass records gradients.
    # train_epoch re-freezes the backbone before its first training forward.
    return net.requires_grad_(True).eval()


def region_step(net, m, batch, optimizer, settings, weight):
    optimizer.zero_grad(set_to_none=True)
    batch.to(m.xyz.device)
    with torch.autocast(
        m.xyz.device.type,
        dtype=torch.bfloat16,
        enabled=settings["precision"] == "bf16" and m.xyz.is_cuda,
    ):
        y = net(m, batch.inputs)
    # STOP remains a diagnostic. The reference termination frequencies do not
    # determine when the learned controller should halt on its own trajectories.
    stop, move = losses(y, batch, settings)
    plan, point, room = region_objective(y.diagnostics, m.travel, batch.records)
    if move is None:
        move = plan.new_zeros(())
    loss = move + plan + (point + room) / 2
    (weight * loss).backward()
    norm = torch.nn.utils.clip_grad_norm_(
        net.joint.ground.region_route.parameters(),
        settings["clip_grad_norm"] * weight,
        error_if_nonfinite=True,
    )
    optimizer.step()
    return (
        torch.stack(
            [
                stop.detach(),
                move.detach(),
                plan.detach(),
                point.detach(),
                room.detach(),
                norm,
                batch.targets["positive"].any(-1).sum(),
                batch.targets["stop"].sum(),
            ]
        )
        .cpu()
        .tolist()
    )


def train_epoch(net, mix, optimizer, scheduler, epoch, count):
    settings = mix.data.c["training"]
    tune_regions(net)
    values = []
    aux = {}
    for i, (source, m, b) in enumerate(mix.batches(epoch, {}), 1):
        weight = 1.0 if source == "r2r" else settings["auxiliary"][source + "_weight"]
        stats = region_step(net, m, b, optimizer, settings, weight)
        starts = sum(row["t"] == 0 for _, row in b.records)
        if source != "r2r":
            rec = aux.setdefault(source, dict(routes=0, states=0, batches=0))
            rec["routes"] += starts
            rec["states"] += len(b.records)
            rec["batches"] += 1
            if (
                starts != len(b.inputs["lengths"])
                or starts != stats[-1]
                or stats[-2] + starts != len(b.records)
            ):
                raise ValueError("Unsupervised auxiliary decision")
        scheduler.step()
        values.append(stats + [starts, len(b.records)])
        if i == 1 or i % 200 == 0:
            print(
                "epoch",
                epoch,
                "batch",
                i,
                "/",
                count,
                "stop diagnostic/move/fused KL/point KL/region KL/grad",
                np.mean(values[-100:], axis=0)[:6],
                flush=True,
            )
    a = np.asarray(values)
    if len(values) != count or not np.isfinite(a).all() or a[:, 5].max() <= 0:
        raise ValueError("Invalid region training epoch")
    covered, positives, starts, n = a[:, -4:].T
    return dict(
        samples=int(n.sum()),
        auxiliary=aux,
        stop_positive=int(positives.sum()),
        stop_negative=int((n - positives).sum()),
        move_supervised=int(covered.sum()),
        stop_bce_diagnostic=float(np.average(a[:, 0], weights=n)),
        move_loss=float(np.average(a[:, 1], weights=covered)),
        waypoint_kl=float(np.average(a[:, 2], weights=n)),
        start_goals=int(starts.sum()),
        description_point_kl=float(np.average(a[:, 3], weights=starts)),
        description_region_kl=float(np.average(a[:, 4], weights=starts)),
        region_grad_norm=float(a[:, 5].mean()),
    )


def setup(net, data, epochs, mix):
    settings = data.c["training"]
    optimizer = torch.optim.AdamW(
        tune_regions(net).parameters(),
        lr=settings["region_lr"],
        weight_decay=settings["weight_decay"],
    )
    count = sum(
        math.ceil(len(rows) / settings["segments_per_batch"])
        for rows in data.segments.values()
    )
    total = count * epochs + (sum(mix.batch_count(i) for i in range(1, epochs + 1)))
    warmup = max(1, int(total * settings["warmup_fraction"]))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda i: schedule(i, total, warmup)
    )
    return optimizer, scheduler, count, total, warmup


def initialize(net, c):
    path = Path(c["training"]["initialize"])
    state = load(path)
    if state["format"] != "MapPointPolicy-Joint-GRU-v24":
        raise ValueError("Expected C8")
    root = Path(c["data"]["memory_root"]).parent
    check_parent(
        c,
        state["protocol"],
        load(Path(c["training"]["alignment"])),
        read(root / "split_manifest.json"),
    )
    added = {
        "joint.ground.region_route." + k: v
        for k, v in net.joint.ground.region_route.state_dict().items()
    }
    if added.keys() & state["policy"].keys():
        raise ValueError("Unexpected regional reader in C8")
    net.load_state_dict({**state["policy"], **added}, strict=True)
    return dict(
        path=str(path),
        source=file_info(path),
        epoch=state["epoch"],
        tensors=len(state["policy"]),
        added_tensors=len(added),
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
    counts = net.parameter_counts()
    net = net.cuda()
    training = Dataset(c, "train", "cuda")
    valid = Dataset(c, "val_unseen", "cuda")
    monitor = ValidationRollout(c, valid)
    mix = TrainingMix(training)
    maps = MapTraining(c, "cuda")
    maps.refresh(training)
    if not maps.frozen:
        raise ValueError("Regional training requires frozen Nav2")
    maps.refresh(valid)
    snapshot = maps.snapshot()
    optimizer, scheduler, count, total, warmup = setup(
        net, training, settings["max_epochs"], mix
    )
    epoch_counts = [
        count + mix.batch_count(i) for i in range(1, settings["max_epochs"] + 1)
    ]
    print(
        "Auxiliary routes", dict(mix.totals), "joint schedule", epoch_counts, flush=True
    )
    write(
        out / "training.json",
        dict(
            config=c,
            optimizer="AdamW",
            reinforcement_learning=False,
            map_trainable=sum(
                p.numel() for p in maps.model.parameters() if p.requires_grad
            ),
            alignment=file_info(Path(settings["alignment"])),
            teacher=False,
            loss="move + fused_plan_kl + (description_point_kl + description_region_kl) / 2",
            region_parameters=sum(
                p.numel() for p in net.parameters() if p.requires_grad
            ),
            stop_threshold=initial["stop_threshold"],
            schedule="linear_warmup_cosine",
            warmup=warmup,
            total_steps=total,
            batches_per_epoch=epoch_counts,
            auxiliary_routes=dict(mix.totals),
            initialization=initial,
            selection=["success", "spl", "ndtw"],
            selection_split="val_unseen",
            selection_episodes=EPISODES,
            early_stop="epochs_since_validation_rollout_improvement",
            parameters=counts,
            device=torch.cuda.get_device_name(),
            static_source=static_source(c),
            static_encoder=file_info(
                Path(c["data"]["memory_root"]).parent / "encoder_only.pt"
            ),
            text=read(directory(c) / "words" / "metadata.json"),
            frozen=["NeoBERT", "IndexedMapEncoder", "C8"],
            trainable=[k for k, p in net.named_parameters() if p.requires_grad],
        ),
    )
    best = best_closed = None
    last_improvement = updates = 0
    print(
        "Training regional route reader on frozen C8 and Nav2. Human batches/epoch",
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
                net, mix, optimizer, scheduler, epoch, epoch_counts[epoch - 1]
            )
            updates += epoch_counts[epoch - 1]
            expected = {}
            for source, _, tot in mix.shards_for(epoch):
                rec = expected.setdefault(source, dict(routes=0, states=0))
                for key in rec:
                    rec[key] += tot[key]
            if {
                k: {t: v[t] for t in ("routes", "states")}
                for k, v in stats["auxiliary"].items()
            } != expected:
                raise ValueError("Auxiliary sample mismatch")
            routes = sum(v["routes"] for v in expected.values())
            states = sum(v["states"] for v in expected.values())
            if (
                stats["samples"] - states != cov["move"] + cov["stop"]
                or stats["start_goals"] - routes != cov["aligned"]
                or stats["stop_positive"] - routes != cov["stop"]
                or stats["move_supervised"] - states + routes != cov["covered"]
            ):
                raise ValueError("Epoch samples differ from preparation")
            deployment_eval(net)
            metrics = evaluate(net, valid, threshold=initial["stop_threshold"])
            if not metrics["stop"] or not metrics["move"]:
                raise ValueError("Invalid selection split")
            write(out / f"epoch-{epoch:02d}.json", metrics)
            val = headline(metrics)
            rank = val["score"], -val["move_nll"] - val["stop_bce"]
            if best is None or rank > best:
                best = rank
                save(
                    out / "best_supervised.pt",
                    bundle(net, c, epoch, val, maps=snapshot),
                )
            # A patience boundary always gets a fresh closed-loop evaluation.
            due = (
                epoch >= settings["min_epochs_before_early_stop"]
                and epoch - last_improvement >= settings["early_stop_patience"]
            )
            finish = epoch == settings["max_epochs"]
            loop = monitor.run(net, val["threshold"], epoch)
            rank_loop = validation_rank(loop)
            if best_closed is None or rank_loop > best_closed:
                best_closed = rank_loop
                last_improvement = epoch
                save(
                    out / "best_rollout.pt",
                    bundle(net, c, epoch, val, loop, maps=snapshot),
                )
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
            save(out / "last.pt", bundle(net, c, epoch, val, loop, maps=snapshot))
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

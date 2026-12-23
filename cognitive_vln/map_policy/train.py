"""Joint training on demonstrations and policy-induced correction states."""

import copy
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
from .corrections import collect
from .dataset import Dataset
from .distillation import MovingTeacher, alignment_loss, decision_distillation
from .evaluate import evaluate, headline
from .export import bundle, restore
from .joint_map import MapTraining, check_parent
from .landmarks import landmark_loss
from .losses import losses
from .mixing import TrainingMix
from .policy import Policy
from .proposals import proposal_loss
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


def train_epoch(
    net, mix, optimizer, scheduler, epoch, count, corrections, teacher=None, maps=None
):
    data = mix.data
    settings = data.c["training"]
    net.train()
    values = []
    starts = []
    extra = 0
    aux = {}
    paired = []
    for i, (source, m, b) in enumerate(mix.batches(epoch, corrections), 1):
        weight = 1.0 if source == "r2r" else settings["auxiliary"][source + "_weight"]
        active = teacher if source == "r2r" else None
        stats = step(
            net,
            m,
            b,
            optimizer,
            settings,
            augment=True,
            source_weight=weight,
            teacher=active,
            maps=maps,
            epoch=epoch,
        )
        if teacher is not None:
            teacher.update(net)
        if active is not None:
            paired.append((stats[7], len(b.records)))
        if source != "r2r":
            rec = aux.setdefault(source, dict(routes=0, states=0, batches=0))
            rec["routes"] += int(stats[-1])
            rec["states"] += len(b.records)
            rec["batches"] += 1
            if stats[-1] != len(b.inputs["lengths"]) or stats[-2] + stats[-1] != len(
                b.records
            ):
                raise ValueError("Unsupervised auxiliary decision")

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
                "recent stop/move/waypoint/traversal/start_goal/proposals/alignment/policy_kl/landmarks",
                np.mean(values[-100:], axis=0)[:9],
                flush=True,
            )
    if len(values) != count:
        raise ValueError("Incorrect batch count")
    a = np.asarray(values)
    n, covered, positives = a[:, -1], a[:, -3], a[:, -2]
    return dict(
        samples=int(n.sum()),
        auxiliary=aux,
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
        proposal_loss=float(a[:, 5].mean()),
        alignment_loss=float(a[:, 6].mean()),
        landmark_loss=float(a[:, 8].mean()),
        paired_states=sum(n for _, n in paired),
        paired_policy_kl=sum(v * n for v, n in paired)
        / max(1, sum(n for _, n in paired)),
        gradients=dict(
            zip(
                (*net.groups(), "token", "total"),
                a[:, 9:-3].mean(0).tolist(),
                strict=True,
            )
        ),
    )


def setup(net, data, epochs, mix=None, maps=None):
    settings = data.c["training"]
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [
                    p
                    for name, p in net.joint.named_parameters()
                    if not name.startswith("ground.proposals.landmarks.")
                ],
                "lr": settings["lr"],
            },
            {
                "params": net.joint.ground.proposals.landmarks.parameters(),
                "lr": settings["landmark_lr"],
            },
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
    if maps is not None and not maps.frozen:
        optimizer.add_param_group(
            dict(
                params=[p for p in maps.model.parameters() if p.requires_grad],
                lr=settings["map_lr"],
            )
        )
    count = sum(
        math.ceil(len(rows) / settings["segments_per_batch"])
        for rows in data.segments.values()
    )
    total = count * epochs + (
        sum(mix.batch_count(i) for i in range(1, epochs + 1)) if mix else 0
    )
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
    net.load_state_dict(state["policy"], strict=True)
    return dict(
        path=str(path),
        source=file_info(path),
        epoch=state["epoch"],
        tensors=len(state["policy"]),
        added_tensors=0,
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
    mix = TrainingMix(training)
    maps = MapTraining(c, "cuda")
    maps.refresh(training)
    # Collect identical corrections from the common initial policy/map in both arms.
    reference = copy.deepcopy(net).requires_grad_(False).eval()
    fixed = copy.copy(training)
    fixed.memories = training.memories.copy()
    teacher = MovingTeacher(net, training, initial["stop_threshold"])
    optimizer, scheduler, count, total, warmup = setup(
        net, training, settings["max_epochs"], mix, maps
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
            paired_instructions=len(teacher.alternatives),
            correction_reference=initial["path"],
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
            parameters=net.parameter_counts(),
            device=torch.cuda.get_device_name(),
            static_source=static_source(c),
            static_encoder=file_info(
                Path(c["data"]["memory_root"]).parent / "encoder_only.pt"
            ),
            text=read(directory(c) / "words" / "metadata.json"),
            frozen=["NeoBERT"] + (["IndexedMapEncoder"] if maps.frozen else []),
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
                    reference, fixed, epoch, initial["stop_threshold"]
                )
                collection["seconds"] = time.monotonic() - start
                print("corrections", epoch, collection, flush=True)
            maps.norms.clear()
            stats = train_epoch(
                net,
                mix,
                optimizer,
                scheduler,
                epoch,
                epoch_counts[epoch - 1],
                corrections,
                teacher,
                maps,
            )
            stats["collection"] = collection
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
            added = [
                r
                for segments in corrections.values()
                for seg in segments
                for r in seg.samples
            ]
            if (
                stats["samples"] - states != cov["move"] + cov["stop"] + len(added)
                or stats["corrective_samples"] != len(added)
                or stats["start_goals"] - routes != cov["aligned"]
                or stats["stop_positive"] - routes
                != cov["stop"] + sum(r["label"]["stop"] for r in added)
                or stats["move_supervised"] - states + routes
                != cov["covered"] + sum(bool(r["label"]["positive"]) for r in added)
            ):
                raise ValueError("Epoch samples differ from preparation")
            if not maps.frozen and (
                len(maps.norms) != epoch_counts[epoch - 1] or min(maps.norms) <= 0
            ):
                raise RuntimeError("Missing navigation gradients in map encoder")
            stats["map_updates"] = len(maps.norms)
            stats["map_grad_norm"] = float(np.mean(maps.norms)) if maps.norms else 0.0
            if not maps.frozen or epoch == 1:
                maps.refresh(valid)
            print(
                "map updates",
                epoch,
                stats["map_updates"],
                stats["map_grad_norm"],
                flush=True,
            )
            # Only the monitored maps are needed in the training loop. Refresh
            # train buildings for the standalone val_seen / deployment cache.
            if not maps.frozen:
                maps.refresh(training)
            snapshot = maps.snapshot()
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

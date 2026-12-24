"""Learn a directed-route policy from demonstrations and supervised recovery."""

import json
import math
import random
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from ..static_map.common import file_info, load, save
from .config import (
    VERSION,
    config,
    directory,
    parser,
    protocol,
    read,
    static_source,
    write,
)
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
from .paired_histories import PairSampler, comparison_losses
from .policy import Policy
from .rollout import ValidationRollout
from .series import validation_rank
from .teacher_data import ReviewedRoutes


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def schedule(i, total, warmup):
    if i < warmup:
        return (i + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (i - warmup) / max(1, total - warmup)))


def make_optimizer(net, maps, settings):
    # The route projections and the per-step blocks are initialized locally.
    # The 28 pretrained layers, vocabulary and final norm never enter AdamW.
    navigation = []
    for name, param in net.named_parameters():
        if name.startswith("teacher."):
            projection = net.teacher.new_projection(name.removeprefix("teacher."))
            if param.requires_grad != projection:
                raise ValueError(f"Unexpected NeoBERT freeze status: {name}")
        if param.requires_grad:
            navigation.append(param)
    encoder = [p for p in maps.model.parameters() if p.requires_grad]
    return torch.optim.AdamW(
        [
            {"params": navigation, "lr": settings["lr"]},
            {"params": encoder, "lr": settings["map_lr"]},
        ],
        weight_decay=settings["weight_decay"],
        fused=navigation[0].is_cuda,
    )


def training_reference(net, training, settings):
    # Random actions are never retention targets, even when correct by chance.
    if not settings["scale_parts"]:
        if settings["retention_weight"] != 0:
            raise ValueError("Cannot retain a random policy")
        return None
    previous = deepcopy(net).eval().requires_grad_(False)
    previous.history.gru.flatten_parameters()
    return previous, training.memories.copy()


@torch.no_grad()
def map_updates(model, before):
    """Track gradient flow and real weight changes for every encoder stage."""
    stats = {}
    for name, layer in model.named_children():
        fields = []
        for key, p in layer.named_parameters():
            if not p.requires_grad:
                if p.grad is not None:
                    raise ValueError("Frozen map layer received gradients")
                continue
            grad = p.grad.abs().amax() if p.grad is not None else p.new_zeros(())
            delta = (p - before[f"{name}.{key}"]).abs().amax()
            fields.append(torch.stack([grad, delta]))
        if fields:
            stats[name] = torch.stack(fields).amax(0)
    maxima = torch.stack(list(stats.values())).tolist()
    return {
        name: {"max_grad": grad, "max_delta": delta}
        for name, (grad, delta) in zip(stats, maxima, strict=True)
    }


def update(net, maps, reference, m, batch, c, optimizer, pair=None):
    settings = c["training"]
    batch.to(m.xyz.device)
    optimizer.zero_grad(set_to_none=True)
    # Extra buildings have no cached parent representation. Do not use the
    # changing student map as a reference target.
    fixed = None
    if reference is not None and m.scene not in maps.scale:
        old, original = reference
        with torch.no_grad():
            fixed = old(original[m.scene], batch.inputs)
    m = maps.encode(m)
    with torch.autocast(m.xyz.device.type, dtype=torch.bfloat16, enabled=m.xyz.is_cuda):
        y = net(m, batch.inputs)
        if pair is not None:
            pair.batch.to(m.xyz.device)
            crossed = net(m, pair.batch.inputs)
    threshold = c["policy"]["stop_threshold"]
    stop, move = losses(y, batch, settings, threshold)
    if stop is None:
        raise ValueError("No supervised states")
    keep = (
        retention_loss(y, fixed, batch, settings, threshold)
        if fixed is not None
        else stop.new_zeros(())
    )
    if move is None:
        move = stop.new_zeros(())
    path = path_supervision(m, y.diagnostics, batch, settings)
    progress = progress_loss(y.diagnostics, batch, settings)
    outcome = outcome_loss(y.diagnostics, batch, settings, threshold)
    pair_stop = pair_goal = pair_move = stop.new_zeros(())
    if pair is not None:
        pair_stop, pair_goal, pair_move = comparison_losses(crossed, pair, threshold)
    loss = (
        stop
        + move
        + settings["path_weight"] * path
        + settings["progress_weight"] * progress
        + settings["outcome_weight"] * outcome
        + settings["retention_weight"] * keep
        + settings["history_pair_weight"]
        * (pair_stop + settings["path_weight"] * pair_goal + pair_move)
    )
    loss.backward()
    clip = settings["clip_grad_norm"]
    # Track trainable path projections separately from the rest of navigation.
    command_norm = torch.nn.utils.clip_grad_norm_(
        (p for p in net.teacher.parameters() if p.requires_grad),
        clip,
        error_if_nonfinite=True,
    )
    norm = torch.nn.utils.clip_grad_norm_(
        (p for k, p in net.named_parameters() if not k.startswith("teacher.")),
        clip,
        error_if_nonfinite=True,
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
            pair_stop.detach(),
            pair_goal.detach(),
            pair_move.detach(),
            command_norm,
            norm,
            map_norm,
        ]
    )


def initial_policy(c):
    maps = MapTraining(c, "cuda")
    net = Policy(c)
    info = initialize(net, c, maps)
    net.cuda().eval()
    print("initialization", info, flush=True)
    return maps, net, info


def check_batch(batch, held):
    """Inspect a real shuffled batch before transfer. Never consume sampler RNG."""
    x, y = batch.inputs, batch.targets
    if (
        set(x) & set(y)
        or (y["neutral"] & (y["positive"] | ~x["valid"])).any()
        or not y["reliable"].all()
    ):
        raise ValueError("Invalid training masks or supervision in inputs")
    corrections = 0
    for i, (key, row) in enumerate(batch.records):
        label = row["label"]
        corrections += int(label.get("correction", False))
        ids = x["candidates"][i]
        expected = {row["rows"][j] for j in label["positive"]}
        if (
            key in held
            or row["node"] != x["anchors"][x["episode"][i], x["step"][i]].item()
            or row["t"] != x["step"][i].item()
            or set(ids[x["valid"][i]].tolist()) != set(row["rows"])
            or set(ids[y["positive"][i]].tolist()) != expected
            or set(ids[y["neutral"][i]].tolist()) != label.get("neutral_moves", set())
            or bool(y["stop"][i]) != label["stop"]
            or label["stop"] == bool(expected)
            or bool(y["optional_stop"][i]) != label.get("optional_stop", False)
            or (
                (y["stop"][i] or y["optional_stop"][i])
                and row["node"] not in label["hits"]
            )
        ):
            raise ValueError(f"Training mismatch in {batch.scene}/{key} at {row['t']}")
    return {
        "scene": batch.scene,
        "states": len(batch.records),
        "corrections": corrections,
        "neutral": int(y["neutral"].sum()),
        "optional_stop": int(y["optional_stop"].sum()),
        "stop": int(y["stop"].sum()),
    }


def decision_probes(net):
    decision = net.places.decision
    return {
        "context": decision.context.weight,
        "locations": decision.locations[1].weight,
        "output": decision.output.weight,
        **{f"layer_{i}": layer.qkv.weight for i, layer in enumerate(decision.layers)},
    }


@torch.no_grad()
def probe_updates(probes, previous):
    return {
        k: {
            "max_grad": p.grad.abs().max().item() if p.grad is not None else 0.0,
            "max_delta": (p - previous[k]).abs().max().item(),
        }
        for k, p in probes.items()
    }


def run_identity(c, info):
    return {
        "policy_version": VERSION,
        "teacher": c["teacher"],
        "language": file_info(Path(c["data"]["text_root"]) / "model.safetensors"),
        "tokenizer": file_info(Path(c["data"]["text_root"]) / "tokenizer.json"),
        "initialization": info,
        "protocol": protocol(c),
        "prepared": file_info(directory(c) / "ready.json"),
        "demonstrations": {
            key: file_info(directory(c) / key / "verified.json")
            for key in ("rxr", "scale")
            if key != "scale" or c["training"]["scale_parts"]
        },
        "encoder": file_info(Path(c["data"]["memory_root"]).parent / "encoder_only.pt"),
    }


def control(c):
    """Run alongside training, using separate weights and validation memories."""
    out = Path(c["run"]) / "control"
    if (out / "identity.json").exists():
        raise FileExistsError("Initial policy has already been evaluated")
    maps, net, info = initial_policy(c)
    identity = run_identity(c, info)
    valid = Dataset(c, "val_unseen", "cuda")
    if set(valid.segments) != maps.valid:
        raise ValueError("Control validation buildings disagree")
    maps.refresh(valid)
    result = ValidationRollout(c, valid).run(net, info["threshold"], 0, out)
    if (
        info["initial_rank"] is not None
        and list(validation_rank(result)) != info["initial_rank"]
    ):
        raise ValueError("Control did not reproduce its T1 parent")
    print("control", validation_rank(result), flush=True)
    if run_identity(c, info) != identity:
        raise ValueError("Initial inputs changed during validation")
    write(out / "identity.json", identity)
    return result, info


def train(c):
    root = Path(c["run"])
    settings = c["training"]
    if (root / "epochs.jsonl").exists():
        raise FileExistsError("Training already started in this directory")
    maps, net, info = initial_policy(c)
    identity = run_identity(c, info)
    threshold = info["threshold"]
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
    reference = training_reference(net, training, settings)
    # Save the full initial map table before updates. The independent control
    # job needs only the unseen buildings and never writes this checkpoint.
    save(
        root / "baseline.pt",
        bundle(net, c, 0, {"threshold": threshold}, maps.snapshot()),
    )
    sampler = PairSampler(training)
    pool_size = sum(map(len, sampler.pool.values()))
    expected_pairs = sampler.expected
    if not expected_pairs:
        raise ValueError("No usable same-pose history pairs in training data")
    print("history pairs", pool_size, "per epoch", expected_pairs, flush=True)
    batches = sum(sampler.batches.values())
    extra_data = ReviewedRoutes(training)
    scale = ReviewedRoutes(training, maps) if settings["scale_parts"] else None
    sources = [extra_data] if scale is None else [extra_data, scale]
    counts = [
        batches + sum(data.batch_count(epoch) for data in sources)
        for epoch in range(1, settings["max_epochs"] + 1)
    ]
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
            "history_pair_pool": pool_size,
            "history_pairs_per_epoch": expected_pairs,
            "identity": identity,
            "frozen": ["NeoBERT", "precomputed_map_description_features"],
            "retention_reference": info["source"] if reference is not None else None,
            "teacher": c["teacher"],
            "map_trainable": static_count,
            "map_parameters": sum(p.numel() for p in maps.model.parameters()),
            "map_fixed_parameters": [
                name for name, p in maps.model.named_parameters() if not p.requires_grad
            ],
            "map_features": "native_nav2",
            "map_layers": [
                name
                for name, layer in maps.model.named_children()
                if any(p.requires_grad for p in layer.parameters())
            ],
            "reinforcement_learning": False,
            "auxiliary_routes": {
                data.source: {
                    key: data.meta[key] for key in ("routes", "states", "parts")
                }
                for data in sources
            },
            "held_training_instructions": sorted(training.held),
            "supervised": coverage["supervised"],
            "trainable": static_count + net.parameter_counts()["total"],
            "selection": ["success", "spl", "ndtw"],
            "protocol": protocol(c),
        },
    )
    print("schedule", counts, "map encoder parameters", static_count, flush=True)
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
            checked = []
            sample = random.Random(c["seed"] + epoch).randint(1, expected)
            policy_probe = net.places.score.weight
            decision = decision_probes(net)
            command_probes = {
                "text": net.teacher.transformer_encoder[0].qkv.weight,
                "joint": net.teacher.transformer_encoder[-1].qkv.weight,
                "route_input": net.teacher.route_input[0].weight,
                "route_output": net.teacher.route_output.weight,
            }
            need_correction = bool(extra)
            sampler.start_epoch(epoch)
            paired = branches = 0
            pair_ids = []
            for step, (source, m, b) in enumerate(
                extra_data.mix(epoch, batches, extra, scale), 1
            ):
                pair = sampler.take(m.scene) if source == "r2r" else None
                check_pair = pair is not None and (
                    paired == 0 or (pair.branch and branches == 0)
                )
                if pair is not None:
                    detail = pair.audit(training.held)
                    pair_ids.append(detail["instructions"])
                    paired += 1
                    branches += int(pair.branch)
                inspect = (
                    step in (1, sample, expected)
                    or source not in seen
                    or (
                        need_correction
                        and any(x["label"].get("correction") for _, x in b.records)
                    )
                    or check_pair
                )
                if inspect:
                    audit = check_batch(b, training.held)
                    if pair is not None:
                        audit["pair"] = detail
                    need_correction = need_correction and not audit["corrections"]
                    before = policy_probe.detach().clone()
                    before_command = {
                        k: p.detach().clone() for k, p in command_probes.items()
                    }
                    before_decision = {
                        k: p.detach().clone() for k, p in decision.items()
                    }
                    previous_map = {
                        name: p.detach().clone()
                        for name, p in maps.model.named_parameters()
                        if p.requires_grad
                    }
                values = update(net, maps, reference, m, b, c, optimizer, pair)
                if inspect:
                    layers = map_updates(maps.model, previous_map)
                    del previous_map
                    audit.update(
                        batch=step,
                        source=source,
                        command_updates=probe_updates(command_probes, before_command),
                        decision_updates=probe_updates(decision, before_decision),
                        map_updates=layers,
                        max_delta_policy_map=[
                            (policy_probe.detach() - before).abs().max().item(),
                            max(layer["max_delta"] for layer in layers.values()),
                        ],
                        losses_and_gradients=values.tolist(),
                    )
                    del before_decision, before_command
                    for key in ("text", "joint"):
                        if any(audit["command_updates"][key].values()):
                            raise ValueError("Frozen NeoBERT changed during training")
                    checked.append(audit)
                    print("supervision check", epoch, audit, flush=True)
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
                        "stop move path progress arrival retention pair_stop pair_goal pair_move grad_route_projections grad_policy grad_map",
                        torch.stack(stats[-100:]).mean(0).tolist(),
                        flush=True,
                    )
            target = {"r2r": coverage["supervised"]}
            for data in sources:
                if data.batch_count(epoch):
                    target[data.source] = data.counts(epoch)
            values = torch.stack(stats)
            if (
                seen != target
                or paired != expected_pairs
                or not branches
                or corrective != stats_online.get("labels", 0)
                or len(stats) != expected
                or not values.isfinite().all()
                or (values[:, -3:].amax(0) <= 0).any()
                or (reference is None and values[:, 5].count_nonzero() > 0)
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
            row = {
                "epoch": epoch,
                "rollout": loop,
                "samples": seen,
                "history_pairs": {
                    "instructions": pair_ids,
                    "branches": branches,
                    "mean_stop_goal_move": (
                        values[:, 6:9].sum(0)
                        / values.new_tensor([paired, paired, branches])
                    ).tolist(),
                },
                "first_decisions": diagnostic,
                "corrections": stats_online,
                "supervision_checks": checked,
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


def compare_control(c, best_epoch, trained):
    """Join completed jobs only for model selection, never for gradient updates."""
    root = Path(c["run"])
    meta = read(root / "training.json")
    identity = read(root / "control/identity.json")
    initial = read(root / "control/rollout.json")
    if (
        identity != meta["identity"]
        or identity != run_identity(c, meta["initialization"])
        or initial["epoch"] != 0
        or initial["threshold"] != meta["initialization"]["threshold"]
        or initial["max_moves"] != read(directory(c) / "budget.json")["max_moves"]
    ):
        raise ValueError("Initial rollout and training do not share the same inputs")
    rank = validation_rank(initial)
    checkpoint = load(root / "baseline.pt")
    if checkpoint["epoch"] != 0 or checkpoint["protocol"] != identity["protocol"]:
        raise ValueError("Mismatched initial checkpoint")
    checkpoint["closed_loop"] = initial
    save(root / "baseline.pt", checkpoint)
    write(root / "training.json", dict(meta, control=initial))
    write(
        root / "selection.json",
        {
            "control": rank,
            "trained": trained,
            "epoch": best_epoch,
            "recommended": "best_rollout.pt" if trained > rank else "baseline.pt",
        },
    )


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
    compare_control(c, state["epoch"], validation_rank(result))
    print("replay", result["epoch"], validation_rank(result), flush=True)


if __name__ == "__main__":
    p = parser()
    p.add_argument(
        "--stage",
        choices=["control", "train", "replay"],
        required=True,
        help="Launch control and train in parallel, then replay after both complete.",
    )
    args = p.parse_args()
    cfg = config(args.config)
    seed_all(cfg["seed"])
    {"control": control, "train": train, "replay": replay}[args.stage](cfg)

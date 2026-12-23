"""D1 study with either inherited or randomly initialized navigation weights.

Both runs share the frozen Nav2 features, instructions, demonstrations, policy
architecture, and full closed-loop evaluation. The scratch run uses its own
learning schedule and does not read a parent navigation checkpoint.
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch

from cognitive_vln.map_policy.config import config, directory, protocol, read, write
from cognitive_vln.map_policy.dataset import Dataset
from cognitive_vln.map_policy.export import bundle
from cognitive_vln.map_policy.joint import CenterEncoder, LocalDecisions, SemanticGraph
from cognitive_vln.map_policy.joint_map import DeploymentMaps, MapTraining, check_parent
from cognitive_vln.map_policy.losses import losses
from cognitive_vln.map_policy.mixing import TrainingMix
from cognitive_vln.map_policy.policy import Policy
from cognitive_vln.map_policy.rollout import ValidationRollout
from cognitive_vln.map_policy.series import validation_rank
from cognitive_vln.map_policy.train import schedule, seed_all
from cognitive_vln.map_policy.waypoints import path_losses
from cognitive_vln.static_map.common import load, save

FORMAT = "MapPolicy-D1"
REMOVED = (
    "joint.ground.refine.",
    "joint.ground.proposals.",
    "joint.ground.region_route.",
    "joint.compare.",
    "joint.arrival.",
)


class DirectGrounding(CenterEncoder):
    def forward(self, m, x, task, descriptions):
        _, _, cells, text, padding = self.encode_centers(m, x, task)
        scores = self.score_centers(cells, text, padding)
        episode = x["episode"]
        return scores[episode], cells[episode], {}


class DirectDecisions(LocalDecisions):
    def forward(self, m, x, token, task, plan, cells):
        current = x["anchors"][x["episode"], x["step"]]
        stop, state, route, pending, *_ = self.stop_features(
            m, token, plan, cells, current
        )
        if not x["candidates"].size(1):
            return x["geometry"].new_empty(x["candidates"].shape), stop.float()
        move, _, _ = self.movement(m, x, task, cells, current, state, route, pending)
        return move.float(), stop.float()


def core_policy(c):
    net = Policy(c)
    m = c["model"]
    d, h, p = m["hidden_dim"], m["action_dim"], m["dropout"]
    graph = SemanticGraph(d, h, p)
    ground = DirectGrounding(d, h, m["attention_heads"], p)
    net.joint = DirectDecisions(m, graph, ground)
    return net


def inherit(net, source):
    """Require an exact match for every retained tensor. No random replacements."""
    keep = {k: v for k, v in source.items() if not k.startswith(REMOVED)}
    net.load_state_dict(keep, strict=True)
    return {
        key: sum(v.numel() for k, v in source.items() if k.startswith(key))
        for key in REMOVED
    }


def initialize(c, device="cuda"):
    seed_all(c["seed"])
    if c["training"]["initialize"] is None:
        net = core_policy(c)
        info = {
            "source": None,
            "seed": c["seed"],
            "threshold": 0.25,
            "inherited_tensors": 0,
            "parameters": net.parameter_counts(),
        }
        print("Random policy initialization", info, flush=True)
        return net.to(device), info

    source = load(Path(c["training"]["initialize"]))
    if source["format"] != "MapPointPolicy-Joint-GRU-v24" or source["epoch"] != 6:
        raise ValueError("Expected C8 epoch 6")
    root = Path(c["data"]["memory_root"]).parent
    check_parent(
        c,
        source["protocol"],
        load(Path(c["training"]["alignment"])),
        read(root / "split_manifest.json"),
    )
    net = core_policy(c)
    removed = inherit(net, source["policy"])
    info = {
        "source": c["training"]["initialize"],
        "epoch": source["epoch"],
        "threshold": source["config"]["policy"]["stop_threshold"],
        "source_parameters": sum(p.numel() for p in source["policy"].values()),
        "removed_parameters": removed,
        "parameters": net.parameter_counts(),
    }
    if info["parameters"]["total"] + sum(removed.values()) != info["source_parameters"]:
        raise ValueError("Incomplete C8 parameter accounting")
    print("initialization", info, flush=True)
    return net.to(device), info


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
    loc, passed, goal = path_losses(
        y.diagnostics,
        m.travel,
        batch.records,
        settings["route_prior_weight"] / settings["start_goal_weight"],
    )
    loss = (
        settings["stop_loss_weight"] * stop
        + settings["move_loss_weight"] * move
        + settings["waypoint_weight"] * loc
        + settings["traversal_weight"] * passed
        + settings["start_goal_weight"] * goal
    )
    (weight * loss).backward()
    norm = torch.nn.utils.clip_grad_norm_(
        net.parameters(), settings["clip_grad_norm"] * weight, error_if_nonfinite=True
    )
    optimizer.step()
    return torch.stack(
        [
            stop.detach(),
            move.detach(),
            loc.detach(),
            passed.detach(),
            goal.detach(),
            norm,
        ]
    )


def validation_data(c):
    valid = Dataset(c, "val_unseen", "cuda")
    maps = MapTraining(c, "cuda")
    if not maps.frozen:
        raise ValueError("D1 requires frozen Nav2")
    maps.refresh(valid)
    return maps, ValidationRollout(c, valid)


def control(c):
    net, info = initialize(c)
    _, monitor = validation_data(c)
    score = monitor.run(net, info["threshold"], 0)
    print("before tuning", validation_rank(score), flush=True)
    write(Path(c["run"]) / "control.json", {"initialization": info, "rollout": score})


def train(c):
    root = Path(c["run"])
    settings = c["training"]
    net, info = initialize(c)
    if settings["initialize"] is not None:
        pre = read(root / "control.json")
        validation_rank(pre["rollout"])
        if pre["initialization"] != info:
            raise ValueError("The pre-training control used a different policy")
    maps, monitor = validation_data(c)
    training = Dataset(c, "train", "cuda")
    maps.refresh(training)
    snapshot = maps.snapshot()
    mix = TrainingMix(training)
    size = settings["segments_per_batch"]
    batches = sum(math.ceil(len(v) / size) for v in training.segments.values())
    counts = [
        batches + mix.batch_count(i) for i in range(1, settings["max_epochs"] + 1)
    ]
    total = sum(counts)
    warmup = max(1, int(total * settings["warmup_fraction"]))
    optimizer = torch.optim.AdamW(
        [
            {"params": net.joint.parameters(), "lr": settings["lr"]},
            {
                "params": [
                    p for k, p in net.named_parameters() if not k.startswith("joint.")
                ],
                "lr": settings["backbone_lr"],
            },
        ],
        weight_decay=settings["weight_decay"],
    )
    sched = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda i: schedule(i, total, warmup)
    )
    coverage = read(directory(c) / "coverage.json")["train"]
    write(
        root / "training.json",
        {
            "initialization": info,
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
            net.train()
            start = time.monotonic()
            stats = []
            seen = {}
            for step, (source, m, b) in enumerate(mix.batches(epoch, {}), 1):
                weight = (
                    1.0
                    if source == "r2r"
                    else settings["auxiliary"][source + "_weight"]
                )
                values = update(net, m, b, settings, optimizer, weight)
                sched.step()
                stats.append(values)
                item = seen.setdefault(source, {"routes": 0, "states": 0})
                item["routes"] += sum(r["t"] == 0 for _, r in b.records)
                item["states"] += len(b.records)
                if step == 1 or step % 200 == 0:
                    print(
                        "epoch",
                        epoch,
                        "batch",
                        step,
                        "/",
                        expected,
                        "stop move location traversal goal gradient",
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
                or len(stats) != expected
                or not values.isfinite().all()
                or values[:, -1].max() <= 0
            ):
                raise ValueError(
                    f"Unexpected epoch coverage or gradients: {seen} {target}"
                )
            loop = monitor.run(net, info["threshold"], epoch)
            rank = validation_rank(loop)
            checkpoint = bundle(
                net, c, epoch, {"threshold": info["threshold"]}, loop, maps=snapshot
            )
            checkpoint["format"] = FORMAT
            if best is None or rank > best:
                best = rank
                best_epoch = epoch
                save(root / "best_rollout.pt", checkpoint)
            save(root / "last.pt", checkpoint)
            row = {
                "epoch": epoch,
                "rollout": loop,
                "samples": seen,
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
    state = load(root / "best_rollout.pt")
    if (
        state["format"] != FORMAT
        or state["protocol"] != protocol(c)
        or state["config"]["training"] != c["training"]
        or not state["maps"]["frozen"]
    ):
        raise ValueError("Unexpected D1 checkpoint")
    net = core_policy(c)
    net.load_state_dict(state["policy"], strict=True)
    net.deployment_maps = DeploymentMaps(state["maps"]["scenes"])
    runner = ValidationRollout(c)
    result = runner.run(
        net.cuda(),
        state["config"]["policy"]["stop_threshold"],
        state["epoch"],
        out=root / "replay",
    )
    if validation_rank(result) != validation_rank(state["closed_loop"]):
        raise ValueError("Best checkpoint failed to reproduce the full rollout")
    print("replay", result["epoch"], validation_rank(result), flush=True)


def study_config(path, out, *, scratch=False):
    c = config(path)
    if Path(c["run"]).resolve() == out.resolve():
        raise ValueError("Use a separate experiment directory")
    c["name"], c["run"] = "map_point_policy_core_d1", str(out)
    # Keep the paired first-move and route objectives from the joint core.
    t = c["training"]
    keys = [
        "initialize",
        "alignment",
        "auxiliary",
        "precision",
        "segments_per_batch",
        "segment_steps",
        "freeze_map_backbone",
        "freeze_text_backbone",
        "clip_grad_norm",
        "warmup_fraction",
        "weight_decay",
        "repeat_stop_weight",
        "correction_weight",
        "correction_stop_weight",
        "route_prior_weight",
        "first_move_weight",
        "stop_loss_weight",
        "move_loss_weight",
        "waypoint_weight",
        "traversal_weight",
        "start_goal_weight",
    ]
    c["training"] = {k: t[k] for k in keys}
    c["training"]["move_smoothing"] = 0.0
    if scratch:
        # All policy layers start fresh, so none need a fine-tuning rate.
        c["name"] += "_scratch"
        c["training"].update(
            initialize=None,
            max_epochs=20,
            min_epochs=8,
            patience=5,
            lr=1e-4,
            backbone_lr=1e-4,
        )
    else:
        c["training"].update(
            max_epochs=6, min_epochs=6, patience=6, lr=3e-5, backbone_lr=3e-6
        )
    return c


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--scratch",
        action="store_true",
        help="Randomly initialize all D1 navigation parameters",
    )
    p.add_argument("--stage", required=True, choices=["control", "train", "replay"])
    args = p.parse_args()
    cfg = study_config(args.config, args.out, scratch=args.scratch)
    {"control": control, "train": train, "replay": replay}[args.stage](cfg)

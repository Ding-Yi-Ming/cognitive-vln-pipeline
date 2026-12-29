"""Matched full-data route and experience denoising, warm-started from a verified parent."""

import argparse
import copy
import hashlib
import os
import subprocess
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch
import train_joint_endpoints as j
import train_route_adaptation as t
from keypoint_layers import FlatGraph
from keypoint_world import AUX_WEIGHT, AlongRoute

RATES = {
    "policy": 2.0e-6,
    "language": 3.0e-7,
    "critic": 6.0e-6,
    "map": 2.0e-6,
    "refine": 1.0e-4,
}
MODES = ("A", "B")


def parent_policy(ctx, parent, extra):
    if any(t.read(parent / f"{name}.exit") for name in ("runner", "fit", "verify")):
        raise ValueError("Expected a completed full-network run")
    old = t.read(parent / "config.json")
    cfg = t.read(ctx.out / "config.json")
    same = (
        "source",
        "tag",
        "snapshot",
        "training",
        "scheduled",
        "action_targets",
        "batches",
        "seed",
        "matched_groups",
        "novel",
        "candidates",
        "grpo_interval",
    )
    if old["mode"] != "full" or any(old[k] != cfg[k] for k in same):
        raise ValueError("Data, schedule or parent changed")
    info = t.read(parent / "joint/summary.json")
    best = parent / "joint/best.pt"
    with best.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    state = torch.load(best, weights_only=True, mmap=True, map_location="cpu")
    if (
        state["tag"] != info["tag"]
        or info["tag"] != t.read(parent / "joint/selection.json")["best"]
    ):
        raise ValueError("Parent is not the selected checkpoint")
    # Use the historical feature extractor only to authenticate tokenization.
    # The bank stores integer IDs, never hidden states from the older checkpoint.
    net = j.JointPolicy(ctx.c).cuda()
    tok, net.lower, net.tail = t.split_encoder(Path(ctx.c["data"]["text_root"]))
    net.lower.requires_grad_(True)
    net.bank = t.InstructionBank()
    net.eval()
    checks = {
        name: net.bank.fill(ctx.out, rows, tok, net.lower, net.tail)
        for name, rows in t.raw_inputs(ctx.c, ctx.info, ctx.inputs, ctx.wording)
    }
    checks["endpoint"] = net.bank.fill(ctx.out, extra, tok, net.lower, net.tail)
    t.write(ctx.out / "text-checks.json", checks)
    net.lower.requires_grad_(False)
    net.map_encoder = FlatGraph(ctx.c).cuda()
    net.critic = j.ranking.EndpointCritic(ctx.c["model"], t.WIDTHS["endpoint"]).cuda()
    net.load_state_dict(state["weights"], strict=True)
    net.eval()
    if len(net.lower.transformer_encoder) != 26 or len(net.tail.blocks) != 2:
        raise ValueError("Unexpected language split")
    ctx.ref = info
    ctx.tag = info["tag"]
    ctx.full_reference = parent
    ctx.control = info["r2r"]["counts"]["success"]
    ctx.geometry = {}
    ctx.encoded = ctx.end_epoch = None
    ctx.ev.decision = ctx.seen.decision = (
        "rank_diffusion_routes_at_departure_then_follow_one_to_stop"
    )
    cfg["policy"]["neobert"] = (
        "fixed inherited embedding and blocks 1..26, train blocks 27..28 and final norm"
    )
    cfg.update(
        mode="route-experience-pair",
        frozen_map=0,
        rates=RATES,
        planned_epochs=None,
        patience=t.WINDOW,
        initialized_from=str(best),
        initialized_tag=info["tag"],
        parent_sha256=digest,
        original_tensors=len(state["weights"]),
        frozen_prefix=sum(p.numel() for p in net.lower.parameters()),
        frozen_reference=cfg.pop("frozen_reference_and_map"),
        updates="independent optimizers, all parameters outside the NeoBERT prefix",
        control=ctx.control,
    )
    t.write(ctx.out / "config.json", cfg)
    print(
        "Strict warm start",
        best,
        ctx.tag,
        digest,
        cfg["original_tensors"],
        "tensors",
        flush=True,
    )
    return net


def make_arm(shared, net, mode):
    ctx = copy.copy(shared)
    ctx.out = shared.out / mode
    ctx.out.mkdir()
    (ctx.out / "user-paused.json").symlink_to("../user-paused.json")
    (ctx.out / "baseline").symlink_to(ctx.full_reference / "joint/best-eval/r2r")
    t.k.seed_all(t.k.SEED)
    refine = net.navigation.refine = AlongRoute(ctx.c, mode).cuda()
    groups = {
        "language": list(net.tail.parameters()),
        "critic": list(net.critic.parameters()),
        "map": list(net.map_encoder.parameters()),
        "refine": list(refine.parameters()),
    }
    excluded = set(net.lower.parameters())
    other = excluded.union(*(set(v) for v in groups.values()))
    groups["policy"] = [p for p in net.parameters() if p not in other]
    params = [p for group in groups.values() for p in group]
    if (
        len(params) != len(set(params))
        or set(params) != {p for p in net.parameters() if p.requires_grad}
        or excluded != {p for p in net.parameters() if not p.requires_grad}
    ):
        raise RuntimeError("Missing, duplicated or frozen parameters")
    opt = torch.optim.AdamW(
        [{"params": v, "name": k, "lr": RATES[k]} for k, v in groups.items()],
        weight_decay=0.01,
        fused=True,
    )
    sizes = {k: sum(p.numel() for p in v) for k, v in groups.items()}
    t.write(ctx.out / "trainable.json", sizes)
    cfg = t.read(shared.out / "config.json")
    cfg.update(arm=mode, event_loss_weight=AUX_WEIGHT if mode == "B" else 0.0)
    t.write(ctx.out / "config.json", cfg)
    folder = ctx.out / "joint"
    folder.mkdir()
    print("Trainable", mode, sizes, "rates", RATES, flush=True)
    return ctx, SimpleNamespace(
        name=mode,
        module=net.eval(),
        opt=opt,
        parts=groups,
        folder=folder,
        rows=[],
        stop=False,
    )


def bind(ctx, arm):
    # A single worker owns the immutable scene tensors. Swap only at an optimizer
    # boundary, never within a gradient, checkpoint recomputation or validation.
    ctx.maps.model = arm.module.map_encoder


def audit(root, ctx, folder, dest, reference=None, split="r2r"):
    cmd = [
        str(root / ".sim/bin/python"),
        str(Path(__file__).with_name("keypoint_world_audit.py")),
        str(ctx.base / "data/config.json"),
        str(folder),
        str(reference or "-"),
        str(dest),
        split,
    ]
    subprocess.run(
        cmd,
        check=True,
        env=dict(os.environ, PYTHONPATH=os.getcwd(), CUDA_VISIBLE_DEVICES=""),
    )
    return t.read(dest)["counts"]["all"]


def start(ctx, parent, novel, root):
    first = parent_policy(ctx, parent, novel)
    second = copy.deepcopy(
        first, {id(first.bank): first.bank, id(first.lower): first.lower}
    )
    arms = [
        make_arm(ctx, net, mode)
        for net, mode in zip((first, second), MODES, strict=True)
    ]
    if any(
        a.data_ptr() == b.data_ptr()
        for a, b in zip(first.parameters(), second.parameters())
        if a.requires_grad
    ):
        raise RuntimeError("Trainable storage shared between arms")
    baseline = parent / "joint/best-eval"
    counts = audit(root, ctx, baseline, ctx.out / "control.json")
    if counts["success"] != ctx.control:
        raise ValueError("Unverified parent results")
    for current, arm in arms:
        bind(current, arm)
        t.exit_if_paused(current.out)
        with t.k.stage(current.out, "initial"):
            initial = current.ev.run(
                arm.module, current.maps, 0, current.out / "untrained"
            )
            if t.k.validation_rank(initial) != t.k.validation_rank(
                ctx.ref["r2r"]
            ) or t.plan_outcomes(baseline / "r2r") != t.plan_outcomes(
                current.out / "untrained"
            ):
                raise ValueError(f"{arm.name} did not start at the parent routes")
            t.write(current.out / "untrained.json", initial)
            print(
                "Verified zero-update replay", arm.name, initial["counts"], flush=True
            )
        t.check_frozen(current)
    return arms


def paired_epoch(arms, epoch):
    start_time = perf_counter()
    steps = [j.train_steps(ctx, arm, epoch) for ctx, arm in arms]
    results = {}
    for _ in range(len(arms[0][0].data) + 1):
        for (ctx, arm), iterator in zip(arms, steps, strict=True):
            bind(ctx, arm)
            result = next(iterator)
            if result is not None:
                results[arm.name] = result
    elapsed = perf_counter() - start_time
    if len(results) != len(arms):
        raise RuntimeError("Inconsistent paired epoch")
    for stats in results.values():
        stats["paired_wall_seconds"] = elapsed
        stats["seconds"] = sum(stats["times"].values())
    return results


def feedback(out, epoch):
    """Independent one-shot epoch receipt. The main hourly/terminal watch continues."""
    folder = out / f"round-{epoch:02}"
    folder.mkdir()
    (folder / "user-paused.json").symlink_to("../user-paused.json")
    t.write(folder / "analysis.exit", 0)
    cmd = [
        "tmux",
        "new-window",
        "-d",
        "-t",
        "navigation-research",
        "-n",
        f"world-{epoch}-check",
        "-c",
        str(folder),
        "bash",
        str(out / "code/train_route_world.sh"),
        "--feedback",
        str(folder),
    ]
    subprocess.run(cmd, check=True)


def validate_round(root, out, arms, results, epoch):
    summaries = {}
    for ctx, arm in arms:
        t.exit_if_paused(out)
        bind(ctx, arm)
        with t.k.stage(ctx.out, f"r2r-{epoch:02}"):
            stats = results[arm.name]
            stats["revision"] = (out / "revision.txt").read_text().strip()
            t.validate(t.evaluation_context(ctx, arm), arm, epoch, stats)
            row = arm.rows[-1]
            dest = arm.folder / row["tag"]
            report = audit(
                root, ctx, dest, dest / "analysis.json", out / "control.json"
            )
            if report.get("success", 0) != row["r2r"]["counts"]["success"] or any(
                report[k] != row["changes"][k] for k in ("won", "lost")
            ):
                raise ValueError("Inconsistent paired diagnostics")
            summaries[arm.name] = {
                "counts": report,
                "best": t.read(arm.folder / "selection.json"),
                "seconds": stats["seconds"],
                "eval_seconds": row["validation_seconds"],
            }
    if len(arms) == 2:
        left, right = [arm.folder / arm.rows[-1]["tag"] / "r2r" for _, arm in arms]
        summaries["B_vs_A"] = t.compare(left, right)
    t.write(out / f"analysis-{epoch:02}.json", summaries)
    print("Round analysis", epoch, summaries, flush=True)


def select(out, arms):
    scores = {}
    for ctx, arm in arms:
        best = t.read(arm.folder / "summary.json")
        scores[arm.name] = t.k.validation_rank(best["r2r"])
    winner = max(MODES, key=scores.get)
    weights = out / winner / "joint/best.pt"
    record = {
        "winner": winner,
        "checkpoint": str(weights),
        "rank": scores,
        "criterion": "R2R val_unseen success, SPL, nDTW",
        "beats_parent": scores[winner] > t.k.validation_rank(arms[0][0].ref["r2r"]),
    }
    t.write(out / "winner.json", record)
    print("Selected", record, flush=True)


def run(root, parent, out):
    cfg = t.read(parent / "config.json")
    base, snapshot = Path(cfg["source"]), Path(cfg["snapshot"])
    prepared = snapshot.parent / "preflight"
    with t.k.stage(out, "preflight"):
        common = t.setup(base, snapshot, prepared, out, "joint")
        extra = j.prepare(common, prepared)
    with t.k.stage(out, "features"):
        arms = start(common, parent, extra, root)
    with t.k.stage(out, "fit"):
        epoch = 0
        active = arms
        while active:
            t.exit_if_paused(out)
            epoch += 1
            with t.k.stage(out, f"training-{epoch:02}"):
                stats = paired_epoch(active, epoch)
            with t.k.stage(out, f"evaluation-{epoch:02}"):
                validate_round(root, out, active, stats, epoch)
            feedback(out, epoch)
            active = [(ctx, arm) for ctx, arm in active if not arm.stop]
    with t.k.stage(out, "verify"):
        for ctx, arm in arms:
            t.exit_if_paused(out)
            bind(ctx, arm)
            with t.k.stage(ctx.out, "verify"):
                t.finish(t.evaluation_context(ctx, arm), arm)
                dest = arm.folder / "best-eval"
                for split in ("rxr-en", "val_seen"):
                    ref = dest / f"parent-{split}.json"
                    audit(root, ctx, parent / "joint/best-eval", ref, split=split)
                    audit(root, ctx, dest, dest / f"analysis-{split}.json", ref, split)
    with t.k.stage(out, "select"):
        select(out, arms)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "parent", "out"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))

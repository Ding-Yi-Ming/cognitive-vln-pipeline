"""Continue the identical mixed training schedule at a validated epoch boundary."""

import json
import random

import torch

import train_k4 as k
from cognitive_vln.map_policy.config import read, write
from cognitive_vln.static_map.common import load
from keypoint_mixed_data import epoch_pools, make_plan
from keypoint_supervision import training_decisions
from keypoint_wait import exit_if_paused, wait


def check_inputs(source, out):
    """Only the output path and evaluation cadence may change."""
    def contract(root):
        config = read(root / "data/config.json")
        config.pop("run")
        config["training"].pop("evaluation", None)
        return config

    if contract(source) != contract(out):
        raise ValueError("Training configuration changed during continuation")
    for file in ("english.json", "paired/english.json", "initialization.json"):
        if read(source / file) != read(out / file):
            raise ValueError(f"Continuation data mismatch in {file}")


def recover_choices(source, history, core, variants, tasks):
    """Reproduce the tied segment choices for checkpoints saved without Python RNG.

    All other random scheduling uses local generators. Check the exact saved
    batch order and recorded labels before using the recovered generator state.
    """
    with (source / "audits.jsonl").open() as stream:
        samples = {(a["tag"], a["step"]): a for a in map(json.loads, stream)}
    random.seed(k.SEED)
    checked = 0
    for epoch, row in enumerate(history, 1):
        tag = row["tag"]
        pools = epoch_pools(core, variants, tasks, epoch)
        schedule = make_plan(pools, f"{k.SEED}/{tag}")
        if [[s, ids] for s, (ids, _) in schedule] != read(source / tag / "schedule.json"):
            raise ValueError("Continuation changed the order of training batches")
        observed = set()
        for step, (s, (ids, _)) in enumerate(schedule, 1):
            segments = [training_decisions(pools[s].demos[i]) for i in ids]
            audit = samples.get((tag, step))
            if audit:
                times = [[x["t"] for x in seg.samples] for seg in segments]
                if audit["source"] != s or audit["ids"] != ids or audit["sampled_steps"] != times:
                    raise ValueError(f"Segmentation replay mismatch at {tag}/{step}")
                observed.add(s)
                checked += 1
        if observed != pools.keys():
            raise ValueError(f"Missing training audits for {tag}")
    return checked


def restore_optimizer(opt, lr, checkpoint, expected):
    opt.load_state_dict(checkpoint["optimizer"])
    lr.load_state_dict(checkpoint["schedule"])
    if lr.last_epoch != expected or lr.get_last_lr() != [g["lr"] for g in opt.param_groups]:
        raise ValueError("Learning-rate schedule does not match completed updates")
    torch.set_rng_state(checkpoint["cpu_rng"])
    torch.cuda.set_rng_state(checkpoint["cuda_rng"])


def resume(out, previous, net, maps, core, variants, tasks, rates, max_epochs):
    source, tag = previous.parent, previous.name
    check_inputs(source, out)
    count = int(tag.removeprefix("joint-"))
    if not 1 <= count <= max_epochs or tag != f"joint-{count:02d}":
        raise ValueError("Invalid continuation epoch")
    # Data preflight can overlap a running epoch. Never read the rolling
    # optimizer until both its checkpoint and its full validation are committed.
    markers = [f"{part}-{tag}.exit" for part in ("fit", "r2r")]
    wait(source, markers, [int(read(source / "runner.pid"))] * len(markers))
    exit_if_paused(out)
    checkpoint = load(source / "optimizer.pt")
    if checkpoint["tag"] != tag:
        raise ValueError("Require the epoch matching the saved optimizer")
    history = []
    for i in range(1, count + 1):
        name = f"joint-{i:02d}"
        dest = source / name
        if (not (dest / "weights.pt").is_file()
                or any(read(source / f"{part}-{name}.exit") != 0 for part in ("fit", "r2r"))):
            raise ValueError(f"Missing completed training and validation for {name}")
        row = k.selection_row(dest, name, "joint", read(dest / "r2r/rollout.json"))
        if row["training"]["steps"] != read(dest / "exposure.json")["steps"]:
            raise ValueError("Inconsistent epoch step counts")
        history.append(row)
    k.restore(source, tag, net, maps)
    opt, lr = k.optimizer(net, maps, rates, history[0]["training"]["steps"] * max_epochs)
    nsteps = sum(row["training"]["steps"] for row in history)
    checked = 0
    if "python_rng" in checkpoint:
        random.setstate(checkpoint["python_rng"])
    else:
        checked = recover_choices(source, history, core, variants, tasks)
    restore_optimizer(opt, lr, checkpoint, nsteps)
    rows = []
    for row in history:
        name = row["tag"]
        (out / name).symlink_to(source / name, target_is_directory=True)
        for part in ("fit", "r2r"):
            marker = f"{part}-{name}.exit"
            (out / marker).symlink_to(source / marker)
        k.record_epoch(out, rows, row)
    receipt = dict(source=str(source), through=tag, steps=nsteps, lr=lr.get_last_lr(),
                   segmentation_audits=checked, prior_revision=(source / "revision.txt").read_text().strip())
    write(out / "continuation.json", receipt)
    print("Resumed full training state", receipt, flush=True)
    return rows, opt, lr

"""Fresh English RxR training followed by R2R, with two separate unseen evaluations."""

import argparse
import json
import math
import subprocess
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import rxr_fit_pool
import torch
from c8_generalization import stage
from c8_joint_rollout import Evaluation, navigate
from c8_route_supervision import ROUTE_WEIGHT
from c8_rxr_validation import validate
from rxr_fit_pool import (
    MIN_EPOCHS,
    PATIENCE,
    SEED,
    phase_rank,
    phase_status,
    read,
    select,
)
from rxr_scratch_batches import (
    BATCH,
    TEMPERATURE,
    TEXT_WEIGHT,
    load_training,
    schedule,
    update,
)
from rxr_scratch_model import FreshMaps, configure
from train_c8_joint import outcomes, record

from cognitive_vln.map_policy.config import write
from cognitive_vln.map_policy.geometry_graph import GeometryGraph
from cognitive_vln.map_policy.policy import Policy
from cognitive_vln.map_policy.series import validation_rank
from cognitive_vln.map_policy.train import seed_all
from cognitive_vln.static_map.common import load, save

# Reset Adam moments at the dataset switch, retain the same learned parameters.
PHASES = {
    "rxr": {"decay_epochs": 6, "policy_lr": 0.00015, "map_lr": 0.00006},
    "r2r": {"decay_epochs": 5, "policy_lr": 0.00005, "map_lr": 0.00002},
}
FOLDER = Path("runs/v3_research/rxr-scratch-checks/en")


def fresh(c, info):
    # Fail closed if a legacy reader ever requests pretrained navigation
    # weights, alignment or exported memory during construction.
    raw = Path(c["data"]["map_text"]).resolve()
    allowed = {raw / "text_index.pt", raw / "neobert.pt"}
    allowed.update(raw / "graphs" / f"{s}.pt" for s in info["train"] + info["unseen"])
    original = torch.load

    def guard(path, *args, **kwargs):
        if Path(path).resolve() not in allowed:
            raise ValueError(f"Unexpected initialization source {path}")
        return original(path, *args, **kwargs)

    with patch.object(torch, "load", guard):
        seed_all(SEED)
        net = Policy(c).cuda()
        maps = FreshMaps(c, info, "cuda")
    return net, maps


def optimizer(net, maps, hp, steps, completed=0):
    opt = torch.optim.AdamW(
        [
            {"params": net.parameters(), "lr": hp["policy_lr"]},
            {
                "params": [p for p in maps.parameters() if p.requires_grad],
                "lr": hp["map_lr"],
            },
        ],
        weight_decay=0.01,
        fused=True,
    )
    warmup = max(1, int(steps * 0.05))

    def factor(i):
        # The original cosine determines the decay window, never a stop or restart.
        i = min(steps, i + completed)
        if i < warmup:
            return (i + 1) / warmup
        return 0.55 + 0.45 * math.cos(math.pi * (i - warmup) / max(steps - warmup, 1))

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, factor)


def train(out, net, maps, pool, plan, opt, lr, tag):
    net.train()
    maps.train()
    tic = time.perf_counter()
    sums = Counter()
    seen = set()
    text = set()
    states = 0
    torch.cuda.reset_peak_memory_stats()
    for step, batch in enumerate(plan, 1):
        ids, groups = batch
        texts = [i for g in groups for i in g]
        if seen.intersection(ids) or text.intersection(texts):
            raise ValueError("Repeated training instruction")
        seen.update(ids)
        text.update(texts)
        states += sum(len(pool.demos[i].samples) for i in ids)
        check = step in (1, len(plan) // 2, len(plan))
        stats = update(net, maps, pool, batch, opt, check)
        record(
            out,
            "batches.jsonl",
            dict(tag=tag, step=step, lr=lr.get_last_lr(), states=states, **stats),
        )
        if check:
            record(
                out,
                "audits.jsonl",
                dict(tag=tag, step=step, paraphrases=groups, **stats),
            )
        lr.step()
        sums.update({k: v for k, v in stats.items() if isinstance(v, float)})
        if step % 50 == 0 or step in (1, 5, len(plan)):
            print(
                "fit",
                tag,
                step,
                "/",
                len(plan),
                "instructions",
                len(seen),
                "states",
                states,
                "action",
                round(sums["action"] / step, 4),
                "route",
                round(sums["route"] / step, 4),
                "seconds",
                round(time.perf_counter() - tic, 1),
                flush=True,
            )
    if seen != pool.demos.keys() or text != pool.texts.keys():
        raise ValueError("Incomplete epoch")
    return dict(
        steps=len(plan),
        demos=len(seen),
        instructions=len(text),
        states=states,
        seconds=time.perf_counter() - tic,
        peak_bytes=torch.cuda.max_memory_allocated(),
        **{k: v / len(plan) for k, v in sums.items()},
    )


@torch.inference_mode()
def probes(c, net, maps, pools, dest):
    """Training fit only. Use the same closed-loop action rule and Habitat scoring."""
    dest.mkdir()
    with (dest / "paths.jsonl").open("w") as f:
        for pool in pools:
            for scene, starts in pool.starts.items():
                graph = GeometryGraph.load(c, scene)
                memory = maps(maps.memories[scene])
                for offset in range(0, len(starts), 32):
                    part = starts[offset : offset + 32]
                    runs = navigate(net, memory, graph, part, 117)
                    for start, r in zip(part, runs, strict=True):
                        if (
                            start.eid != r["episode"]
                            or r["nodes"][0] != graph.ids[start.node]
                        ):
                            raise ValueError("Diagnostic episode mismatch")
                        row = {
                            k: r[k]
                            for k in ("episode", "nodes", "path", "status", "length_m")
                        }
                        print(
                            json.dumps(dict(scene=scene, **row), allow_nan=False),
                            file=f,
                        )
    subprocess.run(
        [
            c["data"]["simulator"],
            rxr_fit_pool.__file__,
            "measure",
            str(dest),
            str(FOLDER),
            str(Path(c["run"]) / "data/config.json"),
        ],
        check=True,
    )
    return read(dest / "result.json")


def restore(folder, tag, net, maps):
    state = load(folder / tag / "weights.pt")
    if state["tag"] != tag:
        raise ValueError("Wrong transfer checkpoint")
    net.load_state_dict(state["policy"], strict=True)
    maps.load_state_dict(state["map"], strict=True)
    net.eval()
    maps.eval()


def transfer_prefix(out, root, c, info):
    """Keep the validated history and the last fitted epoch of this scratch run."""
    origin = read(root / "data/config.json")
    initial = read(root / "initialization.json")
    if (
        origin["name"] != c["name"]
        or Path(origin["run"]).resolve() != root
        or any(origin[k] != c[k] for k in c if k not in {"training", "run"})
        or any(
            origin["training"][k] != c["training"][k]
            for k in (
                "seed",
                "batch",
                "route_weight",
                "contrastive_weight",
                "temperature",
                "freeze_text_backbone",
                "precision",
                "initialization",
            )
        )
        or initial["inherited_checkpoints"]
        or initial["neobert"] != read(FOLDER / "data/words/metadata.json")["weights"]
        or read(root / "english.json") != info
        or any(root.glob("r2r-[0-9]*"))
    ):
        raise ValueError(
            "Expected an uncontaminated prefix of this English scratch experiment"
        )
    rows = [
        json.loads(line) for line in (root / "epochs.jsonl").read_text().splitlines()
    ]
    if (
        not rows
        or any(r["phase"] != "rxr" for r in rows)
        or phase_status(rows, "rxr")["stop"]
    ):
        raise ValueError("Unexpected RxR prefix")
    for row in rows:
        tag = row["tag"]
        loc = root / tag
        if (
            any(
                read(root / f"{s}-{tag}.exit") != 0
                for s in ("fit", "rxr", "r2r", "probes")
            )
            or read(loc / "fit.json") != row["training"]
            or read(loc / "rxr/result.json")["all"] != row["rxr"]
            or read(loc / "r2r/rollout.json") != row["r2r"]
            or read(loc / "train/result.json") != row["train_probe"]
            or not (loc / "weights.pt").is_file()
        ):
            raise ValueError(f"Unverified prefix at {tag}")
        validation_rank(row["r2r"])
    tag = f"rxr-{len(rows) + 1:02d}"
    if read(root / f"fit-{tag}.exit") != 0 or not (root / tag / "weights.pt").is_file():
        raise ValueError("No complete training checkpoint for handoff")
    for row in rows:
        (out / row["tag"]).symlink_to(root / row["tag"])
        record(out, "epochs.jsonl", row)
    (out / tag).mkdir()
    for file in ("weights.pt", "fit.json"):
        (out / tag / file).symlink_to((root / tag / file).resolve(strict=True))
    write(out / ("fit-" + tag + ".exit"), 0)
    return rows, tag


def evaluate_epoch(out, c, net, maps, ev, pools, rows, src, tag):
    dest = out / tag
    net.eval()
    maps.eval()
    with stage(out, "r2r-" + tag):
        r2r = ev.run(net, maps, len(rows) + 1, dest / "r2r")
        print("R2R unseen", tag, validation_rank(r2r), flush=True)
    with stage(out, "rxr-" + tag):
        rxr = validate(c, net, maps, ev, len(rows) + 1, dest / "rxr")["all"]
        print("RxR unseen", tag, phase_rank({"rxr": rxr}, "rxr"), flush=True)
    with stage(out, "probes-" + tag):
        seen = [pools["rxr"]] if src == "rxr" else list(pools.values())
        diag = probes(c, net, maps, seen, dest / "train")
        if set(diag) != ({"rxr"} if src == "rxr" else set(pools)):
            raise ValueError("Incomplete training probes")
        row = {
            "tag": tag,
            "phase": src,
            "training": read(dest / "fit.json"),
            "train_probe": diag,
            "r2r": r2r,
            "rxr": rxr,
        }
        rows.append(row)
        state = phase_status(rows, src)
        record(out, "epochs.jsonl", row)
        write(out / "best.json", max(rows, key=lambda r: validation_rank(r["r2r"])))
        write(out / f"{src}-status.json", state)
        print(
            tag,
            "unseen R2R",
            r2r["success"],
            "RxR",
            rxr["sr"],
            "phase",
            state,
            flush=True,
        )


def fit_phase(out, c, net, maps, ev, pools, rows, src, pending):
    pool = pools[src]
    hp = PHASES[src]
    if pending is not None:
        if src != "rxr" or pending != f"rxr-{len(rows) + 1:02d}":
            raise ValueError("RxR continuation out of order")
        evaluate_epoch(out, c, net, maps, ev, pools, rows, src, pending)
    opt = None
    while True:
        state = phase_status(rows, src)
        if state["stop"]:
            print("Plateau", src, state, flush=True)
            return state["best"]
        epoch = state["epochs"] + 1
        tag = f"{src}-{epoch:02d}"
        dest = out / tag
        with stage(out, "fit-" + tag):
            dest.mkdir()
            plan = schedule(pool, f"{SEED}/{tag}")
            if opt is None:
                opt, lr = optimizer(
                    net,
                    maps,
                    hp,
                    len(plan) * hp["decay_epochs"],
                    completed=(epoch - 1) * len(plan),
                )
            stats = train(out, net, maps, pool, plan, opt, lr, tag)
            opt.zero_grad(set_to_none=True)
            save(
                dest / "weights.pt",
                {"tag": tag, "policy": net.state_dict(), "map": maps.state_dict()},
            )
            save(
                out / "optimizer.pt",
                {
                    "tag": tag,
                    "optimizer": opt.state_dict(),
                    "schedule": lr.state_dict(),
                    "cpu_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(),
                },
            )
            write(dest / "fit.json", stats)
        evaluate_epoch(out, c, net, maps, ev, pools, rows, src, tag)


def run(out, prefix=None):
    with stage(out, "preflight"):
        info = read(FOLDER / "english.json")
        c = configure(
            out,
            {
                "seed": SEED,
                "phases": PHASES,
                "min_epochs": MIN_EPOCHS,
                "patience": PATIENCE,
                "selection": "phase validation SR, SPL, nDTW",
                "batch": BATCH,
                "route_weight": ROUTE_WEIGHT,
                "contrastive_weight": TEXT_WEIGHT,
                "temperature": TEMPERATURE,
                "freeze_text_backbone": True,
                "initialization": "fresh policy and map encoder",
                "precision": "bf16",
            },
        )
        write(out / "english.json", info)
        rows, pending = transfer_prefix(out, prefix, c, info) if prefix else ([], None)
        net, maps = fresh(c, info)
        if pending:
            restore(out, pending, net, maps)
            seed_all(SEED + len(rows) + 1)
        pools = load_training(FOLDER, info)
        ev = Evaluation(c, "cuda", memories=maps.memories)
        init = {
            "policy": net.parameter_counts(),
            "trainable_map": sum(
                p.numel() for p in maps.parameters() if p.requires_grad
            ),
            "inherited_checkpoints": []
            if not pending
            else [str((prefix / pending / "weights.pt").resolve())],
            "optimizer_reset_at_handoff": bool(pending),
            "neobert": read(FOLDER / "data/words/metadata.json")["weights"],
        }
        write(out / "initialization.json", init)
        print("initialization", init, flush=True)
    with stage(out, "rxr"):
        tag = fit_phase(out, c, net, maps, ev, pools, rows, "rxr", pending)
        restore(out, tag, net, maps)
        (out / "rxr_boundary.pt").symlink_to(Path(tag) / "weights.pt")
        write(
            out / "transfer.json",
            {"rxr": tag, "loaded_before": "r2r-01", "new_optimizer": True},
        )
        print("Starting R2R from best RxR", tag, flush=True)
    with stage(out, "r2r"):
        fit_phase(out, c, net, maps, ev, pools, rows, "r2r", None)
    with stage(out, "verify"):
        result = select(rows)
        if result["rxr_boundary"]["tag"] != tag:
            raise ValueError("Incorrect phase transfer")
        for key in ("rxr_last", "final", "best_r2r", "r2r_peak"):
            (out / (key + ".pt")).symlink_to(Path(result[key]["tag"]) / "weights.pt")
        winner = result["best_r2r"]["tag"]
        restore(out, winner, net, maps)
        ev.run(net, maps, len(rows) + 1, out / "replay")
        if outcomes(out / "replay") != outcomes(out / winner / "r2r"):
            raise ValueError("Best R2R replay differs")
        restore(out, tag, net, maps)
        validate(c, net, maps, ev, len(rows) + 2, out / "rxr-replay")
        if read(out / "rxr-replay/metrics.json") != read(
            out / tag / "rxr/metrics.json"
        ):
            raise ValueError("Best RxR replay differs")
        write(out / "summary.json", result)
        print(
            "Verified",
            tag,
            winner,
            "RxR delta at R2R peak",
            result["rxr_change_at_r2r_peak"],
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--rxr-prefix", type=Path)
    args = parser.parse_args()
    run(args.out.resolve(), args.rxr_prefix.resolve() if args.rxr_prefix else None)

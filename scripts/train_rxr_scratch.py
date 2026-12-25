"""Fresh English RxR training followed by R2R, with two separate unseen evaluations."""

import json
import math
import subprocess
import sys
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
from rxr_fit_pool import SEED, read, select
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
    "rxr": {"epochs": 6, "policy_lr": 0.00015, "map_lr": 0.00006},
    "r2r": {"epochs": 5, "policy_lr": 0.00005, "map_lr": 0.00002},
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


def optimizer(net, maps, hp, steps):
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


def run(out):
    with stage(out, "preflight"):
        info = read(FOLDER / "english.json")
        c = configure(
            out,
            {
                "seed": SEED,
                "phases": PHASES,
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
        net, maps = fresh(c, info)
        pools = load_training(FOLDER, info)
        ev = Evaluation(c, "cuda", memories=maps.memories)
        init = {
            "policy": net.parameter_counts(),
            "trainable_map": sum(
                p.numel() for p in maps.parameters() if p.requires_grad
            ),
            "inherited_checkpoints": [],
            "neobert": read(FOLDER / "data/words/metadata.json")["weights"],
        }
        write(out / "initialization.json", init)
        print("random initialization", init, flush=True)
    rows = []
    for src, hp in PHASES.items():
        pool = pools[src]
        print("phase", src, hp, flush=True)
        for epoch in range(1, hp["epochs"] + 1):
            tag = f"{src}-{epoch:02d}"
            dest = out / tag
            with stage(out, "fit-" + tag):
                dest.mkdir()
                plan = schedule(pool, f"{SEED}/{tag}")
                if epoch == 1:
                    opt, lr = optimizer(net, maps, hp, len(plan) * hp["epochs"])
                stats = train(out, net, maps, pool, plan, opt, lr, tag)
                opt.zero_grad(set_to_none=True)
                net.eval()
                maps.eval()
                save(
                    dest / "weights.pt",
                    {"tag": tag, "policy": net.state_dict(), "map": maps.state_dict()},
                )
                write(dest / "fit.json", stats)
            with stage(out, "r2r-" + tag):
                r2r = ev.run(net, maps, len(rows) + 1, dest / "r2r")
                print("R2R unseen", tag, validation_rank(r2r), flush=True)
            with stage(out, "rxr-" + tag):
                rxr = validate(c, net, maps, ev, len(rows) + 1, dest / "rxr")["all"]
                if rxr["n"] != 3669 or rxr["sr"] != rxr["counts"]["success"] / 3669:
                    raise ValueError("Incomplete RxR score")
            with stage(out, "probes-" + tag):
                seen = [pools["rxr"]] if src == "rxr" else list(pools.values())
                diag = probes(c, net, maps, seen, dest / "train")
                if set(diag) != ({"rxr"} if src == "rxr" else set(pools)):
                    raise ValueError("Incomplete training probes")
                row = {
                    "tag": tag,
                    "phase": src,
                    "training": stats,
                    "train_probe": diag,
                    "r2r": r2r,
                    "rxr": rxr,
                }
                rows.append(row)
                record(out, "epochs.jsonl", row)
                best = max(rows, key=lambda r: validation_rank(r["r2r"]))
                write(out / "best.json", best)
                print(
                    tag,
                    "unseen R2R",
                    r2r["success"],
                    "RxR",
                    rxr["sr"],
                    "best",
                    best["tag"],
                    flush=True,
                )
    with stage(out, "verify"):
        result = select(rows)
        for key in ("rxr_boundary", "final", "best_r2r"):
            tag = result[key]["tag"]
            (out / (key + ".pt")).symlink_to(Path(tag) / "weights.pt")
        # Only our own newly trained checkpoint is loaded for this replay.
        winner = load(out / "best_r2r.pt")
        if winner["tag"] != result["best_r2r"]["tag"]:
            raise ValueError("Wrong checkpoint")
        net.load_state_dict(winner["policy"], strict=True)
        maps.load_state_dict(winner["map"], strict=True)
        ev.run(net, maps, len(rows) + 1, out / "replay")
        if outcomes(out / "replay") != outcomes(out / winner["tag"] / "r2r"):
            raise ValueError("Best R2R replay differs")
        write(out / "summary.json", result)
        print(
            "Verified",
            winner["tag"],
            "RxR delta",
            result["rxr_change_during_r2r"],
            flush=True,
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())

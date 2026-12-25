"""Fresh English RxR training followed by R2R, with two separate unseen evaluations."""

import argparse
import json
import math
import random
import subprocess
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import rxr_fit_pool
import torch
from c8_generalization import stage
from c8_rxr_validation import POOL as RXR_VALIDATION
from c8_rxr_validation import validate
from keypoint_policy import KeypointPolicy
from keypoint_rollout import Evaluation, navigate, plan_statistics
from keypoint_supervision import COUNT_WEIGHT, FUTURE_WEIGHT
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
    GOAL_WEIGHT,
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
        net = KeypointPolicy(c).cuda()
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
    spot = random.Random(f"{SEED}/{tag}/audit").randint(1, len(plan))
    for step, batch in enumerate(plan, 1):
        ids, groups = batch
        texts = [i for g in groups for i in g]
        if seen.intersection(ids) or text.intersection(texts):
            raise ValueError("Repeated training instruction")
        seen.update(ids)
        text.update(texts)
        states += sum(1 + pool.demos[i].cost[0] for i in ids)
        check = step in (1, spot, len(plan) // 2, len(plan))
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
                "region top1",
                round(sums["region_hits"] / max(1, sums["go_labels"]), 4),
                "seconds",
                round(time.perf_counter() - tic, 1),
                flush=True,
            )
    if seen != pool.demos.keys() or text != pool.texts.keys():
        raise ValueError("Incomplete epoch")
    if sums["decisions"] != states or sums["go_labels"] != states - len(seen):
        raise ValueError("Expected one STOP per demonstration")
    return dict(
        steps=len(plan),
        region_top1_coverage=sums["region_hits"] / sums["go_labels"],
        length_accuracy=sums["length_hits"] / sums["go_labels"],
        forecast_labels=int(sums.pop("forecast_labels")),
        length_hits=int(sums.pop("length_hits")),
        go_labels=int(sums.pop("go_labels")),
        region_hits=int(sums.pop("region_hits")),
        decisions=int(sums.pop("decisions")),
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
                memory = net.encode(maps(maps.memories[scene]))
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


def distances(metrics, entries):
    """Offline reporting only. Do not tune the policy or early stopping by distance."""
    if metrics.keys() != entries.keys():
        raise ValueError("RxR diagnostic and scored episodes differ")
    result = {}
    for name, lo, hi in (("short", 0, 8), ("medium", 8, 16), ("long", 16, math.inf)):
        rows = [v for i, v in metrics.items() if lo <= entries[i]["length"] < hi]
        n = len(rows)
        counts = {
            k: sum(int(r[k]) for r in rows)
            for k in ("success", "entered", "missed", "unattached")
        }
        result[name] = {
            "n": n,
            "counts": counts,
            "sr": counts["success"] / n,
            **{k: sum(r[k] for r in rows) / n for k in ("spl", "ndtw")},
        }
    return result


def evaluate_epoch(out, c, net, maps, ev, pools, rows, src, tag):
    dest = out / tag
    net.eval()
    maps.eval()
    with stage(out, "r2r-" + tag):
        r2r = ev.run(net, maps, len(rows) + 1, dest / "r2r")
        r2r_plan = plan_statistics([dest / "r2r/trajectories.jsonl.gz"])
        print("R2R unseen", tag, validation_rank(r2r), r2r_plan, flush=True)
    with stage(out, "rxr-" + tag):
        rxr = validate(c, net, maps, ev, len(rows) + 1, dest / "rxr")["all"]
        rxr_plan = plan_statistics(sorted((dest / "rxr").glob("*.jsonl.gz")))
        if rxr_plan["episodes"] != rxr["n"] or r2r_plan["episodes"] != r2r["episodes"]:
            raise ValueError("Incomplete plan audit")
        by_length = distances(
            read(dest / "rxr/metrics.json"),
            read(RXR_VALIDATION / "audit.json")["entries"],
        )
        print(
            "RxR unseen",
            tag,
            phase_rank({"rxr": rxr}, "rxr"),
            "long",
            by_length["long"],
            flush=True,
        )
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
            "rxr_by_length": by_length,
            "plan": {"rxr": rxr_plan, "r2r": r2r_plan},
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


def fit_phase(out, c, net, maps, ev, pools, rows, src):
    pool = pools[src]
    hp = PHASES[src]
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


def run(out):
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
                "goal_weight": GOAL_WEIGHT,
                "future_weight": FUTURE_WEIGHT,
                "count_weight": COUNT_WEIGHT,
                "contrastive_weight": TEXT_WEIGHT,
                "temperature": TEMPERATURE,
                "freeze_text_backbone": True,
                "initialization": "fresh policy and map encoder",
                "precision": "bf16",
            },
        )
        write(out / "english.json", info)
        rows = []
        net, maps = fresh(c, info)
        pools = load_training(FOLDER, info, c)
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
        print("initialization", init, flush=True)
    with stage(out, "rxr"):
        tag = fit_phase(out, c, net, maps, ev, pools, rows, "rxr")
        restore(out, tag, net, maps)
        (out / "rxr_boundary.pt").symlink_to(Path(tag) / "weights.pt")
        write(
            out / "transfer.json",
            {"rxr": tag, "loaded_before": "r2r-01", "new_optimizer": True},
        )
        print("Starting R2R from best RxR", tag, flush=True)
    with stage(out, "r2r"):
        fit_phase(out, c, net, maps, ev, pools, rows, "r2r")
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
    args = parser.parse_args()
    run(args.out.resolve())

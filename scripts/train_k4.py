"""Train global keypoints on full R2R demonstrations and test transfer to RxR EN."""

import argparse
import gzip
import json
import math
import random
import subprocess
import time
from collections import Counter
from pathlib import Path

import c8_rxr_validation
import rxr_fit_pool
import torch
from c8_generalization import stage
from keypoint_model import configure, initialize
from keypoint_policy import PATH_FEATURES, POINT_FEATURES
from keypoint_rollout import Evaluation, navigate, plan_statistics
from keypoint_supervision import BRANCH_WEIGHT, COUNT_WEIGHT, FUTURE_WEIGHT
from rxr_fit_pool import (
    MIN_EPOCHS,
    PATIENCE,
    SEED,
    phase_status,
    read,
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
from train_c8_joint import outcomes, record

from cognitive_vln.map_policy.config import write
from cognitive_vln.map_policy.geometry_graph import GeometryGraph
from cognitive_vln.map_policy.series import validation_rank
from cognitive_vln.map_policy.train import seed_all
from cognitive_vln.static_map.common import file_info, load, save

EXPERIMENT = "r2r_executable_branches_iteration_08"
R2R_TARGET = math.ceil(0.90 * 1839)
RXR_TARGET = math.ceil(0.90 * c8_rxr_validation.SIZE)
PHASES = {
    "r2r": {"decay_epochs": 8, "navigation_lr": 3e-5, "front_lr": 3e-5, "map_lr": 1e-6},
}
FOLDER = Path("runs/v3_research/rxr-scratch-checks/en")


def optimizer(net, maps, hp, steps):
    groups = {
        "navigation": list(net.navigation.parameters()),
        "front": [
            p for k, p in net.named_parameters() if not k.startswith("navigation.")
        ],
        "map": [p for p in maps.parameters() if p.requires_grad],
    }
    opt = torch.optim.AdamW(
        [
            {"name": name, "params": ps, "lr": hp[name + "_lr"]}
            for name, ps in groups.items()
        ],
        weight_decay=0.01,
        fused=True,
    )
    warmup = max(1, int(steps * 0.05))

    def factor(i):
        # The original cosine determines the decay window, never a stop or restart.
        i = min(steps, i)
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
                "point top1",
                round(sums["point_hits"] / max(1, sums["go_labels"]), 4),
                "seconds",
                round(time.perf_counter() - tic, 1),
                flush=True,
            )
    if seen != pool.demos.keys() or text != pool.texts.keys():
        raise ValueError("Incomplete epoch")
    if sums["decisions"] != states or sums["go_labels"] != states - len(seen):
        raise ValueError("Expected one STOP per demonstration")
    return dict(
        ignored_early_stops=int(sums.pop("ignored_early_stops")),
        steps=len(plan),
        point_top1_coverage=sums["point_hits"] / sums["go_labels"],
        branch_top1=sums["branch_hits"] / sums["go_labels"],
        branch_hits=int(sums.pop("branch_hits")),
        length_accuracy=sums["length_hits"] / sums["go_labels"],
        forecast_labels=int(sums.pop("forecast_labels")),
        length_hits=int(sums.pop("length_hits")),
        go_labels=int(sums.pop("go_labels")),
        point_hits=int(sums.pop("point_hits")),
        decisions=int(sums.pop("decisions")),
        demos=len(seen),
        instructions=len(text),
        states=states,
        seconds=time.perf_counter() - tic,
        peak_bytes=torch.cuda.max_memory_allocated(),
        **{k: v / len(plan) for k, v in sums.items()},
    )


@torch.inference_mode()
def probes(c, net, maps, pools, dest, reuse_paths=(), wait=None):
    """Training fit only. Use the same closed-loop action rule and Habitat scoring."""
    pools = list(pools)
    expected = {
        (scene, start.eid): start
        for pool in pools
        for scene, starts in pool.starts.items()
        for start in starts
    }
    if len(expected) != sum(len(s) for p in pools for s in p.starts.values()):
        raise ValueError("Repeated diagnostic sample")
    reused = {}
    for path in reuse_paths:
        seen = set()
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                key = row["scene"], row["episode"]
                if key not in expected or key in seen:
                    raise ValueError("Unexpected or duplicate reused episode")
                seen.add(key)
                start = expected[key]
                if not row["nodes"] or row["nodes"][0] != maps.memories[key[0]].ids[start.node]:
                    raise ValueError("Reused diagnostic start mismatch")
                reused.setdefault(key, row)
    counts = {
        src: {"reused": 0, "inferred": 0}
        for src in {"rxr" if eid.startswith("rxr/") else "r2r" for _, eid in expected}
    }
    for _, eid in reused:
        counts["rxr" if eid.startswith("rxr/") else "r2r"]["reused"] += 1
    dest.mkdir()
    with (dest / "paths.jsonl").open("w") as f, gzip.open(dest / "trajectories.jsonl.gz", "wt") as traces:
        for row in reused.values():
            print(json.dumps(row, allow_nan=False), file=f)
        f.flush()
        for pool in pools:
            for scene, starts in pool.starts.items():
                starts = [start for start in starts if (scene, start.eid) not in reused]
                if not starts:
                    continue
                graph = GeometryGraph.load(c, scene)
                if wait is not None:
                    wait()
                memory = net.encode(maps(maps.memories[scene]))
                for offset in range(0, len(starts), 32):
                    part = starts[offset : offset + 32]
                    runs = navigate(net, memory, graph, part, 117, wait=wait)
                    for start, r in zip(part, runs, strict=True):
                        if (
                            start.eid != r["episode"]
                            or r["nodes"][0] != graph.ids[start.node]
                        ):
                            raise ValueError("Diagnostic episode mismatch")
                        print(json.dumps({**r, "scene": scene}, allow_nan=False), file=traces)
                        row = {
                            k: r[k]
                            for k in ("episode", "nodes", "path", "status", "length_m")
                        }
                        print(
                            json.dumps(dict(scene=scene, **row), allow_nan=False),
                            file=f,
                        )
                        counts["rxr" if start.eid.startswith("rxr/") else "r2r"]["inferred"] += 1
                    f.flush()
    if sum(sum(v.values()) for v in counts.values()) != len(expected):
        raise ValueError("Incomplete diagnostic trajectories")
    write(dest / "evaluation-counts.json", counts)
    subprocess.run(
        [
            c["data"]["simulator"],
            rxr_fit_pool.__file__,
            "measure",
            str(dest),
            str(Path(c["run"])),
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


def select_r2r(rows):
    if not rows or any(row["phase"] != "r2r" for row in rows):
        raise ValueError("Expected R2R-only training history")
    if any(row["r2r"]["episodes"] != 1839 or row["val_seen"]["episodes"] != 778 for row in rows):
        raise ValueError("Expected complete R2R seen and unseen validation")
    phase_status(rows, "r2r")
    return {
        "best_r2r": max(rows, key=lambda row: validation_rank(row["r2r"])),
        "final": rows[-1],
    }


def evaluate_epoch(out, c, net, maps, ev, seen_ev, pools, rows, tag):
    dest = out / tag
    net.eval()
    maps.eval()
    with stage(out, "r2r-" + tag):
        r2r = ev.run(net, maps, len(rows) + 1, dest / "r2r")
        r2r_plan = plan_statistics([dest / "r2r/trajectories.jsonl.gz"])
        if r2r["episodes"] != 1839 or r2r_plan["episodes"] != 1839:
            raise ValueError("Incomplete R2R validation or plan audit")
        print("R2R unseen", tag, validation_rank(r2r), r2r_plan, flush=True)
    with stage(out, "seen-" + tag):
        seen = seen_ev.run(net, maps, len(rows) + 1, dest / "val_seen")
        if seen["episodes"] != 778 or seen["split"] != "val_seen":
            raise ValueError("Incomplete held-out routes in training buildings")
        print("R2R seen", tag, seen["counts"], flush=True)
    with stage(out, "probes-" + tag):
        diag = probes(c, net, maps, pools.values(), dest / "train")
        if set(diag) != {"r2r"} or diag["r2r"]["n"] != 1024:
            raise ValueError("Incomplete R2R training probes")
        metrics = read(dest / "train/metrics.json")
        if set(metrics) != {"r2r"} or len(metrics["r2r"]) != 1024:
            raise ValueError("Incomplete per-episode training scores")
        diag["r2r"]["success_count"] = sum(r["success"] for r in metrics["r2r"].values())
        if not math.isclose(diag["r2r"]["success"], diag["r2r"]["success_count"] / 1024):
            raise ValueError("Training success count mismatch")
        write(dest / "train/result.json", diag)
        row = {
            "tag": tag,
            "phase": "r2r",
            "training": read(dest / "fit.json"),
            "train_probe": diag,
            "r2r": r2r,
            "val_seen": seen,
            "plan": {"r2r": r2r_plan},
        }
        rows.append(row)
        state = phase_status(rows, "r2r")
        record(out, "epochs.jsonl", row)
        write(out / "best.json", select_r2r(rows)["best_r2r"])
        write(out / "r2r-status.json", state)
        print(tag, "unseen R2R", r2r["success"], "phase", state, flush=True)


def fit_phase(out, c, net, maps, ev, seen_ev, pools, rows, max_epochs):
    pool = pools["r2r"]
    hp = PHASES["r2r"]
    opt = None
    while True:
        state = phase_status(rows, "r2r")
        if state["stop"] or state["epochs"] >= max_epochs or any(row["r2r"]["counts"]["success"] >= R2R_TARGET for row in rows):
            print("Finished R2R", state, "budget", max_epochs, flush=True)
            return state["best"]
        epoch = state["epochs"] + 1
        tag = f"r2r-{epoch:02d}"
        dest = out / tag
        with stage(out, "fit-" + tag):
            dest.mkdir()
            plan = schedule(pool, f"{SEED}/{tag}")
            if opt is None:
                opt, lr = optimizer(net, maps, hp, len(plan) * hp["decay_epochs"])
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
        evaluate_epoch(out, c, net, maps, ev, seen_ev, pools, rows, tag)


def warm_start(checkpoint, c, info, net, maps):
    checkpoint = checkpoint.resolve(strict=True)
    source = checkpoint.parent.parent
    original = read(source / "data/config.json")
    manifest = read(source / "english.json")
    for key in ("model", "history", "candidates", "policy", "map_architecture"):
        if original[key] != c[key]:
            raise ValueError("Warm-start architecture mismatch: " + key)
    if original["training"]["sources"] != ["r2r"] or any(
        manifest[key] != json.loads(json.dumps(info[key])) for key in ("train", "unseen", "diagnostic")
    ):
        raise ValueError("Warm-start training or probe split mismatch")
    state = load(checkpoint)
    if state["tag"] != checkpoint.parent.name or not state["tag"].startswith("r2r-"):
        raise ValueError("Expected own R2R checkpoint")
    policy = dict(state["policy"])
    # Only the training initializer expands the input layer. Inference always
    # loads a complete checkpoint with the full geometry input.
    extra = 0
    if original["training"].get("experiment") == "r2r_full_reference_iteration_07":
        key = "navigation.geometry.0.weight"
        weight = policy.get(key)
        if weight is None or weight.ndim != 2 or weight.size(1) != POINT_FEATURES:
            raise ValueError("Expected the trained point geometry projection")
        extra = PATH_FEATURES
        policy[key] = torch.nn.functional.pad(weight, (0, extra))
    net.load_state_dict(policy, strict=True)
    maps.load_state_dict(state["map"], strict=True)
    return {"checkpoint": file_info(checkpoint), "tag": state["tag"], "strict": True,
            "optimizer_restored": False, "all_policy_and_map_weights_restored": True,
            "zero_initialized_path_columns": extra}


def run(out, max_epochs, initialize_from):
    if max_epochs < 1:
        raise ValueError("Epoch budget must be positive")
    with stage(out, "preflight"):
        from keypoint_train_probes import expanded_manifest

        info = read(out / "english-pool/english.json")
        if info != read(FOLDER / "english.json"):
            raise ValueError("English split or fixed probe IDs changed")
        info["diagnostic"] = {"r2r": info["diagnostic"]["r2r"]}
        write(out / "english-original.json", info)
        info = expanded_manifest(info, read(rxr_fit_pool.POOL / "roster.json"), 1024)
        c = configure(
            out,
            {
                "seed": SEED,
                "sources": ["r2r"],
                "phases": PHASES,
                "max_epochs": max_epochs,
                "min_epochs": MIN_EPOCHS,
                "patience": PATIENCE,
                "selection": "complete R2R validation SR, SPL, nDTW",
                "experiment": EXPERIMENT,
                "batch": BATCH,
                "goal_weight": GOAL_WEIGHT,
                "future_weight": FUTURE_WEIGHT,
                "count_weight": COUNT_WEIGHT,
                "contrastive_weight": TEXT_WEIGHT,
                "temperature": TEMPERATURE,
                "freeze_text_backbone": True,
                "point_grounding": {"scope": "all physical points", "attention": "point-to-instruction tokens", "uses_goals_or_future_for_inputs": False},
                "path_features": ["egocentric_departure_xyz", "egocentric_arrival_xyz",
                                  "log1p_distance", "log1p_detour"],
                "branch_weight_within_movement": BRANCH_WEIGHT,
                "initialization": str(initialize_from.resolve(strict=True)),
                "budget": "R2R full passes with a fresh AdamW schedule",
                "validation": {"train_probe": 1024, "val_seen": 778, "val_unseen": 1839,
                               "best_checkpoint_rxr_en": c8_rxr_validation.SIZE},
                "train_probe_samples": 1024,
                "target_success_count": R2R_TARGET,
                "rxr_target_success_count": RXR_TARGET,
                "precision": "bf16",
            },
        )
        write(out / "english.json", info)
        rows = []
        seed_all(SEED)
        net, maps, provenance = initialize(c, info, "cuda")
        transferred = warm_start(initialize_from, c, info, net, maps)
        provenance.pop("random_policy")
        provenance.update(
            navigation_initialization="R2R weights with strict transfer of learned parameters",
            warm_start=transferred,
        )
        pools = load_training(FOLDER, info, c)
        if set(pools) != {"r2r"}:
            raise ValueError("Expected R2R-only training pool")
        ev = Evaluation(c, "cuda", memories=maps.memories)
        seen_ev = Evaluation(c, "cuda", split="val_seen", memories=maps.memories)
        if (not set(seen_ev.roster.scenes) <= set(info["train"])
                or set(ev.roster.scenes) != set(info["unseen"])
                or set(info["train"]) & set(info["unseen"])):
            raise ValueError("Validation buildings inconsistent with training split")
        pool = pools["r2r"]
        if (len(pool.demos), len(pool.texts)) != (10176, 10819):
            raise ValueError("Unexpected R2R coverage")
        init = {
            "policy": net.parameter_counts(),
            "full_reference": {
                "instructions": len(pool.texts),
                "demos": len(pool.demos),
                "restored_tails": sum(t.terminal_start < len(t.route)-1 for t in pool.demos.values()),
                "decisions": sum(t.cost[0]+1 for t in pool.demos.values()),
            },
            "trainable_map": sum(p.numel() for p in maps.parameters() if p.requires_grad),
            **provenance,
            "neobert": read(FOLDER / "data/words/metadata.json")["weights"],
        }
        write(out / "initialization.json", init)
        print("initialization", init, flush=True)
    with stage(out, "r2r"):
        fit_phase(out, c, net, maps, ev, seen_ev, pools, rows, max_epochs)
    with stage(out, "verify"):
        result = select_r2r(rows)
        result["experiment"] = EXPERIMENT
        result["stop_reason"] = (
            "target_candidate" if result["best_r2r"]["r2r"]["counts"]["success"] >= R2R_TARGET
            else "plateau" if phase_status(rows, "r2r")["stop"] else "epoch_budget"
        )
        result["initialization"] = read(out / "initialization.json")
        for key in ("final", "best_r2r"):
            (out / (key + ".pt")).symlink_to(Path(result[key]["tag"]) / "weights.pt")
        winner = result["best_r2r"]["tag"]
        restore(out, winner, net, maps)
        ev.run(net, maps, len(rows) + 1, out / "replay")
        if outcomes(out / "replay") != outcomes(out / winner / "r2r"):
            raise ValueError("Best R2R replay differs")
        result["best_replay_verified"] = True
        result["r2r_target_met"] = result["best_r2r"]["r2r"]["counts"]["success"] >= R2R_TARGET
        write(out / "r2r-verified.json", result)
        print("Verified R2R", winner, flush=True)
    with stage(out, "rxr-transfer"):
        transfer = c8_rxr_validation.validate(
            c, net, maps, ev, int(winner.split("-")[-1]), out / "rxr-en"
        )
        if transfer["all"]["n"] != c8_rxr_validation.SIZE:
            raise ValueError("Incomplete English RxR unseen transfer")
        result["rxr_english"] = transfer["all"]
        result["rxr_target_met"] = transfer["all"]["counts"]["success"] >= RXR_TARGET
        result["target_met"] = result["r2r_target_met"] and result["rxr_target_met"]
        write(out / "summary.json", result)
        print("English RxR transfer", winner, transfer["all"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--max-epochs", type=int, default=4)
    parser.add_argument("--initialize-from", type=Path, required=True)
    args = parser.parse_args()
    run(args.out.resolve(), args.max_epochs, args.initialize_from)

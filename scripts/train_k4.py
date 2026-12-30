"""Train the global keypoint policy and validate each epoch on unseen R2R."""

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
from keypoint_alignment import ALIGN_WEIGHT, FORK_WEIGHT, match_batches, shared_forks
from keypoint_feedback import OUTCOME_WEIGHT, RECOVERY_WEIGHT, distance_trials, success_sets
from keypoint_model import configure, initialize
import keypoint_epoch
from keypoint_wait import exit_if_paused
from keypoint_rollout import Evaluation, navigate, plan_statistics
from keypoint_supervision import BRANCH_WEIGHT, PAIR_WEIGHT, PROGRESS_WEIGHT
from rxr_fit_pool import (
    R2R_STOPPING,
    SEED,
    phase_rank,
    phase_status,
    read,
)
from rxr_scratch_batches import (
    BATCH,
    GOAL_WEIGHT,
    TEMPERATURE,
    TEXT_WEIGHT,
    schedule,
    load_training,
    training_probes,
    update,
)
from train_c8_joint import outcomes, record

from cognitive_vln.map_policy.config import write
from cognitive_vln.map_policy.series import validation_rank
from cognitive_vln.map_policy.train import seed_all
from cognitive_vln.static_map.common import file_info, load, save

EXPERIMENT = "r2r_flat_route_goal"
FEEDBACK_INTERVAL = 8
TRIAL_INTERVAL = 32
R2R_TARGET = math.ceil(0.90 * 1839)
RXR_TARGET = math.ceil(0.90 * c8_rxr_validation.SIZE)
JOINT_STAGES = ("demonstration", "recovery", "feedback")
PHASES = {
    "r2r": {"decay_epochs": 8, "navigation_lr": 3e-5, "front_lr": 3e-5, "map_lr": 1e-6},
}
FOLDER = Path("runs/v3_research/rxr-scratch-checks/en")


def r2r_manifest(info):
    return {"train": info["train"], "unseen": info["unseen"],
            "diagnostic": {"r2r": info["diagnostic"]["r2r"]},
            "languages": {"r2r-en": info["languages"]["r2r-en"]}}


def r2r_pass(pools, seed):
    if (set(pools) != {"r2r"} or not pools["r2r"].demos.keys() <= pools["r2r"].texts.keys()
            or any(i.startswith("rxr/") for i in pools["r2r"].texts)):
        raise ValueError("Iteration requires R2R-only training")
    return [("r2r", batch) for batch in schedule(pools["r2r"], seed)]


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


def train(out, net, maps, pools, plan, opt, lr, tag, *, stops=None, feedback_sources=None):
    net.train()
    maps.train()
    tic = time.perf_counter()
    sums = Counter()
    timing = Counter()
    paired = Counter()
    feedback = Counter()
    worst_replay = 0.
    seen = {src: set() for src in pools}
    text = {src: set() for src in pools}
    totals = {src: Counter() for src in pools}
    states = replans = 0
    torch.cuda.reset_peak_memory_stats()
    checks = set()
    continuation_checks = set()
    fork_count = 0
    for src in pools:
        if stops is not None:
            pools[src].forks = shared_forks(
                pools[src].demos, stops,
                raw_starts=pools[src].raw_starts if net.compare_routes else None,
            )
        indices = [i for i, (name, _) in enumerate(plan, 1) if src == name]
        spot = random.Random(f"{SEED}/{tag}/{src}/audit").choice(indices)
        checks.update((indices[0], spot, indices[len(indices) // 2], indices[-1]))
        if pools[src].corrections:
            corrections = [i for i in indices
                           if any(eid in pools[src].corrections for eid in plan[i-1][1][0])]
            checks.add(corrections[0])
            checks.add(random.Random(f"{SEED}/{tag}/{src}/dagger").choice(corrections))
            if pools[src].continuations:
                verified = [i for i in corrections if any(
                    eid in pools[src].continuations for eid in plan[i-1][1][0])]
                continuation_checks.add(verified[0])
                continuation_checks.add(random.Random(f"{SEED}/{tag}/{src}/suffix").choice(verified))
    for step, (src, batch) in enumerate(plan, 1):
        batch_start = time.perf_counter()
        exit_if_paused(out)
        pool = pools[src]
        ids, groups = batch
        # Single-instruction auxiliary demonstrations have no independent
        # contrastive group. Their command still participates in all decisions.
        texts = [i for g in groups for i in g] if groups else ids
        if (seen[src].intersection(ids) or text[src].intersection(texts)
                or len(set(ids)) != len(ids) or len(set(texts)) != len(texts)):
            raise ValueError("Repeated training instruction")
        seen[src].update(ids)
        text[src].update(texts)
        minimum = sum(1 + pool.demos[i].cost[0] for i in ids)
        source_step = totals[src]["steps"] + 1
        # Preserve an actual contrast after a common arrival, even if the
        # first RxR batch happened to contain no usable pair.
        check = step in checks or (
            src == "rxr" and bool(pool.corrections) and source_step <= 8
            and not totals[src]["shared_arrivals"]
        )
        trials = {}
        trial_time = 0.
        feedback_enabled = stops is not None and (feedback_sources is None or src in feedback_sources)
        if feedback_enabled and (check or source_step % TRIAL_INTERVAL == 0):
            trial_start = time.perf_counter()
            trials = distance_trials(net, maps, [pool.demos[i] for i in ids], stops)
            trial_time = time.perf_counter() - trial_start
            for trial in trials.values():
                paired[trial["prefer"] or "tie"] += 1
                paired["near_success"] += int(trial["near"]["success"])
                paired["far_success"] += int(trial["far"]["success"])
            record(out, "distance-trials.jsonl", dict(tag=tag, step=step, source=src, trials=trials))
        online = feedback_enabled and (check or source_step % FEEDBACK_INTERVAL == 0)
        # Observing an extra continuation must not schedule another online update.
        check = check or step in continuation_checks
        stats = update(net, maps, pool, batch, opt, check, trials=trials, stops=stops, online=online)
        # Wall times at existing synchronization points, without introducing
        # another device barrier in every forward or backward pass.
        durations = stats.setdefault("timing_seconds", {})
        durations["trials"] = trial_time
        durations["demonstration_and_step"] = time.perf_counter() - batch_start - sum(durations.values())
        timing.update(durations)
        extra = stats["replan_states"]
        if not 0 <= extra <= len(ids) or stats["decisions"] != minimum + extra:
            raise ValueError("Incomplete demonstration or extra replan states")
        states += minimum + extra
        replans += extra
        if stops is not None:
            fork_count += stats["fork_count"]
        feedback.update(same_pairs=stats["same_pairs"], different_pairs=stats["different_pairs"])
        if online:
            result = stats["feedback"]
            if (result["groups"] != len(ids) or result["attempts"] != len(ids) * pool.feedback_rollouts
                    or result["discordant"] + result["all_won"] + result["all_failed"] != len(ids)
                    or result["first_pair_discordant"] > result["discordant"]):
                raise ValueError("Incomplete groups in online feedback")
            feedback.update(batches=1, **{k: v for k, v in result.items() if isinstance(v, int)})
            worst_replay = max(worst_replay, result["replay_error"])
            record(out, "feedback.jsonl", dict(tag=tag, step=step, source=src, scene=pool.demos[ids[0]].scene,
                                              ids=ids, **result))
            totals[src].update(online_attempts=result["attempts"], online_successes=result["successes"],
                               online_groups=result["groups"], mixed_groups=result["discordant"],
                               mixed_first_pairs=result["first_pair_discordant"],
                               recovery_moves=result["correct_moves"], recovery_stops=result["correct_stops"])
        if stops is not None:
            totals[src].update(history_pairs=stats["history_pairs"], history_states=stats["history_states"],
                               cross_heading_goals=stats["cross_heading_goals"],
                               start_goal_hits=int(stats["start_goal_hits"]),
                               shared_arrivals=stats["shared_arrivals"],
                               dagger_episodes=stats.get("dagger_episodes", 0),
                               continuation_episodes=stats.get("continuation_episodes", 0),
                               continuation_states=stats.get("continuation_states", 0),
                               dagger_states=stats.get("dagger_states", 0))
        totals[src].update(steps=1, demos=len(ids), instructions=len(texts), replans=extra,
                           decisions=int(stats["decisions"]), go=int(stats["go_labels"]),
                           efficient_hits=int(stats["efficient_hits"]),
                           point_hits=int(stats["point_hits"]), branch_hits=int(stats["branch_hits"]))
        record(
            out,
            "batches.jsonl",
            dict(tag=tag, source=src, step=step, lr=lr.get_last_lr(), states=states, **stats),
        )
        if check:
            record(
                out,
                "audits.jsonl",
                dict(tag=tag, source=src, step=step, paraphrases=groups, **stats),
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
                sum(map(len, seen.values())),
                "states",
                states,
                "action",
                round(sums["action"] / step, 4),
                "route",
                round(sums["route"] / step, 4),
                "sampled wins/tries",
                (feedback["successes"], feedback["attempts"]),
                "mixed groups",
                feedback["discordant"],
                "point top1",
                round(sums["point_hits"] / max(1, sums["go_labels"]), 4),
                "peak_GiB",
                round(torch.cuda.max_memory_allocated() / 2**30, 2),
                "timing_s",
                {k: round(v, 1) for k, v in timing.items()},
                "seconds",
                round(time.perf_counter() - tic, 1),
                flush=True,
            )
    for src, pool in pools.items():
        if seen[src] != pool.demos.keys() or text[src] != pool.texts.keys():
            raise ValueError(f"Incomplete epoch for {src}")
        if totals[src]["decisions"] - totals[src]["go"] != len(pool.demos):
            raise ValueError("Expected one STOP per demonstration")
        if (totals[src]["dagger_episodes"] != len(pool.corrections)
                or totals[src]["dagger_states"] != sum(len(err) for _, err in pool.corrections.values())):
            raise ValueError("Incomplete DAgger replay")
        if (totals[src]["continuation_episodes"] != len(pool.continuations)
                or totals[src]["continuation_states"] != sum(
                    len(err) for _, err in pool.continuations.values())):
            raise ValueError("Incomplete verified continuations")
    if sums["decisions"] != states:
        raise ValueError("Wrong number of physical decision labels")
    if stops is not None and fork_count != sum(
        len(times) for pool in pools.values() for times in pool.forks.values()
    ):
        raise ValueError("Incomplete shared fork supervision")
    return dict(
        fork_count=fork_count,
        by_source=totals,
        paired_starts=paired,
        feedback=dict(feedback, max_replay_error=worst_replay),
        ignored_early_stops=int(sums.pop("ignored_early_stops")),
        steps=len(plan),
        replan_states=replans,
        point_top1_coverage=sums["point_hits"] / sums["go_labels"],
        efficient_top1=sums["efficient_hits"] / sums["go_labels"],
        efficient_hits=int(sums.pop("efficient_hits")),
        branch_top1=sums["branch_hits"] / sums["go_labels"],
        branch_hits=int(sums.pop("branch_hits")),
        stop_accuracy=sums["stop_hits"] / sums["stop_labels"],
        stop_labels=int(sums.pop("stop_labels")),
        stop_hits=int(sums.pop("stop_hits")),
        go_labels=int(sums.pop("go_labels")),
        point_hits=int(sums.pop("point_hits")),
        decisions=int(sums.pop("decisions")),
        demos=sum(map(len, seen.values())),
        instructions=sum(map(len, text.values())),
        states=states,
        seconds=time.perf_counter() - tic,
        timing_seconds=dict(timing),
        peak_bytes=torch.cuda.max_memory_allocated(),
        **{k: v / len(plan) for k, v in sums.items()},
    )


@torch.inference_mode()
def probes(c, net, maps, pools, dest, reuse_paths=(), wait=None, *, roster=None):
    """Training fit only. Use the same closed-loop action rule and Habitat scoring."""
    if c.get("policy", {}).get("actions") == "execute_departure_plan":
        from keypoint_plan import run_plan as rollout
    else:
        rollout = navigate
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
                graph = maps.graphs[scene]
                if wait is not None:
                    wait()
                memory = net.encode(maps(maps.memories[scene]))
                for offset in range(0, len(starts), 32):
                    part = starts[offset : offset + 32]
                    runs = rollout(net, memory, graph, part, 117, wait=wait)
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
            str(Path(c["run"]) if roster is None else roster),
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


def meets_target(row):
    return row["r2r"]["counts"]["success"] >= R2R_TARGET


def select_r2r(rows):
    if not rows or any(row["phase"] != "r2r" for row in rows):
        raise ValueError("Expected training history ranked on R2R")
    if any(row["r2r"]["episodes"] != 1839 or row["val_seen"]["episodes"] != 778 for row in rows):
        raise ValueError("Expected complete R2R seen and unseen validation")
    phase_status(rows, "r2r")
    if any("rxr" in row for row in rows):
        for row in rows:
            phase_rank(row, "rxr")
    return {
        "best_r2r": max(rows, key=lambda row: validation_rank(row["r2r"])),
        "final": rows[-1],
    }


def evaluate_auxiliary(out, c, net, maps, seen_ev, ev, pools, dest, tag, epoch):
    """Evaluate non-selection splits on exactly the model in memory."""
    exit_if_paused(out)
    net.eval()
    maps.eval()
    with stage(out, "seen-" + tag):
        seen = seen_ev.run(net, maps, epoch, dest / "val_seen")
        if seen["episodes"] != 778 or seen["split"] != "val_seen":
            raise ValueError("Incomplete held-out routes in training buildings")
        print("R2R seen", tag, seen["counts"], flush=True)
    transfer = {}
    if "rxr" in pools:
        with stage(out, "rxr-" + tag):
            transfer["rxr"] = c8_rxr_validation.validate(
                c, net, maps, ev, epoch, dest / "rxr-en"
            )["all"]
            phase_rank(transfer, "rxr")
    return finish_auxiliary(out, c, net, maps, pools, dest, tag, seen, transfer)


def finish_auxiliary(out, c, net, maps, pools, dest, tag, seen, transfer, partial=None):
    with stage(out, "probes-" + tag):
        if partial is None:
            diag = probes(c, net, maps, pools.values(), dest / "train")
        else:
            diag = probes(c, net, maps, pools.values(), dest / "train",
                          reuse_paths=[partial / "paths.jsonl"])
            join_probe_traces(partial, dest / "train")
        metrics = read(dest / "train/metrics.json")
        if set(diag) != set(pools) or set(metrics) != set(pools):
            raise ValueError("Missing training source diagnostics")
        for src in pools:
            if diag[src]["n"] != 1024 or len(metrics[src]) != 1024:
                raise ValueError(f"Incomplete training probes for {src}")
            diag[src]["success_count"] = sum(r["success"] for r in metrics[src].values())
            if not math.isclose(diag[src]["success"], diag[src]["success_count"] / 1024):
                raise ValueError("Training success count mismatch")
        write(dest / "train/result.json", diag)
    return {"train_probe": diag, "val_seen": seen, **transfer}


def join_probe_traces(partial, complete):
    """Merge the recorded prefix and new suffix only when every scored path matches."""
    target = complete / "trajectories.jsonl.gz"
    merged = complete / "merged.jsonl.gz"
    with (complete / "paths.jsonl").open() as paths, gzip.open(merged, "wt") as result:
        for source in (partial / target.name, target):
            with gzip.open(source, "rt") as stream:
                for trace in stream:
                    recorded = json.loads(trace)
                    row = next(paths, None)
                    if not row or any(recorded[k] != v for k, v in json.loads(row).items()):
                        raise ValueError("Probe trajectory does not match the scored path")
                    result.write(trace)
        if next(paths, None):
            raise ValueError("Missing probe trajectories")
    merged.replace(target)


def resume_auxiliary(out, c, net, maps, pools, dest):
    """Only resume a failed training probe after the two validation splits succeeded."""
    if (read(out / "seen-best.exit") or read(out / "rxr-best.exit")
            or read(out / "probes-best.exit") == 0):
        raise ValueError("Expected completed validation and interrupted probes")
    seen = read(dest / "val_seen/rollout.json")
    rxr = read(dest / "rxr-en/result.json")
    if (seen["episodes"] != 778 or seen["split"] != "val_seen"
            or rxr["split"] != "rxr_en_val_unseen"):
        raise ValueError("Invalid saved validation splits")
    transfer = {"rxr": rxr["all"]}
    phase_rank(transfer, "rxr")
    partial = dest / "train-interrupted"
    if not partial.exists():
        (dest / "train").rename(partial)
    return finish_auxiliary(out, c, net, maps, pools, dest, "best", seen, transfer, partial)


def selection_row(dest, tag, phase, r2r):
    r2r_plan = plan_statistics([dest / "r2r/trajectories.jsonl.gz"])
    if r2r["episodes"] != 1839 or r2r_plan["episodes"] != 1839:
        raise ValueError("Incomplete R2R validation or plan audit")
    print("R2R unseen", tag, validation_rank(r2r), r2r_plan, flush=True)
    return dict(tag=tag, phase=phase, training=read(dest / "fit.json"),
                r2r=r2r, plan={"r2r": r2r_plan})


def training_status(rows, phase):
    """Keep one global validation ranking, but advance supervision before stopping."""
    state = phase_status(rows, phase)
    if phase != "joint" or (rows and rows[0].get("training", {}).get("exposure", {}).get("stage") == "departure"):
        return state
    current = JOINT_STAGES[0]
    consecutive = 0
    for row in rows:
        exposure = row.get("training", {}).get("exposure", {})
        stage = exposure.get("stage")
        # Earlier fixed-schedule epochs keep their results in the global ranking.
        # Only epochs actually run under this schedule count toward its stage window.
        if stage is None:
            if consecutive:
                raise ValueError("Missing supervision stage after staged training started")
            continue
        if stage != current:
            if JOINT_STAGES.index(stage) != JOINT_STAGES.index(current) + 1:
                raise ValueError("Unexpected training stage transition")
            current, consecutive = stage, 0
        consecutive += 1
    # Each stage gets a complete observation window. Once it has one, the
    # rolling reference is at or after its entrance checkpoint.
    plateau = state["stop"] and consecutive >= R2R_STOPPING["patience"]
    last = current == JOINT_STAGES[-1]
    following = JOINT_STAGES[JOINT_STAGES.index(current)+1] if plateau and not last else current
    return dict(state, stage=current, stage_epochs=consecutive, plateau=plateau,
                next_stage=following, stop=plateau and last)


def record_epoch(out, rows, row):
    phase = row["phase"]
    rows.append(row)
    state = training_status(rows, phase)
    record(out, "epochs.jsonl", row)
    best = (select_r2r(rows)["best_r2r"] if phase == "r2r"
            else max(rows, key=lambda item: validation_rank(item["r2r"])))
    write(out / "best.json", best)
    write(out / "r2r-status.json", state)
    print(row["tag"], "unseen R2R", row["r2r"]["success"], "phase", state, flush=True)


def evaluate_epoch(out, c, net, maps, ev, seen_ev, pools, rows, tag, *, phase="r2r"):
    exit_if_paused(out)
    dest = out / tag
    net.eval()
    maps.eval()
    epoch = len(rows) + 1
    with stage(out, "r2r-" + tag):
        r2r = ev.run(net, maps, epoch, dest / "r2r")
        row = selection_row(dest, tag, phase, r2r)
        revision = Path(c.get("run", out)) / "revision.txt"
        if revision.exists():
            row["revision"] = revision.read_text().strip()
    if phase != "joint":
        row.update(evaluate_auxiliary(out, c, net, maps, seen_ev, ev, pools, dest, tag, epoch))
    record_epoch(out, rows, row)


def fit_phase(out, c, net, maps, ev, seen_ev, pools, rows, max_epochs, stops):
    hp = PHASES["r2r"]
    opt = None
    folder = Path(c["run"])
    if folder != out:
        history, opt, lr = keypoint_epoch.resume_epoch(out, folder, net, maps, hp, hp["decay_epochs"])
        rows.extend(history)
    while True:
        state = phase_status(rows, "r2r")
        if state["stop"] or state["epochs"] >= max_epochs or any(map(meets_target, rows)):
            print("Finished R2R training", state, "budget", max_epochs, flush=True)
            return state["best"]
        if rows:
            keypoint_epoch.apply_if_ready(out, rows[-1]["tag"], net, maps, opt)
        epoch = state["epochs"] + 1
        tag = f"r2r-{epoch:02d}"
        dest = out / tag
        with stage(out, "fit-" + tag):
            dest.mkdir()
            seed = f"{SEED}/{tag}"
            plan = match_batches(pools["r2r"], r2r_pass(pools, seed), seed + "/poses")
            if opt is None:
                opt, lr = optimizer(net, maps, hp, len(plan) * hp["decay_epochs"])
            stats = train(out, net, maps, pools, plan, opt, lr, tag, stops=stops)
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
                    "python_rng": random.getstate(),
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
    sources = original["training"]["sources"]
    if (sources != ["r2r"] or set(info["diagnostic"]) != {"r2r"}
            or set(manifest["diagnostic"]) != set(sources)
            or any(manifest[key] != info[key] for key in ("train", "unseen"))
            or any(manifest["diagnostic"][src] != json.loads(json.dumps(info["diagnostic"].get(src)))
                   for src in sources)):
        raise ValueError("Warm-start training or probe split mismatch")
    state = load(checkpoint)
    if state["tag"] != checkpoint.parent.name or not state["tag"].startswith("r2r-"):
        raise ValueError("Expected own R2R checkpoint")
    net.load_state_dict(state["policy"], strict=True)
    maps.load_state_dict(state["map"], strict=True)
    return {"checkpoint": file_info(checkpoint), "tag": state["tag"], "strict": True,
            "optimizer_restored": False, "initialized": [],
            "all_policy_and_map_weights_restored": True,
            "training_sources": sources}


def run(out, max_epochs, initialize_from, train_stops):
    exit_if_paused(out)
    if max_epochs < 1:
        raise ValueError("Epoch budget must be positive")
    folder = keypoint_epoch.setup_root(out)
    with stage(folder, "preflight"):
        info = r2r_manifest(read(folder / "english-pool/english.json"))
        if info != r2r_manifest(read(FOLDER / "english.json")):
            raise ValueError("R2R split or fixed probe IDs changed")
        write(folder / "english-original.json", info)
        c = configure(
            folder,
            {
                "seed": SEED,
                "sources": ["r2r"],
                "phases": PHASES,
                "max_epochs": max_epochs,
                **R2R_STOPPING,
                "selection": "complete R2R validation SR, SPL, nDTW",
                "experiment": EXPERIMENT,
                "training_references": file_info(rxr_fit_pool.REFERENCES),
                "batch": BATCH,
                "goal_weight": GOAL_WEIGHT,
                "goal_target": "half exact endpoint, half train success-set likelihood",
                "initial_goal_share": 0.5,
                "compare_routes": True,
                "destination_evidence": "joint executable segment and destination",
                "shared_forks": {"weight": FORK_WEIGHT, "scope": "distinct train goals",
                                 "targets": "destination set and outgoing edge given GO"},
                "pair_weight": PAIR_WEIGHT,
                "contrastive_weight": TEXT_WEIGHT,
                "temperature": TEMPERATURE,
                "freeze_text_backbone": True,
                "point_grounding": {"scope": "all physical points", "attention": "point-to-instruction tokens", "uses_goals_or_future_for_inputs": False},
                "path_features": "shared causal encoder over actual and hypothetical arrivals",
                "branch_weight_within_movement": BRANCH_WEIGHT,
                "initialization": str(initialize_from.resolve(strict=True)) if initialize_from else "random",
                "budget": "one complete R2R pass per epoch",
                "progress_weight": PROGRESS_WEIGHT,
                "matched_starts": {"weight": ALIGN_WEIGHT, "positive": "same pose and path",
                                   "negative": "same pose with disjoint valid stop sets"},
                "paired_histories": {"weight": ALIGN_WEIGHT, "scope": "same raw start and rotation",
                                     "supervision": "recoverable alternative goal and balanced STOP"},
                "paired_feedback": {"interval": FEEDBACK_INTERVAL, "include_audits": True,
                                    "failed_goal_weight_in_recovery": GOAL_WEIGHT,
                                    "attempts": 2, "outcome_weight": OUTCOME_WEIGHT,
                                    "recovery_weight": RECOVERY_WEIGHT, "reward": "train STOP success"},
                "plan_memory": "learned prior over all physical goal columns",
                "distance_trials": {"interval": TRIAL_INTERVAL, "include_audits": True,
                                    "train_stops": file_info(train_stops)},
                "validation": {"train_probe": 1024, "val_seen": 778, "val_unseen": 1839},
                "train_probe_samples": 1024,
                "target_success_count": R2R_TARGET,
                "precision": "bf16",
            },
        )
        rows = []
        seed_all(SEED)
        pools = load_training(FOLDER, info, c)
        if set(pools) != {"r2r"}:
            raise ValueError("Expected R2R-only training pool")
        write(folder / "anchor-routes.json", {s: p.normalized for s, p in pools.items()})
        stops = success_sets(read(train_stops), pools["r2r"])
        info = training_probes(info, read(rxr_fit_pool.POOL / "roster.json"), pools, 1024)
        write(folder / "english.json", info)
        net, maps, provenance = initialize(c, info, "cuda")
        if initialize_from is not None:
            transferred = warm_start(initialize_from, c, info, net, maps)
            provenance.pop("random_policy")
            provenance.update(navigation_initialization="same flat R2R architecture",
                              warm_start=transferred)
        ev = Evaluation(c, "cuda", memories=maps.memories)
        seen_ev = Evaluation(c, "cuda", split="val_seen", memories=maps.memories)
        if (not set(seen_ev.roster.scenes) <= set(info["train"])
                or set(ev.roster.scenes) != set(info["unseen"])
                or set(info["train"]) & set(info["unseen"])):
            raise ValueError("Validation buildings inconsistent with training split")
        expected = {"r2r": (10176, 10819)}
        if any((len(pool.demos), len(pool.texts)) != expected[src] for src, pool in pools.items()):
            raise ValueError("Unexpected executable English supervision coverage")
        init = {
            "policy": net.parameter_counts(),
            "full_reference": {src: {
                "instructions": len(pool.texts),
                "demos": len(pool.demos),
                "over_budget_text_only": pool.over_budget,
                "restored_tails": sum(t.terminal_start < len(t.route)-1 for t in pool.demos.values()),
                "decisions": sum(t.cost[0]+1 for t in pool.demos.values()),
            } for src, pool in pools.items()},
            "trainable_map": sum(p.numel() for p in maps.parameters() if p.requires_grad),
            **provenance,
            "neobert": read(FOLDER / "data/words/metadata.json")["weights"],
        }
        write(folder / "initialization.json", init)
        print("initialization", init, flush=True)
    with stage(out, "r2r"):
        fit_phase(out, c, net, maps, ev, seen_ev, pools, rows, max_epochs, stops)
    with stage(out, "verify"):
        result = select_r2r(rows)
        result["experiment"] = EXPERIMENT
        result["stop_reason"] = (
            "target_candidate" if any(map(meets_target, rows))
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
        # Post-selection analysis only. Habitat distances and the previous
        # policy's per-episode outcomes never enter training or model selection.
        if initialize_from is not None:
            comparison = out / "vs-initial"
            subprocess.run([
                c["data"]["simulator"], str(Path(__file__).with_name("keypoint_intent_metrics.py")),
                str(initialize_from.resolve().parent), str(out / winner), str(comparison),
            ], check=True)
            result["vs_initial"] = read(comparison / "paired.json")
            for split in ("r2r", "val_seen"):
                if result["vs_initial"][split]["all"]["after"] != result["best_r2r"][split]["counts"]["success"]:
                    raise ValueError("Paired outcomes disagree with full validation")
        result["r2r_target_met"] = meets_target(result["best_r2r"])
        write(out / "r2r-verified.json", result)
        print("Verified R2R", winner, flush=True)
        result["target_met"] = result["r2r_target_met"]
        write(out / "summary.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--max-epochs", type=int, default=4)
    parser.add_argument("--initialize-from", type=Path)
    parser.add_argument("--train-stops", type=Path, required=True)
    args = parser.parse_args()
    run(args.out.resolve(), args.max_epochs, args.initialize_from, args.train_stops.resolve(strict=True))

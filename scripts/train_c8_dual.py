"""C8-J4: localize the intended route on expert and sampled histories.

Only the complete R2R val_unseen split selects the checkpoint. RxR has its
own closed-loop validation and is never pooled into that ranking.
"""

import argparse
import copy
import json
import random
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

import torch
from c8_actions import C8, NAV2, SOURCE, initialize
from c8_dual_batches import additive_online_epochs, dual_step, load_scene, paired_epochs
from c8_generalization import compare, results, stage
from c8_joint_rollout import Evaluation
from c8_online import BATCH, BETA, HORIZON, SAMPLES, reward_server
from c8_route_supervision import ROUTE_WEIGHT
from c8_rxr_validation import validate
from c8_training_paths import EPOCHS
from train_c8_joint import (
    RATES,
    diagnostics,
    evaluate,
    groups,
    make_optimizer,
    record,
    verify,
    verify_maps,
)

from cognitive_vln.map_policy.ce_data import corpus
from cognitive_vln.map_policy.config import read, write
from cognitive_vln.map_policy.geometry_graph import GeometryGraph
from cognitive_vln.map_policy.memory_adapter import MemoryAdapter
from cognitive_vln.map_policy.series import validation_rank
from cognitive_vln.map_policy.train import seed_all
from cognitive_vln.static_map.common import file_info, save

J2 = Path("runs/map_point_policy_c8_j2")
DATA = Path("runs/v3_research/c8-equal-data")
J3 = Path("runs/map_point_policy_c8_j3")
FORMAT = "C8-J4-fused-route"
ONLINE = 2
DEMOS = 8


def selected(batch):
    return {eid for ids in batch.values() for eid in ids}


def plan(roster, seed):
    old = read(J2 / "sampling.json")
    budgets = [
        json.loads(s) for s in (J2 / "r2r/epochs.jsonl").read_text().splitlines()
    ]
    if len(budgets) != EPOCHS or BATCH != 2 * ONLINE:
        raise ValueError("Cannot verify the original pure R2R budget")
    steps = 2 * budgets[0]["training"]["steps"]
    demos = paired_epochs(roster["dense"], EPOCHS, steps, DEMOS, seed)
    online = additive_online_epochs(roster["online"], old, EPOCHS, steps, ONLINE, seed)
    plans = []
    for epoch, (dense, live, row) in enumerate(
        zip(demos, online, budgets, strict=True)
    ):
        training = row["training"]
        keep = {eid for per_scene in old.values() for eid in per_scene[epoch]["r2r"]}
        expected = set(keep)
        expected.update(
            eid for per_scene in old.values() for eid in per_scene[epoch]["mixed"]
        )
        actual = set().union(*(selected(b) for b in live))
        if (
            len(actual) != steps * ONLINE * 2
            or not expected <= actual
            or len(keep) != training["instructions"]
            or training["rxr"] != 0
            or training["steps"] * 2 != steps
            or training["paths"] > steps * ONLINE * SAMPLES
            or row["epoch"] != epoch + 1
        ):
            raise ValueError("R2R or RxR reference exposure would be displaced")
        plans.append(
            {
                "dense": dense,
                "online": live,
                "retain_r2r": len(keep),
                "retain_rxr": len(expected - keep),
            }
        )
    return plans


class Data:
    def __init__(self, c, maps):
        self.memories = {
            s: MemoryAdapter(c, s).tensors("cuda") for s in sorted(maps.allowed)
        }

        self.scene = lru_cache(maxsize=8)(lambda s: load_scene(DATA, s))
        self.graph = lru_cache(maxsize=6)(lambda s: GeometryGraph.load(c, s))

    def segments(self, batch, live=False):
        seq = []
        for scene, ids in batch.items():
            rows, eligible = self.scene(scene)
            if live and not eligible.issuperset(ids):
                raise ValueError("Ineligible online start")
            seq.extend(rows[i] for i in ids)
        return seq


def verified_roster(maps):
    # Check the old starts and targets separately from scheduling. The new
    # text cache stores original whitespace rather than normalizing it.
    previous = read(J2 / "training_starts.json")
    old_goals = read(J2 / "training_goals.json")
    goals = read(DATA / "training_goals.json")
    if set(goals) != maps.allowed or set(previous) != maps.allowed:
        raise ValueError("Training split mismatch")
    roster = {"dense": [], "online": []}
    for scene in sorted(goals):
        segs, eligible = load_scene(DATA, scene)
        if set(segs) != goals[scene].keys() or not eligible.issuperset(previous[scene]):
            raise ValueError("A required training record is missing")
        words = torch.load(
            DATA / "data/words" / f"train-{scene}.pt",
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        for eid, seg in segs.items():
            source = "rxr" if eid.startswith("rxr/") else "r2r"
            item = (source, scene, eid)
            roster["dense"].append(item)
            if eid in eligible:
                roster["online"].append(item)
            if eid in previous[scene]:
                start, rotation, text = previous[scene][eid]
                row = seg.samples[0]
                if (
                    row["start"] != start
                    or list(row["initial_rotation"]) != rotation
                    or text.split() != words[eid][0].split()
                    or goals[scene][eid] != old_goals[scene][eid]
                ):
                    raise ValueError(f"Changed J2 exposure {scene}/{eid}")
    counts = read(DATA / "coverage.json")["counts"]
    for source in ("r2r", "rxr"):
        for key, field in (("dense", "demos"), ("online", "online")):
            if sum(x[0] == source for x in roster[key]) != counts[source][field]:
                raise ValueError("Eligible pool is incomplete")
    return roster


def setup(out):
    c, net, maps = initialize(out, "cuda")
    seed_all(c["seed"])
    if read(J2 / "runner.exit") != 0:
        raise ValueError("Unverified reference experiment")
    plans = plan(verified_roster(maps), c["seed"])
    steps = len(plans[0]["online"])
    prior = read(J2 / "setup.json")
    initial = [
        file_info(f)
        for f in (
            C8 / "best_rollout.pt",
            NAV2 / "encoder_only.pt",
            NAV2.parent.parent / "train_alignment.pt",
        )
    ]
    meta = read(DATA / "data/words/metadata.json")
    original = read(C8 / "data/words/metadata.json")
    if initial != prior["initial"] or any(
        meta[k] != original[k] for k in ("repo", "revision", "weights")
    ):
        raise ValueError("Wrong initialization or text cache")
    if (
        read(J3 / "runner.exit") != 0
        or plans != read(J3 / "sampling.json")
        or initial != read(J3 / "setup.json")["initial"]
    ):
        raise ValueError("Changed training exposure or initialization relative to J3")
    c["name"] = "C8-J4"
    prev = c["training"]
    c["training"] = {
        k: prev[k]
        for k in (
            "weight_decay",
            "warmup_fraction",
            "initialize",
            "freeze_text_backbone",
            "freeze_map_backbone",
            "clip_grad_norm",
        )
    }
    c["training"].update(
        max_epochs=EPOCHS,
        rates=RATES,
        samples_per_instruction=SAMPLES,
        decision_horizon=HORIZON,
        kl_weight=BETA,
        online_per_source=ONLINE,
        demos_per_source=DEMOS,
        steps_per_epoch=steps,
        steps=EPOCHS * steps,
        objective="action_nll_and_online_return_with_fused_route_supervision",
        route_weight=ROUTE_WEIGHT,
        center_sigma_m=1.0,
        demo_positions="ordered_arc_quarters",
        sampled_positions="goal_only_normalized_by_prefix_reach",
        temperature_start=1.3,
        temperature_end=1.0,
    )
    if (
        not c["training"]["freeze_text_backbone"]
        or c["training"]["freeze_map_backbone"]
    ):
        raise ValueError("Wrong freeze boundary")
    write(out / "data/config.json", c)
    write(out / "sampling.json", plans)
    routes = {
        sp: {(s, e["id"]): e["trajectory"] for s, eps in scenes.items() for e in eps}
        for sp, scenes in corpus(c).items()
    }
    data = Data(c, maps)
    evaluator = Evaluation(c, "cuda")
    verify_maps(maps, data, evaluator)
    params = groups(net, maps)
    counts = {k: sum(p.numel() for p in ps) for k, ps in params.items()}
    if counts != prior["parameters"]:
        raise ValueError("Optimizer coverage differs from J2")
    write(
        out / "setup.json",
        {
            "format": FORMAT,
            "snapshot": SOURCE,
            "config": c,
            "initial": initial,
            "parameters": counts,
            "training_data": str(DATA),
            "coverage": read(DATA / "coverage.json")["counts"],
            "preserve": [(p["retain_r2r"], p["retain_rxr"]) for p in plans],
        },
    )
    print(
        "preflight",
        counts,
        "per epoch",
        steps,
        "updates",
        ONLINE * steps,
        "online/source",
        DEMOS * steps,
        "demos/source",
    )
    return c, net, maps, data, evaluator, routes, plans


def fit_epoch(out, c, net, reference, maps, data, optimizer, scheduler, epoch, p):
    started = time.monotonic()
    steps = len(p["online"])
    seed = c["seed"] + epoch * 113
    temp = 1.3 - 0.3 * (epoch - 1) / (EPOCHS - 1)
    audit = random.Random(seed).randint(steps // 3, 2 * steps // 3)
    totals = Counter()
    seen = {"dense": set(), "online": set()}
    with reward_server(c, DATA) as measure:
        for i, (d, o) in enumerate(zip(p["dense"], p["online"], strict=True), 1):
            demos = data.segments(d)
            online = data.segments(o, live=True)
            for key, batch, seq in (("online", o, online), ("dense", d, demos)):
                ids = {s.eid for s in seq}
                if seen[key] & ids or ids != selected(batch) or len(ids) != len(seq):
                    raise ValueError("Repeated or missing task")
                seen[key].update(ids)
            check = i in (1, 2, audit, steps)
            torch.manual_seed(seed * 1000 + i)
            info = dual_step(
                net,
                reference,
                maps,
                data.memories,
                {s: data.graph(s) for s in o},
                demos,
                online,
                optimizer,
                scheduler,
                measure,
                temp,
                check,
            )
            if check:
                record(
                    out,
                    "audits.jsonl",
                    dict(epoch=epoch, batch=i, random=i == audit, **info),
                )
                for key in ("changed", "dense_ids", "online_ids"):
                    info.pop(key)
            totals.update(info)
            record(
                out,
                "batches.jsonl",
                dict(epoch=epoch, batch=i, dense=d, online=o, **info),
            )
            if check or i % 10 == 0:
                print(
                    "J4",
                    epoch,
                    "batch",
                    i,
                    "/",
                    steps,
                    "online",
                    len(seen["online"]),
                    "demos",
                    len(seen["dense"]),
                    "expected online R2R/RxR",
                    *[round(totals[k + "_expected"] / i, 4) for k in ("r2r", "rxr")],
                    "demo route / online goal KL",
                    *[
                        round(totals[src + kind] / i, 4)
                        for src in ("r2r", "rxr")
                        for kind in ("_demo_route", "_online_goal")
                    ],
                    "seconds",
                    round(time.monotonic() - started, 2),
                )
    for src in ("r2r", "rxr"):
        if (
            totals[src + "_count"] != steps * DEMOS
            or totals[src + "_online"] != steps * ONLINE
            or totals[src + "_paths"] != steps * ONLINE * SAMPLES
        ):
            raise ValueError("Training exposure differs from budget")
        for key in (
            "loss",
            "demo_route",
            "online_goal",
            "expected",
            "visited",
            "kl",
            "residual",
        ):
            totals[src + "_" + key] /= steps
    if scheduler.last_epoch != epoch * steps:
        raise ValueError("Scheduler and updates disagree")
    return dict(
        totals, temperature=temp, updates=steps, seconds=time.monotonic() - started
    )


def run(out):
    if not out.is_absolute():
        raise ValueError("Expected an absolute experiment path")
    (out / "started").touch(exist_ok=False)
    with stage(out, "preflight"):
        c, net, maps, data, evaluator, routes, plans = setup(out)
        baseline = results(C8 / "nav2/c8_nav2")
        if len(baseline) != 1839 or sum(baseline.values()) != 1188:
            raise ValueError("Missing baseline")
        net.eval()
        reference = copy.deepcopy(net).eval().requires_grad_(False)
        reference.history.gru.flatten_parameters()
        seed_all(c["seed"])
        optimizer, scheduler = make_optimizer(
            groups(net, maps), c["training"], c["training"]["steps"]
        )
    best = None
    for epoch, p in enumerate(plans, 1):
        with stage(out, f"fit-{epoch:02}"):
            metrics = fit_epoch(
                out, c, net, reference, maps, data, optimizer, scheduler, epoch, p
            )
            state = {
                "format": FORMAT,
                "policy": net.state_dict(),
                "maps": maps.state_dict(),
                "epoch": epoch,
            }
            save(out / "latest.pt", state)
        with stage(out, f"r2r-{epoch:02}"):
            scores = evaluate(out, net, maps, evaluator, epoch, baseline, routes)
            if best is None or validation_rank(scores) > validation_rank(best):
                best = scores
                save(out / "best.pt", state)
                write(out / "best.json", best)
        with stage(out, f"rxr-{epoch:02}"):
            rxr = validate(c, net, maps, evaluator, epoch, out / f"rxr-{epoch:02}")
            record(
                out,
                "epochs.jsonl",
                {
                    "epoch": epoch,
                    "training": metrics,
                    "validation": scores,
                    "rxr_en": rxr["all"],
                    "best": best["epoch"],
                },
            )
    with stage(out, "verify"):
        verify(out, net, maps, best, evaluator, expected_format=FORMAT)
        picked = best["epoch"]
        validate(c, net, maps, evaluator, picked, out / "rxr-replay")
        if read(out / "rxr-replay/metrics.json") != read(
            out / f"rxr-{picked:02}/metrics.json"
        ):
            raise ValueError("RxR replay differs from selected R2R checkpoint")
    with stage(out, "diagnostics"):
        diagnostics(out, c, net, maps, picked, data, routes)
    with stage(out, "comparison"):
        actual = results(out / "replay")
        checks = {
            name: compare(results(J2 / name), actual)
            for name in ("epoch-00", "r2r/replay", "mixed/replay")
        }
        checks["C8+Nav2"] = compare(baseline, actual)
        checks["J3"] = compare(results(J3 / "replay"), actual)
        write(out / "comparison.json", checks)
        print("verified J4", checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)

"""C8-J2. Matched online training from the same C8+Nav2 weights.

Run through scripts/train_c8_joint.sh, which pins the C8 graph environment
and the compatible Nav2 training snapshot. The official scorer is unchanged.
"""

import argparse
import copy
import gzip
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import torch
from c8_actions import C8, NAV2, SOURCE, initialize
from c8_generalization import compare, nav2, results, stage
from c8_joint_rollout import Evaluation
from c8_online import ARMS, BATCH, BETA, HORIZON, SAMPLES, Tasks, habitat, train_epoch
from c8_training_paths import EPOCHS

from cognitive_vln.map_policy.ce_data import corpus
from cognitive_vln.map_policy.config import read, write
from cognitive_vln.map_policy.memory_adapter import MemoryAdapter
from cognitive_vln.map_policy.series import validation_rank
from cognitive_vln.map_policy.train import schedule, seed_all
from cognitive_vln.static_map.common import file_info, load, save

RATES = {
    "map": 2e-7,
    "projection": 5e-7,
    "policy": 6e-7,
    "joint": 1e-6,
    "landmark": 3e-6,
}
FORMAT = "C8-J2-conditional-online-v1"


def groups(net, maps):
    params = {
        "map": [p for p in maps.model.parameters() if p.requires_grad],
        "projection": list(maps.projection.parameters()),
        "joint": [],
        "policy": [],
        "landmark": [],
    }
    for name, p in net.named_parameters():
        key = (
            "landmark"
            if name.startswith("joint.ground.proposals.landmarks.")
            else "joint"
            if name.startswith("joint.")
            else "policy"
        )
        params[key].append(p)
    flat = [id(p) for part in params.values() for p in part]
    required = {
        id(p) for model in [net, maps] for p in model.parameters() if p.requires_grad
    }
    if (
        len(set(flat)) != len(flat)
        or set(flat) != required
        or any(not p for p in params.values())
    ):
        raise ValueError("Incomplete optimizer coverage")
    return params


def make_optimizer(params, settings, steps):
    optimizer = torch.optim.AdamW(
        [{"params": ps, "lr": RATES[k], "name": k} for k, ps in params.items()],
        weight_decay=settings["weight_decay"],
    )
    warmup = max(1, int(steps * settings["warmup_fraction"]))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda i: schedule(i, steps, warmup)
    )
    return optimizer, scheduler


@torch.no_grad()
def verify_maps(maps, train, evaluation):
    if set(train.memories) != maps.allowed or set(evaluation.memories) != maps.unseen:
        raise ValueError("Incomplete building roster")
    for s, m in {**train.memories, **evaluation.memories}.items():
        fresh = maps(m)
        old = nav2(m)
        if not torch.equal(fresh.local, old.local) or not torch.equal(
            fresh.topology, old.topology
        ):
            raise ValueError(f"Baseline feature mismatch in {s}")


def setup(out):
    c, net, maps = initialize(out, "cuda")
    seed_all(c["seed"])
    old = c["training"]
    c["training"] = {
        k: old[k]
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
        arms=list(ARMS),
        samples_per_instruction=SAMPLES,
        decision_horizon=HORIZON,
        kl_weight=BETA,
        instructions_per_update=BATCH,
        objective="expected_success_over_stop_times",
        temperature_start=1.3,
        temperature_end=1.0,
    )
    write(out / "data/config.json", c)
    routes = {
        split: {
            (s, e["id"]): e["trajectory"]
            for s, items in buildings.items()
            for e in items
        }
        for split, buildings in corpus(c).items()
    }
    if (len(routes["train"]), len(routes["val_seen"]), len(routes["val_unseen"])) != (
        10819,
        778,
        1839,
    ):
        raise ValueError("R2R roster mismatch")
    memory = {s: MemoryAdapter(c, s).tensors("cuda") for s in sorted(maps.allowed)}
    tasks = Tasks(out, memory)
    evaluator = Evaluation(c, "cuda")
    verify_maps(maps, tasks, evaluator)
    print("Reproduced Nav2 features on all 72 buildings")
    params = groups(net, maps)
    counts = {
        len(list(tasks.batches(epoch, arm, c["seed"])))
        for epoch in range(1, EPOCHS + 1)
        for arm in ARMS
    }
    if len(counts) != 1:
        raise ValueError("Update budgets differ")
    count = counts.pop()
    meta = {
        "format": FORMAT,
        "snapshot": SOURCE,
        "initial": [
            file_info(path)
            for path in (
                C8 / "best_rollout.pt",
                NAV2 / "encoder_only.pt",
                NAV2.parent.parent / "train_alignment.pt",
            )
        ],
        "parameters": {k: sum(p.numel() for p in ps) for k, ps in params.items()},
        "navigation": net.parameter_counts(),
        "coverage": read(out / "coverage.json"),
        "batches_per_epoch": count,
        "config": c,
    }
    write(out / "setup.json", meta)
    print("preflight", count, "batches", meta["coverage"], meta["parameters"])
    return c, tasks, routes, net, maps, evaluator, count


def record(out, filename, row):
    with (out / filename).open("a") as f:
        print(json.dumps(row, allow_nan=False), file=f)


def outcomes(dest):
    """Verify every logged choice, including ties and empty candidate sets."""
    traces = {}
    with gzip.open(dest / "trajectories.jsonl.gz", "rt") as f:
        for raw in f:
            r = json.loads(raw)
            key = (r["scene"], r["episode"])
            if key in traces:
                raise ValueError("Duplicate trajectory")
            for d in r["decisions"]:
                if len(d["candidates"]) != len(d["move_logits"]):
                    raise ValueError("Action list mismatch")
                index = max(
                    enumerate([d["stop_logit"], *d["move_logits"]]), key=lambda x: x[1]
                )[0]
                expected = (
                    ("GO_TO", d["candidates"][index - 1]) if index else ("STOP", None)
                )
                if expected != (d["decision"], d["selected"]):
                    raise ValueError("Execution and prediction differ")
            success = r["metrics"]["success"]
            if success and (r["status"] != "STOP" or not r["metrics"]["ne"] < 3):
                raise ValueError("Inconsistent scoring")
            traces[key] = (
                r["status"],
                r["nodes"],
                [d["selected"] for d in r["decisions"]],
                success,
            )
    return traces


def differences(previous, now, ids):
    paired = compare(previous, now)
    if ids.keys() != now.keys():
        raise ValueError("Mismatched instruction IDs")
    groups = defaultdict(list)
    for k, v in ids.items():
        groups[(k[0], v)].append(k)
    paired["triples_before_after"] = dict(
        Counter(
            f"{sum(previous[k] for k in keys)}->{sum(now[k] for k in keys)}"
            for keys in groups.values()
            if len(keys) == 3
        )
    )
    paired["scenes"] = {
        scene: compare(
            {k: y for k, y in previous.items() if k[0] == scene},
            {k: y for k, y in now.items() if k[0] == scene},
        )
        for scene in sorted({k[0] for k in now})
    }
    return paired


def evaluate(out, net, maps, evaluator, epoch, baseline, routes):
    dest = out / f"epoch-{epoch:02}"
    scores = evaluator.run(net, maps, epoch, dest)
    current = results(dest)
    if (
        sum(current.values()) != validation_rank(scores)[0]
        or len(outcomes(dest)) != 1839
    ):
        raise ValueError("Full val_unseen check failed")
    paired = differences(baseline, current, routes["val_unseen"])
    write(dest / "paired.json", paired)
    print(
        "full validation",
        epoch,
        scores["counts"],
        "SPL",
        scores["spl"],
        "nDTW",
        scores["ndtw"],
        "gained",
        paired["gained"],
        "lost",
        paired["lost"],
    )
    return scores


def fit(
    root, out, c, tasks, net, reference, maps, evaluator, count, baseline, routes, arm
):
    best = None
    seed_all(c["seed"])
    optimizer, scheduler = make_optimizer(
        groups(net, maps), c["training"], EPOCHS * count
    )
    for epoch in range(1, EPOCHS + 1):
        metrics = train_epoch(
            root,
            out,
            c,
            tasks,
            net,
            reference,
            maps,
            optimizer,
            scheduler,
            epoch,
            arm,
            record,
        )
        state = {
            "format": FORMAT,
            "policy": net.state_dict(),
            "maps": maps.state_dict(),
            "epoch": epoch,
            "arm": arm,
        }
        save(out / "latest.pt", state)
        scores = evaluate(out, net, maps, evaluator, epoch, baseline, routes)
        if best is None or validation_rank(scores) > validation_rank(best):
            best = scores
            save(out / "best.pt", state)
            write(out / "best.json", best)
        record(
            out,
            "epochs.jsonl",
            {
                "epoch": epoch,
                "training": metrics,
                "validation": scores,
                "best": best["epoch"],
            },
        )
    return best


def verify(out, net, maps, best, evaluator, *, expected_format=FORMAT):
    state = load(out / "best.pt")
    epoch = best["epoch"]
    if state["format"] != expected_format or state["epoch"] != epoch:
        raise ValueError("Checkpoint mismatch")
    net.load_state_dict(state["policy"], strict=True)
    maps.load_state_dict(state["maps"], strict=True)
    replay = out / "replay"
    scores = evaluator.run(net, maps, epoch, replay)
    if validation_rank(best) != validation_rank(scores) or outcomes(
        out / f"epoch-{epoch:02}"
    ) != outcomes(replay):
        raise ValueError("Selected checkpoint does not reproduce its decisions")
    print("verified best on val_unseen", epoch, validation_rank(scores))


def diagnostics(out, c, net, maps, epoch, train, routes):
    # Fixed samples from the earlier baseline audit. No diagnostic informs
    # checkpoint selection, optimization or the STOP rule.
    prior = Path("runs/v3_research/c8-generalization/paired-880dfe7")
    for split, n, hits in [("val_seen", 778, 514), ("train", 478, 451)]:
        baseline = results(prior / split / "parent")
        if len(baseline) != n or sum(baseline.values()) != hits:
            raise ValueError("Historical paired cohort mismatch")
        subset = baseline.keys() if split == "train" else None
        cohort = Evaluation(c, "cuda", split, subset, train.memories)
        dest = out / "diagnostics" / split
        scores = cohort.run(net, maps, epoch, dest)
        after = results(dest)
        if (
            sum(after.values()) != scores["counts"]["success"]
            or len(outcomes(dest)) != n
        ):
            raise ValueError("Incomplete paired diagnostic")
        delta = differences(baseline, after, {k: routes[split][k] for k in baseline})
        write(dest / "paired.json", delta)
        print(
            "paired",
            split,
            n,
            scores["counts"],
            "gained",
            delta["gained"],
            "lost",
            delta["lost"],
        )


def run(out):
    if not out.is_absolute():
        raise ValueError("An absolute, fresh output path is required")
    out.mkdir(parents=True, exist_ok=True)
    (out / "started").touch(exist_ok=False)
    with stage(out, "paths"):
        subprocess.run(
            **habitat(read(C8 / "data/config.json"), out, "prepare"), check=True
        )
    with stage(out, "preflight"):
        c, tasks, routes, net, maps, evaluator, count = setup(out)
        baseline = results(C8 / "nav2/c8_nav2")
        if len(baseline) != 1839 or sum(baseline.values()) != 1188:
            raise ValueError("Missing C8 + Nav2 reference")
    with stage(out, "initial"):
        evaluate(out, net, maps, evaluator, 0, baseline, routes)
        initial = results(out / "epoch-00")
        reference = copy.deepcopy(net).eval().requires_grad_(False)
        reference.history.gru.flatten_parameters()
        start_maps = {k: v.detach().cpu().clone() for k, v in maps.state_dict().items()}
    for arm in ARMS:
        dest = out / arm
        with stage(out, arm):
            dest.mkdir()
            net.load_state_dict(reference.state_dict(), strict=True)
            maps.load_state_dict(start_maps, strict=True)
            print("arm", arm)
            best = fit(
                out,
                dest,
                c,
                tasks,
                net,
                reference,
                maps,
                evaluator,
                count,
                baseline,
                routes,
                arm,
            )
        with stage(out, arm + "_verify"):
            verify(dest, net, maps, best, evaluator)
        with stage(out, arm + "_diagnostics"):
            diagnostics(dest, c, net, maps, best["epoch"], tasks, routes)
    with stage(out, "comparison"):
        comparison = {}
        for label in [*(f"epoch-{i:02}" for i in range(1, EPOCHS + 1)), "replay"]:
            outcomes_by_arm = {arm: results(out / arm / label) for arm in ARMS}
            a, b = outcomes_by_arm.values()
            comparison[label] = {
                "mixed_vs_r2r": differences(a, b, routes["val_unseen"]),
                "vs_no_update": {
                    arm: compare(initial, y) for arm, y in outcomes_by_arm.items()
                },
            }
        write(out / "comparison.json", comparison)
        print("verified matched comparison", comparison["replay"]["vs_no_update"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)

"""Fine-tune C8 + Nav2 on the audited R2R training buildings, with frozen NeoBERT.

Use the source snapshot recorded by runs/static_map_spatial_c9. It contains
the C8 policy, Nav2 encoder and the original geometry and Habitat scorer.
"""

import argparse
import gzip
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from c8_actions import (
    C8,
    NAV2,
    SOURCE,
    action_loss,
    action_scores,
    action_targets,
    choose,
    initialize,
)
from c8_generalization import compare, nav2, results, stage
from c8_joint_rollout import Evaluation, corrections
from cognitive_vln.map_policy.distillation import MovingTeacher, alignment_loss
from cognitive_vln.map_policy.online import training_rewards
from torch.nn import functional as F

from cognitive_vln.map_policy.augmentation import augmented_view
from cognitive_vln.map_policy.ce_data import corpus
from cognitive_vln.map_policy.config import read, write
from cognitive_vln.map_policy.dataset import Dataset
from cognitive_vln.map_policy.geometry_graph import GeometryGraph
from cognitive_vln.map_policy.landmarks import landmark_loss
from cognitive_vln.map_policy.losses import paired_first_moves
from cognitive_vln.map_policy.proposals import proposal_loss
from cognitive_vln.map_policy.series import validation_rank
from cognitive_vln.map_policy.train import schedule, seed_all
from cognitive_vln.map_policy.waypoints import path_losses
from cognitive_vln.static_map.common import file_info, load, save

# One short continuation of the R2R stage, with the original C8 graph and
# current-policy roll-ins. No threshold fit and no updates on validation.
EPOCHS = 5
PATIENCE = 2
RATES = {
    "map": 3e-7,
    "projection": 8e-7,
    "policy": 8e-7,
    "joint": 3e-6,
    "landmark": 6e-6,
}
FORMAT = "C8-J1-stop-waypoint-v1"


def annotate(c, groups, measure, allowed):
    """The mesh says whether STOP would succeed. The route says when to stop.

    Only attach targets to supervision records. collate never exposes these
    values to a policy or map forward.
    """
    stats = Counter()
    for scene, segments in groups.items():
        if scene not in allowed:
            raise ValueError("Non-training scene in supervision")
        requests = []
        graph = GeometryGraph.load(c, scene)
        for seg in segments:
            rows = seg.samples
            if not rows or seg.scene != scene:
                raise ValueError("Missing or mixed route")
            # Event 7 stores log(1 + distance travelled) at each graph arrival.
            decisions = [
                (x["position"], math.expm1(float(seg.events[x["t"]][0][7])))
                for x in rows
            ]
            requests.append(
                {
                    "episode": seg.eid,
                    "status": "STOP",
                    "length_m": decisions[-1][1],
                    "path": [
                        list(map(float, graph.xyz[rows[0]["start"]])),
                        rows[-1]["position"],
                    ],
                    "decisions": decisions,
                }
            )
        if not requests:
            continue
        for seg, (_, labels) in zip(segments, measure(scene, requests), strict=True):
            for row, target in zip(seg.samples, labels, strict=True):
                y = row["label"]
                y["arrival"] = target
                stats["states"] += 1
                stats["early_near"] += int(target[0] and not y["stop"])
                stats["repeat"] += int(y.get("repeat_stop", False))
                if y["stop"] and not target[0]:
                    if not y.get("correction"):
                        raise ValueError("Expert STOP outside the success region")
                    stats["unverified_stop"] += 1
    return dict(stats)


def decision_loss(y, b, c):
    scores = action_scores(y, b.inputs["valid"])
    t = b.targets
    labels = [row["label"] for _, row in b.records]
    arrival = scores.new_tensor([label["arrival"] for label in labels])
    repeats = torch.tensor(
        [label.get("repeat_stop", False) for label in labels], device=scores.device
    )
    weights = scores.new_tensor(
        [c["correction_weight"] if label.get("correction") else 1.0 for label in labels]
    )
    # An executed STOP ends the episode. Later expert positions retain the
    # auxiliary success/SPL and route labels, not another action vote.
    reliable = t["reliable"] & ~repeats & (~t["stop"] | arrival[:, 0].bool())
    targets = action_targets(b.inputs["valid"], t["positive"], t["stop"], reliable)
    joint = action_loss(scores, targets, weights)
    prefix = F.binary_cross_entropy_with_logits(
        y.diagnostics["prefix_scores"].float(), arrival
    )
    best = choose(scores)
    correct = targets.gather(1, best[:, None]).sum()
    return joint, prefix, correct, targets.any(1).sum(), (best == 0).sum()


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


def audit(b, m, roster):
    x, t = b.inputs, b.targets
    if x["words"].requires_grad or m.descriptions.requires_grad:
        raise ValueError("Unexpected text gradients")
    for i, (eid, row) in enumerate(b.records):
        origin = roster[eid]
        y = row["label"]
        candidates = x["candidates"][i]
        ep = int(x["episode"][i])
        step = int(x["step"][i])
        positive = {row["candidate_ids"][j] for j in y["positive"]}
        if (
            origin["scene"] != b.scene
            or origin["start"] != int(x["start"][i])
            or row["t"] != step
            or row["node"] != int(x["anchors"][ep, step])
            or bool(t["stop"][i]) != y["stop"]
            or (positive and y["stop"])
            or {m.ids[k] for k in candidates[t["positive"][i]]} != positive
            or sorted(m.ids[k] for k in candidates[x["valid"][i]])
            != sorted(row["candidate_ids"])
        ):
            raise ValueError(f"Incorrect decision record {b.scene}/{eid}/{step}")
        if not y.get("correction") and (
            (step >= origin["first_stop"]) != y["stop"]
            or (step > origin["first_stop"]) != y["repeat_stop"]
            or [m.ids[k] for k in x["anchors"][ep, : step + 1]]
            != origin["node_ids"][: step + 1]
        ):
            raise ValueError("Wrong expert prefix or terminal state")


def step(net, maps, teacher, base, b, c, epoch, optimizer, scheduler, check, roster):
    if check:
        audit(b, base, roster)
    optimizer.zero_grad(set_to_none=True)
    b.to(base.xyz.device)
    m = maps(base)
    if not m.local.requires_grad or not m.topology.requires_grad:
        raise ValueError("Cached or detached map feature")
    view, x = augmented_view(m, b.inputs, random.randrange(4), c["feature_dropout"])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        peer = teacher.predict(m, b, epoch)
        y = net(view, x)
    action, prefix, hits, total, stops = decision_loss(y, b, c)
    ranking = paired_first_moves(y.move_logits, b)
    location, traversal, goal = path_losses(
        y.diagnostics,
        view.travel,
        b.records,
        c["route_prior_weight"] / c["start_goal_weight"],
    )
    proposal, heat, landmarks = proposal_loss(
        y.diagnostics, view, b.records, net.success_radius, c["proposal_sigma"]
    )
    local = landmark_loss(y.diagnostics, view, landmarks)
    aligned = alignment_loss(y.diagnostics, peer.diagnostics, x, heat, landmarks)
    loss = (
        action
        + c["first_move_weight"] * ranking
        + c["arrival_weight"] * prefix
        + c["waypoint_weight"] * location
        + c["traversal_weight"] * traversal
        + c["start_goal_weight"] * goal
        + c["proposal_weight"] * proposal
        + c["landmark_weight"] * local
        + c["alignment_weight"] * aligned
    )
    if not loss.isfinite():
        raise ValueError("Non-finite joint loss")
    loss.backward()

    def clip(params):
        return torch.nn.utils.clip_grad_norm_(
            params, c["clip_grad_norm"], error_if_nonfinite=True
        )

    policy_grad = clip(net.parameters())
    map_grad = clip(maps.parameters())
    if not (policy_grad > 0 and map_grad > 0):
        raise ValueError("Missing map or policy gradient")
    if check:
        watches = {}
        for group in optimizer.param_groups:
            active = [p for p in group["params"] if p.grad is not None]
            if not active or not torch.stack([p.grad.norm() for p in active]).any():
                raise ValueError(f"No gradients in {group['name']}")
            watches[group["name"]] = [(p, p.detach().clone()) for p in active]
        for name, modules in net.groups().items():
            if not any(
                p.grad is not None and p.grad.norm() > 0
                for sub in modules
                for p in sub.parameters()
            ):
                raise ValueError("No policy gradient for " + name)
    optimizer.step()
    scheduler.step()
    teacher.update(net)
    if check:
        for name, snapshots in watches.items():
            if (
                not any(not torch.equal(before, p) for p, before in snapshots)
                or not torch.stack([p.isfinite().all() for p, _ in snapshots]).all()
            ):
                raise ValueError("No usable update in " + name)
    values = torch.stack(
        [
            loss.detach(),
            action.detach(),
            prefix.detach(),
            policy_grad,
            map_grad,
            hits,
            total,
            stops,
            ranking.detach(),
            location.detach(),
            traversal.detach(),
            goal.detach(),
            proposal.detach(),
            local.detach(),
            aligned.detach(),
        ]
    ).tolist()
    return dict(
        zip(
            (
                "loss",
                "decision",
                "arrival",
                "policy_grad",
                "map_grad",
                "correct",
                "active",
                "stops",
                "paired",
                "location",
                "traversal",
                "goal",
                "proposal",
                "landmark",
                "alignment",
            ),
            values,
            strict=True,
        )
    )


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
    # Record only the objectives and sampler in use. The C8 online RL stage
    # and the old independent binary STOP loss are not part of this experiment.
    cfg = c["training"]
    cfg["arrival_weight"] = cfg["online"]["score_weight"]
    for key in (
        "online",
        "auxiliary",
        "distillation_weight",
        "move_smoothing",
        "landmark_lr",
        "backbone_lr",
        "lr",
        "repeat_stop_weight",
        "correction_stop_weight",
        "stop_loss_weight",
        "move_loss_weight",
    ):
        del cfg[key]
    cfg.update(
        max_epochs=EPOCHS,
        min_epochs_before_early_stop=3,
        early_stop_patience=PATIENCE,
        correction_start=1,
        correction_interval=1,
        rates=RATES,
        source="r2r_train",
    )
    write(out / "data/config.json", c)
    routes = {
        split: {
            (s, e["id"]): e["trajectory"] for s, items in groups.items() for e in items
        }
        for split, groups in corpus(c).items()
    }
    train = Dataset(c, "train", "cuda")
    roster = read(C8 / "data/train-episodes.json")
    if (
        train.episodes,
        train.aligned,
        len(routes["train"]),
        len(routes["val_seen"]),
        len(routes["val_unseen"]),
    ) != (10819, 10176, 10819, 778, 1839):
        raise ValueError("R2R roster mismatch")
    evaluator = Evaluation(c, "cuda")
    verify_maps(maps, train, evaluator)
    print("Reproduced exact Nav2 features for 61 train and 11 unseen buildings.")
    with training_rewards(c) as measure:
        expert = annotate(c, train.segments, measure, maps.allowed)
    if expert != {"states": 169239, "repeat": 28078, "early_near": 17346}:
        raise ValueError(f"Unexpected expert supervision {expert}")
    params = groups(net, maps)
    count = sum(
        math.ceil(len(rows) / cfg["segments_per_batch"])
        for rows in train.segments.values()
    )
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
        "demo": expert,
        "aligned": train.aligned,
        "episodes": train.episodes,
        "batches": count,
        "config": c,
    }
    write(out / "setup.json", meta)
    print("preflight", count, "batches", expert, meta["parameters"])
    return c, train, roster, routes, net, maps, evaluator, count


def record(out, filename, row):
    with (out / filename).open("a") as f:
        print(json.dumps(row, allow_nan=False), file=f)


def train_epoch(
    out, train, roster, net, maps, teacher, optimizer, scheduler, epoch, count
):
    cfg = train.c["training"]
    print("training roll-ins", epoch)
    extra, hist = corrections(net, maps, train, epoch)
    with training_rewards(train.c) as measure:
        corrections_seen = annotate(train.c, extra, measure, maps.allowed)
    if hist["labels"] != corrections_seen["states"]:
        raise ValueError("Correction count mismatch")
    print("corrections", epoch, hist, corrections_seen)
    write(out / f"rollins-{epoch:02}.json", dict(hist, **corrections_seen))
    net.train()
    start = time.monotonic()
    totals = Counter()
    audited = set()
    audit_index = random.Random(train.c["seed"] + epoch).randint(
        count // 3, 2 * count // 3
    )
    for i, (m, b) in enumerate(train.batches(training=True, corrections=extra), 1):
        labels = [row["label"] for _, row in b.records]
        recovery = sum(int(y.get("correction", False)) for y in labels)
        kinds = {"demo"}
        if recovery:
            kinds.add("correction")
        if any(y["stop"] and not y.get("repeat_stop") for y in labels):
            kinds.add("stop")
        if any(y["arrival"][0] and not y["stop"] for y in labels):
            kinds.add("early_near")
        if any(not y["stop"] and not y["positive"] for y in labels):
            kinds.add("continue_only")
        check = bool(kinds - audited) or i == audit_index
        metrics = step(
            net, maps, teacher, m, b, cfg, epoch, optimizer, scheduler, check, roster
        )
        totals.update(metrics)
        totals["extra"] += recovery
        totals["states"] += len(labels)
        if check:
            audited.update(kinds)
            record(
                out,
                "audits.jsonl",
                {
                    "epoch": epoch,
                    "batch": i,
                    "scene": b.scene,
                    "cases": sorted(kinds),
                    "random": i == audit_index,
                    "corrections": recovery,
                    "samples": [(eid, x["t"]) for eid, x in b.records],
                    "optimizer_updates": [g["name"] for g in optimizer.param_groups],
                    **metrics,
                },
            )
        if check or i % 100 == 0 or i == count:
            print(
                "epoch",
                epoch,
                "batch",
                i,
                "/",
                count,
                "mean_loss",
                round(totals["loss"] / i, 5),
                "action",
                round(totals["decision"] / i, 5),
                "correct",
                round(totals["correct"] / max(1, totals["active"]), 4),
                "grad_policy",
                round(metrics["policy_grad"], 4),
                "grad_map",
                round(metrics["map_grad"], 4),
                "seconds",
                round(time.monotonic() - start, 1),
                "audited" if check else "",
            )
    if (
        i != count
        or totals["extra"] != hist["labels"]
        or totals["states"] != 169239 + hist["labels"]
        or not {"demo", "stop", "correction", "early_near"} <= audited
    ):
        raise ValueError("Incomplete epoch or missing supervision cases")
    return {
        "steps": i,
        "counts": {
            k: totals[k] for k in ("states", "extra", "active", "correct", "stops")
        },
        "mean": {
            k: totals[k] / i
            for k in totals
            if k not in ("states", "extra", "active", "correct", "stops")
        },
        "seconds": time.monotonic() - start,
    }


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


def fit(out, train, roster, net, maps, evaluator, count, baseline, routes):
    best = None
    seed_all(train.c["seed"])
    optimizer, scheduler = make_optimizer(
        groups(net, maps), train.c["training"], EPOCHS * count
    )
    teacher = MovingTeacher(net, train, threshold=None)
    for epoch in range(1, EPOCHS + 1):
        metrics = train_epoch(
            out, train, roster, net, maps, teacher, optimizer, scheduler, epoch, count
        )
        state = {
            "format": FORMAT,
            "policy": net.state_dict(),
            "maps": maps.state_dict(),
            "epoch": epoch,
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
        if (
            epoch >= train.c["training"]["min_epochs_before_early_stop"]
            and epoch - best["epoch"] >= PATIENCE
        ):
            break
    return best


def verify(out, net, maps, best, evaluator):
    state = load(out / "best.pt")
    epoch = best["epoch"]
    if state["format"] != FORMAT or state["epoch"] != epoch:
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
    with stage(out, "preflight"):
        c, train, roster, routes, net, maps, evaluator, count = setup(out)
        baseline = results(C8 / "nav2/c8_nav2")
        if len(baseline) != 1839 or sum(baseline.values()) != 1188:
            raise ValueError("Missing C8 + Nav2 reference")
    with stage(out, "initial"):
        evaluate(out, net, maps, evaluator, 0, baseline, routes)
    with stage(out, "train"):
        best = fit(out, train, roster, net, maps, evaluator, count, baseline, routes)
    with stage(out, "verify"):
        verify(out, net, maps, best, evaluator)
    with stage(out, "diagnostics"):
        diagnostics(out, c, net, maps, best["epoch"], train, routes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)

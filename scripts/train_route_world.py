"""Full-data route and experience denoising from a verified parent policy."""

import argparse
import copy
import os
import runpy
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch
import keypoint_added_routes as added
import train_joint_endpoints as j
import train_route_adaptation as t
from keypoint_verifier import RouteCritic, fit_selection, matched_walks
from keypoint_direct import direct_plan, direct_sites, prepare_direct, stop_comparison
from keypoint_layers import FlatGraph
from keypoint_ordered import OrderedPolicy, demonstrated_exits
from keypoint_panorama_training import PanoramaTraining, retention
from keypoint_spatial_training import SpatialTraining, WEIGHT
from keypoint_world import AUX_WEIGHT, AlongRoute
from keypoint_yaw import average_stops, map_view, pose_view
from train_route_transfer import record_plan

RATES = {
    "policy": 2.0e-6,
    "language": 3.0e-7,
    "critic": 6.0e-6,
    "map": 2.0e-6,
    "refine": 1.0e-4,
}
MODES = ("A", "B")
ORDERED = "ordered-masked-diffusion"
ARRIVAL_READ = "single-building-frame-relative-arrival"
FRAME_DESCRIPTION = "one aligned graph per forward, local bearings, arrival relative to departure"
ORDERED_CRITIC = "causal-walk-independent-contrasts"
ORDERED_RATES = dict(RATES, policy=1.0e-5, critic=3.0e-5)


class DeparturePolicy(j.JointPolicy):
    """Offer the global prediction alongside the four stochastic routes."""

    stop_comparison = staticmethod(stop_comparison)
    average_frames = False

    def forward(self, encoded, starts, *, frozen=None, words=None):
        # GRPO and supervision use one sampled coordinate system per update.
        # Never change the original policy when replaying the parent checkpoint.
        if (not self.average_frames or getattr(self, "verify_parent", False)
                or self.training or torch.is_grad_enabled()):
            return super().forward(encoded, starts, frozen=frozen, words=words)
        if frozen is None:
            frozen = self.frozen_inputs(encoded, starts)
        state = super().forward(encoded, starts, frozen=frozen, words=words)
        # This cache belongs to this evaluation's encoded building. It cannot
        # survive the next map encoding, optimizer step or checkpoint reload.
        if not hasattr(encoded, "orientations"):
            views = []
            for k in (1, 2, 3):
                view = map_view(encoded.memory, k)
                native, local = self.map_encoder(view)
                views.append(replace(view, native=native, local=local))
            encoded.orientations = views
        logits = [state.destination]
        here, distance, depth, _, mask, rotation = frozen
        for k, view in enumerate(encoded.orientations, 1):
            inputs = (here, distance, depth, state.joint_words, mask, pose_view(rotation, k))
            logits.append(self.read_departure(view, inputs).destination)
        # Keep the four original diffusion draws and their full route contexts.
        # Only the direct proposal and the critic's stop prior use this mixture.
        state.destination = average_stops(logits, direct_sites(state))
        return state

    def supervised_count_logits(self, state):
        """Keep the demonstrated segmentation local to the two length heads.

        The route and destination objectives still update the original map read.
        Executed samples (including policy gradients) use count_logits directly.
        """
        view = copy.copy(state)
        view.task = state.task.detach()
        view.stop = self.empty(view.task[:, 0]).flatten().float()
        return self.count_logits(view)

    def plan(self, state):
        if getattr(self, "verify_parent", False):
            return super().plan(state)
        return direct_plan(state, self.radius)


def verified_parent(parent, old):
    """Resolve a completed run's winning policy, including its learned route model."""
    if old["mode"] == "full":
        run = parent
        continuing = False
    elif old["mode"] == "rotated-direct-and-diffusion" and old["arm"] == parent.name == "B":
        run = parent.parent
        if t.read(run / "select.exit") or t.read(parent / "verify.exit"):
            raise ValueError("Unverified route selection")
        winner = t.read(run / "winner.json")
        best = parent / "joint/best.pt"
        if (winner["winner"] != "B" or Path(winner["preferred_checkpoint"]) != best
                or Path(winner["checkpoint"]) != best or not winner["beats_zero_update"]
                or not winner["beats_parent"]):
            raise ValueError("Must start from the best verified policy")
        continuing = True
    else:
        raise ValueError("Unsupported parent policy")
    if (run / "user-paused.json").exists() or any(
        t.read(run / f"{name}.exit") for name in ("runner", "fit", "verify")
    ):
        raise ValueError("Expected a completed full-network run")
    return continuing


def parent_policy(ctx, parent, extra, policy=j.JointPolicy):
    old = t.read(parent / "config.json")
    continuing = verified_parent(parent, old)
    ordered = policy is OrderedPolicy
    if ordered and (not continuing or (ctx.out / "spatial.json").exists()):
        raise ValueError("Expected the verified B checkpoint without spatial pairs")
    cfg = t.read(ctx.out / "config.json")
    same = (
        "source",
        "tag",
        "snapshot",
        "training",
        "scheduled",
        "batches",
        "seed",
        "matched_groups",
        "novel",
        "candidates",
        "grpo_interval",
    )
    actions = old["original_action_targets" if continuing else "action_targets"]
    if actions != cfg["action_targets"] or any(old[k] != cfg[k] for k in same):
        raise ValueError("Data, schedule or parent changed")
    info = t.read(parent / "joint/summary.json")
    best = parent / "joint/best.pt"
    checkpoint_info = t.file_info(best)
    state = torch.load(best, weights_only=True, mmap=True, map_location="cpu")
    if (
        state["tag"] != info["tag"]
        or info["tag"] != t.read(parent / "joint/selection.json")["best"]
    ):
        raise ValueError("Parent is not the selected checkpoint")
    # Use the historical feature extractor only to authenticate tokenization.
    # The bank stores integer IDs, never hidden states from the older checkpoint.
    net = policy(ctx.c).cuda()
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
    critic = RouteCritic if ordered else j.ranking.EndpointCritic
    net.critic = critic(ctx.c["model"], t.WIDTHS["endpoint"]).cuda()
    if continuing:
        net.navigation.refine = AlongRoute(ctx.c, "B").cuda()
        if not ordered:
            net.average_frames = net.record_coverage = True
    weights = state["weights"].copy()
    if ordered:
        # The initial goal read has exactly one dedicated tensor. Shared node
        # pointers are still used in every reverse step, never for a direct plan.
        weights.pop("condition.weight")
        weights["halt.weight"] = net.halt.weight.detach()
    net.load_state_dict(weights, strict=True)
    net.eval()
    if len(net.lower.transformer_encoder) != 26 or len(net.tail.blocks) != 2:
        raise ValueError("Unexpected language split")
    ctx.ref = info
    ctx.tag = info["tag"]
    ctx.full_reference = parent
    ctx.continuing = continuing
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
        parent_checkpoint=checkpoint_info,
        original_tensors=len(state["weights"]),
        frozen_prefix=sum(p.numel() for p in net.lower.parameters()),
        frozen_reference=cfg.pop("frozen_reference_and_map"),
        updates="independent optimizers, all parameters outside the NeoBERT prefix",
        control=ctx.control,
    )
    if ordered:
        net.training_exits = demonstrated_exits(ctx.data, ctx.maps.memories)
        ctx.walk_pairs = matched_walks(ctx.data, ctx.maps.memories, net.budget)
        print("Verified reciprocal instruction contrasts", len(ctx.walk_pairs), flush=True)
        ctx.expansion = added.AddedRoutes(ctx.catalog, ctx.base, ctx.maps)
        ctx.expansion.encoder = tok, net.lower
        ctx.panorama = PanoramaTraining(ctx)
        ctx.panorama_after = 0
        ctx.panorama_anchor = None
        cfg.update(panorama=ctx.panorama.config, panorama_after=0, panorama_anchor=None)
        ctx.ev.decision = ctx.seen.decision = "rank_five_rolling_prefix_plans_then_execute"
        cfg["policy"].update(credit="all executed horizon, move and STOP decisions")
        cfg.update(
            mode=ORDERED, arm="B", decision=ctx.ev.decision, rates=ORDERED_RATES,
            ordered_read=ARRIVAL_READ, ordered_critic=ORDERED_CRITIC,
            paired_commands=len(ctx.walk_pairs),
            branch_loss="same-origin demonstrated exits on human maps, feasible exits on other maps",
            original_action_targets=ctx.points, inherited_tensors=len(weights)-1,
            removed=["condition.weight"], initialized=["halt.weight"],
            optimizer="fresh AdamW after changing the decoder",
            destination_objective=None, train_candidates="one greedy and four sampled rolling plans",
            extra_train_peaks=0, contrasts=[],
            scoring="full causal STOP on own walks, no parent context on shared walks and reciprocal pairs",
            frame_pool=FRAME_DESCRIPTION,
            reward="executed success on the instruction's own samples",
            map_frames=dict(training="quarter turn map and pose jointly", execution="original frame"),
            catalog=str(ctx.catalog), available=ctx.expansion.counts, cycles=added.CYCLE,
            auxiliary_weight=added.WEIGHT, synthetic_spatial_pairs=0,
            outcome_only="critic, comparison feedback and on-policy rewards without invented actions",
        )
    elif continuing:
        ctx.ev.decision = ctx.seen.decision = old["decision"]
        ctx.spatial = SpatialTraining(ctx.out / "spatial.json", ctx.maps, net, tok)
        spatial = ctx.spatial.summary
        cfg.update({k: old[k] for k in (
            "mode", "map_frames", "destination_objective", "destination_fallback",
            "supervised_count", "arm", "extra_train_peaks", "contrasts", "train_candidates",
        )})
        cfg.update(
            reset=[], experience=checkpoint_info, experience_tag=info["tag"],
            inherited_experience_tensors=len(net.navigation.refine.state_dict()),
            optimizer="fresh AdamW for paired reduced and full map inputs",
            scoring="endpoint calibration and negative log probability of any valid success",
            spatial=dict(summary=spatial, weight=WEIGHT, labels="paired departure and blank diffusion",
                         views=["reduced", "full"], unique_spatial_inputs=spatial["all"]["examples"],
                         batches_per_epoch=ctx.spatial.batches_per_epoch,
                         batching="same scene and task, balanced by pair count",
                         examples_per_epoch=sum(ctx.expected.values())+ctx.spatial.examples_per_epoch),
        )
    t.write(ctx.out / "config.json", cfg)
    print(
        "Strict warm start",
        best,
        ctx.tag,
        checkpoint_info,
        len(weights)-int(ordered),
        "tensors",
        flush=True,
    )
    return net


def selected_experience(previous, parent):
    """Keep the winning experience model and the highest validated common policy."""
    if any(
        t.read(previous / f"{name}.exit")
        for name in ("fit", "verify", "select", "runner")
    ):
        raise ValueError("Unverified A/B comparison")
    record = t.read(previous / "winner.json")
    scores = {
        mode: t.k.validation_rank(t.read(previous / mode / "joint/summary.json")["r2r"])
        for mode in MODES
    }
    winner = max(scores, key=scores.get)
    if (
        record["winner"] != winner
        or Path(record["checkpoint"]) != previous / winner / "joint/best.pt"
        or Path(t.read(previous / "config.json")["initialized_from"])
        != parent / "joint/best.pt"
        or scores[winner]
        > t.k.validation_rank(t.read(parent / "joint/summary.json")["r2r"])
    ):
        raise ValueError(
            "Unexpected selection or parent no longer the best full policy"
        )
    return winner


def inherit_experience(refine, weights):
    """Open the two residual outputs from zero, retaining the learned latent model."""
    prefix = "navigation.refine."
    source = {
        k.removeprefix(prefix): v for k, v in weights.items() if k.startswith(prefix)
    }
    refine.load_state_dict(source, strict=True)
    torch.nn.init.zeros_(refine.delta[-1].weight)
    torch.nn.init.zeros_(refine.direction.weight)
    return len(source) - 2


def make_arm(shared, net, mode, *, previous=None, rates=None):
    ctx = copy.copy(shared)
    ctx.out = shared.out / mode
    ctx.out.mkdir()
    (ctx.out / "user-paused.json").symlink_to("../user-paused.json")
    (ctx.out / "baseline").symlink_to(ctx.full_reference / "joint/best-eval/r2r")
    t.k.seed_all(t.k.SEED)
    if not ctx.continuing:
        net.navigation.refine = AlongRoute(ctx.c, mode).cuda()
    refine = net.navigation.refine
    if previous is not None:
        checkpoint = previous / mode / "joint/best.pt"
        source = torch.load(
            checkpoint, map_location="cpu", mmap=True, weights_only=True
        )
        if source["tag"] != t.read(previous / mode / "joint/summary.json")["tag"]:
            raise ValueError("Wrong experience snapshot")
        inherited = inherit_experience(refine, source["weights"])
        net.average_frames = True
        cfg = t.read(shared.out / "config.json")
        cfg.update(
            mode="rotated-direct-and-diffusion",
            map_frames={
                "training": "one uniform quarter turn per batch, map and body together",
                "execution": "mean of four legal stop distributions, fixed diffusion frame",
                "quarter_turns": [0, 1, 2, 3],
            },
            destination_objective="strongest executable hit vs miss, exclusive coverage",
            destination_fallback="original stop-set likelihood for inseparable pairs",
            supervised_count="empty and positive length heads only, unchanged online policy",
            arm=mode,
            experience=t.file_info(checkpoint),
            inherited_experience_tensors=inherited,
            reset=["delta.1.weight", "direction.weight"],
            experience_tag=source["tag"],
            extra_train_peaks=0,
            contrasts=[],
            train_candidates="direct global choice and four diffusions, own and same task",
            scoring="endpoint calibration and negative log probability of any valid success",
        )
        t.write(shared.out / "config.json", cfg)
        print(
            "Using selected arm",
            mode,
            source["tag"],
            "inherited experience tensors",
            inherited,
            flush=True,
        )
    groups = {
        "language": list(net.tail.parameters()),
        "critic": list(net.critic.parameters()),
        "map": list(net.map_encoder.parameters()),
        "refine": list(refine.parameters()),
    }
    excluded = set(net.lower.parameters())
    if getattr(net, "ordered", False):
        groups["refine"].extend(net.halt.parameters())
    other = excluded.union(*(set(v) for v in groups.values()))
    groups["policy"] = [p for p in net.parameters() if p not in other]
    params = [p for group in groups.values() for p in group]
    if (
        len(params) != len(set(params))
        or set(params) != {p for p in net.parameters() if p.requires_grad}
        or excluded != {p for p in net.parameters() if not p.requires_grad}
    ):
        raise RuntimeError("Missing, duplicated or frozen parameters")
    if rates is None:
        rates = ORDERED_RATES if getattr(net, "ordered", False) else RATES
    opt = torch.optim.AdamW(
        [{"params": v, "name": k, "lr": rates[k]} for k, v in groups.items()],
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
    print("Trainable", mode, sizes, "rates", rates, flush=True)
    return ctx, SimpleNamespace(
        name=mode,
        module=net.eval(),
        opt=opt,
        parts=groups,
        matched_five=ctx.continuing or previous is not None or getattr(net, "ordered", False),
        turn_maps=ctx.continuing or previous is not None or getattr(net, "ordered", False),
        folder=folder,
        rows=[],
        stop=False,
    )


def bind(ctx, arm):
    # A single worker owns the immutable scene tensors. Swap only at an optimizer
    # boundary, never within a gradient, checkpoint recomputation or validation.
    ctx.maps.model = arm.module.map_encoder
    ctx.maps.prepare_frame = getattr(arm.module, "prepare_frame", None)


def audit(root, ctx, folder, dest, reference=None, split="r2r"):
    # Historical trajectories contain node IDs from their own map. Never
    # reinterpret them on the current graph, or use them to build labels.
    if folder == ctx.full_reference / "joint/best-eval":
        from keypoint_world_audit import recorded_reference

        if reference is not None:
            raise ValueError("Historical reference cannot be a new evaluation")
        return recorded_reference(folder, dest, split)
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


def prepare_departures(root, ctx, arm):
    """Measure the change in proposals before learning from shortened routes."""
    ctx.ev.decision = ctx.seen.decision = "rank_four_frame_stop_and_four_diffusion_routes"
    arm.module.verify_parent = False
    # Coverage is retained as a per-candidate diagnostic, never the selected score.
    arm.module.record_coverage = True
    with t.k.stage(ctx.out, "departure"):
        folder = ctx.out / "departure"
        if ctx.continuing:
            folder.mkdir()
            (folder / "r2r").symlink_to("../untrained")
            result = t.read(ctx.out / "untrained.json")
        else:
            result = ctx.ev.run(arm.module, ctx.maps, 0, folder / "r2r")
        report = audit(
            root, ctx, folder, folder / "analysis.json", ctx.out.parent / "control.json"
        )
        if report["success"] != result["counts"]["success"]:
            raise ValueError("Unverified direct proposal control")
        t.write(folder / "summary.json", result)
        ctx.control = max(ctx.control, report["success"])
        print("Direct proposal before training", report, flush=True)
    with t.k.stage(ctx.out, "labels"):
        original = ctx.points
        changes = prepare_direct(ctx, t.k.rxr_fit_pool.jobs, t.write, t.exit_if_paused)
        if ctx.continuing and (
            ctx.points != t.read(ctx.full_reference / "config.json")["action_targets"]
            or t.read(ctx.out / "direct-targets.json") != t.read(ctx.full_reference / "direct-targets.json")
        ):
            raise ValueError("Paired grouping changed demonstration supervision")
        for path in (ctx.out.parent / "config.json", ctx.out / "config.json"):
            cfg = t.read(path)
            cfg.update(
                original_action_targets=original,
                action_targets=ctx.points,
                direct_targets=changes,
                departure_success=report["success"],
                early_stop_control=ctx.control,
                decision=ctx.ev.decision,
            )
            t.write(path, cfg)
        print("Verified route labels", changes, "points", ctx.points, flush=True)


def start(ctx, parent, novel, root, previous=None):
    continuing = t.read(parent / "config.json")["mode"] == "rotated-direct-and-diffusion"
    if continuing and previous is not None:
        raise ValueError("A full route checkpoint cannot be mixed with another experience arm")
    policy = DeparturePolicy if continuing or previous is not None else j.JointPolicy
    if hasattr(ctx, "catalog"):
        policy = OrderedPolicy
    first = parent_policy(ctx, parent, novel, policy)
    if continuing:
        arms = [make_arm(ctx, first, "B")]
    elif previous is None:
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
    else:
        winner = selected_experience(previous, parent)
        arms = [make_arm(ctx, first, winner, previous=previous)]
    baseline = parent / "joint/best-eval"
    counts = audit(root, ctx, baseline, ctx.out / "control.json")
    if counts["success"] != ctx.control:
        raise ValueError("Unverified parent results")
    for current, arm in arms:
        bind(current, arm)
        t.exit_if_paused(current.out)
        with t.k.stage(current.out, "initial"):
            if previous is not None:
                arm.module.verify_parent = True
            initial = current.ev.run(
                arm.module, current.maps, 0, current.out / "untrained"
            )
            if policy is not OrderedPolicy and (t.k.validation_rank(initial) != t.k.validation_rank(
                ctx.ref["r2r"]
            ) or t.plan_outcomes(baseline / "r2r") != t.plan_outcomes(
                current.out / "untrained"
            )):
                raise ValueError(f"{arm.name} did not start at the parent routes")
            t.write(current.out / "untrained.json", initial)
            print(
                "Verified zero-update replay", arm.name, initial["counts"], flush=True
            )
        if policy is OrderedPolicy:
            # Compare the new decoder before training, not a replay of the old direct proposal.
            folder = current.out / "departure"
            folder.mkdir()
            (folder / "r2r").symlink_to("../untrained")
            report = audit(root, current, folder, folder / "analysis.json", ctx.out / "control.json")
            if report["success"] != initial["counts"]["success"]:
                raise ValueError("Incorrect rolling plan replay")
            t.write(folder / "summary.json", initial)
            current.control = report["success"]
            for side in (ctx.out, current.out):
                cfg = t.read(side / "config.json")
                cfg.update(departure_success=current.control, early_stop_control=current.control)
                t.write(side / "config.json", cfg)
            print("Ordered baseline vs parent", report, flush=True)
        elif continuing or previous is not None:
            prepare_departures(root, current, arm)
        t.check_frozen(current)
    return arms


@torch.no_grad()
def calibrate_selection(ctx, net):
    """Use a fixed building-balanced panel of verified human training tasks."""
    panel = {}
    # One regular batch per building and source, excluding small tail
    # batches only from the fit. All tasks still contribute to joint training.
    for b in sorted(ctx.data, key=lambda b: (b.scene, b.source, b.starts[0].eid)):
        if b.source in ("r2r", "rxr") and len(b.starts) >= 9:
            panel.setdefault((b.scene, b.source), b)
    if not panel or any(sc not in ctx.maps.allowed or sc in ctx.maps.unseen for sc, _ in panel):
        raise ValueError("Selection requires verified training scenes only")
    # The graph and weights are constant only during this short calibration.
    # Aggregate examples after generating and scoring the unlabelled walks.
    previous = None
    rows, sources = [], {}
    net.eval()
    for (sc, source), batch in panel.items():
        t.exit_if_paused(ctx.out)
        if sc != previous:
            encoded = j.training_map(ctx, net, sc)
            geometry = t.policy_pair.geometry(ctx, encoded.memory)
            previous = sc
        with torch.autocast("cuda", dtype=torch.bfloat16):
            state = net(encoded, batch.starts)
            groups = net.generate(state, batch.starts, geometry, None)
            logits = net.critic(*net.critic.inputs(state, groups, geometry[1], batch.starts))
        stops = {row["eid"]: set(row["stops"]) for row in batch.rows}
        truth, keep = j.ranking.targets(groups, batch.starts, stops)
        rows.append((logits, truth, keep))
        sources[source] = sources.get(source, 0) + len(groups)
    scores, hits, keep = (torch.cat(xs).cpu() for xs in zip(*rows, strict=True))
    beta, stats = fit_selection(scores, hits, keep)
    net.selection_weights.copy_(beta)
    stats.update(sources=sources, buildings=len({sc for sc, _ in panel}))
    return stats


def paired_epoch(arms, epoch):
    start_time = perf_counter()
    steps, totals = [], {}
    for ctx, arm in arms:
        schedule = None
        if hasattr(ctx, "expansion"):
            schedule = ctx.expansion.plan(epoch, len(ctx.data))
            totals[arm.name] = record_plan(ctx, epoch, schedule)
            reference = t.read(ctx.catalog / "coverage" / f"added-{epoch:02d}.json") if epoch <= 6 else None
            if reference is not None and t.read(ctx.out / f"added-{epoch:02d}.json") != reference:
                raise ValueError("Expansion changed relative to the verified training schedule")
        steps.append(j.train_steps(ctx, arm, epoch, added=schedule))
    results = {}
    for _ in range(len(arms[0][0].data) + 1):
        for (ctx, arm), iterator in zip(arms, steps, strict=True):
            bind(ctx, arm)
            result = next(iterator)
            if getattr(ctx, "graph_cache", None) is not None:
                arm.opt.zero_grad(set_to_none=True)
            if result is not None:
                results[arm.name] = result
    if len(results) != len(arms):
        raise RuntimeError("Inconsistent paired epoch")
    for ctx, arm in arms:
        if getattr(arm.module, "ordered", False):
            bind(ctx, arm)
            start = perf_counter()
            if getattr(getattr(ctx, "objectives", None), "choice_only", False):
                fit = dict(frozen=True, weights=arm.module.selection_weights.tolist())
            else:
                fit = calibrate_selection(ctx, arm.module)
            fit["seconds"] = perf_counter() - start
            results[arm.name]["selection_fit"] = fit
            print("Training-only selection fit", epoch, fit, flush=True)
    elapsed = perf_counter() - start_time
    for name, expected in totals.items():
        if results[name]["added"] != expected:
            raise RuntimeError("Incomplete auxiliary data")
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
        str(Path(__file__).with_name("train_route_world.sh")),
        "--feedback",
        str(folder),
    ]
    subprocess.run(cmd, check=True)


def measure_fit(ctx, arm, dest):
    """Measure the fixed training panel after selection without changing rank."""
    start = perf_counter()
    with torch.inference_mode(), torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        panel = t.k.probes(ctx.c, arm.module.eval(), ctx.maps, ctx.pools.values(), dest / "train")
    metrics = t.read(dest / "train/metrics.json")
    if set(panel) != {"r2r", "rxr"} or set(panel) != set(metrics):
        raise ValueError("Missing training probe split")
    for src, row in panel.items():
        if row["n"] != 1024 or len(metrics[src]) != row["n"] or not set(metrics[src]) <= ctx.train_ids:
            raise ValueError("Training probes outside this training roster")
        row["success_count"] = sum(z["success"] for z in metrics[src].values())
        if abs(row["success_count"] / row["n"] - row["success"]) > 1e-8:
            raise ValueError("Inconsistent training probe count")
    t.check_frozen(ctx)
    t.write(dest / "fit-probes.json", dict(results=panel, seconds=perf_counter()-start))
    print("Fixed training probes", dest.name, panel, flush=True)


def validate_round(root, out, arms, results, epoch):
    summaries = {}
    for ctx, arm in arms:
        t.exit_if_paused(out)
        bind(ctx, arm)
        with t.k.stage(ctx.out, f"r2r-{epoch:02}"):
            stats = results[arm.name]
            stats["revision"] = (getattr(ctx, "update_dir", out) / "revision.txt").read_text().strip()
            if getattr(arm.module, "ordered", False):
                stats["ordered_read"] = ARRIVAL_READ
                stats["ordered_critic"] = ORDERED_CRITIC
                stats["frame_pool"] = t.read(ctx.out / "config.json")["frame_pool"]
                stats["paired_commands"] = len(ctx.walk_pairs)
            if hasattr(ctx, "spatial"):
                stats["spatial_batches"] = ctx.spatial.groups
            if hasattr(ctx, "objective_after"):
                stats["objective_after"] = ctx.objective_after
            t.validate(t.evaluation_context(ctx, arm), arm, epoch, stats)
            row = arm.rows[-1]
            dest = arm.folder / row["tag"]
            report = audit(
                root, ctx, dest, dest / "analysis.json", out / "control.json"
            )
            anchor = getattr(ctx, "panorama_anchor", None)
            if anchor is not None:
                before = t.read(arm.folder / anchor / "analysis.json")["episodes"]
                after = t.read(dest / "analysis.json")["episodes"]
                kept = retention(before, after)
                t.write(dest / "retention.json", dict(reference=anchor, **kept))
                print("Before data expansion", anchor, "vs", row["tag"], kept, flush=True)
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
            if getattr(ctx, "epoch_probes", False):
                measure_fit(ctx, arm, dest)
                summaries[arm.name]["training_panel"] = t.read(dest / "fit-probes.json")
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
    winner = max(scores, key=scores.get)
    weights = out / winner / "joint/best.pt"
    record = {
        "winner": winner,
        "checkpoint": str(weights),
        "rank": scores,
        "criterion": "R2R val_unseen success, SPL, nDTW",
        "beats_parent": scores[winner] > t.k.validation_rank(arms[0][0].ref["r2r"]),
    }
    departure = out / winner / "departure/summary.json"
    if departure.exists():
        unchanged = t.k.validation_rank(t.read(departure))
        improved = scores[winner] > unchanged
        record.update(
            zero_update_rank=unchanged,
            beats_zero_update=improved,
            preferred_checkpoint=str(
                weights if improved else arms[0][0].full_reference / "joint/best.pt"
            ),
        )
    if getattr(arms[0][0], "decision_phase", False) or getattr(arms[0][0], "supervised_extension", False):
        parent = arms[0][0].full_reference / "joint/best.pt"
        if hasattr(arms[0][0], "supervised_checkpoint"):
            record["policy_best"] = str(parent)
        record.update(supervised_best=str(getattr(arms[0][0], "supervised_checkpoint", parent)),
                      preferred_checkpoint=str(weights if record["beats_parent"] else parent))
    t.write(out / "winner.json", record)
    print("Selected", record, flush=True)


def update_dir(out, epoch):
    return out / "epoch-updates" / f"joint-{epoch:02d}"


def check_boundary(out, epoch):
    """Never accept a partially written training epoch or an unverified evaluation."""
    t.exit_if_paused(out)
    for stage in (f"training-{epoch:02d}", f"evaluation-{epoch:02d}", f"B/r2r-{epoch:02d}",
                  f"round-{epoch:02d}/analysis"):
        if t.read(out / f"{stage}.exit") != 0:
            raise ValueError(f"Bad epoch update boundary: {stage}")
    report = t.read(out / f"analysis-{epoch:02d}.json")["B"]
    selected = t.read(out / "B/joint/selection.json")
    if (report["best"] != selected or selected["epochs"] != epoch
            or (out / f"training-{epoch+1:02d}.exit").exists()):
        raise ValueError("Outdated or incomplete update boundary")


def prepare_update(root, parent, out, work):
    """Rebuild immutable inputs separately. Never replay old training steps."""
    old = t.read(out / "config.json")
    ordered = old["mode"] == ORDERED
    marker = "ordered" if ordered else "spatial.json"
    if (old["arm"] != "B" or old["mode"] not in (ORDERED, "rotated-direct-and-diffusion")
            or Path(old["initialized_from"]) != parent / "joint/best.pt"
            or not (work / marker).samefile(out / marker)):
        raise ValueError("Expected the original input corpus and model lineage")
    base, snapshot = Path(old["source"]), Path(old["snapshot"])
    prepared = snapshot.parent / "preflight"
    with t.k.stage(work, "preflight"):
        common = t.setup(base, snapshot, prepared, work, "joint")
        extra = j.prepare(common, prepared)
    with t.k.stage(work, "features"):
        if ordered:
            common.catalog = Path(old["catalog"])
        net = parent_policy(common, parent, extra, OrderedPolicy if ordered else DeparturePolicy)
        ctx, arm = make_arm(common, net, "B")
        bind(ctx, arm)
        net.verify_parent = False
        net.record_coverage = True
        if ctx.ev.decision != old["decision"] or ctx.seen.decision != old["decision"]:
            raise ValueError("Changed execution or validation rule")
        if not ordered:
            prepare_direct(ctx, t.k.rxr_fit_pool.jobs, t.write, t.exit_if_paused)
        for file in ("B/trainable.json", "text-checks.json" if ordered else "B/direct-targets.json"):
            if t.read(work / file) != t.read(out / file):
                raise ValueError(f"Continuation changed {file}")
        cfg = t.read(work / "config.json")
        for key in ("scheduled", "rates", "original_tensors", "frozen_prefix", "seed",
                    "frozen_map", "map_frames", "grpo_interval", "candidates", "batches"):
            if old[key] != cfg[key]:
                raise ValueError(f"Continuation changed {key}")
        if old["action_targets"] != ctx.points or (not ordered and
                cfg["spatial"]["summary"] != old["spatial"]["summary"]):
            raise ValueError("Training targets changed across the boundary")
        if ordered and any(old[k] != cfg[k] for k in ("catalog", "available", "cycles", "removed")):
            raise ValueError("Changed ordered data or weight migration")
        t.check_frozen(ctx)
        ctx.out, arm.folder = out / "B", out / "B/joint"
        ctx.update_dir = work
    return ctx, arm


def resume_update(out, work, epoch, ctx, arm):
    check_boundary(out, epoch)
    cfg = t.read(work / "config.json")
    # A decoder speed update preserves the validated stopping window.
    old = t.read(out / "config.json")
    changed = cfg["mode"] != ORDERED or any(
        cfg.get(k) != old.get(k) for k in ("ordered_read", "ordered_critic", "panorama"))
    options = dict(updated_objective=changed)
    if (work / "from-best.json").is_file():
        restart = t.read(work / "from-best.json")
        if (cfg["mode"] != ORDERED or not changed
                or restart["tag"] != t.read(arm.folder / "best.json")["tag"]):
            raise ValueError("Invalid winner for this training update")
        options["restart"] = restart
    result = j.restore_joint(ctx, arm, epoch, **options)
    last = arm.rows[-1]
    if last["r2r"]["counts"]["success"] != t.read(out / f"analysis-{epoch:02d}.json")["B"]["counts"]["success"]:
        raise ValueError("Mismatched saved evaluation")
    if changed:
        ctx.objective_after = epoch
        if cfg["mode"] == ORDERED:
            ctx.control = max(r["r2r"]["counts"]["success"] for r in arm.rows)
    elif "objective_after" in old:
        ctx.objective_after = old["objective_after"]
    if "panorama" in cfg:
        if old.get("panorama") == cfg["panorama"]:
            ctx.panorama_after, ctx.panorama_anchor = old["panorama_after"], old["panorama_anchor"]
        else:
            ctx.panorama_after = epoch
            ctx.panorama_anchor = t.read(arm.folder / "best.json")["tag"]
            # Checkpoints are published by atomic replacement. Keep the two
            # pre-expansion states without an extra model write.
            for name in ("latest.pt", "best.pt", "best-state.pt"):
                if (arm.folder / name).is_file():
                    (work / ("before-" + name)).hardlink_to(arm.folder / name)
        result.update(panorama=cfg["panorama"], panorama_after=ctx.panorama_after,
                      panorama_anchor=ctx.panorama_anchor)
    result.update(revision=(work / "revision.txt").read_text().strip(),
                  old_revision=last["training"]["revision"], first_epoch=epoch+1,
                  spatial=cfg.get("spatial"), learning_rates={g["name"]: g["lr"] for g in arm.opt.param_groups})
    for name in ("config.json", "B/config.json"):
        before = t.read(out / name)
        t.write(work / Path(name).parent / "prior-config.json", before)
        before.update(optimizer=result.get("optimizer", "continued AdamW, original moments and steps"),
                      active_revision=result["revision"])
        if "restart" in options:
            before["restart"] = options["restart"]
        if "panorama" in cfg:
            before.update(panorama=cfg["panorama"], panorama_after=ctx.panorama_after,
                          panorama_anchor=ctx.panorama_anchor)
        if cfg["mode"] == ORDERED and changed:
            before.update(ordered_read=cfg["ordered_read"], branch_loss=cfg["branch_loss"],
                          objective_after=epoch, early_stop_control=ctx.control)
            for key in ("ordered_critic", "scoring", "paired_commands", "frame_pool"):
                if key in cfg:
                    before[key] = cfg[key]
        elif changed:
            before.update(spatial=cfg.get("spatial"), objective_after=epoch)
        t.write(out / name, before)
    t.write(work / "resumed.json", result)
    print("Continued validated route epoch", result, flush=True)


def apply_pending(root, parent, out, epoch):
    """Re-exec at a validated boundary under the original writer lock and watch."""
    work = update_dir(out, epoch)
    if not (work / "ready.json").exists():
        return
    check_boundary(out, epoch)
    ready = t.read(work / "ready.json")
    if (ready["through"] != epoch or ready["out"] != str(out)
            or ready["revision"] != (work / "revision.txt").read_text().strip()
            or (work / "resumed.json").exists()):
        raise ValueError("Stale route update")
    code = work / "code"
    env = dict(os.environ, PYTHONPATH=str(code) + os.pathsep + os.environ["PYTHONPATH"])
    os.execve(sys.executable, [sys.executable, str(code / "train_route_world.py"),
              str(root), str(parent), str(out), "--after", str(epoch)], env)


def run(root, parent, out, previous=None, after=0, ordered=False):
    if after:
        if after < 0 or previous is not None:
            raise ValueError("Expected a validated joint epoch")
        check_boundary(out, after)
        work = update_dir(out, after)
        ctx, arm = prepare_update(root, parent, out, work)
        resume_update(out, work, after, ctx, arm)
        # Diagnostics must use the snapshot that actually restored the checkpoint.
        active = out / "active-code.path"
        pending = active.with_suffix(".tmp")
        pending.write_text(str(Path(__file__).resolve().parent) + "\n")
        pending.replace(active)
        return train_and_evaluate(root, parent, out, [(ctx, arm)], after)
    cfg = t.read(parent / "config.json")
    base, snapshot = Path(cfg["source"]), Path(cfg["snapshot"])
    prepared = snapshot.parent / "preflight"
    with t.k.stage(out, "preflight"):
        common = t.setup(base, snapshot, prepared, out, "joint")
        extra = j.prepare(common, prepared)
        if ordered:
            common.catalog = root / "runs/v3_research/transfer33"
    with t.k.stage(out, "features"):
        arms = start(common, parent, extra, root, previous)
    train_and_evaluate(root, parent, out, arms, 0)


def replay_arm(out, arm):
    """Use the winning epoch's archived decoder for independent final evaluation."""
    if not getattr(arm.module, "ordered", False):
        return arm
    training = t.read(arm.folder / "best.json")["training"]
    if (training.get("ordered_read") == ARRIVAL_READ
            and training.get("ordered_critic") == ORDERED_CRITIC):
        return arm
    for snapshot in (out, *sorted((out / "epoch-updates").glob("joint-*"))):
        rev = snapshot / "revision.txt"
        if rev.is_file() and rev.read_text().strip() == training["revision"]:
            cls = runpy.run_path(str(snapshot / "code/keypoint_ordered.py"))["OrderedPolicy"]
            replay = copy.copy(arm)
            replay.module = cls.__new__(cls)
            replay.module.__setstate__(arm.module.__getstate__())
            if "selection_fit" not in training:
                replay.module._buffers = arm.module._buffers.copy()
                replay.module._buffers.pop("selection_weights", None)
            if hasattr(arm.module, "critic"):
                # The same weights have different meanings in the old scorer.
                # Do not mutate the active model's shared module dictionary.
                path, name = (("keypoint_verifier.py", "RouteCritic") if training.get("ordered_critic")
                              else ("keypoint_comparison.py", "ArrivalCritic"))
                critic = runpy.run_path(str(snapshot / "code" / path))[name]
                archived = critic.__new__(critic)
                archived.__setstate__(arm.module.critic.__getstate__())
                replay.module._modules = arm.module._modules.copy()
                replay.module.critic = archived
            return replay
    raise ValueError("Missing selected decoder snapshot")


def train_and_evaluate(root, parent, out, arms, epoch):
    with t.k.stage(out, "fit"):
        active = arms
        while active:
            t.exit_if_paused(out)
            epoch += 1
            with t.k.stage(out, f"training-{epoch:02}"):
                stats = paired_epoch(active, epoch)
            with t.k.stage(out, f"evaluation-{epoch:02}"):
                validate_round(root, out, active, stats, epoch)
            feedback(out, epoch)
            if not t.human_data(arms[0][0]):
                apply_pending(root, parent, out, epoch)
            active = [(ctx, arm) for ctx, arm in active if not arm.stop]
    verify_and_select(root, parent, out, arms)


def verify_and_select(root, parent, out, arms):
    with t.k.stage(out, "verify"):
        for ctx, arm in arms:
            t.exit_if_paused(out)
            with t.k.stage(ctx.out, "verify"):
                replay = replay_arm(out, arm)
                bind(ctx, replay)
                if t.human_data(ctx):
                    ctx.net = replay.module
                t.finish(t.evaluation_context(ctx, replay), replay)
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
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--after", type=int, default=0)
    parser.add_argument("--ordered", action="store_true")
    run(**vars(parser.parse_args()))

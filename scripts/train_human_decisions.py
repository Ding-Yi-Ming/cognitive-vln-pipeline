"""Use a verified winner, keeping the label roster separate from the model source."""

import argparse
import gzip
import json
from pathlib import Path

import torch

import keypoint_decisions as decisions
import train_human_ordered as human
from train_human_ordered import t, world


RATES = dict(world.ORDERED_RATES, refine=1.e-5)
ARCHIVE = "map_point_policy_joint_iteration_46_ordered"
# Single-map validation keeps the same 32-start groups as the full policy.
# The larger val_seen graphs exceed the 6.34 GiB training-only allowance.
CRITIC_MEMORY_FRACTION = .15


def selected_parent(parent, *, archive=False):
    """Must run before loading any training data, CUDA model or optimizer."""
    run = parent.parent
    # A completed experiment can be read as a checkpoint archive while its
    # later, cancelled continuation stays paused. Never resume that worker.
    if parent.name != "B" or (archive and run.name != ARCHIVE):
        raise ValueError("Unexpected checkpoint archive")
    if not archive and (run/"user-paused.json").exists():
        raise ValueError("Expected active supervised parent B")
    for stage in ("runner", "preflight", "features", "fit", "verify", "B/verify", "select"):
        marker = run/f"{stage}.exit"
        if not marker.is_file() or t.read(marker) != 0:
            raise ValueError(f"Supervised stage {stage} has not completed successfully")
    cfg = t.read(run/"config.json")
    if archive:
        if cfg["mode"] != world.ORDERED or cfg["arm"] != "B":
            raise ValueError("Expected ordered diffusion archive B")
    elif (cfg["mode"] != "human-supervised-ordered" or cfg["grpo"] or cfg["dagger"]
            or cfg["expansion"] or cfg["unique_instructions"] != 30554
            or cfg["ordered_read"] != world.ARRIVAL_READ):
        raise ValueError("Expected complete human supervision and single-map execution")
    folder = parent/"joint"
    rows = [json.loads(s) for s in (folder/"epochs.jsonl").read_text().splitlines()]
    selection, winner = t.read(folder/"selection.json"), t.read(run/"winner.json")
    if not selection["stop"] or selection["epochs"] != len(rows) or not rows:
        raise ValueError("The supervised run has not reached its stopping condition")
    for i, row in enumerate(rows, 1):
        train = row["training"]
        if row["tag"] != f"joint-{i:02}" or row["r2r"]["episodes"] != 1839:
            raise ValueError("Incomplete validation")
        if archive:
            continue
        if (train["examples"] != cfg["scheduled"] or train["policy_gradient_batches"]
                or train["points"] != cfg["action_targets"] or train["batches"] != cfg["batches"]
                or train["added"] or any(s.get("decisions") for s in train["proposals"].values())):
            raise ValueError("Incomplete epoch, extra data or non-supervised updates")
    selected = max(rows, key=lambda row: t.k.validation_rank(row["r2r"]))
    summary = t.read(folder/"summary.json")
    if archive:
        replay = t.read(folder/"best-eval/r2r/rollout.json")
        if (selected["tag"] != "joint-07" or selected["r2r"]["counts"]["success"] != 1217
                or t.k.validation_rank(replay) != t.k.validation_rank(selected["r2r"])):
            raise ValueError("Expected group 46 epoch 7 with verified replay")
    if (winner["winner"] != parent.name or Path(winner["checkpoint"]) != folder/"best.pt"
            or selected["tag"] != selection["best"] or selected["tag"] != summary["tag"]
            or selected["tag"] != t.read(folder/"best-eval/checkpoint.json")["tag"]
            or selected != t.read(folder/"best.json") or selected["r2r"] != summary["r2r"]):
        raise ValueError("Selected checkpoint disagrees with full validation or independent replay")
    return cfg, summary


def restore_selected(ctx, arm, parent, summary, *, fresh=False):
    """Never pair selected weights with optimizer moments from another epoch."""
    folder = parent/"joint"
    def load(name):
        checkpoint = torch.load(folder/name, map_location="cpu", weights_only=True, mmap=True)
        if checkpoint["tag"] != summary["tag"]:
            raise ValueError(f"Wrong selected epoch in {name}")
        return checkpoint
    best = load("best.pt")
    weights = best["weights"]
    if fresh:
        if arm.opt.state or not isinstance(arm.opt, torch.optim.AdamW):
            raise ValueError("Controls require a fresh AdamW")
    else:
        saved = load("best-state.pt")
        if (weights.keys() != saved["weights"].keys() or
                any(not torch.equal(p, saved["weights"][name]) for name, p in weights.items())):
            raise ValueError("Best model and optimizer snapshot disagree")
        groups = saved["optimizer"]["param_groups"]
        expected = arm.opt.state_dict()["param_groups"]
        if (len(groups) != len(expected) or
                any(a["name"] != b["name"] or a["params"] != b["params"] for a, b in zip(groups, expected))):
            raise ValueError("Different optimizer layout")
        # Only the human-supervised winner started from public NeoBERT.
        # Archive controls inherit a previously fine-tuned prefix. Its
        # immutable reference is the selected checkpoint after strict load.
        for key, p in arm.module.lower.state_dict().items():
            if not torch.equal(p.cpu(), weights["lower."+key]):
                raise ValueError("Unexpected change to frozen text prefix")
    if weights.keys() != arm.module.state_dict().keys():
        raise ValueError("Incomplete selected model")
    arm.module.load_state_dict(weights, strict=True)
    if fresh:
        if any(p.requires_grad or p.grad is not None for p in arm.module.lower.parameters()):
            raise ValueError("Expected frozen inherited text prefix")
        if any(not torch.equal(p.cpu(), weights[k]) for k, p in arm.module.state_dict().items()):
            raise ValueError("Archive weights changed on import")
    else:
        arm.opt.load_state_dict(saved["optimizer"])
    for g in arm.opt.param_groups:
        g["lr"] = RATES[g["name"]]
        if not fresh and not any(arm.opt.state[p].get("step", 0) > 0 for p in g["params"]):
            raise ValueError(f"No optimized parameters for {g['name']}")
    del arm.lr_schedule
    ctx.frozen = [(p, p._version) for p in arm.module.lower.parameters()]
    t.check_frozen(ctx)
    return dict(tag=best["tag"], initialized_from=str(folder/"best.pt"),
                inherited_tensors=len(weights), optimizer_from=None if fresh else str(folder/"best-state.pt"),
                optimizer_states=len(arm.opt.state), rates=RATES)


def isolate_critic(ctx, arm):
    """Leave the selected AdamW moments intact, without stepping other parameters."""
    net = arm.module.eval()
    net.requires_grad_(False)
    net.critic.requires_grad_(True)
    trainable = {p for p in net.parameters() if p.requires_grad}
    if not trainable or trainable != set(arm.parts["critic"]):
        raise ValueError("Wrong trainable verifier parameters")
    ctx.frozen = [(p, p._version) for p in net.parameters() if not p.requires_grad]
    t.check_frozen(ctx)
    return {name: sum(p.numel() for p in group if p.requires_grad)
            for name, group in arm.parts.items()}


def proposals(folder):
    rows = {}
    with gzip.open(folder/"trajectories.jsonl.gz", "rt") as stream:
        for row in map(json.loads, stream):
            key = row["scene"], row["episode"]
            if key in rows:
                raise ValueError("Duplicate proposal group")
            if row["status"] == "NO_ATTACHMENT":
                rows[key] = None
            else:
                ranking = row["ranking"]
                if len(ranking["options"]) != 5 or len(ranking["complete"]) != 5:
                    raise ValueError("Incomplete proposal group")
                rows[key] = (row["nodes"][0], ranking["options"], ranking["complete"])
    return rows


@torch.no_grad()
def critic_reference(root, ctx, arm):
    """Cross verifier weights with calibration, always using the same five proposals."""
    world.bind(ctx, arm)
    net = arm.module.eval()
    original = net.selection_weights.clone()
    zero = ctx.out/"zero-update"
    zero.mkdir()
    start = zero/"r2r"
    torch.cuda.reset_peak_memory_stats()
    if ctx.ref["training"]["ordered_read"] == world.ARRIVAL_READ:
        start.symlink_to(ctx.full_reference/"joint/best-eval/r2r")
    else:
        # A winner from before the change of frames needs a zero-update
        # single-map reference. Never credit a frame switch to the verifier.
        ctx.ev.run(net, ctx.maps, 0, start)
    for split in ("r2r", "val_seen", "rxr-en"):
        t.exit_if_paused(ctx.out)
        if split == "val_seen":
            ctx.seen.run(net, ctx.maps, 0, zero/split)
        elif split == "rxr-en":
            t.k.c8_rxr_validation.validate(ctx.c, net, ctx.maps, ctx.ev, 0, zero/split)
        result = world.audit(root, ctx, zero, zero/f"analysis-{split}.json", split=split)
        print("Single-map zero-update", split, result, "peak GiB",
              round(torch.cuda.max_memory_allocated() / 2**30, 2), flush=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    panel = world.calibrate_selection(ctx, net)
    recalibrated = ctx.out/"calibration-only"
    if torch.equal(original, net.selection_weights):
        recalibrated.symlink_to(start)
    else:
        ctx.ev.run(net, ctx.maps, 0, recalibrated)
    net.selection_weights.copy_(original)
    result = dict(inherited=original.tolist(), calibration=panel,
                  frame_change=t.compare(ctx.out/"baseline", start),
                  calibration_only=t.compare(start, recalibrated))
    t.write(ctx.out/"reference.json", result)
    print("Isolated verifier baseline", result, flush=True)


@torch.no_grad()
def critic_comparison(ctx, arm, parent):
    net = arm.module.eval()
    previous = torch.load(parent/"joint/best.pt", map_location="cpu", weights_only=True, mmap=True)["weights"]
    for k, p in net.state_dict().items():
        if k != "selection_weights" and not k.startswith("critic.") and not torch.equal(p.cpu(), previous[k]):
            raise ValueError(f"Verifier changed upstream weight {k}")
    learned = arm.folder/"best-eval/r2r"
    fixed = ctx.out/"fixed-calibration"
    fitted = net.selection_weights.clone()
    try:
        net.selection_weights.copy_(previous["selection_weights"])
        ctx.ev.run(net, ctx.maps, 0, fixed)
    finally:
        net.selection_weights.copy_(fitted)
    start, calibrated = ctx.out/"zero-update/r2r", ctx.out/"calibration-only"
    reference = proposals(start)
    if len(reference) != 1839 or any(proposals(p) != reference for p in (calibrated, fixed, learned)):
        raise ValueError("Proposals changed in the frozen verifier comparison")
    changes = dict(identical_proposals=len(reference), verifier_only=t.compare(start, fixed),
                   verifier_with_refit=t.compare(calibrated, learned), refit_after=t.compare(fixed, learned),
                   total=t.compare(start, learned))
    t.write(ctx.out/"critic-comparison.json", changes)
    print("Matched verifier changes", changes, flush=True)


def paired_effect(reference, candidate, size):
    """Separate coverage changes from choices on questions solvable by both."""
    labels = {"success", "misrank", "no_hit", "unattached"}
    if (reference.keys() != candidate.keys() or len(reference) != size
            or not (set(reference.values()) | set(candidate.values())).issubset(labels)):
        raise ValueError("Mismatched evaluation episodes")
    pairs = [(a, candidate[i]) for i, a in reference.items()]
    available = {"success", "misrank"}
    if any((a == "unattached") != (b == "unattached") for a, b in pairs):
        raise ValueError("Start attachment changed")
    return dict(n=size, success=sum(b == "success" for a, b in pairs),
                reference=sum(a == "success" for a, b in pairs),
                won=sum(a != "success" and b == "success" for a, b in pairs),
                lost=sum(a == "success" and b != "success" for a, b in pairs),
                coverage_gain=sum(a not in available and b in available for a, b in pairs),
                coverage_loss=sum(a in available and b not in available for a, b in pairs),
                both_covered=sum(a in available and b in available for a, b in pairs),
                recovered=sum(a == "misrank" and b == "success" for a, b in pairs),
                misranked=sum(a == "success" and b == "misrank" for a, b in pairs))


def compare_trial(out, objective):
    folder = out/"B/joint"
    trial = t.read(folder/"summary.json")
    train = trial["training"]
    cfg = t.read(out/"config.json")
    if (cfg["objective"] != objective or trial["tag"] != "joint-01" or train["examples"] != cfg["scheduled"]
            or train["batches"] != cfg["batches"] or train["points"] != cfg["action_targets"]
            or train["added"] or (not cfg["grpo"] and train["policy_gradient_batches"])):
        raise ValueError("Incomplete or contaminated control run")
    comparisons = {}
    # Each policy starts from the same archive. Compare completed policies
    # directly without attributing their shared supervision to either method.
    control = out.parent/"dagger"
    paired = objective == "grpo" and (control/"comparison.exit").is_file()
    if paired:
        previous = t.read(control/"B/joint/summary.json")["training"]
        if (t.read(control/"comparison.exit") or t.read(control/"inherited.json") != t.read(out/"inherited.json")
                or any(train[k] != previous[k] for k in ("draw_epoch", "rates", "batches_by_quarter_turn",
                                                        "examples", "points", "batches", "revision"))):
            raise ValueError("Unmatched supervision or initialization")
        def samples(folder):
            with (folder/"B/audits.jsonl").open() as src:
                return [(r["step"], r["seed"], r["source"], r["ids"]) for r in map(json.loads, src)]
        trace = samples(out)
        if not trace or trace != samples(control):
            raise ValueError("Different sampled training batches or seeds")
    for split, n in (("r2r", 1839), ("val_seen", 778), ("rxr-en", 3669)):
        if split == "r2r":
            analysis = Path("joint-01/analysis.json")
            reference = out/"control.json"
        else:
            analysis = Path(f"best-eval/analysis-{split}.json")
            reference = folder/f"best-eval/parent-{split}.json"
        actual = t.read(folder/analysis)["episodes"]
        zero = t.read(out.parent/"critic/B/zero-update"/f"analysis-{split}.json")["episodes"]
        result = {"vs_archive": paired_effect(t.read(reference)["episodes"], actual, n),
                  "vs_zero_update": paired_effect(zero, actual, n)}
        if paired:
            baseline = t.read(control/"B/joint"/analysis)["episodes"]
            result["vs_dagger"] = paired_effect(baseline, actual, n)
        comparisons[split] = result
    t.write(out/"comparison.json", comparisons)
    print("Compared", objective, comparisons, flush=True)


def run(root, parent, out, objective="joint", roster_run=None):
    objectives = decisions.OBJECTIVES[objective]
    trial = objective != "joint"
    if trial:
        if (roster_run is None or parent != root/"runs"/ARCHIVE/"B"
                or roster_run == parent.parent or (roster_run/"user-paused.json").exists()):
            raise ValueError("Independent controls require the group 46 archive and a separate roster")
        # The roster provides inputs and the scheduling gate, never the weights.
        old = t.read(roster_run/"config.json")
        if (old["mode"] != "human-supervised-ordered" or old["unique_instructions"] != 30554
                or Path(old["reference_metrics"]) != parent/"joint/summary.json"):
            raise ValueError("Unexpected human roster or reference")
        if not objectives.critic_only:
            selected_parent(roster_run/"B")
        _, summary = selected_parent(parent, archive=True)
    else:
        if roster_run is not None:
            raise ValueError("Separate rosters are only for independent controls")
        old, summary = selected_parent(parent)
        roster_run = parent.parent
    t.exit_if_paused(out)
    print("Selected checkpoint", parent, summary["tag"], summary["r2r"]["counts"], flush=True)
    if objectives.critic_only:
        # The isolated verifier can run alongside the supervised trainer.
        # Bound its footprint, including the frozen text cache.
        torch.cuda.set_per_process_memory_fraction(CRITIC_MEMORY_FRACTION)
        limit = torch.cuda.get_device_properties(0).total_memory * CRITIC_MEMORY_FRACTION
        print("Verifier allocator limit GiB", round(limit / 2**30, 2), flush=True)
    source = Path(old["reference_metrics"]).parents[1]
    ctx, arm = human.make_training_arm(root, source, out, check_control=False)
    with t.k.stage(out, "inherit"):
        human.verify_inputs(roster_run, out)
        ctx.full_reference, ctx.ref, ctx.tag = parent, summary, summary["tag"]
        (ctx.out/"baseline").unlink()
        (ctx.out/"baseline").symlink_to(parent/"joint/best-eval/r2r")
        baseline = world.audit(root, ctx, parent/"joint/best-eval", out/"control.json")
        ctx.control = summary["r2r"]["counts"]["success"]
        if baseline["success"] != ctx.control:
            raise ValueError("Incorrect control replay")
        restored = restore_selected(ctx, arm, parent, summary, fresh=trial)
        ctx.train_ids = {s.eid for b in ctx.data for s in b.starts}
        if len(ctx.train_ids) != old["unique_instructions"]:
            raise ValueError("Repeated training ID")
        ctx.supervised_only, ctx.decision_phase = False, True
        ctx.objectives = objectives
        if trial:
            ctx.end_epoch = 1
            ctx.draw_offset = int(summary["tag"].split("-")[1])
        if objectives.critic_only:
            ctx.prefix_cache = world.j.FrozenPrefixCache(limit=0)
            t.write(ctx.out/"trainable.json", isolate_critic(ctx, arm))
        for folder in (out, ctx.out):
            cfg = t.read(folder/"config.json")
            cfg.update(restored, mode="human-decision-continuation", objective=objective,
                       dagger=objectives.dagger, grpo=objectives.grpo, critic_only=objectives.critic_only,
                       hard_pairs=objectives.hard_pairs, end_epoch=ctx.end_epoch,
                       draw_offset=getattr(ctx, "draw_offset", 0),
                       reference_metrics=str(parent/"joint/summary.json"),
                       roster_run=str(roster_run),
                       navigation_initialization=("group 46 selected weights, fresh AdamW" if trial
                                                  else "selected human-supervised weights and AdamW"),
                       warmup_batches=0, decay_epochs=None,
                       online_policy_weight=decisions.GRPO_WEIGHT if objectives.grpo else 0.,
                       dagger_weight=decisions.DAGGER_WEIGHT if objectives.dagger else 0.,
                       hard_pair_weight=decisions.HARD_WEIGHT if objectives.hard_pairs else 0.,
                       branches=decisions.BRANCHES if objectives.grpo else 0,
                       continuations=decisions.CONTINUATIONS if objectives.grpo else 0,
                       max_forks=decisions.FORKS if objectives.grpo else 0,
                       interval=decisions.INTERVAL if objectives.grpo else 0,
                       supervision_retained=not objectives.critic_only,
                       decision_source="online, train only, supervised demonstration or verified continuation",
                       reward="signed final success per independent continuation, credited only at fork"
                              if objectives.grpo else None)
            if objectives.critic_only:
                cfg.update(trainable_language="none", critic_feedback_weight=0., action_targets=0,
                           frozen_map=sum(p.numel() for p in arm.module.map_encoder.parameters()),
                           rates={"critic": RATES["critic"]}, event_loss_weight=0.)
            t.write(folder/"config.json", cfg)
        t.write(out/"inherited.json", restored)
        print("Verified winner, initializing", objective, restored, flush=True)
        if objectives.critic_only:
            critic_reference(root, ctx, arm)
    world.train_and_evaluate(root, parent, out, [(ctx, arm)], 0)
    if objectives.critic_only:
        with t.k.stage(out, "fixed-candidates"):
            critic_comparison(ctx, arm, parent)
    if objective != "joint":
        with t.k.stage(out, "comparison"):
            compare_trial(out, objective)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--objective", choices=decisions.OBJECTIVES, default="joint")
    parser.add_argument("--roster-run", type=Path)
    run(**vars(parser.parse_args()))

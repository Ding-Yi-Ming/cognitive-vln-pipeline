"""Use a verified winner, keeping the label roster separate from the model source."""

import argparse
import copy
import gzip
import json
import shutil
from collections import OrderedDict
from contextlib import ExitStack
from pathlib import Path

import torch

import keypoint_decisions as decisions
import keypoint_paired as paired
from keypoint_masking import DescriptionSampler
import train_human_ordered as human
from train_human_ordered import t, world


RATES = dict(world.ORDERED_RATES, refine=1.e-5)
ARCHIVE = "map_point_policy_joint_iteration_46_ordered"
CONTROLS = ("dagger", "grpo", "critic")
REFINEMENTS = ("critic-choice", "dagger-selected", "dagger-arrival", "grpo-paired")
SUPERVISED_RUNS = ("supervised", "masked")
CONTINUATIONS = (*SUPERVISED_RUNS, "dagger", "grpo", "grpo-stop", "grpo-peer", *REFINEMENTS)
EXTRA_SUPERVISED_EPOCHS = 4
CONTROL_MEMORY_FRACTION = .175


def selected_parent(parent, *, archive=False, policy=False, scored=False, masked=False):
    """Must run before loading any training data, CUDA model or optimizer."""
    run = parent.parent
    if sum((archive, policy, scored, masked)) > 1:
        raise ValueError("Incompatible checkpoint sources")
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
    if not archive and cfg["unique_instructions"] != sum(cfg["scheduled"].values()):
        raise ValueError("Inconsistent training roster")
    if archive:
        if cfg["mode"] != world.ORDERED or cfg["arm"] != "B":
            raise ValueError("Expected ordered diffusion archive B")
    elif masked:
        if (cfg["mode"] != "human-supervised-extension" or cfg["objective"] != "masked"
                or cfg["grpo"] or cfg["dagger"] or cfg["critic_only"] or cfg["expansion"]
                or not cfg["supervision_retained"]
                or cfg["ordered_read"] != world.ARRIVAL_READ or cfg["rates"] != RATES
                or (run/"decision-phase").read_text().strip() != "masked"):
            raise ValueError("Expected verified masked supervision")
    elif scored:
        if (cfg["mode"] != "human-decision-continuation" or cfg["objective"] != "critic-choice"
                or cfg["grpo"] or cfg["dagger"] or not cfg["critic_only"] or not cfg["fixed_calibration"]
                or cfg["supervision_retained"] or cfg["expansion"] or cfg["action_targets"]
                or cfg["ordered_read"] != world.ARRIVAL_READ
                or (run/"decision-phase").read_text().strip() != cfg["objective"]
                or t.read(run/"fixed-candidates.exit") != 0
                or t.read(parent/"critic-comparison.json")["identical_proposals"] != 1839):
            raise ValueError("Expected verified frozen-policy critic training")
    elif policy:
        if (cfg["mode"] != "human-decision-continuation" or not cfg["grpo"] or cfg["dagger"]
                or cfg["objective"] not in decisions.OBJECTIVES
                or not decisions.OBJECTIVES[cfg["objective"]].grpo
                or cfg["critic_only"] or not cfg["supervision_retained"] or cfg["expansion"]
                or cfg["ordered_read"] != world.ARRIVAL_READ
                or (run/"decision-phase").read_text().strip() != cfg["objective"]):
            raise ValueError("Expected a complete GRPO continuation with human supervision")
    elif (cfg["mode"] != "human-supervised-ordered" or cfg["grpo"] or cfg["dagger"]
            or cfg["expansion"]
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
        if (train["examples"] != cfg["scheduled"] or train["points"] != cfg["action_targets"]
                or train["batches"] != cfg["batches"] or train["added"]):
            raise ValueError("Incomplete epoch or extra data")
        if scored:
            updates = sum(s["decisions"].get("choice_updates", 0) for s in train["proposals"].values())
            if (not updates or train["policy_gradient_batches"] or not train["selection_fit"]["frozen"]
                    or train["draw_epoch"] != cfg["draw_offset"] + i):
                raise ValueError("Unverified critic updates")
        elif policy:
            updates = sum(s["decisions"].get("gradient_batches", 0) for s in train["proposals"].values())
            if (not updates or train["policy_gradient_batches"] != updates
                    or train["draw_epoch"] != cfg["draw_offset"] + i):
                raise ValueError("Missing policy updates or inconsistent draw schedule")
        elif train["policy_gradient_batches"] or any(s.get("decisions") for s in train["proposals"].values()):
            raise ValueError("Unexpected non-supervised updates")
        if masked and (train["draw_epoch"] != cfg["draw_offset"] + i or train["rates"] != RATES):
            raise ValueError("Inconsistent masking draw or optimizer schedule")
    selected = max(rows, key=lambda row: t.k.validation_rank(row["r2r"]))
    summary = t.read(folder/"summary.json")
    if (policy or scored or masked) and t.k.validation_rank(t.read(folder/"best-eval/r2r/rollout.json")) != t.k.validation_rank(selected["r2r"]):
        raise ValueError("Policy replay disagrees with its selected epoch")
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


def continuation_source(parent, *, masked=False):
    """Load the verified continuation and the original run's immutable inputs."""
    run = parent.parent
    roster = run.parent
    old, supervised = selected_parent(roster/"B")
    cfg, summary = selected_parent(parent, policy=not masked, masked=masked)
    if (Path(cfg["roster_run"]) != roster or Path(cfg["initialized_from"]) != roster/"B/joint/best.pt"
            or Path(cfg["optimizer_from"]) != roster/"B/joint/best-state.pt"
            or cfg["tag"] != supervised["tag"] or cfg["scheduled"] != old["scheduled"]
            or cfg["action_targets"] != old["action_targets"] or cfg["batches"] != old["batches"]):
        raise ValueError("Policy does not descend from this supervised winner")
    if masked and (cfg["draw_offset"] != draw_epoch(supervised)
                   or cfg["end_epoch"] != 1 or summary["tag"] != "joint-01"):
        raise ValueError("Expected the completed first masking epoch")
    for name in ("roster.json", "text-checks.json", "B/trainable.json"):
        if t.read(roster/name) != t.read(run/name):
            raise ValueError(f"Policy input mismatch in {name}")
    return old, summary, roster


def arrival_source(parent):
    """Resume the winning scorer together with the policy it actually scored."""
    run = parent.parent
    policy = run.parent / "B"
    old, base, roster = continuation_source(policy)
    cfg, summary = selected_parent(parent, scored=True)
    winner = t.read(run/"winner.json")
    if (Path(cfg["roster_run"]) != roster or cfg["scheduled"] != old["scheduled"]
            or cfg["batches"] != old["batches"] or cfg["tag"] != base["tag"]
            or Path(cfg["initialized_from"]) != policy/"joint/best.pt"
            or Path(cfg["optimizer_from"]) != policy/"joint/best-state.pt"
            or cfg["draw_offset"] != base["training"]["draw_epoch"]
            or not winner["beats_parent"] or Path(winner["preferred_checkpoint"]) != parent/"joint/best.pt"
            or t.k.validation_rank(summary["r2r"]) <= t.k.validation_rank(base["r2r"])):
        raise ValueError("Expected the verified winning scorer on its own GRPO policy")
    for name in ("roster.json", "text-checks.json"):
        if t.read(roster/name) != t.read(run/name):
            raise ValueError(f"Scorer input mismatch in {name}")
    return old, summary, roster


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
    if (ctx.ref["training"]["ordered_read"] == world.ARRIVAL_READ
            and Path(t.read(ctx.full_reference / "config.json")["source"]) == ctx.base):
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
    if ctx.objectives.choice_only:
        if not torch.equal(fitted.cpu(), previous["selection_weights"]):
            raise ValueError("Selection weights changed in the isolated trial")
        fixed = learned
    else:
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


def sources(root, parent, roster_run, *, trial):
    if trial:
        if (roster_run is None or parent != root/"runs"/ARCHIVE/"B"
                or roster_run == parent.parent or (roster_run/"user-paused.json").exists()):
            raise ValueError("Independent controls require the group 46 archive and a separate roster")
        # This run supplies immutable inputs only. Its current epoch, weights
        # and eventual winner have no bearing on an archive comparison.
        old = t.read(roster_run/"config.json")
        if (old["mode"] != "human-supervised-ordered" or old["unique_instructions"] != sum(old["scheduled"].values())
                or Path(old["reference_metrics"]) != parent/"joint/summary.json"):
            raise ValueError("Unexpected human roster or reference")
        _, summary = selected_parent(parent, archive=True)
    else:
        if roster_run is not None:
            raise ValueError("Separate rosters are only for independent controls")
        old, summary = selected_parent(parent)
        roster_run = parent.parent
    return old, summary, roster_run


def draw_epoch(summary):
    return int(summary["training"].get("draw_epoch", summary["tag"].split("-")[1]))


def initialize_trial(root, parent, out, objective, roster_run, old, summary, ctx, arm, prior=None,
                     *, from_supervised=False):
    supervised = objective in SUPERVISED_RUNS
    objectives = decisions.SUPERVISED if supervised else decisions.OBJECTIVES[objective]
    trial = not from_supervised
    if supervised and trial:
        raise ValueError("Additional supervision requires the selected supervised optimizer")
    after_policy = (from_supervised and objectives.choice_only and roster_run == parent.parent.parent
                    and (parent.parent/"decision-phase").is_file())
    after_score = (from_supervised and objectives.arrivals and roster_run == parent.parent.parent.parent
                   and (parent.parent/"decision-phase").is_file())
    after_mask = (from_supervised and objective in SUPERVISED_RUNS and roster_run == parent.parent.parent
                  and (parent.parent/"decision-phase").is_file())
    if from_supervised and ((roster_run != parent.parent and not (after_policy or after_score or after_mask)) or prior is not None
                            or (objectives.critic_only and not objectives.choice_only)):
        raise ValueError("Continuation requires the selected policy's own data and optimizer")
    t.exit_if_paused(out)
    print("Selected checkpoint", parent, summary["tag"], summary["r2r"]["counts"], flush=True)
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
        ctx.supervised_only, ctx.decision_phase = supervised, not supervised
        ctx.supervised_extension = supervised
        ctx.objectives = objectives
        # Restart validation history but keep draws aligned to the winning checkpoint.
        ctx.draw_offset = draw_epoch(summary)
        if trial or objective in REFINEMENTS:
            ctx.end_epoch = 1
        if supervised:
            ctx.end_epoch = 1 if after_mask or objective == "masked" else EXTRA_SUPERVISED_EPOCHS
            if objective == "masked":
                ctx.description_sampler = DescriptionSampler(ctx.maps.memories, len(ctx.data))
        if objectives.paired:
            ctx.reference_critic = copy.deepcopy(arm.module.critic).eval().requires_grad_(False)
        if supervised or objectives.paired:
            ctx.epoch_probes = True
            ctx.graph_cache = GraphCache(limit=9 * 2**30)
            ctx.prefix_cache = world.j.FrozenPrefixCache(limit=6 * 2**30)
        if objectives.critic_only:
            if objectives.choice_only:
                ctx.reference_critic = copy.deepcopy(arm.module.critic).eval().requires_grad_(False)
            else:
                ctx.prefix_cache = world.j.FrozenPrefixCache(limit=0)
            t.write(ctx.out/"trainable.json", isolate_critic(ctx, arm))
        for folder in (out, ctx.out):
            cfg = t.read(folder/"config.json")
            cfg.update(restored, mode=("human-supervised-extension" if supervised
                                       else "human-decision-continuation"), objective=objective,
                       dagger=objectives.dagger, grpo=objectives.grpo, critic_only=objectives.critic_only,
                       compare_omitted_stop=objectives.compare_stop,
                       selected_and_greedy_failed=objectives.selected_only,
                       fixed_calibration=objectives.choice_only,
                       peer_weight=decisions.PEER_WEIGHT if objectives.peer else 0.,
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
                       decision_source=(None if supervised else
                                        "online, train only, supervised demonstration or verified continuation"),
                       reward=("signed final success at fork plus the exact immediate STOP outcome "
                               "against mean movement return only when STOP was omitted"
                               if objectives.compare_stop else
                               "signed final success per independent continuation, credited only at fork"
                               if objectives.grpo else None))
            if objectives.paired:
                cfg.update(continuations=paired.DRAWS, max_continuations=2*paired.DRAWS,
                           interval=1, epoch_train_probes=True, choice_weight=paired.CHOICE_WEIGHT,
                           minimum_lead=paired.MIN_LEAD, reward_normalization="conditional policy mean",
                           decision_source="selected no-hit walk, demonstrated fork or recovery",
                           branch_actions=["original", "verified", "highest remaining", "random remaining"],
                           reward="final success at the fixed prefix, repeat close comparisons once",
                           choice_supervision="own mixed five, calibrated success mass and frozen verifier KL")
            if supervised:
                cfg.update(patience=None, epoch_train_probes=True)
                if objective == "masked":
                    cfg["description_mask"] = ctx.description_sampler.cfg
                    cfg["mask_round"] = 2 if after_mask else 1
                if after_mask:
                    cfg["navigation_initialization"] = "preceding masking epoch and matching AdamW"
                    cfg["demonstration_input"] = "random mask" if objective == "masked" else "full"
            if after_score:
                cfg.update(navigation_initialization="verified GRPO plus selected critic and AdamW",
                           decision_source="paired STOP evidence on own executed training keypoints",
                           arrival_critic_weight=decisions.HARD_WEIGHT, arrival_policy_weight=decisions.DAGGER_WEIGHT)
                ctx.supervised_checkpoint = roster_run/"B/joint/best.pt"
            if objectives.critic_only:
                cfg.update(trainable_language="none", critic_feedback_weight=0., action_targets=0,
                           frozen_map=sum(p.numel() for p in arm.module.map_encoder.parameters()),
                           rates={"critic": RATES["critic"]}, event_loss_weight=0.)
            if objectives.choice_only:
                cfg.update(critic_loss="mixed own walks, calibrated success mass + KL(parent || live)",
                           decision_source="own train proposals only, no prefix or shared losses")
                if after_policy:
                    cfg.update(navigation_initialization="selected GRPO policy and AdamW",
                               policy_parent=(parent.parent/"decision-phase").read_text().strip())
                    ctx.supervised_checkpoint = roster_run/"B/joint/best.pt"
            t.write(folder/"config.json", cfg)
        t.write(out/"inherited.json", restored)
        print("Verified winner, initializing", objective, restored, flush=True)
        if objectives.critic_only:
            if objectives.choice_only:
                (ctx.out/"zero-update").symlink_to(parent/"joint/best-eval")
                (ctx.out/"calibration-only").symlink_to(parent/"joint/best-eval/r2r")
            elif prior is None:
                critic_reference(root, ctx, arm)
            else:
                reuse_reference(prior, out)


def reuse_reference(prior, out):
    """Reuse completed pre-update rollouts only for the same frozen verifier."""
    if t.read(prior/"inherit.exit") or t.read(prior/"config.json") != t.read(out/"config.json"):
        raise ValueError("Different or incomplete verifier reference")
    for name in ("inherited.json", "roster.json", "text-checks.json", "B/trainable.json", "control.json"):
        if t.read(prior/name) != t.read(out/name):
            raise ValueError(f"Changed reference input {name}")
    base = prior/"B/zero-update"
    for split, n in (("r2r", 1839), ("val_seen", 778), ("rxr-en", 3669)):
        rows = t.read(base/f"analysis-{split}.json")["episodes"]
        paired_effect(rows, rows, n)
    if (t.read(prior/"B/reference.json")["calibration_only"] != t.compare(
            base/"r2r", prior/"B/calibration-only")
            or proposals(base/"r2r") != proposals(prior/"B/calibration-only")):
        raise ValueError("Different fixed proposals or calibration")
    for name in ("zero-update", "calibration-only", "reference.json"):
        (out/"B"/name).symlink_to(prior/"B"/name)
    print("Reusing verified zero-update rollouts", prior, flush=True)


class GraphCache:
    """Bound quadratic scene tables shared across matched batches on one GPU."""
    def __init__(self, limit=768 * 2**20):
        self.limit = limit
        self.tables = OrderedDict()
        self.used = 0

    def visit(self, memory, geometry):
        index = memory.index
        if index in self.tables:
            self.tables.move_to_end(index)
            return
        # int16[4] event paths, uint8 metric steps, bool reachability,
        # float32 neighbourhoods. The active graph is always kept whole.
        cost = 14 * len(memory.rows)**2
        while self.tables and self.used + cost > self.limit:
            self.evict()
        self.tables[index] = (geometry, memory.scene, cost)
        self.used += cost

    def evict(self):
        index, (geometry, scene, cost) = self.tables.popitem(last=False)
        self.used -= cost
        geometry.pop(scene, None)
        for key in ("_metric_edges", "_route_observations", "metric_depth", "_endpoint_sites"):
            if hasattr(index, key):
                delattr(index, key)

    def clear(self):
        while self.tables:
            self.evict()


def clone_arm(ctx, arm, out):
    """Copy the policy, leaving the data and verified token IDs read-only."""
    base = ctx.out.parent
    with t.k.stage(out, "preflight"):
        for name in ("config.json", "roster.json", "text-checks.json"):
            shutil.copyfile(base/name, out/name)
    with t.k.stage(out, "features"):
        shared = copy.copy(ctx)
        shared.out = out
        original = arm.module
        net = copy.deepcopy(original, {id(original.bank): original.bank,
                                       id(original.training_exits): original.training_exits})
        shared.net = net
        other, trial = world.make_arm(shared, net, "B", rates=human.RATES)
        trial.lr_schedule = arm.lr_schedule
    return other, trial


def run_controls(root, parent, out, roster_run, old, summary, prior):
    """Alternate complete updates on identical batches, never exchange learned weights."""
    if (out/"control-series").read_text().split() != list(CONTROLS):
        raise ValueError("Unexpected independent controls")
    first = human.make_training_arm(root, parent, out/CONTROLS[0], check_control=False)
    arms = [first] + [clone_arm(*first, out/name) for name in CONTROLS[1:]]
    cache = GraphCache()
    prefix = world.j.FrozenPrefixCache(limit=64 * 2**20)
    params = set()
    for name, (ctx, arm) in zip(CONTROLS, arms, strict=True):
        arm.name = name
        ctx.graph_cache = cache
        arm.module.reader.read_budget = 16_384
        world.bind(ctx, arm)
        initialize_trial(root, parent, out/name, name, roster_run, old, summary, ctx, arm, prior)
        if arm.opt.state:
            raise ValueError("Expected a fresh optimizer for each control")
        # Each archive was strictly loaded and checked before sharing this
        # frozen, dropout-free prefix. All other parameters are independent.
        arm.module.lower = first[1].module.lower
        ctx.frozen = [(p, p._version) for p in arm.module.parameters() if not p.requires_grad]
        ctx.prefix_cache = prefix
        own = {p.data_ptr() for p in arm.module.parameters() if p.requires_grad}
        if not own or params & own:
            raise ValueError("An optimized parameter is shared between controls")
        params.update(own)
        t.check_frozen(ctx)
    for trial, _ in arms:
        for index in (m.index for m in trial.maps.memories.values()):
            for key in ("_metric_edges", "_route_observations", "metric_depth", "_endpoint_sites"):
                if hasattr(index, key):
                    delattr(index, key)
        trial.geometry.clear()
    torch.cuda.empty_cache()
    t.write(out/"initialized.exit", 0)
    with ExitStack() as fitting:
        with ExitStack() as training:
            for name in CONTROLS:
                fitting.enter_context(t.k.stage(out/name, "fit"))
                training.enter_context(t.k.stage(out/name, "training-01"))
            results = world.paired_epoch(arms, 1)
        cache.clear()
        for name, (ctx, arm) in zip(CONTROLS, arms, strict=True):
            arm.name = "B"
            with t.k.stage(out/name, "evaluation-01"):
                world.validate_round(root, out/name, [(ctx, arm)], {"B": results[name]}, 1)
            if not arm.stop:
                raise ValueError("Expected exactly one matched epoch")
    t.write(out/"r2r.exit", 0)
    # Replaying the first policy can require a large temporary map read.
    # None of the saved optimizers are needed after the last training step.
    for _, arm in arms:
        arm.opt.zero_grad(set_to_none=True)
        arm.opt.state.clear()
    torch.cuda.empty_cache()
    for name, (ctx, arm) in zip(CONTROLS, arms, strict=True):
        # Replaying a winner reloads its prefix. Isolate this load from
        # the remaining frozen version checks.
        t.check_frozen(ctx)
        arm.module.lower = copy.deepcopy(arm.module.lower)
        ctx.frozen = [(p, p._version) for p in arm.module.parameters() if not p.requires_grad]
        verify_trial(root, parent, out, name, ctx, arm)


def verify_trial(root, parent, out, name, ctx, arm):
    trial = out/name
    with t.k.stage(out, "trial-"+name):
        world.verify_and_select(root, parent, trial, [(ctx, arm)])
        if name == "critic":
            with t.k.stage(trial, "fixed-candidates"):
                critic_comparison(ctx, arm, parent)
        with t.k.stage(trial, "comparison"):
            compare_trial(trial, name)


def verified_training(out):
    """Reject a missing batch, an unfinished epoch or a mixed checkpoint series."""
    t.exit_if_paused(out)
    if ((out/"control-series").read_text().split() != list(CONTROLS)
            or t.read(out/"initialized.exit") or t.read(out/"r2r.exit")):
        raise ValueError("Expected a completed series of matched controls")
    revision = (out/"revision.txt").read_text().strip()
    for name in CONTROLS:
        trial = out/name
        for stage in ("preflight", "features", "inherit", "fit", "training-01", "B/r2r-01", "evaluation-01"):
            if t.read(trial/f"{stage}.exit"):
                raise ValueError(f"Incomplete training stage {name}/{stage}")
        folder = trial/"B/joint"
        selected, row = t.read(folder/"selection.json"), t.read(folder/"best.json")
        audit = t.read(trial/"analysis-01.json")["B"]
        if (not selected["stop"] or selected["best"] != "joint-01" or row["tag"] != "joint-01"
                or audit["best"] != selected or not (folder/"best.pt").is_file()
                or audit["counts"]["success"] != row["r2r"]["counts"]["success"]
                or row["training"]["revision"] != revision or row["r2r"]["episodes"] != 1839
                or list(map(json.loads, (folder/"epochs.jsonl").read_text().splitlines())) != [row]
                or t.read(trial/"config.json")["objective"] != name):
            raise ValueError(f"Unexpected trained control {name}")


def finish_controls(root, parent, out, roster_run, work):
    """Evaluate saved selections sequentially with one model and no training loop."""
    verified_training(out)
    _, summary, _ = sources(root, parent, roster_run, trial=True)
    if out != roster_run/"controls" or parent != Path((out/"archive.path").read_text().strip()):
        raise ValueError("Different control inputs")
    torch.cuda.set_per_process_memory_fraction(CONTROL_MEMORY_FRACTION)
    ctx, arm = human.make_training_arm(root, parent, work, check_control=False)
    human.verify_inputs(roster_run, work)
    # The archive's frozen language prefix had already been tuned in group 42.
    # Load that reference before finish() compares it with each trained policy.
    inherited = restore_selected(ctx, arm, parent, summary, fresh=True)
    if any(inherited != t.read(out/name/"inherited.json") for name in CONTROLS):
        raise ValueError("Different frozen archive for the saved controls")
    ctx.supervised_only, ctx.decision_phase = False, True
    for name in CONTROLS:
        done = out/f"trial-{name}.exit"
        if done.exists() and t.read(done) == 0:
            if t.read(out/name/"comparison.exit") or not (out/name/"comparison.json").is_file():
                raise ValueError("Missing completed comparison")
            continue
        ctx.out = out/name/"B"
        arm.folder = ctx.out/"joint"
        ctx.resume_train_probes = (arm.folder/"best-eval").exists()
        ctx.objectives = decisions.OBJECTIVES[name]
        if any(t.read(work/f) != t.read(out/name/f) for f in ("roster.json", "text-checks.json")):
            raise ValueError("Evaluation inputs differ from the trained control")
        t.exit_if_paused(ctx.out)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        print("Replay only", name, "resume training diagnostics", ctx.resume_train_probes, flush=True)
        verify_trial(root, parent, out, name, ctx, arm)
        print("Verified", name, "peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)
        if arm.opt.state or any(p.grad is not None for p in arm.module.parameters()):
            raise RuntimeError("Unexpected optimizer or gradient during verification")


def run(root, parent, out, objective, roster_run=None, prior=None, from_supervised=False):
    if from_supervised and (objective not in CONTINUATIONS or prior is not None):
        raise ValueError("Select one tested policy objective for supervised continuation")
    if not from_supervised and objective not in (*CONTROLS, "controls"):
        raise ValueError("Expected a named control or a single continuation objective")
    if objective == "dagger-arrival":
        if roster_run is not None:
            raise ValueError("Arrival supervision must use the original roster")
        old, summary, roster_run = arrival_source(parent)
    elif from_supervised and objective in SUPERVISED_RUNS and (parent.parent/"decision-phase").is_file():
        if roster_run is not None:
            raise ValueError("Masked supervision must use the original roster")
        old, summary, roster_run = continuation_source(parent, masked=True)
    elif from_supervised and (parent.parent/"decision-phase").is_file():
        if objective != "critic-choice" or roster_run is not None:
            raise ValueError("A policy continuation can provide its own candidates only to the choice critic")
        old, summary, roster_run = continuation_source(parent)
    else:
        old, summary, roster_run = sources(root, parent, roster_run, trial=not from_supervised)
    if not from_supervised:
        torch.cuda.set_per_process_memory_fraction(CONTROL_MEMORY_FRACTION)
        limit = torch.cuda.get_device_properties(0).total_memory * CONTROL_MEMORY_FRACTION
        print("Control allocator limit GiB", round(limit / 2**30, 2), flush=True)
    if objective == "controls":
        return run_controls(root, parent, out, roster_run, old, summary, prior)
    if objective == "supervised" and torch.cuda.is_available():
        # A separate GPU slot shares this device with the decision worker.
        torch.cuda.set_per_process_memory_fraction(.42)
    objectives = decisions.SUPERVISED if objective in SUPERVISED_RUNS else decisions.OBJECTIVES[objective]
    source = Path(old["reference_metrics"]).parents[1]
    ctx, arm = human.make_training_arm(root, source, out, check_control=False)
    initialize_trial(root, parent, out, objective, roster_run, old, summary, ctx, arm, prior,
                     from_supervised=from_supervised)
    world.train_and_evaluate(root, parent, out, [(ctx, arm)], 0)
    if objectives.critic_only:
        with t.k.stage(out, "fixed-candidates"):
            critic_comparison(ctx, arm, parent)
    if not from_supervised:
        with t.k.stage(out, "comparison"):
            compare_trial(out, objective)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--objective", choices=(*CONTINUATIONS, "critic", "controls"), required=True)
    parser.add_argument("--from-supervised", action="store_true",
                        help="Restore the verified supervision winner and its AdamW state")
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--roster-run", type=Path)
    parser.add_argument("--verify-only", type=Path, metavar="WORK",
                        help="Recover interrupted control evaluation in a fresh working directory")
    args = vars(parser.parse_args())
    work = args.pop("verify_only")
    if work is None:
        run(**args)
    else:
        if args["objective"] != "controls" or args["from_supervised"] or args["prior"] is not None:
            parser.error("--verify-only requires the matched controls")
        finish_controls(args["root"], args["parent"], args["out"], args["roster_run"], work)

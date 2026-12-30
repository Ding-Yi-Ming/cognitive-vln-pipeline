"""Continue only a finished, independently verified human-supervised winner."""

import argparse
import json
from pathlib import Path

import torch

import keypoint_decisions as decisions
import train_human_ordered as human
from train_human_ordered import t, world


RATES = dict(world.ORDERED_RATES, refine=1.e-5)


def selected_parent(parent):
    """Must run before loading any training data, CUDA model or optimizer."""
    run = parent.parent
    if parent.name != "B" or (run/"user-paused.json").exists():
        raise ValueError("Expected active supervised parent B")
    for stage in ("runner", "preflight", "features", "fit", "verify", "B/verify", "select"):
        marker = run/f"{stage}.exit"
        if not marker.is_file() or t.read(marker) != 0:
            raise ValueError(f"Supervised stage {stage} has not completed successfully")
    cfg = t.read(run/"config.json")
    if (cfg["mode"] != "human-supervised-ordered" or cfg["grpo"] or cfg["dagger"]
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
        if (row["tag"] != f"joint-{i:02}" or row["r2r"]["episodes"] != 1839
                or train["examples"] != cfg["scheduled"] or train["policy_gradient_batches"]
                or train["points"] != cfg["action_targets"] or train["batches"] != cfg["batches"]
                or train["added"] or any(s.get("decisions") for s in train["proposals"].values())):
            raise ValueError("Incomplete epoch, extra data or non-supervised updates")
    selected = max(rows, key=lambda row: t.k.validation_rank(row["r2r"]))
    summary = t.read(folder/"summary.json")
    if (winner["winner"] != parent.name or Path(winner["checkpoint"]) != folder/"best.pt"
            or selected["tag"] != selection["best"] or selected["tag"] != summary["tag"]
            or selected["tag"] != t.read(folder/"best-eval/checkpoint.json")["tag"]
            or selected != t.read(folder/"best.json") or selected["r2r"] != summary["r2r"]):
        raise ValueError("Selected checkpoint disagrees with full validation or independent replay")
    return cfg, summary


def restore_selected(ctx, arm, parent, summary):
    """Weights and moments must come from the same winning epoch."""
    folder = parent/"joint"
    def load(name):
        checkpoint = torch.load(folder/name, map_location="cpu", weights_only=True, mmap=True)
        if checkpoint["tag"] != summary["tag"]:
            raise ValueError(f"Wrong selected epoch in {name}")
        return checkpoint
    best = load("best.pt")
    saved = load("best-state.pt")
    weights = best["weights"]
    if (weights.keys() != saved["weights"].keys() or
            any(not torch.equal(p, saved["weights"][name]) for name, p in weights.items())):
        raise ValueError("Best model and optimizer snapshot disagree")
    for key, p in arm.module.lower.state_dict().items():
        if not torch.equal(p.cpu(), weights["lower."+key]):
            raise ValueError("Unexpected change to frozen text prefix")
    groups = saved["optimizer"]["param_groups"]
    expected = arm.opt.state_dict()["param_groups"]
    if (len(groups) != len(expected) or
            any(a["name"] != b["name"] or a["params"] != b["params"] for a, b in zip(groups, expected))):
        raise ValueError("Different optimizer layout")
    arm.module.load_state_dict(weights, strict=True)
    arm.opt.load_state_dict(saved["optimizer"])
    for g in arm.opt.param_groups:
        g["lr"] = RATES[g["name"]]
        if not any(arm.opt.state[p].get("step", 0) > 0 for p in g["params"]):
            raise ValueError(f"No optimized parameters for {g['name']}")
    del arm.lr_schedule
    ctx.frozen = [(p, p._version) for p in arm.module.lower.parameters()]
    t.check_frozen(ctx)
    return dict(tag=best["tag"], initialized_from=str(folder/"best.pt"),
                inherited_tensors=len(weights), optimizer_from=str(folder/"best-state.pt"),
                optimizer_states=len(arm.opt.state), rates=RATES)


def run(root, parent, out):
    old, summary = selected_parent(parent)
    t.exit_if_paused(out)
    print("Selected supervised checkpoint", summary["tag"], summary["r2r"]["counts"], flush=True)
    # Prepare exactly the same train labels. The previous reference directory
    # supplies the stop enumeration only, never the starting weights.
    source = Path(old["reference_metrics"]).parents[1]
    ctx, arm = human.make_training_arm(root, source, out, check_control=False)
    with t.k.stage(out, "inherit"):
        human.verify_inputs(parent.parent, out)
        ctx.full_reference, ctx.ref, ctx.tag = parent, summary, summary["tag"]
        (ctx.out/"baseline").unlink()
        (ctx.out/"baseline").symlink_to(parent/"joint/best-eval/r2r")
        baseline = world.audit(root, ctx, parent/"joint/best-eval", out/"control.json")
        ctx.control = summary["r2r"]["counts"]["success"]
        if baseline["success"] != ctx.control:
            raise ValueError("Incorrect control replay")
        restored = restore_selected(ctx, arm, parent, summary)
        ctx.train_ids = {s.eid for b in ctx.data for s in b.starts}
        if len(ctx.train_ids) != old["unique_instructions"]:
            raise ValueError("Repeated training ID")
        ctx.supervised_only, ctx.decision_phase = False, True
        for folder in (out, ctx.out):
            cfg = t.read(folder/"config.json")
            cfg.update(restored, mode="human-decision-continuation", dagger=True, grpo=True,
                       reference_metrics=str(parent/"joint/summary.json"),
                       navigation_initialization="selected human-supervised weights and AdamW",
                       warmup_batches=0, decay_epochs=None,
                       online_policy_weight=decisions.GRPO_WEIGHT, dagger_weight=decisions.DAGGER_WEIGHT,
                       hard_pair_weight=decisions.HARD_WEIGHT, branches=decisions.BRANCHES,
                       continuations=decisions.CONTINUATIONS, max_forks=decisions.FORKS,
                       interval=decisions.INTERVAL, supervision_retained=True,
                       decision_source="online, train only, supervised demonstration or verified continuation",
                       reward="signed final success per independent continuation, credited only at fork")
            t.write(folder/"config.json", cfg)
        t.write(out/"inherited.json", restored)
        print("Verified supervised winner, initializing decision updates", restored, flush=True)
    world.train_and_evaluate(root, parent, out, [(ctx, arm)], 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "out"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))

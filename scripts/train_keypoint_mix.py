"""Mixed training on audited routes with updates at validated epoch boundaries."""
import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path

import torch

import train_k4 as k
import keypoint_dagger
import keypoint_epoch
from cognitive_vln.map_policy.config import read, write
from cognitive_vln.static_map.common import save
from keypoint_long_routes import distant_variants
from keypoint_mixed_data import (
    ExpandedMaps, LONG_SOURCES, SCALE_BATCH, epoch_pools, expansion, load_long_routes, make_plan,
)
from keypoint_policy import KeypointPolicy

RATES = dict(navigation_lr=1e-4, front_lr=1e-4, map_lr=6e-5)
CONTINUATION_RATES = dict(navigation_lr=2e-5, front_lr=2e-5, map_lr=1.2e-5)
FEEDBACK_ROLLOUTS = 4
SOURCES = ["r2r", "rxr", "rewrite", "scale", "landmarks", "geometry"]


def paired_metrics(original, alternate):
    if not alternate or not alternate.keys() <= original.keys():
        raise ValueError("Missing original for held-out rewording")
    prior = sum(original[i]["success"] for i in alternate)
    now = sum(a["success"] for a in alternate.values())
    lost = sum(original[i]["success"] and not a["success"] for i, a in alternate.items())
    gains = sum(not original[i]["success"] and a["success"] for i, a in alternate.items())
    return dict(n=len(alternate), original=prior, reworded=now, lost=lost, gained=gains,
                delta=(now - prior) / len(alternate))


def wording_probe(out, c, net, maps, held, dest):
    """Paired same-route check only. No effect on stopping or model selection."""
    k.probes(c, net, maps, [held], dest / "heldout", roster=out / "paired")
    old = read(dest / "train/metrics.json")["r2r"]
    new = read(dest / "heldout/metrics.json")["r2r"]
    if len(new) != 512:
        raise ValueError("Incomplete held-out check")
    stats = paired_metrics(old, new)
    write(dest / "paired.json", stats)
    print("Paired wording", stats, flush=True)


def source_counts(pools):
    def source(name, i):
        return i.split("/")[0] if "/" in i else name

    counts = Counter(source(s, i) for s, p in pools.items() for i in p.demos)
    if set(counts) != set(SOURCES) | (LONG_SOURCES & pools.keys()):
        raise ValueError("Missing training source")
    return dict(counts)


def shared_policy(state):
    """Discard both learned map modules; retain every other policy tensor."""
    prefixes = ("maps.", "semantic.")
    if not all(any(k.startswith(prefix) for k in state) for prefix in prefixes):
        raise ValueError("Control requires the ordinary learned-map policy")
    return {k: v for k, v in state.items() if not k.startswith(prefixes)}


def load_selected(checkpoint, c, info, net, maps):
    """Start a new data schedule from one verified, full mixed checkpoint."""
    source = checkpoint.parent.parent
    original = read(source / "data/config.json")
    summary = read(source / "summary.json")
    tag = summary["best_r2r"]["tag"]
    if (not summary["replay_verified"] or checkpoint != source / tag / "weights.pt"
            or not tag.startswith("joint-") or original["training"]["sources"] != SOURCES):
        raise ValueError("Expected the replayed winner of mixed training")
    raw = c["map_architecture"].get("type") == "raw_graph"
    for key in ("model", "history", "candidates"):
        if original[key] != c[key]:
            raise ValueError("Incompatible checkpoint: " + key)
    if raw:
        if not (net.raw and maps.raw and c["training"].get("raw_map_control")):
            raise ValueError("Raw graph initialization requires a paired control")
    elif original["map_architecture"] != c["map_architecture"]:
        raise ValueError("Incompatible checkpoint: map_architecture")
    migrate = original["policy"] != c["policy"]
    if migrate and (original["policy"].get("point_descriptions", False) or
                    c["policy"] != dict(original["policy"], point_descriptions=True)):
        raise ValueError("Incompatible checkpoint: policy")
    if (read(source / "english.json") != json.loads(json.dumps(info))
            or read(source / "initialization.json")["neobert"] !=
            read(k.FOLDER / "data/words/metadata.json")["weights"]):
        raise ValueError("English splits, probes or backbone changed")
    initialized = []
    if migrate or raw:
        state = k.load(checkpoint)
        if state["tag"] != tag:
            raise ValueError("Wrong transfer checkpoint")
        policy = shared_policy(state["policy"]) if raw else dict(state["policy"])
        if migrate:
            key = "navigation.descriptions.weight"
            new = net.state_dict()[key]
            if key in policy or new.count_nonzero().item():
                raise ValueError("Invalid point description initialization")
            policy[key] = new
            initialized.append(key)
        net.load_state_dict(policy, strict=True)
        if raw:
            if set(maps.state_dict()) != {"projection.weight"}:
                raise ValueError("Expected one raw-input projection only")
            initialized.append("map.projection.weight")
        else:
            maps.load_state_dict(state["map"], strict=True)
        net.eval()
        maps.eval()
    else:
        k.restore(source, tag, net, maps)
    return dict(tag=tag, checkpoint=k.file_info(checkpoint), optimizer_restored=False,
                strict=True, initialized=initialized,
                prior_score=summary["best_r2r"]["r2r"]["counts"]["success"])


def verify_control(reference, c, checkpoint, *, at_boundary=False):
    """The only change to the paired full run is its map representation."""
    original = read(reference / "data/config.json")
    if original["map_architecture"].get("type") == "raw_graph":
        raise ValueError("Expected an encoded-map reference")
    for key in ("model", "history", "policy", "candidates", "data", "labels", "navigation"):
        if original[key] != c[key]:
            raise ValueError("Control differs from reference: " + key)
    training = dict(c["training"])
    del training["raw_map_control"]
    expected = dict(original["training"])
    if at_boundary:
        # The paired root manifest predates the revision staged for both jobs.
        # Keep the data, optimiser and per-epoch schedule checks exact.
        expected.update(k.R2R_STOPPING)
    training["initialization"] = expected["initialization"]
    if json.loads(json.dumps(training)) != expected:
        raise ValueError("Training data or schedule differs from reference")
    prior = read(reference / "initialization.json")["warm_start"]
    if prior["checkpoint"] != k.file_info(checkpoint) or prior["optimizer_restored"]:
        raise ValueError("Changed initialization for paired control")


def compare_schedule(reference, tag, plan):
    """Match recorded batches exactly when the reference has run this epoch."""
    path = reference / tag / "schedule.json"
    if not path.is_file() and tag != "joint-01":
        return False
    if read(path) != [[src, list(ids)] for src, (ids, _) in plan]:
        raise ValueError("Paired instructions or batch order changed for " + tag)
    return True


def setup(out, folder, max_epochs, initialize_from=None, *, long_routes=None, raw_map_control=None):
    info = read(out / "english-pool/english.json")
    if info != read(k.FOLDER / "english.json") or info != read(folder / "english-pool/english.json"):
        raise ValueError("English split or training roles changed")
    if max_epochs < 1:
        raise ValueError("Epoch budget must be positive")
    settings = dict(
        experiment="mixed_rolling_keypoints", sources=SOURCES, seed=k.SEED, max_epochs=max_epochs,
        training_references=k.file_info(k.rxr_fit_pool.REFERENCES),
        **k.R2R_STOPPING, batch=k.BATCH, precision="bf16",
        initialization="verified mixed policy and map" if initialize_from else "random policy and map",
        freeze_text_backbone=True, learning_rates=CONTINUATION_RATES if initialize_from else RATES,
        scale_batch=SCALE_BATCH, data=str(folder),
        budget="all English originals + 1/4 of alternative wordings + 1/8 per ScaleVLN building",
        replanning="extra first arrival only on paired near failure and far success",
        history_pairs="exact start pose or verified shared edge with original initial rotations",
        point_descriptions=True, initial_goal_share=0.5, compare_routes=True,
        initial_goal_loss="equal likelihood and best valid vs highest scoring invalid point",
        goal_pairs="disjoint stop sets at identical pose or same original xyz across headings",
        shared_forks="disjoint goals or distinct paths to one goal after a common arrival",
        dagger=dict(sources=["r2r", "rxr"], rotation=keypoint_dagger.ROTATION,
                    weight=keypoint_dagger.RECOVERY_WEIGHT, policy="greedy deployment",
                    samples_per_failure=keypoint_dagger.SAMPLES,
                    stop="failed history", movement="verified suffix or graph recovery",
                    refresh="replace the selected shard including recovered successes"),
        selection="R2R val_unseen success, SPL, nDTW", train_probe_samples=1024,
        evaluation=dict(each_epoch=["r2r_val_unseen"],
                        best_only=["val_seen", "rxr_en", "train_probes", "paired_wording"]),
        feedback=dict(start_epoch=1 if initialize_from else 4, sources=["r2r", "rxr"], interval=k.FEEDBACK_INTERVAL,
                      trial_interval=k.TRIAL_INTERVAL, rollouts=FEEDBACK_ROLLOUTS,
                      reward="train STOP success", baseline="mean of the other attempts on the same instruction",
                      outcome_weight=k.OUTCOME_WEIGHT, recovery_weight=k.RECOVERY_WEIGHT),
        weights=dict(goal=k.GOAL_WEIGHT, future=k.FUTURE_WEIGHT, count=k.COUNT_WEIGHT,
                     progress=k.PROGRESS_WEIGHT, branch=k.BRANCH_WEIGHT, paraphrase=k.TEXT_WEIGHT,
                     matched=k.ALIGN_WEIGHT, paired_histories=k.ALIGN_WEIGHT, fork=k.FORK_WEIGHT),
    )
    if long_routes is not None:
        settings["long_routes"] = dict(
            directory=str(long_routes), coverage=read(long_routes / "coverage.json"),
            commands=k.file_info(long_routes / "commands.json"),
            exposure="all verified supplements plus a second rotation of distant English rewrites",
        )
    if raw_map_control:
        if initialize_from is None:
            raise ValueError("Provide the same starting checkpoint as the reference")
        settings.update(raw_map_control=str(raw_map_control),
                        initialization="shared navigation policy with fresh raw projection")
    c = k.configure(out, settings)
    if raw_map_control:
        verify_control(raw_map_control, c, initialize_from, at_boundary=(out / "change.json").is_file())
    write(out / "english-original.json", info)
    k.seed_all(k.SEED)
    core = k.load_training(k.FOLDER, info, c)
    write(out / "anchor-routes.json", {s: p.normalized for s, p in core.items()})
    labels = read(folder / "stops.json")
    stops = {i: s for name, pool in core.items() for i, s in k.success_sets(labels[name], pool).items()}
    info = k.training_probes(info, read(k.rxr_fit_pool.POOL / "roster.json"), core, 1024)
    write(out / "english.json", info)
    net = KeypointPolicy(c).cuda()
    maps = ExpandedMaps(c, info, "cuda")
    ev = k.Evaluation(c, "cuda", memories=maps.memories)
    seen_ev = k.Evaluation(c, "cuda", split="val_seen", memories=maps.memories)
    if set(ev.roster.scenes) != maps.unseen or not set(seen_ev.roster.scenes) <= maps.allowed:
        raise ValueError("Validation split mismatch")
    meta = read(folder / "data/words/metadata.json")
    if meta["weights"] != read(k.FOLDER / "data/words/metadata.json")["weights"]:
        raise ValueError("Text backbone changed")
    variants, tasks, held, added = expansion(folder, core, maps, stops)
    if len(maps.auxiliary) != 665 or len(maps.allowed) != 726:
        raise ValueError("Incomplete building coverage for this experiment")
    if (set(stops) != {i for p in core.values() for i in p.demos} | {d.eid for d in variants.values()} | set(tasks)
            or any(i.startswith("heldout/") for i in stops)):
        raise ValueError("Wrong source of training goals")
    (out / "paired").mkdir()
    write(out / "paired/english.json", {"diagnostic": {"r2r": read(folder / "paired.json")}})
    counts = net.parameter_counts()
    init = dict(initialization=settings["initialization"], policy=counts,
                trainable_map=sum(p.numel() for p in maps.parameters() if p.requires_grad),
                map_architecture=c["map_architecture"], neobert=meta["weights"], added=dict(added),
                original={s: dict(instructions=len(p.texts), demos=len(p.demos), text_only=len(p.over_budget))
                          for s, p in core.items()}, buildings=len(maps.allowed))
    if initialize_from is not None:
        init["warm_start"] = load_selected(initialize_from, c, info, net, maps)
    write(out / "initialization.json", init)
    print("initialization", init, flush=True)
    return c, net, maps, core, variants, tasks, held, stops, ev, seen_ev


def final_evaluation(out, c, net, maps, ev, seen_ev, core, held, rows):
    """All reported validation splits and paired probes use one selected checkpoint."""
    best = max(rows, key=lambda row: k.validation_rank(row["r2r"]))
    tag = best["tag"]
    k.restore(out, tag, net, maps)
    epoch = int(tag.removeprefix("joint-"))
    dest = out / "best-eval"
    dest.mkdir()
    write(dest / "checkpoint.json", dict(tag=tag, selection="R2R val_unseen"))
    with k.stage(out, "replay-best"):
        replay = ev.run(net, maps, epoch, dest / "r2r")
        if (k.validation_rank(replay) != k.validation_rank(best["r2r"])
                or k.outcomes(dest / "r2r") != k.outcomes(out / tag / "r2r")):
            raise ValueError("Best full replay changed")
    extra = k.evaluate_auxiliary(out, c, net, maps, seen_ev, ev, core, dest, "best", epoch)
    with k.stage(out, "wording-best"):
        wording_probe(out, c, net, maps, held, dest)
    full = dict(best, **extra, evaluation_dir=dest.name, wording=read(dest / "paired.json"))
    for key, candidate in (("best_r2r", best), ("final", rows[-1])):
        (out / (key + ".pt")).symlink_to(Path(candidate["tag"]) / "weights.pt")
    write(out / "best.json", full)
    status = k.phase_status(rows, "joint")
    write(out / "summary.json", dict(best_r2r=full, final=rows[-1], replay_verified=True,
          stop_reason="plateau" if status["stop"] else "epoch_budget",
          scale_rotation_complete=len(rows) >= 8,
          wording=full["wording"], target_met=k.meets_target(full)
          and full["rxr"]["counts"]["success"] >= k.RXR_TARGET))
    print("Verified joint evaluation", tag, full["r2r"]["success"], full["rxr"]["sr"], flush=True)


def supplement(manifests, root, core, variants, maps, stops):
    if root is None:
        return {}, set()
    weights = read(manifests / "initialization.json")["neobert"]
    extra = load_long_routes(root, core, maps, stops, weights)
    focus = distant_variants(core, variants, maps, stops)
    write(manifests / "distant-rewrites.json", sorted(focus))
    print("Long-route supplements", {s: len(rows) for s, rows in extra.items()},
          "eligible rewordings", len(focus), flush=True)
    return extra, focus


def run(out, folder, max_epochs, resume_from=None, initialize_from=None, long_routes=None,
        raw_map_control=None):
    k.exit_if_paused(out)
    manifests = keypoint_epoch.setup_root(out)
    if (manifests / "long-routes.path").is_file():
        long_routes = Path((manifests / "long-routes.path").read_text().strip())
    with k.stage(manifests, "preflight"):
        c, net, maps, core, variants, tasks, held, stops, ev, seen_ev = setup(
            manifests, folder, max_epochs, initialize_from, long_routes=long_routes,
            raw_map_control=raw_map_control)
        extra, focus = supplement(manifests, long_routes, core, variants, maps, stops)
        if raw_map_control:
            for name in ("english.json", "anchor-routes.json", "distant-rewrites.json"):
                if read(manifests / name) != read(raw_map_control / name):
                    raise ValueError("Control coverage differs for " + name)
        rates = c["training"]["learning_rates"]
        feedback = c["training"]["feedback"]
        rows, opt = [], None
        if manifests != out:
            rows, opt, lr = keypoint_epoch.resume_epoch(out, manifests, net, maps, rates, max_epochs)
        elif resume_from is not None:
            from keypoint_joint_resume import resume
            rows, opt, lr = resume(out, resume_from, net, maps, core, variants, tasks, rates, max_epochs)
    with k.stage(out, "joint"):
        for epoch in range(len(rows) + 1, max_epochs+1):
            status = k.phase_status(rows, "joint")
            if status["stop"]:
                print("Stopping joint training after full R2R validation", status, flush=True)
                break
            k.exit_if_paused(out)
            if rows:
                keypoint_epoch.apply_if_ready(out, rows[-1]["tag"], net, maps, opt)
            tag = f"joint-{epoch:02d}"
            dest = out / tag
            with k.stage(out, "fit-" + tag):
                dest.mkdir()
                pools = epoch_pools(core, variants, tasks, epoch, focus=focus, long_routes=extra)
                plan = make_plan(pools, f"{k.SEED}/{tag}")
                if opt is None:
                    opt, lr = k.optimizer(net, maps, rates, len(plan) * max_epochs)
                counts = source_counts(pools)
                manifest = {s: {d.scene for d in p.demos.values()} for s, p in pools.items()}
                if set.union(*manifest.values()) != maps.allowed:
                    raise ValueError("Training building coverage incomplete")
                exposure = dict(counts=counts, steps=len(plan), total=sum(counts.values()),
                                buildings={s: len(b) for s, b in manifest.items()})
                if raw_map_control:
                    exposure["matched_reference_schedule"] = compare_schedule(raw_map_control, tag, plan)
                    print("Raw map control", tag, exposure, flush=True)
                    write(dest / "control.json", exposure)
                if extra:
                    exposure["distant_rewrites"] = {
                        s: sum("rewrite/" + i in pools[s].demos for i in focus & p.demos.keys())
                        for s, p in core.items()
                    }
                active = set(feedback["sources"]) if epoch >= feedback["start_epoch"] else set()
                if active:
                    for src in active:
                        pools[src].feedback_rollouts = feedback["rollouts"]
                    exposure["rollouts_per_instruction"] = feedback["rollouts"]
                    exposure["dagger"] = keypoint_dagger.aggregate(
                        out, dest, rows[-1] if rows else None, epoch, k.SEED, net, maps, core, pools, stops)
                print("epoch budget", tag, exposure, flush=True)
                write(dest / "exposure.json", exposure)
                write(dest / "schedule.json", [(s, ids) for s, (ids, _) in plan])
                stats = k.train(out, net, maps, pools, plan, opt, lr, tag, stops=stops,
                                feedback_sources=active)
                if stats["demos"] != exposure["total"] or not math.isfinite(stats["action"]):
                    raise ValueError("Invalid epoch updates")
                stats["exposure"] = exposure
                opt.zero_grad(set_to_none=True)
                save(dest / "weights.pt", dict(tag=tag, policy=net.state_dict(), map=maps.state_dict()))
                save(out / "optimizer.pt", dict(tag=tag, optimizer=opt.state_dict(), schedule=lr.state_dict(),
                                                python_rng=random.getstate(),
                                                cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()))
                write(dest / "fit.json", stats)
            k.evaluate_epoch(out, c, net, maps, ev, seen_ev, core, rows, tag, phase="joint")
    with k.stage(out, "verify"):
        final_evaluation(out, c, net, maps, ev, seen_ev, core, held, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--max-epochs", type=int, default=12)
    parser.add_argument("--long-routes", type=Path)
    parser.add_argument("--raw-map-control", type=Path,
                        help="Remove map encoders and match this full encoded-map run")
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--resume-from", type=Path, help="Resume an identical schedule after validation")
    start.add_argument("--initialize-from", type=Path, help="Use verified mixed weights with a fresh optimizer")
    args = parser.parse_args()
    run(args.out.resolve(), args.folder.resolve(), args.max_epochs,
        args.resume_from.resolve(strict=True) if args.resume_from else None,
        args.initialize_from.resolve(strict=True) if args.initialize_from else None,
        args.long_routes.resolve(strict=True) if args.long_routes else None,
        args.raw_map_control.resolve(strict=True) if args.raw_map_control else None)

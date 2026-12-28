"""Mixed training on audited routes with updates at validated epoch boundaries."""
import argparse
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import torch

import train_k4 as k
import keypoint_dagger
import keypoint_epoch
import keypoint_grpo
import keypoint_ranking
from cognitive_vln.map_policy.config import read, write
from cognitive_vln.static_map.common import save
from keypoint_long_routes import distant_variants
from keypoint_mixed_data import (
    ExpandedMaps, GEMINI_CYCLE, LONG_SOURCES, SCALE_BATCH, apply_via_routes, epoch_pools, expansion,
    include_prefixes, load_gemini, load_long_routes, load_prefixes, load_via_routes, make_plan,
)
from keypoint_plan import AGREEMENT_WEIGHT, PlanEvaluation, RoutePolicy
from keypoint_plan_train import train as fit_plans
from keypoint_route_graphs import RouteGraphs

RATES = dict(navigation_lr=1e-4, front_lr=1e-4, map_lr=6e-5)
FEEDBACK_ROLLOUTS = 4
DECAY_EPOCHS = 12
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
    if set(counts) != set(SOURCES) | ((LONG_SOURCES | {"gemini"}) & pools.keys()):
        raise ValueError("Missing training source")
    return dict(counts)


def setup(out, folder, max_epochs, *, long_routes=None, via_routes=None, prefixes=None, gemini=None):
    info = read(out / "english-pool/english.json")
    if info != read(k.FOLDER / "english.json") or info != read(folder / "english-pool/english.json"):
        raise ValueError("English split or training roles changed")
    if max_epochs is not None and max_epochs < 1:
        raise ValueError("Epoch budget must be positive")
    settings = dict(
        experiment="ranked_map_diffusion", seed=k.SEED, max_epochs=max_epochs,
        sources=SOURCES + (["gemini"] if gemini else []),
        scale_cycle=4, auxiliary_cycle=8,
        ranking=dict(draws=keypoint_ranking.DRAWS, anchor=1, eval_seed=keypoint_ranking.EVAL_SEED,
                     interval=keypoint_ranking.INTERVAL, tracking=keypoint_ranking.TRACKING,
                     reference="one positive during training only", warmup=keypoint_ranking.WARMUP),
        decay_epochs=DECAY_EPOCHS, stages=["departure"],
        training_references=k.file_info(k.rxr_fit_pool.REFERENCES),
        **k.R2R_STOPPING, batch=k.BATCH, precision="bf16",
        initialization="random diffusion, reader and flat graph",
        freeze_text_backbone=True, learning_rates=RATES,
        scale_batch=SCALE_BATCH, data=str(folder),
        budget="all verified English demos + rotated rewrites and expansion per building",
        selection="R2R val_unseen success, SPL, nDTW", train_probe_samples=1024,
        evaluation=dict(each_epoch=["r2r_val_unseen"], plans_per_start=1+keypoint_ranking.DRAWS,
                        executed_per_start=1, replanning=False,
                        best_only=["val_seen", "rxr_en", "train_probes", "paired_wording"]),
        weights=dict(length=1., all_masked=1/3, random_masked=1/3, destination=1/3,
                     paraphrase=k.TEXT_WEIGHT, agreement=AGREEMENT_WEIGHT, ranking=keypoint_ranking.WEIGHT,
                     per_view=dict(exact=.5, spatial=.5, spatial_groups="turns_and_goal_equal_if_masked")),
    )
    if long_routes is not None:
        settings["long_routes"] = dict(
            directory=str(long_routes), coverage=read(long_routes / "coverage.json"),
            commands=k.file_info(long_routes / "commands.json"),
            exposure="all verified supplements plus a second rotation of distant English rewrites",
        )
    if via_routes is not None:
        settings["via_routes"] = dict(directory=str(via_routes), coverage=read(via_routes / "coverage.json"),
                                      commands=k.file_info(via_routes / "commands.json"))
    if prefixes is not None:
        settings["prefixes"] = dict(directory=str(prefixes), coverage=read(prefixes / "coverage.json"),
                                    commands=k.file_info(prefixes / "commands.json"))
    if gemini is not None:
        settings["gemini"] = dict(directory=str(gemini), cycle=GEMINI_CYCLE,
                                  coverage=read(gemini / "coverage.json"),
                                  commands=k.file_info(gemini / "commands.json"))
    c = k.configure(out, settings)
    c.update(name="flat-graph-ranked-diffusion", history=dict(type="start_only"),
             labels=dict(route="full_trace_with_equivalent_boundaries", stop="feasible_training_sites",
                         destination="all_training_stops_before_route_conditioning"),
             candidates=dict(mode="reachable_geometry", normalization="per_masked_slot", allow_revisit=True))
    c["policy"].update(actions="execute_departure_plan", decoder="masked_node_diffusion",
                       draws=1+keypoint_ranking.DRAWS, decode="rank_feasible_expanded_routes", replan=False)
    write(out / "data/config.json", c)
    write(out / "english-original.json", info)
    k.seed_all(k.SEED)
    core = k.load_training(k.FOLDER, info, c)
    write(out / "anchor-routes.json", {s: p.normalized for s, p in core.items()})
    labels = read(folder / "stops.json")
    stops = {i: s for name, pool in core.items() for i, s in k.success_sets(labels[name], pool).items()}
    info = k.training_probes(info, read(k.rxr_fit_pool.POOL / "roster.json"), core, 1024)
    write(out / "english.json", info)
    net = RoutePolicy(c).cuda()
    maps = ExpandedMaps(c, info, "cuda")
    ev = PlanEvaluation(c, "cuda", memories=maps.memories)
    seen_ev = PlanEvaluation(c, "cuda", split="val_seen", memories=maps.memories)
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
    write(out / "initialization.json", init)
    print("initialization", init, flush=True)
    return c, net, maps, core, variants, tasks, held, stops, ev, seen_ev


def final_evaluation(out, c, net, maps, ev, seen_ev, core, held, rows, *, finish=False):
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
        outcomes = getattr(ev, "outcomes", k.outcomes)
        if (k.validation_rank(replay) != k.validation_rank(best["r2r"])
                or outcomes(dest / "r2r") != outcomes(out / tag / "r2r")):
            raise ValueError("Best full replay changed")
    extra = k.evaluate_auxiliary(out, c, net, maps, seen_ev, ev, core, dest, "best", epoch)
    with k.stage(out, "wording-best"):
        wording_probe(out, c, net, maps, held, dest)
    full = dict(best, **extra, evaluation_dir=dest.name, wording=read(dest / "paired.json"))
    for key, candidate in (("best_r2r", best), ("final", rows[-1])):
        (out / (key + ".pt")).symlink_to(Path(candidate["tag"]) / "weights.pt")
    write(out / "best.json", full)
    status = k.phase_status(rows, "joint") if not finish else None
    write(out / "summary.json", dict(best_r2r=full, final=rows[-1], replay_verified=True,
          stop_reason="requested_boundary" if finish else "plateau" if status["stop"] else "epoch_budget",
          scale_rotation_complete=len(rows) >= 4, auxiliary_rotation_complete=len(rows) >= 8,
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


def prepare_supervision(stage, feedback, exposure, out, dest, rows, epoch, net, maps, core, pools, stops):
    """Keep demonstrations in every stage. Sample alternate paths only in the last one."""
    if stage not in k.JOINT_STAGES:
        raise ValueError("Unknown mixed training stage")
    exposure["stage"] = stage
    if stage == "demonstration":
        return set()
    online = stage == "feedback"
    started = time.perf_counter()
    exposure["dagger"] = keypoint_dagger.aggregate(
        out, dest, rows[-1], epoch, k.SEED, net, maps, core, pools, stops,
        sample_continuations=online)
    exposure["collection_seconds"] = time.perf_counter() - started
    if not online:
        return set()
    for src in feedback["sources"]:
        pools[src].feedback_rollouts = feedback["rollouts"]
    exposure["rollouts_per_instruction"] = feedback["rollouts"]
    return set(feedback["sources"])


def check_supervision(exposure, stats):
    """The recorded training work must agree with the selected stage."""
    stage = exposure["stage"]
    count = sum(source.get("dagger_states", 0) for source in stats["by_source"].values())
    if count != exposure.get("dagger", {}).get("states", 0):
        raise ValueError("DAgger supervision count differs from collection")
    if (stage != "demonstration") != ("dagger" in exposure):
        raise ValueError("Wrong stage for DAgger collection")
    if stage == "feedback":
        if not stats["feedback"].get("attempts") or not stats["paired_starts"]:
            raise ValueError("Missing online trials or feedback")
    elif (stats["feedback"].get("attempts") or stats["paired_starts"]
          or exposure.get("dagger", {}).get("sampled")
          or any(s.get("continuation_states") for s in stats["by_source"].values())):
        raise ValueError("Online sampling before feedback stage")


def run(out, folder, max_epochs, resume_from=None, long_routes=None, via_routes=None, *,
        grpo=False, prefixes=None, gemini=None):
    k.exit_if_paused(out)
    if grpo and resume_from is None:
        raise ValueError("Start GRPO from a supervised checkpoint")
    if prefixes is not None and via_routes is None:
        raise ValueError("Paired prefixes require their parent directory")
    manifests = keypoint_epoch.setup_root(out)
    finish = manifests != out and (manifests / "finish-after-validation").exists()
    if (manifests / "long-routes.path").is_file():
        long_routes = Path((manifests / "long-routes.path").read_text().strip())
    if (manifests / "gemini.path").is_file():
        gemini = Path((manifests / "gemini.path").read_text().strip()).resolve(strict=True)
    with k.stage(manifests, "preflight"):
        c, net, maps, core, variants, tasks, held, stops, ev, seen_ev = setup(
            manifests, folder, max_epochs, long_routes=long_routes, via_routes=via_routes, prefixes=prefixes, gemini=gemini)
        extra, focus = supplement(manifests, long_routes, core, variants, maps, stops)
        replacements = {}
        if via_routes is not None:
            replacements = load_via_routes(via_routes, folder, maps, tasks, stops)
            print("Checked multi-leg alternatives", len(replacements), flush=True)
        pairs = {}
        if prefixes is not None:
            pairs = load_prefixes(prefixes, folder, via_routes, maps, replacements, stops)
            print("Checked short and long instruction pairs", len(pairs), flush=True)
        gemini_tasks = load_gemini(gemini, folder, maps, stops) if gemini else None
        if gemini_tasks:
            print("Checked Gemini training demonstrations", len(gemini_tasks), flush=True)
        rates = c["training"]["learning_rates"]
        rows, opt = [], None
        if manifests != out:
            rows, opt, lr = keypoint_epoch.resume_epoch(out, manifests, net, maps, rates, DECAY_EPOCHS)
        elif resume_from is not None:
            from keypoint_joint_resume import resume
            rows, opt, lr = resume(out, resume_from, net, maps, core, variants, tasks, rates, DECAY_EPOCHS)
        group = keypoint_grpo.RouteGRPO() if grpo else None
        if group:
            spec = dict(source=str(resume_from), draws=keypoint_grpo.DRAWS,
                        interval_per_source=keypoint_grpo.INTERVAL, sources=["r2r", "rxr"],
                        success=1., tracking=keypoint_grpo.TRACKING, weight=keypoint_grpo.WEIGHT,
                        stop_mass_temperature=keypoint_grpo.MASS_TEMP, updates_per_group=1,
                        reference_kl=0., anchor="all demonstration losses")
            write(manifests / "grpo.json", spec)
            print("On-policy GRPO", spec, flush=True)
    with k.stage(out, "joint"):
        replay = None
        ranking = keypoint_ranking.Ranking()
        while not finish and (max_epochs is None or len(rows) < max_epochs):
            epoch = len(rows) + 1
            status = k.phase_status(rows, "joint")
            if status["stop"]:
                print("Stopping joint training after full R2R validation", status, flush=True)
                break
            k.exit_if_paused(out)
            if rows:
                keypoint_epoch.apply_if_ready(out, rows[-1]["tag"], net, maps, opt)
            tag = f"joint-{epoch:02d}"
            dest = out / tag
            print("Starting", tag, "rank at departure, execute once", status, flush=True)
            with k.stage(out, "fit-" + tag):
                dest.mkdir()
                pools = epoch_pools(core, variants, tasks, epoch, focus=focus, long_routes=extra, gemini=gemini_tasks)
                plan = make_plan(pools, f"{k.SEED}/{tag}")
                via = apply_via_routes(pools, plan, replacements) if replacements else None
                if pairs:
                    added = include_prefixes(pools, plan, pairs, f"{k.SEED}/{tag}")
                if opt is None:
                    opt, lr = k.optimizer(net, maps, rates, len(plan) * DECAY_EPOCHS)
                counts = source_counts(pools)
                manifest = {s: {d.scene for d in p.demos.values()} for s, p in pools.items()}
                if set.union(*manifest.values()) != maps.allowed:
                    raise ValueError("Training building coverage incomplete")
                exposure = dict(counts=counts, steps=len(plan), total=sum(counts.values()),
                                buildings={s: len(b) for s, b in manifest.items()})
                if gemini_tasks:
                    exposure["gemini"] = dict(
                        directory=str(gemini), cycle=GEMINI_CYCLE, part=(epoch-1) % GEMINI_CYCLE + 1,
                        available=len(gemini_tasks), scheduled=counts.get("gemini", 0),
                        routes=len({(d.scene, d.route) for d in pools["gemini"].demos.values()}))
                if via is not None:
                    exposure["via_routes"] = via
                if pairs:
                    exposure["prefixes"] = added
                if extra:
                    exposure["distant_rewrites"] = {
                        s: sum("rewrite/" + i in pools[s].demos for i in focus & p.demos.keys())
                        for s, p in core.items()
                    }
                exposure["stage"] = "departure"
                if group:
                    exposure["grpo"] = spec
                print("epoch budget", tag, exposure, flush=True)
                write(dest / "exposure.json", exposure)
                write(dest / "schedule.json", [(s, ids) for s, (ids, _) in plan])
                if replay is None:
                    replay = RouteGraphs(net, maps)
                stats = fit_plans(out, net, maps, pools, plan, opt, lr, tag, stops=stops,
                                  replay=replay, grpo=group, ranking=ranking)
                if not stats.get("rank_groups") or not stats.get("rank_batches"):
                    raise ValueError("Missing generated candidate groups")
                if group and (stats["rl_rollouts"] != keypoint_grpo.DRAWS * stats["rl_groups"]
                              or not stats["rl_signal"]):
                    raise ValueError("Invalid on-policy exposure")
                if stats["demos"] != exposure["total"] or not math.isfinite(stats["loss"]):
                    raise ValueError("Invalid departure updates")
                stats["exposure"] = exposure
                opt.zero_grad(set_to_none=True)
                save(dest / "weights.pt", dict(tag=tag, policy=net.state_dict(), map=maps.state_dict()))
                save(out / "optimizer.pt", dict(tag=tag, optimizer=opt.state_dict(), schedule=lr.state_dict(),
                                                python_rng=random.getstate(),
                                                cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()))
                write(dest / "fit.json", stats)
            k.evaluate_epoch(out, c, net, maps, ev, seen_ev, core, rows, tag, phase="joint")
        del replay
    with k.stage(out, "verify"):
        final_evaluation(out, c, net, maps, ev, seen_ev, core, held, rows, finish=finish)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--max-epochs", type=int, help="Optional hard limit independent of LR decay")
    parser.add_argument("--long-routes", type=Path)
    parser.add_argument("--via-routes", type=Path, help="Verified alternatives for synthetic expansion slots")
    parser.add_argument("--prefixes", type=Path, help="Audit-verified prefix pairs in the expansion maps")
    parser.add_argument("--resume-from", type=Path, help="Resume the same architecture at an epoch boundary")
    parser.add_argument("--gemini", type=Path, help="Replay-verified additional English instructions")
    parser.add_argument("--grpo", action="store_true", help="Add on-policy route groups to supervised continuation")
    args = parser.parse_args()
    run(args.out.resolve(), args.folder.resolve(), args.max_epochs,
        args.resume_from.resolve(strict=True) if args.resume_from else None,
        args.long_routes.resolve(strict=True) if args.long_routes else None,
        args.via_routes.resolve(strict=True) if args.via_routes else None, grpo=args.grpo,
        prefixes=args.prefixes.resolve(strict=True) if args.prefixes else None,
        gemini=args.gemini.resolve(strict=True) if args.gemini else None)

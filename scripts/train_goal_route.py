"""Adapt the B navigation weights to one ordered route on verified maps."""

import argparse
import gzip
import json
import math
import os
import random
import subprocess
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path
from time import perf_counter

import torch

from cognitive_vln.map_policy.ce_data import episodes
from cognitive_vln.map_policy.config import read, write
from cognitive_vln.map_policy.rollout import Start, score_runs
from keypoint_goal_route import GoalRoutePolicy
from keypoint_language import InstructionBank, split_encoder
from keypoint_model import FlatGraph, GeometryGraph, GraphInputs
from keypoint_plan import run_plan
from keypoint_plan_audit import plan_outcomes
from keypoint_wait import exit_if_paused


def load_parent(cfg, parent):
    model = GoalRoutePolicy(cfg)
    tokenizer, model.lower, model.tail = split_encoder(Path(cfg["data"]["text_root"]))
    model.map_encoder = FlatGraph(cfg)
    model.bank = InstructionBank()
    model.cuda()
    checkpoint = torch.load(parent / "best.pt", map_location="cpu", weights_only=True, mmap=True)
    best = read(parent / "best.json")
    if checkpoint["tag"] != best["tag"] or best["tag"] != read(parent / "selection.json")["best"]:
        raise ValueError("The selected checkpoint and evaluation disagree")
    count = model.inherit(checkpoint["weights"])
    print("Inherited", parent, best["tag"], count, "tensors. Trainable",
          sum(p.numel() for p in model.parameters() if p.requires_grad), flush=True)
    return model, tokenizer


def read_map(cfg, scene):
    graph = GeometryGraph.load(cfg, scene)
    raw = GraphInputs(cfg, scene).memory(graph, "cuda")
    if raw.ids != graph.ids:
        raise ValueError("Inconsistent graph IDs")
    frame, axes = GoalRoutePolicy.prepare_frame(raw)
    return graph, replace(frame, axes=axes)


def encode(model, memory):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        native, local = model.map_encoder(memory)
    return model.encode(replace(memory, native=native, local=local))


def register(model, tokenizer, scene, entries):
    bank = model.bank.rows
    bank.clear()
    boundary = getattr(model, "boundary_tokens", True)
    ids = tokenizer([text for _, text in entries], add_special_tokens=boundary,
                    truncation=False)["input_ids"]
    for (eid, _), row in zip(entries, ids, strict=True):
        tokens = torch.tensor(row, dtype=torch.long)
        words = tokens[1:-1] if boundary else tokens
        if not len(words) or (scene, eid) in bank:
            raise ValueError("Missing or duplicate instruction")
        bank[scene, eid].append((words, tokens))


def evaluation_roster(cfg, split):
    """Use original instructions and verified start nodes, independent of the tokenizer."""
    directory = Path(cfg["run"]) / "data"
    prompts = episodes(cfg, split)
    entries = read(directory / f"{split}-episodes.json")
    ids = [e["id"] for group in prompts.values() for e in group]
    if len(ids) != len(entries) or set(ids) != entries.keys():
        raise ValueError("Incomplete or duplicated rollout roster")
    if any(entries[e["id"]]["scene"] != sc for sc, group in prompts.items() for e in group):
        raise ValueError("Mismatched validation scene")
    return prompts, entries


def evaluation_starts(model, tokenizer, scene, group, entries):
    register(model, tokenizer, scene, [(e["id"], e["text"]) for e in group])
    return [Start(e["id"], entries[e["id"]]["start"], e["rotation"],
                  model.bank.rows[scene, e["id"]][0][0]) for e in group]


def validation_scene(cfg, model, tokenizer, sc, group, entries):
    graph, memory = read_map(cfg, sc)
    encoded = encode(model, memory)
    if entries is None:
        if any(set(e) != {"id", "text", "node", "orientation"} for e in group):
            raise ValueError("Unexpected fields in RxR inference inputs")
        register(model, tokenizer, sc, [(e["id"], e["text"]) for e in group])
        starts = [Start(e["id"], e["node"], e["orientation"], model.bank.rows[sc, e["id"]][0][0])
                  for e in group]
    else:
        starts = evaluation_starts(model, tokenizer, sc, group, entries)
    rows = []
    for batch in [starts[:1], starts[1:32], *(starts[i:i+32] for i in range(32, len(starts), 32))]:
        if not batch:
            continue
        for site, run in zip(batch, run_plan(model, encoded, graph, batch), strict=True):
            if ("ranking" in run or run.get("policy_calls", 0) > 1
                    or site.eid != run["episode"] or (not run["nodes"]) != (site.node is None)
                    or (run["nodes"] and graph.ids[site.node] != run["nodes"][0])):
                raise ValueError("Expected one unranked plan from the verified start")
            rows.append(dict(scene=sc, **run))
    model.bank.rows.clear()
    return rows


@torch.inference_mode()
def evaluate(cfg, model, tokenizer, out, *, split="val_unseen"):
    model.eval()
    start = perf_counter()
    prompts, entries = evaluation_roster(cfg, split)
    expected = {"val_unseen": 1839, "val_seen": 778}[split]
    if split == "val_seen":
        train = read(Path(cfg["run"]) / "graphs.json")["splits"]["train"]
        if not set(prompts) <= set(train):
            raise ValueError("Unexpected building in the seen validation split")
    traces = []
    for sc, group in sorted(prompts.items()):
        exit_if_paused(out.parent if split == "val_unseen" else out.parent.parent)
        traces.extend(validation_scene(cfg, model, tokenizer, sc, group, entries))
        if split == "val_unseen":
            print("R2R", sc, len(traces), round(perf_counter()-start, 1), flush=True)
    metrics = score_runs(cfg, traces, split, out)
    if not len(plan_outcomes(out)) == metrics["episodes"] == len(traces) == expected:
        raise ValueError(f"Incomplete {split} validation roster")
    write(out / "metrics.json", metrics)
    print("Validation", metrics["counts"], metrics["spl"], metrics["ndtw"],
          "waypoints", metrics["waypoint_commands"], "max GiB",
          round(torch.cuda.max_memory_allocated() / 2**30, 3), flush=True)
    return metrics


@torch.inference_mode()
def evaluate_transfer(cfg, model, tokenizer, out, rxr_config):
    """Run both transfer splits on the finalized weights during checkpoint I/O."""
    from c8_rxr_validation import input_pool, SIZE

    model.eval()
    start = perf_counter()
    folder = out / "after"
    dest = folder / "rxr-en"
    dest.mkdir(parents=True, exist_ok=False)
    prompts = read(input_pool(cfg) / "inputs.json")
    splits = read(Path(cfg["run"]) / "graphs.json")["splits"]
    if set(prompts) != set(splits["val_unseen"]) or sum(map(len, prompts.values())) != SIZE:
        raise ValueError("Incomplete RxR validation roster")
    for sc, group in sorted(prompts.items()):
        exit_if_paused(out)
        rows = validation_scene(cfg, model, tokenizer, sc, group, None)
        with gzip.open(dest / f"{sc}.jsonl.gz", "wt", compresslevel=2) as f:
            for r in rows:
                print(json.dumps(r, allow_nan=False, separators=(",", ":")), file=f)
    subprocess.run([cfg["data"]["simulator"], "scripts/c8_rxr_validation.py", str(dest),
                    str(rxr_config)], check=True, env={**os.environ, "PYTHONPATH": str(Path.cwd())})
    metrics = read(dest / "result.json")["all"]
    if metrics["n"] != SIZE:
        raise ValueError("Incomplete RxR results")
    print("after rxr-en", metrics["counts"], "seconds", round(perf_counter()-start, 1), flush=True)
    start = perf_counter()
    metrics = evaluate(cfg, model, tokenizer, folder / "val_seen", split="val_seen")
    print("after val_seen", metrics["counts"], "seconds", round(perf_counter()-start, 1), flush=True)


def demonstrations(inputs, cfg, folder, roster, *, out):
    """Join only training IDs. Reconstruct every segment on this exact graph."""
    from rxr_fit_pool import jobs

    split = read(inputs / "graphs.json")["splits"]
    records = read(folder / "coverage.json")
    rejected = set(records["held_out"]) | set(records["disconnected"]) | set(records["excluded"])
    train = set(split["train"])
    if train & set(split["val_unseen"]) or set(records["labels"]) != train:
        raise ValueError("Validation building in training split")
    starts = {src: read(inputs / "data" / name) for src, name in (
        ("r2r", "train-episodes.json"), ("rxr", "rxr_train-episodes.json"))}
    samples, maps = {}, {}
    for scene in sorted(train):
        exit_if_paused(out)
        _, memory = read_map(cfg, scene)
        maps[scene] = memory
        labels = read(folder / "labels" / f"{scene}.json")
        index = memory.index
        for src, e in jobs(scene):
            eid = e["id"]
            if eid in rejected:
                continue
            row = labels.pop(eid)
            route, y = row["route"], row["labels"]
            if (eid in samples or e["text"] != row["text"] or e["scene"] != scene
                    or src != row["source"] or e["rotation"] != row["rotation"]
                    or str(e["trajectory"]) != row["trajectory"]
                    or starts[src][eid] != dict(scene=scene, start=route[0])
                    or route[-1] not in row["stops"] or not y or len(route) < 2
                    or len(y) > cfg["policy"]["route_slots"]):
                raise ValueError(f"Misaligned training instruction {scene}/{eid}")
            walked = [route[0]]
            for col, choices in zip(y, row["choices"], strict=True):
                if col not in choices or not all(0 <= c < len(memory.rows) for c in choices):
                    raise ValueError(f"Invalid choices in {eid}")
                walked.extend(index.path(walked[-1], int(index.rows[col])))
            if walked != route:
                raise ValueError(f"Incorrect directed demonstration in {eid}")
            samples[eid] = scene, row
        if labels:
            raise ValueError(f"Unmatched labels for {scene}")
    if set(samples) | rejected != set(starts["r2r"]) | set(starts["rxr"]) | set(records["held_out"]):
        raise ValueError("Unaccounted training episodes")
    schedule = read(roster)
    ids = [eid for b in schedule for eid in b["ids"]]
    if (len(ids) != len(samples) or set(ids) != samples.keys() or len(ids) != records["used"]
            or sum(len(x["labels"]) for _, x in samples.values()) != records["points"]
            or any(samples[i][0] != b["scene"] or samples[i][1]["source"] != b["source"]
                   for b in schedule for i in b["ids"])):
        raise ValueError("Missing, repeated or misplaced demonstration in schedule")
    return maps, samples, schedule


def batch_inputs(model, tokenizer, memory, samples, ids):
    rows = [samples[i][1] for i in ids]
    register(model, tokenizer, memory.scene, [(i, samples[i][1]["text"]) for i in ids])
    starts = [Start(i, r["route"][0], r["rotation"], model.bank.rows[memory.scene, i][0][0])
              for i, r in zip(ids, rows, strict=True)]

    def padded(seq):
        return torch.nn.utils.rnn.pad_sequence([torch.tensor(x) for x in seq],
                                              batch_first=True, padding_value=-1)

    y = padded(r["labels"] for r in rows)
    sites = padded([memory.index.column[u] for u in r["stops"]] for r in rows)
    choices = [padded(r["choices"]) for r in rows]
    width = max(x.size(1) for x in choices)
    choices = torch.nn.utils.rnn.pad_sequence(
        [torch.nn.functional.pad(x, (0, width-x.size(1)), value=-1) for x in choices],
        batch_first=True, padding_value=-1)
    return starts, tuple(x.to(memory.xyz.device) for x in (y, choices, sites))


def attach_prefixes(maps, samples, records, source):
    """Assign the same eligible decisions to both training conditions."""
    if records.keys() != samples.keys() or source not in ("teacher", "policy"):
        raise ValueError("Expected exactly the matched training roster")
    counts = Counter()
    for eid, (scene, row) in samples.items():
        r = records[eid]
        expert, rollout = r["teacher"], r["policy"]
        if (r["scene"] != scene or r["source"] != row["source"] or
                len(rollout) != len(expert) or expert != row["labels"][:len(expert)] or
                len(expert) >= len(row["labels"]) or (expert and len(rollout) >= r["planned"])):
            raise ValueError(f"Misaligned history for {eid}")
        index = maps[scene].index
        prev = index.column[row["route"][0]]
        for point in rollout:
            if not 0 <= point < len(index.rows):
                raise ValueError(f"Invalid history point in {eid}")
            # Validate directed connectivity, without limiting the expanded route.
            index.path(int(index.rows[prev]), int(index.rows[point]))
            prev = point
        if rollout and not math.isfinite(index.tree(int(index.rows[prev]))[0][row["labels"][-1]]):
            raise ValueError(f"Unreachable supervised goal for {eid}")
        row["goal_prefix"] = r[source]
        counts["eligible"] += int(bool(expert))
        counts["different"] += int(expert != rollout)
    return counts


def optimizer(model):
    if hasattr(model, "qwen"):
        from goal_route_full_train import full_optimizer
        return full_optimizer(model)
    rates = {"policy": 2.e-6, "language": 3.e-7, "reestimate": 1.e-4}
    if not getattr(model, "boundary_tokens", True):
        rates.update(policy=1.e-5, language=2.e-6, projection=1.e-4)
    groups = {k: [] for k in rates}
    for name, param in model.named_parameters():
        if name.startswith("lower.") != (not param.requires_grad):
            raise ValueError(f"Unexpected frozen parameter {name}")
        if param.requires_grad:
            group = ("language" if name.startswith("tail.") else "reestimate"
                     if name.startswith("revise.") else "policy")
            if "projection" in rates and name.startswith("reader.language.adapter."):
                group = "projection"
            groups[group].append(param)
    return torch.optim.AdamW([dict(name=k, lr=rates[k], params=v) for k, v in groups.items()],
                             weight_decay=.01, fused=True)


def language_update_audit(tail, before):
    """Require a live gradient and an actual update in every unfrozen block.

    The final normalization may round to its previous FP32 value at a small
    learning rate. Report it separately from the attention and FFN weights.
    """
    parameters = dict(tail.named_parameters())
    report = {}
    stack = "blocks" if hasattr(tail, "blocks") else "layers"
    for name in [*(f"{stack}.{i}" for i in range(len(getattr(tail, stack)))), "norm"]:
        keys = [key for key in before if key.startswith(name + ".")]
        if not keys or any(parameters[key].grad is None for key in keys):
            raise ValueError(f"Missing language gradient in {name}")
        delta = torch.stack([(parameters[k].detach() - before[k]).abs().amax() for k in keys])
        gradients = torch.stack([parameters[k].grad.detach().abs().amax() for k in keys])
        peak, grad = float(delta.amax()), float(gradients.amax())
        report[name] = dict(delta=peak, gradient=grad)
        if not math.isfinite(peak) or not math.isfinite(grad) or grad == 0:
            raise ValueError(f"Invalid language gradients or weights in {name}: {report[name]}")
        if name != "norm" and peak == 0:
            raise ValueError(f"No language weight changed in {name}")
    return report


def update(model, tokenizer, opt, memory, samples, ids, *, audit, grounding=None, step=0,
           reinforcement=None):
    if hasattr(model, "qwen"):
        from goal_route_full_train import full_update
        return full_update(model, tokenizer, opt, memory, samples, ids, audit=audit,
                           batch_inputs=batch_inputs, encode=encode)
    opt.zero_grad(set_to_none=True)
    # Keep the original update batch. Microbatch only for large maps.
    width = max(1, 48000 // len(memory.xyz))
    losses, proofs = {}, []
    inspect = dict(map=model.map_encoder.geometry.weight,
                   reader=model.reader.spatial[0].weight, route=model.navigation.query[-1].weight,
                   goal=model.condition.weight, length=model.navigation.count.weight)
    if not getattr(model, "boundary_tokens", True):
        inspect["projection"] = model.reader.language.adapter[1].weight
    before = {name: p.detach().clone() for name, p in inspect.items()} if audit else {}
    if audit:
        language_before = {k: p.detach().clone() for k, p in model.tail.named_parameters()}
    for start in range(0, len(ids), width):
        batch = ids[start:start+width]
        starts, labels = batch_inputs(model, tokenizer, memory, samples, batch)
        history = None
        if "goal_prefix" in samples[batch[0]][1]:
            history = torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(samples[i][1]["goal_prefix"], dtype=torch.long) for i in batch],
                batch_first=True, padding_value=-1).to(memory.xyz.device)
        encoded = encode(model, memory)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            state = model(encoded, starts)
            loss, stats, proof = model.objective(state, *labels, audit=audit, goal_prefix=history)
            if "turns" in samples[batch[0]][1]:
                from goal_route_dagger import objective
                rows = [samples[eid][1] for eid in batch]
                # Keep the reference run's dropout and prefix draws unchanged
                # even when this batch contains additional learner histories.
                with torch.random.fork_rng(devices=[memory.xyz.device]):
                    extra, terms, trace = objective(model, state, rows, audit=audit)
                loss = loss + extra
                stats.update(terms)
                if audit:
                    proof["actions"] = trace
        weight = len(batch) / len(ids)
        (loss * weight).backward()
        for key, value in stats.items():
            losses[key] = losses.get(key, 0.) + value * weight
        del state, encoded, loss
        if reinforcement is not None:
            action = reinforcement.backward(model, memory, starts, labels[2], weight, encode,
                                             audit=audit)
            if audit:
                proof["terminal"] = action
        if audit:
            proofs.append(dict(ids=batch, **proof))
        del labels
    model.bank.rows.clear()
    if grounding is not None:
        extra_proof = grounding.backward(model, tokenizer, step, register, encode, audit)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    if audit and any(p.grad is not None for p in model.lower.parameters()):
        raise ValueError("Unexpected gradient in frozen language prefix")
    opt.step()
    details = {}
    if audit:
        delta = {k: float((p.detach()-before[k]).abs().max()) for k, p in inspect.items()}
        language = language_update_audit(model.tail, language_before)
        delta["language"] = max(x["delta"] for x in language.values())
        if not all(math.isfinite(v) and v > 0 for v in delta.values()):
            raise ValueError(f"Missing parameter update {delta}")
        details = dict(scene=memory.scene, batches=proofs, delta=delta, norm=float(norm),
                       language=language, reestimate_grad=float(model.revise.weight.grad.norm()))
        if grounding is not None:
            details["scale"] = extra_proof
    return losses, details


def save_checkpoint(path, snapshot, improved):
    """Never write through inherited links. One full checkpoint per new epoch."""
    with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
        new = Path(scratch) / "latest.pt"
        torch.save(snapshot, new)
        if improved:
            best = Path(scratch) / "best.pt"
            best.hardlink_to(new)
        new.replace(path)
        if improved:
            best.replace(path.with_name("best.pt"))


def finalize_epoch(save, transfer):
    """Join the writer even when validation fails. No updates during either task."""
    if transfer is None:
        save()
        return
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(save)
        try:
            transfer()
        finally:
            pending.result()


def fit(args, cfg, model, tokenizer):
    out = args.out
    opt = optimizer(model)
    started = perf_counter()
    maps, samples, schedule = demonstrations(args.inputs, cfg, args.demonstrations, args.roster, out=out)
    if args.prefixes:
        counts = attach_prefixes(maps, samples, read(args.prefixes), args.history)
        write(out / "history.json", dict(source=args.history, **counts))
        print("Re-estimation histories", args.history, counts, flush=True)
    print("Validated", len(maps), "buildings,", len(samples), "commands,", len(schedule),
          "batches, seconds", round(perf_counter()-started, 1), flush=True)
    first = 1
    best = None
    path = out / "latest.pt"
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if not args.qwen:
            model.load_state_dict(saved["weights"], strict=True)
        if hasattr(model, "qwen"):
            from goal_route_full_train import restore_full, set_full_lr
            restore_full(model, opt, saved)
            if args.full_lr_scale is not None:
                set_full_lr(opt, args.full_lr_scale)
            print("Full Qwen learning rates", {g["name"]: g["lr"] for g in opt.param_groups},
                  flush=True)
        else:
            opt.load_state_dict(saved["optimizer"])
        first = saved["epoch"] + 1
        if not args.fork:
            best = tuple(saved["best"])
        print("Restored epoch", first-1, "parameters with optimizer state", len(opt.state),
              "previous best", best, flush=True)
        del saved
    elif args.qwen:
        from goal_route_qwen import calibrate
        stats = calibrate(model, tokenizer, samples, args.align_targets, model.source_epoch)
        write(out / "alignment.json", stats)
        print("Training-only projection", stats, flush=True)
        torch.cuda.empty_cache()
    if first > args.epochs:
        raise ValueError("No new training epochs requested")
    if args.decisions:
        from goal_route_dagger import attach
        exit_if_paused(args.decisions)
        meta = read(args.decisions / "policy.json")
        if (not path.is_file() or first != args.epochs or meta["epoch"] != first-1
                or not path.samefile(meta["checkpoint"]) or read(args.decisions / "done.exit") != 0):
            raise ValueError("Collect fresh training decisions from this exact optimizer checkpoint")
        counts = attach(maps, samples, read(args.decisions / "decisions.json"),
                        episodes(cfg, "train"), model.navigation.count.out_features, model.radius)
        write(out / "interventions.json", counts)
        print("Learner state corrections", counts, "seconds", round(perf_counter()-started, 1),
              flush=True)
    grounding = None
    if args.scale:
        from goal_route_scale import Grounding
        grounding = Grounding(args.scale, args.inputs, cfg, out, read_map)
    for epoch in range(first, args.epochs + 1):
        rng = random.Random(cfg["seed"] + epoch)
        torch.manual_seed(cfg["seed"] + epoch)
        order = rng.sample(schedule, len(schedule))
        inspect = set()
        reinforcement = None
        if args.terminal_grpo:
            from goal_route_grpo import TerminalGRPO
            reinforcement = TerminalGRPO(next(model.parameters()).device, cfg["seed"] + epoch)
        if args.qwen or args.decisions or grounding is not None or reinforcement is not None:
            probe = random.Random(cfg["seed"] + 5000 + epoch)
            # Recheck each intervention type as well as randomly sampled later batches.
            inspect.update(probe.sample(range(1, len(order)+1), min(4, len(order))))
        if grounding is not None:
            grounding.begin(cfg["seed"] + epoch, len(order), out / f"scale-{epoch:02}.json")
            inspect.update(grounding.audit)
        if args.decisions:
            inspected = set()
            for step, batch in enumerate(order, 1):
                for eid in batch["ids"]:
                    row = samples[eid][1]
                    kinds = {x.kind for x in row["duels"]}
                    kinds.update("recovery" if x.recovery else "turn" for x in row["turns"])
                    if kinds - inspected:
                        inspect.add(step)
                        inspected.update(kinds)
        model.train()
        if hasattr(model, "lower"):
            model.lower.eval()
        torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        losses, seen, proofs = {}, Counter(), []
        write(out / f"schedule-{epoch:02}.json", order)
        for step, batch in enumerate(order, 1):
            exit_if_paused(out)
            src = batch["source"]
            ids = batch["ids"]
            losses_row, check = update(model, tokenizer, opt, maps[batch["scene"]], samples,
                                       ids, audit=not seen[src] or step in inspect,
                                       grounding=grounding, step=step, reinforcement=reinforcement)
            if check:
                proofs.append(dict(source=src, step=step, **check))
                write(out / f"checks-{epoch:02}.json", proofs)
            seen[src] += len(ids)
            for k, value in losses_row.items():
                losses[k] = losses.get(k, 0.) + len(ids)*value
            if step == 1 or step % 100 == 0 or step == len(order) or (args.full_qwen and step in (5, 20, 50)):
                means = {k: round(float(x)/seen.total(), 5) for k, x in losses.items()}
                extra = grounding.stats() if grounding is not None else {}
                if reinforcement is not None:
                    extra["terminal"] = reinforcement.stats()
                print("fit", epoch, step, "/", len(order), {**seen, **extra}, means, "s",
                      round(perf_counter()-started, 1), "max GiB",
                      round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)
        if seen.total() != len(samples):
            raise ValueError("Epoch coverage mismatch")
        report = dict(epoch=epoch, seen=dict(seen), losses=means, seconds=perf_counter()-started,
                      batches=len(order), peak_gib=torch.cuda.max_memory_allocated()/2**30,
                      rates={g["name"]: g["lr"] for g in opt.param_groups})
        if grounding is not None:
            if grounding.seen != grounding.size:
                raise ValueError("Missing ScaleVLN locations")
            report.update(grounding.stats())
        if reinforcement is not None:
            counts = reinforcement.stats()
            if (counts["groups"] != seen.total() or sum(counts[k] for k in
                    ("mixed", "all_hit", "recover", "unreachable")) != seen.total()):
                raise ValueError("Incomplete terminal policy groups")
            report["terminal"] = counts
            reinforcement = None
        write(out / f"fit-{epoch:02}.json", report)
        if epoch == args.epochs:
            grounding = None
            maps.clear()
            model.map_encoder._structure.clear()
            model.map_encoder._layouts.clear()
            torch.cuda.empty_cache()
        validation_start = perf_counter()
        metrics = evaluate(cfg, model, tokenizer, out / f"epoch-{epoch:02}")
        report["validation_seconds"] = perf_counter() - validation_start
        rank = (metrics["counts"]["success"], metrics["spl"], metrics["ndtw"])
        improved = best is None or rank > best
        if improved:
            best = rank
        snapshot = dict(epoch=epoch, weights=model.state_dict(), optimizer=opt.state_dict(), best=best)
        if args.qwen:
            snapshot["backbone"] = "Qwen3.5-0.8B"
            snapshot["full_qwen"] = hasattr(model, "qwen")
            snapshot["weights"] = {k: v for k, v in snapshot["weights"].items()
                                   if not k.startswith("lower.")}
        report.update(rank=rank, best=best)

        def save():
            started_save = perf_counter()
            save_checkpoint(path, snapshot, improved)
            report["save_seconds"] = perf_counter() - started_save
            write(out / f"epoch-{epoch:02}" / "training.json", report)
            print("Checkpoint seconds", round(report["save_seconds"], 1), flush=True)

        transfer = None
        if args.transfer_rxr_config and epoch == args.epochs:
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            transfer = partial(evaluate_transfer, cfg, model, tokenizer, out, args.transfer_rxr_config)
        finalize_epoch(save, transfer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("parent", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--gpu-fraction", type=float, default=1.)
    parser.add_argument("--qwen", type=Path, help="Local Qwen3.5-0.8B model directory")
    parser.add_argument("--full-qwen", action="store_true",
                        help="Train the complete Qwen text model as the navigation decision network")
    parser.add_argument("--full-lr-scale", type=float,
                        help="Set full Qwen rates relative to their original values after restoring AdamW. "
                             "Omit to keep the checkpoint rates.")
    parser.add_argument("--fork", action="store_true",
                        help="Start a comparison from a shared checkpoint, resetting model selection")
    parser.add_argument("--initialize-navigation", type=Path, help="Fused navigation checkpoint")
    parser.add_argument("--align-targets", type=Path, help="Training-only text alignment targets")
    parser.add_argument("--demonstrations", type=Path)
    parser.add_argument("--roster", type=Path)
    parser.add_argument("--prefixes", type=Path)
    parser.add_argument("--decisions", type=Path, help="Single-epoch training deployment traces")
    parser.add_argument("--scale", type=Path, help="Additional train-only ScaleVLN grounding data")
    parser.add_argument("--terminal-grpo", action="store_true",
                        help="Compare final actions after on-policy intermediate decisions")
    parser.add_argument("--history", choices=("teacher", "policy"))
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--transfer-rxr-config", type=Path,
                        help="Score RxR-English and R2R seen during the final checkpoint write")
    args = parser.parse_args()
    if args.full_lr_scale is not None and not (
            args.full_qwen and args.epochs > 0 and math.isfinite(args.full_lr_scale)
            and args.full_lr_scale > 0):
        parser.error("--full-lr-scale requires full Qwen training and a positive finite value")
    if args.transfer_rxr_config and not (args.full_qwen and args.epochs and args.transfer_rxr_config.is_file()):
        parser.error("Transfer validation needs a full Qwen training run and an RxR scoring config")
    if args.fork and (not args.qwen or not args.epochs or not (args.out / "latest.pt").is_file()
                      or (args.out / "best.pt").exists()):
        parser.error("Fork a shared Qwen checkpoint in a fresh output folder")
    if args.full_qwen and (not args.qwen or not (args.out / "latest.pt").is_file()
                           or args.decisions or args.terminal_grpo or args.scale
                           or (args.epochs and (not args.prefixes or args.history != "teacher"))):
        parser.error("Full Qwen needs a Qwen checkpoint and matched supervised teacher prefixes")
    if bool(args.prefixes) != bool(args.history):
        parser.error("A matched prefix file and one source must be specified together")
    if (args.decisions or args.scale or args.terminal_grpo) and not args.epochs:
        parser.error("Learner traces, reinforcement and ScaleVLN examples are training-only")
    if args.epochs < 0 or (args.epochs and not (args.demonstrations and args.roster)):
        parser.error("Training requires verified human demonstrations and a batch roster")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(args.gpu_fraction)
    cfg = read(args.inputs / "data/config.json")
    if Path(cfg["run"]) != args.inputs.resolve() or cfg["navigation"]["success_m"] != 3:
        raise ValueError("Unexpected evaluation config")
    torch.manual_seed(cfg["seed"])
    if args.qwen:
        from goal_route_qwen import load_qwen
        path = args.out / "latest.pt"
        if args.full_qwen:
            from goal_route_decision import load_full
            model, tokenizer = load_full(cfg, args.qwen, checkpoint=path)
        elif path.exists():
            model, tokenizer = load_qwen(cfg, args.qwen, checkpoint=path)
        elif args.epochs and args.initialize_navigation and args.align_targets:
            model, tokenizer = load_qwen(cfg, args.qwen, teacher=args.initialize_navigation)
        else:
            parser.error("New Qwen runs require a navigation checkpoint and aligned training targets")
    else:
        if args.initialize_navigation or args.align_targets:
            parser.error("Only Qwen transfer needs an initial navigation checkpoint and targets")
        model, tokenizer = load_parent(cfg, args.parent)
    if args.epochs:
        fit(args, cfg, model, tokenizer)
    else:
        evaluate(cfg, model, tokenizer, args.out / "r2r")


if __name__ == "__main__":
    main()

"""Train the NeoBERT fusion policy on one ordered route per instruction."""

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
from goal_route_forks import attach_forks, paraphrase_groups, route_batches
from goal_route_precision import (load_optimizer, precision_counts, split_pointer,
                                  supervised_geometry, tighten_auxiliary)
from goal_route_referents import attach_landmarks, attach_pairs, map_read, pair_loss, referent_loss
from keypoint_goal_route import GoalRoutePolicy
from keypoint_language import InstructionBank, split_encoder
from keypoint_model import FlatGraph, GeometryGraph, GraphInputs
from keypoint_plan import run_plan
from keypoint_plan_audit import plan_outcomes
from keypoint_wait import exit_if_paused
from prepare_goal_precision import TRAIN_SUCCESS_M, fingerprint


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
    weights = checkpoint["weights"]
    # The source policy used the last column for a physical move budget.
    # Only the nine rotation entries are inputs to the fusion policy.
    pose = "reader.pose.0.weight"
    if weights[pose].shape != (model.reader.pose[0].out_features, 10):
        raise ValueError("Expected the original joint policy with 9 rotation inputs and a move budget")
    weights[pose] = weights[pose][:, :9].contiguous()
    count = model.inherit(weights)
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


class DispatchMap:
    """Share one dropout-free map across a single optimizer step's policy draws.

    The supervised map uses dropout and stays separate. Each policy backward
    frees its own activations. The accumulated gradients at the two shared
    tensors reach the map parameters together before clipping and updating.
    """

    def __init__(self, model, memory):
        self.model = model
        self.memory = memory
        self.view = None

    def __call__(self, model, memory):
        if (model is not self.model or memory is not self.memory or model.training
                or model.map_encoder.training or not torch.is_grad_enabled()):
            raise ValueError("Dispatch features require the same eval policy and map with gradients")
        if self.view is None:
            encoded = encode(model, memory).memory
            self.inputs = (encoded.native, encoded.local)
            self.leaves = tuple(x.detach().requires_grad_() for x in self.inputs)
            self.view = model.encode(replace(encoded, native=self.leaves[0], local=self.leaves[1]))
        return self.view

    def backward(self):
        if self.view is None or any(x.grad is None for x in self.leaves):
            raise ValueError("Missing dispatch gradients")
        torch.autograd.backward(self.inputs, [x.grad for x in self.leaves])
        self.view = self.model = self.memory = None
        self.inputs = self.leaves = ()


def register(model, tokenizer, scene, entries):
    bank = model.bank.rows
    bank.clear()
    ids = tokenizer([text for _, text in entries], add_special_tokens=True,
                    truncation=False)["input_ids"]
    for (eid, _), row in zip(entries, ids, strict=True):
        tokens = torch.tensor(row, dtype=torch.long)
        words = tokens[1:-1]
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


def validation_scene(cfg, model, tokenizer, sc, group, entries, *, record=None):
    from goal_route_trace import capture_decisions, summarize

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
    evidence = {}
    for batch in [starts[:1], starts[1:32], *(starts[i:i+32] for i in range(32, len(starts), 32))]:
        if not batch:
            continue
        if record is None:
            runs = run_plan(model, encoded, graph, batch)
        else:
            with capture_decisions(model) as decisions:
                runs = run_plan(model, encoded, graph, batch)
            evidence.update(summarize(memory, model.radius, runs, decisions))
        for site, run in zip(batch, runs, strict=True):
            if ("ranking" in run or run.get("policy_calls", 0) > 1
                    or site.eid != run["episode"] or (not run["nodes"]) != (site.node is None)
                    or (run["nodes"] and graph.ids[site.node] != run["nodes"][0])):
                raise ValueError("Expected one unranked plan from the verified start")
            rows.append(dict(scene=sc, **run))
    model.bank.rows.clear()
    if record is not None:
        record.mkdir(exist_ok=True, parents=True)
        write(record / f"{sc}.json", evidence)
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
        traces.extend(validation_scene(cfg, model, tokenizer, sc, group, entries,
                                       record=out.parent / "observations" / out.name))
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
        rows = validation_scene(cfg, model, tokenizer, sc, group, None,
                                record=out / "observations" / "rxr")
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
    if (records.get("train_success_m") != TRAIN_SUCCESS_M
            or not inputs.samefile(records["complete"]) or cfg["navigation"]["success_m"] != 3):
        raise ValueError("Use tight human training destinations and unchanged formal scoring")
    rejected = set(records["held_out"]) | set(records["disconnected"]) | set(records["excluded"])
    train = set(split["train"])
    if train & set(split["val_unseen"]) or set(records["labels"]) != train:
        raise ValueError("Validation building in training split")
    starts = {src: read(inputs / "data" / name) for src, name in (
        ("r2r", "train-episodes.json"), ("rxr", "rxr_train-episodes.json"))}
    samples, maps = {}, {}
    for scene in sorted(train):
        exit_if_paused(out)
        if (fingerprint(inputs / "data" / f"{scene}.graph") != records["graphs"][scene]
                or fingerprint(folder / "labels" / f"{scene}.json") != records["labels"][scene]):
            raise ValueError(f"Stale precision supervision for {scene}")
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
                    or not set(row["stops"]) <= set(row["context_stops"])
                    or route[-1] not in row["stops"] or not y or len(route) < 2
                    or len(y) > cfg["policy"]["route_slots"]):
                raise ValueError(f"Misaligned training instruction {scene}/{eid}")
            # Audit-only pairing key. The policy still receives just the
            # deployed graph node, heading and command.
            row["raw_start"] = tuple(e["start"])
            walked = [route[0]]
            row["offsets"] = [0]
            for col, choices in zip(y, row["choices"], strict=True):
                if col not in choices or not all(0 <= c < len(memory.rows) for c in choices):
                    raise ValueError(f"Invalid choices in {eid}")
                walked.extend(index.path(walked[-1], int(index.rows[col])))
                row["offsets"].append(len(walked) - 1)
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
    rates = {"policy": 2.e-6, "language": 3.e-7, "reestimate": 1.e-4}
    groups = {k: [] for k in rates}
    for name, param in model.named_parameters():
        if name.startswith("routes."):
            continue
        if name.startswith("lower.") != (not param.requires_grad):
            raise ValueError(f"Unexpected frozen parameter {name}")
        if param.requires_grad:
            group = ("language" if name.startswith("tail.") else "reestimate"
                     if name.startswith("revise.") else "policy")
            groups[group].append(param)
    opt = torch.optim.AdamW([dict(name=k, lr=rates[k], params=v) for k, v in groups.items()],
                            weight_decay=.01, fused=True)
    split_pointer(model, opt)
    opt.add_param_group(dict(name="routes", lr=1.e-4, params=list(model.routes.parameters())))
    registered = [p for g in opt.param_groups for p in g["params"]]
    if (len(registered) != len(set(registered))
            or set(registered) != {p for p in model.parameters() if p.requires_grad}):
        raise ValueError("Incomplete optimizer for joint routes")
    return opt


def restore_training(model, opt, saved):
    """Initialize only joint attention on transfer. Restore all groups on continuation."""
    weights, adam = saved["weights"], saved["optimizer"]
    if not any(k.startswith("routes.") for k in weights):
        # The incoming pointer and all of its Adam moments must remain in place.
        groups = adam["param_groups"]
        current = opt.state_dict()["param_groups"]
        if ([g["name"] for g in groups] != [g["name"] for g in current[:-1]]
                or [g["params"] for g in groups] != [g["params"] for g in current[:-1]]):
            raise ValueError("Unexpected source optimizer layout")
        adam = dict(adam, param_groups=[*groups, current[-1]])
        fresh = {k: v for k, v in model.state_dict().items() if k.startswith("routes.")}
        weights = {**weights, **fresh}
        print("Initializing joint route attention on the transferred policy", flush=True)
    model.load_state_dict(weights, strict=True)
    load_optimizer(model, opt, adam)


def language_update_audit(tail, before):
    """Require a live gradient and an actual update in every unfrozen block.

    The final normalization may round to its previous FP32 value at a small
    learning rate. Report it separately from the attention and FFN weights.
    """
    parameters = dict(tail.named_parameters())
    report = {}
    for name in [*(f"blocks.{i}" for i in range(len(tail.blocks))), "norm"]:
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
           reinforcement=None, tasks=None, directions=None):
    opt.zero_grad(set_to_none=True)
    # Keep the original update batch. Microbatch only for large maps.
    width = max(1, 48000 // len(memory.xyz))
    policy_map = DispatchMap(model, memory) if reinforcement is not None else None
    # A fine teacher window must never be reused for a deployed policy decision.
    nearby = supervised_geometry(memory, model.training_radius) if model.precise else None
    policy_nearby = (reinforcement._nearby(memory, memory.xyz.device, model.radius)
                     if reinforcement is not None else None)
    losses, proofs = {}, []
    inspect = dict(map=model.map_encoder.geometry.weight,
                   reader=model.reader.spatial[0].weight, route=model.navigation.query[-1].weight,
                   goal=model.condition.weight, length=model.navigation.count.weight)
    before = {name: p.detach().clone() for name, p in inspect.items()} if audit else {}
    if audit:
        language_before = {k: p.detach().clone() for k, p in model.tail.named_parameters()}
    for batch in route_batches(ids, samples, width):
        starts, labels = batch_inputs(model, tokenizer, memory, samples, batch)
        history = None
        if "goal_prefix" in samples[batch[0]][1]:
            history = torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(samples[i][1]["goal_prefix"], dtype=torch.long) for i in batch],
                batch_first=True, padding_value=-1).to(memory.xyz.device)
        encoded = encode(model, memory)
        rows = [samples[eid][1] for eid in batch]
        named = any("landmark" in r for r in rows)
        spatial = [(i, z) for i, row in enumerate(rows) for z in row.get("cues", ())]
        plans = [(i, p) for i, row in enumerate(rows) for p in row.get("plans", ())]
        for i, z in spatial:
            if [int(starts[i].words[j-1]) for j in z["positions"]] != z["tokens"]:
                raise ValueError("Map evidence differs from actual input tokens")
        if named:
            for start_row, row in zip(starts, rows, strict=True):
                z = row.get("landmark")
                if z and [int(start_row.words[j-1]) for j in z["positions"]] != z["tokens"]:
                    raise ValueError("Misaligned landmark span in training batch")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            with map_read(model.reader, named or (audit and bool(spatial))) as projections:
                state = model(encoded, starts)
            forks = [(i, samples[eid][1]["fork"]) for i, eid in enumerate(batch)
                     if "fork" in samples[eid][1]]
            groups = paraphrase_groups(rows)
            loss, stats, proof = model.objective(state, *labels, audit=audit, goal_prefix=history,
                                                 forks=forks, paraphrases=groups, plans=plans, nearby=nearby)
            if named:
                grounding_loss, examples = referent_loss(projections, rows, len(memory.ids), audit=audit)
                loss = loss + .25 * grounding_loss
                stats["landmark"] = grounding_loss.detach()
                if audit:
                    proof["landmarks"] = examples
                del grounding_loss
            if spatial:
                from goal_route_locations import localize
                phrase_loss, examples = localize(model, state, rows, audit=audit)
                loss = loss + .25 * phrase_loss
                stats["phrase_sites"] = phrase_loss.detach()
                if audit:
                    proof["phrase_sites"] = examples
                    # Log attention on exactly the former probe for comparison.
                    # Only the shared physical-site pointer trains on dense labels.
                    with torch.no_grad():
                        _, proof["map_words"] = referent_loss(
                            projections, rows, len(memory.ids), audit=True, records=spatial)
                del phrase_loss
            del projections
            if any("co_start" in r for r in rows):
                pairs = pair_loss(state.destination, labels[2], rows)
                loss = loss + .5 * pairs
                stats["co_start"] = pairs.detach()
                if audit:
                    proof["co_start"] = [dict(row=j, **r["co_start"]) for j,r in enumerate(rows)
                                         if "co_start" in r]
            if "turns" in samples[batch[0]][1]:
                from goal_route_dagger import objective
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
            action = reinforcement.backward(model, memory, starts, labels[2], weight, policy_map,
                                             audit=audit, source=rows[0]["source"], peers=groups,
                                             rooms=[r.get("room_pair") for r in rows], nearby=policy_nearby)
            if audit:
                proof["departure_grpo"] = action
        if audit:
            if model.precise and reinforcement is None:
                proof["teacher"] = dict(graph_rows=[int(x) for x in memory.index.rows],
                                        sites=labels[2].tolist())
            proofs.append(dict(ids=batch, **proof))
        del labels
    model.bank.rows.clear()
    if directions is not None:
        direction_proof = directions.backward(model, tokenizer, memory, ids, register, policy_map,
                                               reinforcement, audit=audit)
    if policy_map is not None:
        policy_map.backward()
    if grounding is not None:
        extra_proof = grounding.backward(model, tokenizer, step, register, encode, audit)
    if tasks is not None:
        task_proof = tasks.backward(model, tokenizer, step, register, encode, audit)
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
        details["joint_grad"] = {name: float(layer.weight.grad.norm()) for name, layer in
                                     (("support", model.routes.support), ("feedback", model.routes.feedback),
                                      ("compare", model.routes.compare.attend.query))}
        if grounding is not None:
            details["scale"] = extra_proof
        if tasks is not None:
            details["extra_grpo"] = task_proof
        if directions is not None:
            details["directions"] = direction_proof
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


@torch.inference_mode()
def evaluate_sample(cfg, model, tokenizer, samples, roster, out):
    """Free navigation on a fixed training subset, after the checkpoint is saved."""
    model.eval()
    started = perf_counter()
    if set(roster) != {scene for scene, _ in samples.values()}:
        raise ValueError("Training sample must cover the training buildings only")
    results, counts = {}, {}
    for scene, ids in sorted(roster.items()):
        exit_if_paused(out)
        if not ids or any(samples[i][0] != scene for i in ids):
            raise ValueError("Wrong training sample scene")
        _, memory = read_map(cfg, scene)
        encoded = encode(model, memory)
        nearby = supervised_geometry(memory, model.radius)
        register(model, tokenizer, scene, [(i, samples[i][1]["text"]) for i in ids])
        width = min(40, max(2, 75000 // len(memory.xyz)))
        for start in range(0, len(ids), width):
            batch = ids[start:start+width]
            starts = [Start(i, samples[i][1]["route"][0], samples[i][1]["rotation"],
                            model.bank.rows[scene, i][0][0]) for i in batch]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                paths = model.plan(model(encoded, starts), nearby=nearby)
            for i, path in zip(batch, paths, strict=True):
                row = samples[i][1]
                end = path[-1] if path else row["route"][0]
                if i in results:
                    raise ValueError("Repeated training sample")
                strict = end in row["stops"]
                official = end in row["context_stops"]
                results[i] = dict(scene=scene, source=row["source"], stop=end,
                                  strict=strict, official=official)
                for key in (row["source"], "all"):
                    counts.setdefault(key, Counter()).update(n=1, strict=int(strict), official=int(official))
        del encoded, memory, nearby
    write(out / "training-sample.json", dict(counts=counts, results=results,
                                            seconds=perf_counter()-started))
    print("Training sample", counts, flush=True)


def fit(args, cfg, model, tokenizer):
    out = args.out
    opt = optimizer(model)
    started = perf_counter()
    maps, samples, schedule = demonstrations(args.inputs, cfg, args.demonstrations, args.roster, out=out)
    if args.evidence:
        from goal_route_evidence import attach_evidence
        coverage = attach_evidence(maps, samples, args.evidence, args.demonstrations, tokenizer)
        write(out / "language-coverage.json", coverage)
        print("Grounded training commands", coverage, flush=True)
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
        restore_training(model, opt, saved)
        first = saved["epoch"] + 1
        best = tuple(saved["best"])
        print("Restored epoch", first-1, "parameters with optimizer state", len(opt.state),
              "previous best", best, flush=True)
        del saved
    print("Joint walks per decision", model.routes.limit, "joint parameters",
          sum(p.numel() for p in model.routes.parameters()), flush=True)
    model.use_precision()
    if model.training_radius != TRAIN_SUCCESS_M or model.radius != cfg["navigation"]["success_m"]:
        raise ValueError("Stop supervision or inference window differs from configuration")
    print("Teacher selection", model.training_radius, "m. Inference selection", model.radius, "m. Learning rates",
          {g["name"]: g["lr"] for g in opt.param_groups}, flush=True)
    if first > args.epochs:
        raise ValueError("No new training epochs requested")
    if args.decisions:
        from goal_route_dagger import attach
        exit_if_paused(args.decisions)
        meta = read(args.decisions / "policy.json")
        if (not path.is_file() or first != args.epochs or meta["epoch"] != first-1
                or meta.get("train_success_m") != TRAIN_SUCCESS_M or meta.get("selection_m") != model.radius
                or not path.samefile(meta["checkpoint"]) or read(args.decisions / "done.exit") != 0):
            raise ValueError("Collect fresh training decisions from this exact optimizer checkpoint")
        counts = attach(maps, samples, read(args.decisions / "decisions.json"),
                        episodes(cfg, "train"), model.navigation.count.out_features, model.radius)
        evidence = read(args.decisions / "room-counts.json")
        for src, values in counts["by_source"].items():
            for name in ("tested", "repair", "protect"):
                if values.get("room_" + name, 0) != evidence[src].get(name, 0):
                    raise ValueError("Room comparison counts differ from collected traces")
        write(out / "interventions.json", counts)
        print("Learner state corrections", counts, "seconds", round(perf_counter()-started, 1),
              flush=True)
    grounding = None
    if args.scale:
        from goal_route_scale import Grounding
        grounding = Grounding(args.scale, args.inputs, cfg, out, read_map, roster=args.scale_roster)
    sources = {}
    if args.scale_grpo:
        from goal_route_scale import prepare
        from goal_route_tasks import ordered_goals
        rows, memories, _ = prepare(args.scale_grpo, args.inputs, cfg, out, read_map,
                                    roster=args.scale_roster)
        sources["scale"] = ordered_goals(rows), memories
        del rows, memories
    if args.reverie:
        from goal_route_tasks import object_goals
        sources["reverie"] = object_goals(args.reverie, maps, samples), maps
    if args.segments:
        from goal_route_tasks import segment_goals
        sources["segment"] = segment_goals(args.segments, maps, samples), maps
    inventory = tighten_auxiliary(sources)
    write(out / "auxiliary-labels.json", inventory)
    print("Precise auxiliary targets", inventory, flush=True)
    if args.landmarks or args.paired_goals:
        checks = {}
        if args.landmarks:
            from cognitive_vln.map_policy.memory_adapter import text_table
            index, _ = text_table(cfg["data"]["map_text"])
            checks["landmark"] = attach_landmarks(maps, samples, index, tokenizer)
        if args.paired_goals:
            checks["co_start"] = attach_pairs(maps, samples)
        for key in checks:
            if not any(key in row for _,row in samples.values()):
                raise ValueError(f"Empty training set for {key}")
        print("Grounding supervision", checks, flush=True)
        write(out / "grounding.json", dict(counts=checks,
              labels={eid: {k:r[k] for k in checks if k in r} for eid,(_,r) in samples.items()
                      if any(k in r for k in checks)}))
    for epoch in range(first, args.epochs + 1):
        rng = random.Random(cfg["seed"] + epoch)
        torch.manual_seed(cfg["seed"] + epoch)
        order = rng.sample(schedule, len(schedule))
        forks = attach_forks(maps, samples, cfg["seed"] + epoch)
        print("Verified forks", forks, flush=True)
        write(out / f"forks-{epoch:02}.json",
              {eid: row["fork"] for eid, (_, row) in samples.items() if "fork" in row})
        inspect = set()
        pending = {"departure", "arrival"}
        for step, batch in enumerate(order, 1):
            for eid in batch["ids"]:
                fork = samples[eid][1].get("fork")
                if fork:
                    kind = "arrival" if fork["step"] else "departure"
                    if kind in pending:
                        inspect.add(step)
                        pending.remove(kind)
            if not pending:
                break
        reinforcement = None
        if args.departure_grpo:
            from goal_route_grpo import DepartureGRPO
            reinforcement = DepartureGRPO()
        directions = None
        practice_log = None
        if args.opening_actions:
            from goal_route_direction import DirectionTasks
            directions = DirectionTasks(maps, samples, cfg["seed"] + epoch)
            write(out / f"openings-{epoch:02}.json", directions.manifest)
            print("Opening actions", directions.manifest["counts"], flush=True)
            if "segment" in sources:
                from goal_route_practice import practice
                practice_log = practice(model, tokenizer, opt, maps, samples, sources["segment"][0],
                                        reinforcement, register, encode, cfg["seed"] + epoch, out)
                write(out / f"practice-{epoch:02}.json", practice_log)
            pending = set(directions.manifest["counts"]) & {"paired", "reversed", "full"}
            for step, batch in enumerate(order, 1):
                kinds = {r.kind for i in batch["ids"] for r in directions.rows.get(i, ())}
                if pending & kinds:
                    inspect.add(step)
                    pending -= kinds
                if not pending:
                    break
        tasks = None
        if sources:
            from goal_route_tasks import ExtraTasks
            tasks = ExtraTasks(sources, len(order), len(samples),
                               cfg["seed"] + epoch, out / f"extra-grpo-{epoch:02}.json")
            inspect.update(tasks.audit)
        probe = random.Random(cfg["seed"] + 5000 + epoch)
        inspect.update(probe.sample(range(1, len(order)+1), min(4, len(order))))
        if args.evidence:
            probed = set()
            for step, batch in enumerate(order, 1):
                for eid in batch["ids"]:
                    row = samples[eid][1]
                    kinds = {c["kind"] for c in row["cues"]} | {p["kind"] for p in row["plans"]}
                    if any(c.get("opposite") for c in row["cues"]):
                        kinds.add("opposite")
                    for kind in kinds:
                        case = row["source"], kind
                        if case not in probed:
                            inspect.add(step)
                            probed.add(case)
        if args.landmarks or args.paired_goals:
            covered = set()
            for step, batch in enumerate(order, 1):
                for eid in batch["ids"]:
                    row = samples[eid][1]
                    for kind in ("landmark", "co_start"):
                        if kind not in row:
                            continue
                        info = row[kind]
                        case = (kind, row["source"], len(info.get("positive", [])) > 1,
                                bool(info.get("distant")))
                        if case not in covered:
                            inspect.add(step)
                            covered.add(case)
        if grounding is not None:
            grounding.begin(cfg["seed"] + epoch, len(order), out / f"scale-{epoch:02}.json")
            inspect.update(grounding.audit)
        if args.decisions:
            inspected = set()
            for step, batch in enumerate(order, 1):
                for eid in batch["ids"]:
                    row = samples[eid][1]
                    kinds = {x.kind for x in row["duels"]}
                    if row["departure"] is not None:
                        kinds.add("departure")
                    if "room_pair" in row:
                        kinds.add("room_" + row["room_pair"][0])
                    kinds.update("recovery" if x.recovery else "turn" for x in row["turns"])
                    if any(x.early for x in row["turns"]):
                        kinds.add("early")
                    if kinds - inspected:
                        inspect.add(step)
                        inspected.update(kinds)
        model.train()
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
                                       grounding=grounding, step=step, reinforcement=reinforcement,
                                       tasks=tasks, directions=directions)
            if check:
                proofs.append(dict(source=src, step=step, **check))
                write(out / f"checks-{epoch:02}.json", proofs)
            seen[src] += len(ids)
            for k, value in losses_row.items():
                losses[k] = losses.get(k, 0.) + len(ids)*value
            if step == 1 or step % 100 == 0 or step == len(order) or step in (5, 20, 50):
                means = {k: round(float(x)/seen.total(), 5) for k, x in losses.items()}
                extra = grounding.stats() if grounding is not None else {}
                if reinforcement is not None:
                    extra["departure_grpo"] = reinforcement.stats()
                if tasks is not None:
                    extra["extra_grpo"] = tasks.stats()
                if directions is not None:
                    extra["directions"] = directions.stats()
                print("fit", epoch, step, "/", len(order), {**seen, **extra}, means, "s",
                      round(perf_counter()-started, 1), "max GiB",
                      round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)
        if seen.total() != len(samples):
            raise ValueError("Epoch coverage mismatch")
        # selection_m records the supervised competition window. Inference has its own field.
        report = dict(epoch=epoch, seen=dict(seen), forks=forks, losses=means, seconds=perf_counter()-started,
                      joint_routes=model.routes.limit,
                      supervised_only=args.supervised_only,
                      train_success_m=TRAIN_SUCCESS_M, eval_success_m=cfg["navigation"]["success_m"],
                      selection_m=model.training_radius, inference_selection_m=model.radius,
                      auxiliary_targets=inventory,
                      batches=len(order), peak_gib=torch.cuda.max_memory_allocated()/2**30,
                      rates={g["name"]: g["lr"] for g in opt.param_groups})
        if args.evidence:
            report["evidence"] = coverage
        if grounding is not None:
            if grounding.seen != grounding.size:
                raise ValueError("Missing ScaleVLN locations")
            report.update(grounding.stats())
        if reinforcement is not None:
            counts = reinforcement.stats()
            if (counts["groups"] != seen.total() or counts["poses"] != seen.total()+counts["multi"]
                    or counts["location_only"] or counts["unreachable"]):
                raise ValueError("Incomplete departure policy groups")
            report["departure_grpo"] = counts
            report["grpo_sources"] = {s: reinforcement.stats(s) for s in seen}
            if any(report["grpo_sources"][s]["groups"] != n for s, n in seen.items()):
                raise ValueError("Departure samples assigned to wrong source")
            if args.decisions:
                for src, details in report["grpo_sources"].items():
                    if (details["room_repairs"] != evidence[src].get("repair", 0)
                            or details["room_protected"] != evidence[src].get("protect", 0)):
                        raise ValueError("Missing or repeated room comparisons during training")
            reinforcement = None
        if tasks is not None:
            report["extra_grpo"] = tasks.stats(final=True)
            tasks = None
        if directions is not None:
            report["directions"] = directions.stats(final=True)
            directions = None
        if practice_log is not None:
            report["practice"] = {k: v for k, v in practice_log.items() if k != "schedule"}
        write(out / f"fit-{epoch:02}.json", report)
        if epoch == args.epochs:
            grounding = None
            sources.clear()
            maps.clear()
            model.map_encoder._structure.clear()
            model.map_encoder._layouts.clear()
            torch.cuda.empty_cache()
        validation_start = perf_counter()
        metrics = evaluate(cfg, model, tokenizer, out / f"epoch-{epoch:02}")
        with gzip.open(out / f"epoch-{epoch:02}" / "trajectories.jsonl.gz") as traces:
            report["precision"] = precision_counts(map(json.loads, traces))
        if report["precision"]["n"] != metrics["episodes"]:
            raise ValueError("Incomplete precise validation")
        print("Exact stop validation", report["precision"], flush=True)
        report["validation_seconds"] = perf_counter() - validation_start
        rank = (metrics["counts"]["success"], metrics["spl"], metrics["ndtw"])
        improved = best is None or rank > best
        if improved:
            best = rank
        snapshot = dict(epoch=epoch, weights=model.state_dict(), optimizer=opt.state_dict(), best=best,
                        precision=report["precision"], selection_m=model.training_radius,
                        inference_selection_m=model.radius)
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
        if args.train_sample and epoch == args.epochs:
            evaluate_sample(cfg, model, tokenizer, samples, read(args.train_sample), out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("parent", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--gpu-fraction", type=float, default=1.)
    parser.add_argument("--demonstrations", type=Path)
    parser.add_argument("--roster", type=Path)
    parser.add_argument("--supervised-only", action="store_true",
                        help="Use only verified human demonstrations and their offline annotations")
    parser.add_argument("--train-sample", type=Path, help="Fixed train IDs for a post-training diagnostic")
    parser.add_argument("--prefixes", type=Path)
    parser.add_argument("--decisions", type=Path, help="Single-epoch training deployment traces")
    scale = parser.add_mutually_exclusive_group()
    scale.add_argument("--scale", type=Path, help="Additional train-only ScaleVLN grounding data")
    scale.add_argument("--scale-grpo", type=Path, help="Run branches on audited ordered ScaleVLN tasks")
    parser.add_argument("--reverie", type=Path, help="Verified training-only REVERIE object commands")
    parser.add_argument("--segments", type=Path, help="Training-only aligned intermediate locations")
    parser.add_argument("--scale-roster", type=Path,
                        help="Verify an audited export against the independently saved training ID list")
    parser.add_argument("--landmarks", action="store_true",
                        help="Align explicit stop nouns with compatible training-map instances")
    parser.add_argument("--evidence", type=Path, help="Train-only route phrases and verified decisions")
    parser.add_argument("--paired-goals", action="store_true",
                        help="Contrast disjoint training goals at the identical starting pose")
    parser.add_argument("--departure-grpo", action="store_true",
                        help="Integrate GRPO credit at departure and at the policy's actual last pose")
    parser.add_argument("--opening-actions", action="store_true",
                        help="Teach first movements at verified two-sided training poses")
    parser.add_argument("--history", choices=("teacher", "policy"))
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--transfer-rxr-config", type=Path,
                        help="Score RxR-English and R2R seen during the final checkpoint write")
    args = parser.parse_args()
    if args.supervised_only and (not args.epochs or args.decisions or args.prefixes or args.scale
            or args.scale_grpo or args.reverie or args.segments or args.opening_actions or args.departure_grpo):
        parser.error("Supervised-only training forbids policy data and auxiliary task streams")
    if args.train_sample and not (args.epochs and args.train_sample.is_file()):
        parser.error("Training sample requires a readable roster and a training epoch")
    if args.scale_roster and (not (args.scale or args.scale_grpo) or not args.scale_roster.is_file()):
        parser.error("An approved ScaleVLN roster needs its training export and a readable file")
    if (args.scale_grpo or args.reverie or args.segments or args.opening_actions) and not args.departure_grpo:
        parser.error("New on-policy tasks require departure GRPO")
    if args.transfer_rxr_config and not (args.epochs and args.transfer_rxr_config.is_file()):
        parser.error("Transfer validation needs training and an RxR scoring config")
    if bool(args.prefixes) != bool(args.history):
        parser.error("A matched prefix file and one source must be specified together")
    if (args.decisions or args.scale or args.departure_grpo or args.landmarks
            or args.evidence or args.paired_goals) and not args.epochs:
        parser.error("Additional supervision requires training")
    if args.epochs < 0 or (args.epochs and not (args.demonstrations and args.roster)):
        parser.error("Training requires verified human demonstrations and a batch roster")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(args.gpu_fraction)
    cfg = read(args.inputs / "data/config.json")
    if Path(cfg["run"]) != args.inputs.resolve() or cfg["navigation"]["success_m"] != 3:
        raise ValueError("Unexpected evaluation config")
    torch.manual_seed(cfg["seed"])
    model, tokenizer = load_parent(cfg, args.parent)
    if args.epochs:
        fit(args, cfg, model, tokenizer)
    else:
        evaluate(cfg, model, tokenizer, args.out / "r2r")


if __name__ == "__main__":
    main()

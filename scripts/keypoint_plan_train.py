"""Departure-only supervision for a complete executable keypoint itinerary."""

import math
import random
import time
from collections import Counter

import torch
from torch.nn.utils.rnn import pad_sequence

from cognitive_vln.map_policy.rollout import Start
import keypoint_ranking
from keypoint_agreement import agreement_pairs
from keypoint_grpo import INTERVAL
from keypoint_supervision import training_decisions
from keypoint_wait import exit_if_paused
from rxr_fit_pool import SEED
from rxr_scratch_batches import TEXT_WEIGHT, text_alignment
from train_c8_joint import record

METRICS = ("sequence", "length", "blank", "denoise", "length_hits", "blank_hits",
           "points", "masked_points", "exact", "spatial", "goal", "destination", "destination_hits", "agreement", "text", "loss",
           "policy_norm", "map_norm")


def waypoint_sets(demo, boundaries, index, stops, budget):
    """Swap ONE internal boundary at a time, leaving both adjacent legs exact.

    The final point has a different role. Any verified stop reachable after
    the demonstrated prefix within the physical move budget is acceptable.
    """
    route = demo.route
    sets = []
    for left, chosen, right in zip(boundaries, boundaries[1:], boundaries[2:]):
        # end[t] is the last prefix reproduced exactly from route[t].
        options = [index.column[route[j]]
                   for j in range(left+1, min(demo.end[left]+1, right))
                   if demo.end[j] >= right]
        if index.column[route[chosen]] not in options or len(set(options)) != len(options):
            raise ValueError("Incorrect intermediate waypoint alternatives")
        sets.append(options)
    last = boundaries[-2]
    prev = route[last]
    distance = index.tree(prev)[0]
    valid = [index.column[u] for u in sorted(stops)
             if u != prev and math.isfinite(distance[index.column[u]])
             and len(index.path(prev, u)) <= budget - last]
    if index.column[route[-1]] not in valid:
        raise ValueError("Reference endpoint missing from feasible training goals")
    return [*sets, valid]


def departures(demos, base, check, stops, budget):
    starts, labels, groups, destinations = [], [], [], []
    for demo in demos:
        if demo.scene != base.scene:
            raise ValueError("Batch crosses scenes")
        seg = training_decisions(demo, base.index.graph if check else None)
        first = seg.samples[0]
        if (first["t"] != 0 or first["start"] != first["node"]
                or first["node"] != demo.route[0] or seg.samples[-1]["t"] != len(demo.route)-1):
            raise ValueError("Not a complete departure-to-end demonstration")
        starts.append(Start(demo.eid, first["start"], first["initial_rotation"], demo.words))
        points = [s["node"] for s in seg.samples[1:]]
        if len(points) != demo.cost[0] or not points or points[-1] != demo.route[-1]:
            raise ValueError("Missing or extra waypoint in the physical itinerary")
        physical = []
        prev = first["node"]
        for point in points:
            physical.extend(base.index.path(prev, point))
            prev = point
        if tuple(physical) != demo.route[1:]:
            raise ValueError("Decoded labels would bypass a required arrival")
        labels.append(torch.tensor([base.index.column[p] for p in points], dtype=torch.long))
        boundaries = [s["t"] for s in seg.samples]
        # A valid destination may coincide with the penultimate demonstration
        # point. Only the supervised last movement must exclude that point.
        valid = stops[demo.eid]
        destinations.append([base.index.column[u] for u in sorted(set(valid))])
        groups.append(waypoint_sets(demo, boundaries, base.index, valid, budget))
    targets = pad_sequence(labels, batch_first=True, padding_value=-1)
    width = max(len(cols) for row in groups for cols in row)
    padded = [[cols + [-1] * (width-len(cols)) for cols in row]
              + [[-1] * width] * (targets.size(1)-len(row)) for row in groups]
    choices = torch.tensor(padded, dtype=torch.long)
    site_width = max(map(len, destinations))
    sites = torch.tensor([row + [-1] * (site_width-len(row)) for row in destinations],
                         dtype=torch.long)
    return (starts, targets.to(base.xyz.device, non_blocking=True),
            choices.to(base.xyz.device, non_blocking=True), sites.to(base.xyz.device, non_blocking=True))


def update(net, maps, pool, batch, opt, check, *, stops, replay=None, grpo=None, seed=None, ranking=None):
    ids, groups = batch
    demos = [pool.demos[i] for i in ids]
    base = maps.memories[demos[0].scene]
    if base.scene not in maps.allowed:
        raise ValueError("Invalid training building")
    starts, targets, choices, sites = departures(demos, base, check, stops, net.budget)
    opt.zero_grad(set_to_none=True)
    # groups are a separately sampled language contrastive batch. Only the
    # actual navigation demonstrations describe rows in the policy logits.
    pairs = agreement_pairs(demos, stops, base.xyz.device) if groups else None
    metrics = (replay.run(base, starts, targets, choices, sites, pairs)
               if replay is not None and groups and not check and ranking is None else None)
    if metrics is not None:
        loss, evidence = metrics[0], {}
    else:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            state = net(net.encode(maps(base)), starts)
            loss, metrics, evidence = net.objective(state, targets, choices, sites, pairs, audit=check)
    text = (text_alignment(net, pool, groups, base.xyz.device)
            if groups else loss.new_zeros(()))
    total = loss + TEXT_WEIGHT * text
    rank_stats = {}
    if ranking is not None:
        if base.scene in maps.unseen or base.scene in maps.auxiliary:
            raise ValueError("Only verified primary training scenes can supply ranking labels")
        # The shared decoder and map reader learn from grouped trajectory scores.
        critic, rank_stats, rank_audit = ranking.criterion(
            net, state, base, starts, demos, stops, seed, check)
        total = total + keypoint_ranking.WEIGHT * critic
        if check:
            evidence["ranking"] = rank_audit
    # The route gradients have already been written by a graph replay.
    # Backward on the independent paraphrase term adds into the same buffers.
    total.backward()
    rl = {}
    if grpo is not None:
        # Same parameter version, single Adam step. Preserve the demonstration
        # gradients (including captured ones) and isolate the sampling RNG.
        if check:
            before_rl = {name: [(p, p.grad.clone() if p.grad is not None else 0.)
                                for p in module.parameters() if p.requires_grad]
                         for name, module in (("policy", net), ("map", maps))}
        torch.cuda.synchronize()
        started = time.perf_counter()
        rl, sample = grpo.apply(net, maps, base, starts, demos, stops, seed, check)
        torch.cuda.synchronize()
        rl["rl_seconds"] = time.perf_counter() - started
        if check:
            sample["gradient_norms"] = {
                name: float(torch.stack([(p.grad - prev).norm() for p, prev in pairs
                                         if p.grad is not None]).norm())
                for name, pairs in before_rl.items()
            }
            del before_rl
            evidence["grpo"] = sample
    # Check both unclipped norms with the other metrics in one transfer before
    # the optimizer can consume the gradients.
    norms = [torch.nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=False)
             for m in (net, maps)]
    values = torch.cat((metrics, torch.stack([text.detach(), total.detach(), *norms]))).tolist()
    if not all(map(math.isfinite, values)):
        raise ValueError("Non-finite diffusion batch")
    stats = dict(zip(METRICS, values, strict=True))
    stats.update(rl)
    stats.update(rank_stats)
    if check:
        if evidence["here"] != [base.index.column[x.node] for x in starts]:
            raise ValueError("Start row differs from demonstrated departure")
        evidence.update(ids=ids, scene=base.scene, trajectories=[d.route for d in demos],
                        paraphrases=groups)
        # Check the pointer and length classifier independently on real data.
        audit = {**net.groups(), **maps.audit_groups(), "count": (net.navigation.count,),
                 "keys": (net.navigation.key,), "query": (net.navigation.query,)}
        if ranking is None:
            del audit['critic']
        before = {}
        for name, components in audit.items():
            params = [p for layer in components for p in layer.parameters() if p.grad is not None]
            if not params or not torch.stack([p.grad.abs().amax() for p in params]).max() > 0:
                raise ValueError("No gradient in " + name)
            before[name] = [(p, p.detach().clone()) for p in params]
    opt.step()
    if check:
        evidence["changes"] = {}
        for name, pairs in before.items():
            change = max(float((p.detach()-old).abs().amax()) for p, old in pairs)
            if not 0 < change < math.inf:
                raise ValueError("No finite update to " + name)
            evidence["changes"][name] = change
    return stats, evidence


def train(out, net, maps, pools, plan, opt, lr, tag, *, stops, replay, grpo=None, ranking=None):
    net.train()
    maps.train()
    seen = {s: set() for s in pools}
    words = {s: set() for s in pools}
    totals = {s: Counter() for s in pools}
    checks = set()
    for name in pools:
        indices = [i for i, (src, _) in enumerate(plan, 1) if src == name]
        checks.update((indices[0], indices[len(indices)//2], indices[-1],
                       random.Random(f"{SEED}/{tag}/{name}/diffusion").choice(indices)))
    # Also audit the first real batch of every new type of multi-leg task.
    sampled = set()
    for i, (src, (ids, _)) in enumerate(plan, 1):
        if src in ("geometry", "semantics"):
            for key in ids:
                if key.endswith(("/via", "/prefix")):
                    group = src, key.rsplit("/", 1)[-1], pools[src].demos[key].cost[0]
                    if group not in sampled:
                        checks.add(i)
                        sampled.add(group)
    tic = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    previous_hits = replay.hits
    sums = Counter()
    for step, (src, batch) in enumerate(plan, 1):
        exit_if_paused(out)
        ids, groups = batch
        texts = [i for group in groups for i in group] if groups else ids
        for roster, entries in ((seen[src], ids), (words[src], texts)):
            if len(set(entries)) != len(entries) or roster.intersection(entries):
                raise ValueError("Repeated training example")
            roster.update(entries)
        started = time.perf_counter()
        policy = (grpo if src in ("r2r", "rxr") and totals[src]["steps"] % INTERVAL == 0
                  else None)
        # Keep the first few hundred updates cheap while the length distribution
        # is still close to random. Train the critic on a fixed stride thereafter.
        ready = tag != "joint-01" or step >= keypoint_ranking.WARMUP
        rank = ranking if (ready and src in ("r2r", "rxr", "gemini", "composed", "envdrop_geometry")
                           and (step in checks or totals[src]["steps"] % keypoint_ranking.INTERVAL == 0)) else None
        seed = SEED + 1000000 * int(tag.split("-")[-1]) + step if policy or rank else None
        if rank and not totals[src]["rank_batches"]:
            checks.add(step)
        stats, audit = update(net, maps, pools[src], batch, opt, step in checks,
                              stops=stops, replay=replay, grpo=policy, seed=seed, ranking=rank)
        duration = time.perf_counter() - started
        stats.update(demos=len(ids), steps=1, seconds=duration)
        sums.update(stats)
        totals[src].update(stats)
        row = dict(tag=tag, source=src, step=step, lr=lr.get_last_lr(), **stats)
        record(out, "batches.jsonl", row)
        if step in checks:
            record(out, "audits.jsonl", dict(**row, **audit))
        lr.step()
        if step in (1, 5, len(plan)) or step % 50 == 0:
            print("fit", tag, step, "/", len(plan), "routes", sums["demos"],
                  "keypoints", int(sums["points"]), "loss", round(sums["loss"]/step, 4),
                  "blank", round(sums["blank"]/step, 4), "denoise", round(sums["denoise"]/step, 4),
                  "goal", round(sums["goal"]/step, 4),
                  "destination_top1", round(sums["destination_hits"]/sums["demos"], 4),
                  "count_top1", round(sums["length_hits"]/sums["demos"], 4),
                  "blank_top1", round(sums["blank_hits"]/sums["points"], 4),
                  "rank_groups", sums["rank_groups"], "rank_selected", sums["rank_selected"],
                  "rank_anchor", sums["rank_anchor"], "agreement", round(sums["agreement"]/step, 4),
                  "peak_GiB", round(torch.cuda.max_memory_allocated()/2**30, 2),
                  "graph_steps", replay.hits - previous_hits, "graphs", len(replay.graphs),
                  *(("rl_rollouts", sums["rl_rollouts"], "rl_mixed", sums["rl_mixed"],
                     "rl_seconds", round(sums["rl_seconds"], 1)) if grpo else ()),
                  "seconds", round(time.perf_counter()-tic, 1), flush=True)
    for src, pool in pools.items():
        if seen[src] != pool.demos.keys() or words[src] != pool.texts.keys():
            raise ValueError("Incomplete epoch for " + src)

    def summary(data):
        means = {k: data[k]/data["steps"] for k in
                 ("loss", "sequence", "length", "blank", "denoise", "exact", "spatial", "goal",
                  "destination", "agreement", "text")}
        if data["rank_batches"]:
            means["ranking_loss"] = data["ranking_loss"]/data["rank_batches"]
        return dict(data, **means, count_top1=data["length_hits"]/data["demos"],
                    destination_top1=data["destination_hits"]/data["demos"],
                    blank_top1=data["blank_hits"]/data["points"])
    return dict(summary(sums), by_source={s: summary(v) for s, v in totals.items()},
                elapsed=time.perf_counter()-tic, checks=len(checks),
                graph_steps=replay.hits - previous_hits, captured_graphs=len(replay.graphs),
                peak_gib=torch.cuda.max_memory_allocated()/2**30)

"""Balanced C8 supervision. Each source contributes half, regardless of sequence length."""

import pickle
import random
from collections import Counter, defaultdict
from pathlib import Path


def paired_epochs(roster, epochs, steps, per_source, seed):
    """Each roster entry is (source, building, episode). Rotate both full pools.

    Pair at the optimizer level. A batch may have several per-building forwards
    so buildings with only one source can still contribute.
    """
    if min(epochs, steps, per_source) < 1:
        raise ValueError("Empty plan")
    pools = {"r2r": [], "rxr": []}
    seen = set()
    for name, scene, eid in roster:
        if (
            name not in pools
            or eid in seen
            or (name == "rxr") != eid.startswith("rxr/")
        ):
            raise ValueError("Incorrect source or duplicate ID")
        pools[name].append((scene, eid))
        seen.add(eid)
    draws = per_source * steps
    if min(map(len, pools.values())) < draws:
        raise ValueError("Each epoch must use different instructions within a source")
    streams = {}
    for name, pool in pools.items():
        rng = random.Random(f"{seed}/{name}")
        pool = sorted(pool)
        rng.shuffle(pool)
        streams[name] = pool
    for epoch in range(epochs):
        portions = {}
        for name, pool in streams.items():
            rows = [pool[(epoch * draws + i) % len(pool)] for i in range(draws)]
            rng = random.Random(f"{seed}/{name}/{epoch}")
            # Group spatially after drawing, so coverage is not decided by scene order.
            rank = sorted({scene for scene, _ in rows})
            rng.shuffle(rank)
            order = {s: k for k, s in enumerate(rank)}
            rows.sort(key=lambda entry: order[entry[0]])
            portions[name] = rows
        batches = []
        for lo in range(0, draws, per_source):
            groups = defaultdict(list)
            for rows in portions.values():
                for scene, eid in rows[lo : lo + per_source]:
                    groups[scene].append(eid)
            batches.append(dict(groups))
        yield batches


def dense_nll(output, batch):
    """Return one mean negative log likelihood per instruction, not per token.

    A missing move target still supervises continuation. The stop target has
    no move target, and all equivalent moves form a single accepted set.
    """
    import torch
    from torch.nn import functional as F

    x, y = batch.inputs, batch.targets
    stop, pos, valid = y["stop"], y["positive"], x["valid"]
    logits = output.move_logits.float()
    if (
        not y["reliable"].all()
        or (stop & pos.any(1)).any()
        or (pos & ~valid).any()
        or not output.stop_logit.isfinite().all()
        or not (logits.isfinite() | ~valid).all()
    ):
        raise ValueError("Inconsistent demonstration label or policy output")
    loss = F.binary_cross_entropy_with_logits(
        output.stop_logit.float(), stop.float(), reduction="none"
    )
    active = pos.any(1)
    if active.any():
        m = logits[active].masked_fill(~valid[active], -torch.inf)
        correct = m.masked_fill(~pos[active], -torch.inf)
        loss = loss.index_add(
            0, active.nonzero().flatten(), m.logsumexp(1) - correct.logsumexp(1)
        )
    ep = x["episode"]
    n = x["words"].shape[0]
    count = torch.bincount(ep, minlength=n)
    stops = torch.bincount(ep[stop], minlength=n)
    if (count == 0).any() or (stops != 1).any() or not loss.isfinite().all():
        raise ValueError("Expected a complete prefix through the first STOP")
    return loss.new_zeros(n).index_add(0, ep, loss) / count


def backward_demonstrations(net, maps, memories, segments, per_source, *, weight=1.0):
    """Accumulate one balanced gradient before clipping or taking an optimizer step."""
    from cognitive_vln.map_policy.dataset import collate

    names = Counter("rxr" if s.eid.startswith("rxr/") else "r2r" for s in segments)
    if (
        per_source <= 0
        or weight <= 0
        or names != {"r2r": per_source, "rxr": per_source}
        or len({s.eid for s in segments}) != len(segments)
    ):
        raise ValueError("Unbalanced instruction batch")
    grouped = defaultdict(list)
    for seg in segments:
        if seg.scene not in maps.allowed or seg.words.requires_grad:
            raise ValueError("Bad training split or unfrozen words")
        if len(seg.events) != len(seg.samples) or any(
            r["t"] != i or r["label"]["stop"] != (i == len(seg.samples) - 1)
            for i, r in enumerate(seg.samples)
        ):
            raise ValueError("Truncated or repeated STOP")
        grouped[seg.scene].append(seg)
    totals = Counter()
    net.train()
    for scene, items in grouped.items():
        base = memories[scene]
        b = collate(items, shuffle=True).to(base.xyz.device)
        m = maps(base)
        if not m.local.requires_grad or not m.topology.requires_grad:
            raise ValueError("Missing map gradients")
        costs = dense_nll(net(m, b.inputs), b)
        (weight * costs.sum() / (2 * per_source)).backward()
        for seg, nll in zip(items, costs.detach().tolist(), strict=True):
            source = "rxr" if seg.eid.startswith("rxr/") else "r2r"
            totals[source + "_loss"] += nll / per_source
            totals[source + "_steps"] += len(seg.samples)
            totals[source + "_count"] += 1
    return dict(totals)


def load_scene(data, scene):
    import torch

    from cognitive_vln.map_policy.dataset import Segment

    folder = Path(data)
    words = torch.load(
        folder / "data/words" / f"train-{scene}.pt",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    with (folder / "traces" / (scene + ".pkl")).open("rb") as f:
        records = pickle.load(f)
    segments = {}
    online = set()
    for source, eid, text, trace, eligible in records:
        original, feat = words[eid]
        if (
            (source == "rxr") != eid.startswith("rxr/")
            or eid in segments
            or original != text
            or feat.requires_grad
            or not len(feat)
        ):
            raise ValueError("Mismatched text or episode")
        segments[eid] = Segment(scene, eid, feat, trace["events"], trace["samples"])
        if eligible:
            online.add(eid)
    if segments.keys() != words.keys():
        raise ValueError("Incomplete encoding")
    return segments, online


def dual_step(
    net,
    reference,
    maps,
    memories,
    graphs,
    demos,
    online,
    optimizer,
    scheduler,
    measure,
    temperature,
    check=False,
):
    """One update, equal source weight in both the demo and the J2 rollout losses.

    Two independent schedules allow start-near-goal tasks in the supervised
    pool without giving them a trivial immediate-stop reward in the online pool.
    Only precomputed train inputs for the first decision reach collect().
    """
    import torch
    from c8_generalization import nav2
    from c8_online import SAMPLES, check_trace, collect, replay_group

    from cognitive_vln.map_policy.rollout import Start

    per_source = len(demos) // 2
    if (
        not per_source
        or len(online) != 2 * per_source
        or sum(s.eid.startswith("rxr/") for s in online) != per_source
        or len({s.eid for s in online}) != len(online)
    ):
        raise ValueError("Unbalanced online batch")
    if any(p.requires_grad for p in reference.parameters()) or reference.training:
        raise ValueError("Expected a frozen reference")
    optimizer.zero_grad(set_to_none=True)
    result = backward_demonstrations(net, maps, memories, demos, per_source)
    by_scene = defaultdict(list)
    for seg in online:
        if seg.scene not in maps.allowed or seg.words.requires_grad:
            raise ValueError("Invalid online inputs")
        row = seg.samples[0]
        if row["t"] or row["node"] != row["start"]:
            raise ValueError("Expected the original start")
        by_scene[seg.scene].append(
            Start(seg.eid, row["start"], row["initial_rotation"], seg.words)
        )
    net.eval()
    costs = Counter()
    for scene, starts in by_scene.items():
        m = memories[scene]
        graph = graphs[scene]
        with torch.no_grad():
            trials = collect(net, maps(m), graph, starts, temperature)
            targets = measure(scene, trials)
            prior = nav2(m)
        for i, start in enumerate(starts):
            sub = slice(i * SAMPLES, (i + 1) * SAMPLES)
            if check:
                for trial in trials[sub]:
                    check_trace(trial, graph, start)
            loss, stats = replay_group(
                net,
                reference,
                maps,
                m,
                prior,
                trials[sub],
                targets[sub],
                temperature,
                check,
            )
            (loss / (2 * per_source)).backward()
            src = "rxr" if start.eid.startswith("rxr/") else "r2r"
            costs[src + "_online"] += 1
            for k, v in zip(
                ("expected", "residual", "kl", "visited"),
                stats.detach().tolist(),
                strict=True,
            ):
                costs[src + "_" + k] += v / per_source
    for name, obj in (("policy", net), ("map", maps)):
        result[name + "_grad"] = torch.nn.utils.clip_grad_norm_(
            obj.parameters(), 1.0, error_if_nonfinite=True
        ).item()
    if check:
        saved = {
            g["name"]: [
                (p, p.detach().clone()) for p in g["params"] if p.grad is not None
            ]
            for g in optimizer.param_groups
        }
        if any(p.grad is not None for p in reference.parameters()):
            raise ValueError("Reference received gradients")
    optimizer.step()
    scheduler.step()
    if check:
        result["changed"] = []
        for name, entries in saved.items():
            if (
                not entries
                or not torch.stack([p.isfinite().all() for p, _ in entries]).all()
                or not any(not torch.equal(p, q) for p, q in entries)
            ):
                raise ValueError("Missing or non-finite update in " + name)
            result["changed"].append(name)
        result["dense_ids"] = [s.eid for s in demos]
        result["online_ids"] = [s.eid for s in online]
    return {**result, **costs}

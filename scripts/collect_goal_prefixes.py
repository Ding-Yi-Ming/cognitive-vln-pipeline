"""Generate matched teacher and policy prefixes, on the training split only."""
import argparse
import random
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import torch
from train_goal_route import (read, write, load_parent, exit_if_paused, demonstrations,
                              batch_inputs, encode)


def matched_prefix(row, points, memory, rng):
    index = memory.index
    predicted = [index.column[p] for p in points]
    start = row["route"][0]
    budget = 0
    for node in points:
        step = index.path(start, node)
        if node == start or not step or step[-1] != node:
            raise ValueError("Invalid training rollout")
        budget += len(step)
        start = node
    teacher = row["labels"]
    common = min(len(predicted), len(teacher)) - 1
    depth = rng.randint(1, common) if common > 0 else 0
    reason = "eligible" if depth else "no_common_intermediate"
    if depth and int(index.metric_depth[predicted[depth-1], teacher[-1]]) == 255:
        depth, reason = 0, "unreachable"
    record = dict(scene=memory.scene, source=row['source'], teacher=teacher[:depth],
                  policy=predicted[:depth], planned=len(points), reason=reason)
    return record, budget


def decision_trace(row, points, memory, horizons, terminal, budget):
    """Record the deployed plan before consulting the training stop set."""
    index = memory.index
    count = len(horizons) - 1
    if (count < 0 or len(points) not in (count, count + 1)
            or any(h <= j + 1 for j, h in enumerate(horizons[:-1]))
            or horizons[-1] != count + 1):
        raise ValueError("Invalid rollout horizon")
    here = row["route"][0]
    spent = 0
    for node in points:
        part = index.path(here, node)
        if node == here or not part or part[-1] != node:
            raise ValueError("Invalid rollout leg")
        spent += len(part)
        here = node
    if index.column[here] != terminal or spent > budget:
        raise ValueError("Training rollout and decision trace disagree")
    return dict(scene=memory.scene, source=row["source"], start=row["route"][0],
                moves=list(points[:count]), end=here, horizons=horizons, edges=spent,
                success=here in row["stops"])


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "parent", "checkpoint", "demonstrations", "roster", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--decisions", action="store_true")
    args = parser.parse_args()
    w = args.out
    w.mkdir(parents=True, exist_ok=True)
    cfg = read(args.inputs / "data/config.json")
    torch.cuda.set_per_process_memory_fraction(.4)
    torch.manual_seed(cfg["seed"])
    net, tok = load_parent(cfg, args.parent)
    saved = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=True)
    if args.decisions:
        print("Collecting training decisions", args.checkpoint, "epoch", saved["epoch"], flush=True)
        write(w / "policy.json", dict(epoch=saved["epoch"], checkpoint=str(args.checkpoint.resolve())))
    rng = random.Random(cfg["seed"] + saved["epoch"] + 1)
    net.load_state_dict(saved["weights"], strict=True)
    net.eval()
    del saved

    maps, samples, schedule = demonstrations(
        args.inputs, cfg, args.demonstrations, args.roster, out=w)
    groups = defaultdict(list)
    for batch in schedule:
        groups[batch["scene"]].extend(batch["ids"])
    split = read(args.inputs / "graphs.json")["splits"]
    if set(groups) != set(split["train"]) or set(groups) & set(split["val_unseen"]):
        raise ValueError("Expected training buildings only")

    result = {}
    counts = {source: Counter() for source in ("rxr", "r2r")}
    begin = perf_counter()
    for scene, ids in sorted(groups.items()):
        exit_if_paused(w)
        memory = maps[scene]
        encoded = encode(net, memory)
        width = min(40, max(2, 75000 // len(memory.xyz)))
        for off in range(0, len(ids), width):
            exit_if_paused(w)
            batch = ids[off:off+width]
            starts, _ = batch_inputs(net, tok, memory, samples, batch)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                planned = net.plan(net(encoded, starts), trace=args.decisions)
                if args.decisions:
                    plans, horizons, terminals = planned
                else:
                    plans = planned
            for j, (eid, points) in enumerate(zip(batch, plans, strict=True)):
                recorded_scene, row = samples[eid]
                if args.decisions:
                    if eid in result or recorded_scene != scene:
                        raise ValueError(f"Invalid training ID {scene}/{eid}")
                    record = decision_trace(row, points, memory, horizons[j], terminals[j], net.budget)
                    result[eid] = record
                    c = counts[row["source"]]
                    c["all"] += 1
                    c["success"] += int(record["success"])
                    c["decisions"] += len(horizons[j])
                    c["direct"] += int(len(horizons[j]) == 1)
                    c["finish_here"] += int(len(points) < len(horizons[j]))
                    continue
                record, spent = matched_prefix(row, points, memory, rng)
                if eid in result or recorded_scene != scene or spent > net.budget:
                    raise ValueError(f"Invalid training rollout {scene}/{eid}")
                result[eid] = record
                c = counts[row["source"]]
                c["all"] += 1
                c[record["reason"]] += 1
                c["different"] += int(record["teacher"] != record["policy"])
                c["steps"] += len(record["policy"])
        net.bank.rows.clear()
        del encoded
        print("prefixes", scene, len(result), round(perf_counter()-begin, 1),
              "peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)
    if result.keys() != samples.keys() or not result:
        raise ValueError("Training roster mismatch")
    write(w / ("decisions.json" if args.decisions else "prefixes.json"), result)
    write(w / "counts.json", counts)
    print("Training only", counts, flush=True)


if __name__ == "__main__":
    main()

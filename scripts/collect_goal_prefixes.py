"""Generate matched teacher and policy prefixes, on the training split only."""
import argparse
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import torch
from prepare_goal_precision import TRAIN_SUCCESS_M
from goal_route_room import contrast, departure_gaps, room_view, training_views
from goal_route_trace import proposals
from keypoint_ordered import reachable_sites
from keypoint_plan import decision_geometry, destination_choice
from train_goal_route import (read, write, load_parent, exit_if_paused, demonstrations,
                              batch_inputs, encode)


def matched_prefix(row, points, memory, rng):
    index = memory.index
    predicted = [index.column[p] for p in points]
    start = row["route"][0]
    edges = 0
    for node in points:
        step = index.path(start, node)
        if node == start or not step or step[-1] != node:
            raise ValueError("Invalid training rollout")
        edges += len(step)
        start = node
    teacher = row["labels"]
    common = min(len(predicted), len(teacher)) - 1
    depth = rng.randint(1, common) if common > 0 else 0
    reason = "eligible" if depth else "no_common_intermediate"
    if depth and not math.isfinite(index.tree(points[depth-1])[0][teacher[-1]]):
        depth, reason = 0, "unreachable"
    record = dict(scene=memory.scene, source=row['source'], teacher=teacher[:depth],
                  policy=predicted[:depth], planned=len(points), reason=reason)
    return record, edges


def departure_choices(state, plans, horizons, radius):
    """Re-evaluate the departure belief at the same last position as the policy."""
    index = state.index
    arrivals = [index.column[p[len(h)-2]] if len(h) > 1 else -1
                for p, h in zip(plans, horizons, strict=True)]
    last = state.here.new_tensor(arrivals)
    here = torch.where(last < 0, state.here, last)
    allowed = reachable_sites(state.map_memory, here)
    _, near = decision_geometry(index, here.device, radius)
    chosen = destination_choice(state.destination.masked_fill(~allowed, -torch.inf), near)
    return [int(index.rows[j]) for j in chosen.tolist()]


def initial_candidates(state, horizons, radius, *, limit=5):
    """Score at the start, then keep distinct competing stop neighbourhoods.

    These are proposals for training. A multi-leg plan uses the whole initial
    belief, so its top proposal need not be a waypoint or the executed stop.
    """
    scores = state.destination.masked_fill(~state.reachable, -torch.inf)
    direct = scores.new_tensor([len(h) == 1 for h in horizons], dtype=torch.bool)
    return proposals(state.index, scores, direct, radius, limit=limit)


def decision_trace(row, points, memory, horizons, terminal):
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
    if index.column[here] != terminal:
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
    net.load_state_dict(saved["weights"], strict=True)
    net.use_precision()
    if args.decisions:
        print("Collecting training decisions", args.checkpoint, "epoch", saved["epoch"], flush=True)
        write(w / "policy.json", dict(epoch=saved["epoch"], checkpoint=str(args.checkpoint.resolve()),
                                      train_success_m=TRAIN_SUCCESS_M, selection_m=net.radius))
    rng = random.Random(cfg["seed"] + saved["epoch"] + 1)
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
    views = training_views(cfg, maps, split) if args.decisions else {}
    pairs = {source: Counter() for source in ("rxr", "r2r")}
    if args.decisions:
        write(w / "room-edits.json", {sc: rows for sc, (rows, _) in views.items()})
    counts = {source: Counter() for source in ("rxr", "r2r")}
    begin = perf_counter()
    for scene, ids in sorted(groups.items()):
        exit_if_paused(w)
        memory = maps[scene]
        encoded = encode(net, memory)
        if args.decisions:
            alternate = encode(net, room_view(memory, views[scene])) if views[scene][0] else None
            nearby = decision_geometry(memory.index, memory.xyz.device, net.radius)[1]
        width = min(40, max(2, 75000 // len(memory.xyz)))
        for off in range(0, len(ids), width):
            exit_if_paused(w)
            batch = ids[off:off+width]
            starts, labels = batch_inputs(net, tok, memory, samples, batch)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                state = net(encoded, starts)
                planned = net.plan(state, trace=args.decisions)
                if args.decisions:
                    plans, horizons, terminals = planned
                    prior = departure_choices(state, plans, horizons, net.radius)
                    candidates = initial_candidates(state, horizons, net.radius)
                    # Same model, pose, text, graph and batch order. Keep all object nodes.
                    if alternate is not None:
                        alt_state = net(alternate, starts)
                        paths, lengths, ends = net.plan(alt_state, trace=True)
                        alt_picks = initial_candidates(alt_state, lengths, net.radius, limit=1)
                        alt_gaps = departure_gaps(alt_state, labels[2], nearby)
                    gaps = departure_gaps(state, labels[2], nearby)
                else:
                    plans = planned
            for j, (eid, points) in enumerate(zip(batch, plans, strict=True)):
                recorded_scene, row = samples[eid]
                if args.decisions:
                    if eid in result or recorded_scene != scene:
                        raise ValueError(f"Invalid training ID {scene}/{eid}")
                    record = decision_trace(row, points, memory, horizons[j], terminals[j])
                    record["prior"] = prior[j]
                    record["departure_candidates"] = candidates[j]
                    record["stop_gap"] = gaps[j]
                    if alternate is not None:
                        view = decision_trace(row, paths[j], memory, lengths[j], ends[j])
                        view.update(departure_candidates=alt_picks[j], stop_gap=alt_gaps[j])
                        if not view["moves"] and alt_picks[j][0] != view["end"]:
                            raise ValueError("Direct room comparison disagrees with the policy")
                        pair = contrast(record, view, row["stops"])
                        counts_for_source = pairs[row["source"]]
                        counts_for_source["tested"] += 1
                        counts_for_source["success"] += view["success"]
                        counts_for_source["won"] += view["success"] and not record["success"]
                        counts_for_source["lost"] += record["success"] and not view["success"]
                        if pair:
                            counts_for_source[pair[0]] += 1
                        record["without_inventory"] = view
                    if not record["moves"] and candidates[j][0] != record["end"]:
                        raise ValueError("Direct dispatch disagrees with the initial proposal")
                    result[eid] = record
                    c = counts[row["source"]]
                    c["initial_hit"] += int(candidates[j][0] in row["stops"])
                    c["covered"] += int(any(u in row["stops"] for u in candidates[j]))
                    c["all"] += 1
                    c["success"] += int(record["success"])
                    c["decisions"] += len(horizons[j])
                    c["direct"] += int(len(horizons[j]) == 1)
                    c["finish_here"] += int(len(points) < len(horizons[j]))
                    continue
                record, spent = matched_prefix(row, points, memory, rng)
                if eid in result or recorded_scene != scene:
                    raise ValueError(f"Invalid training rollout {scene}/{eid}")
                result[eid] = record
                c = counts[row["source"]]
                c["all"] += 1
                c[record["reason"]] += 1
                c["different"] += int(record["teacher"] != record["policy"])
                c["steps"] += len(record["policy"])
        net.bank.rows.clear()
        del encoded
        if args.decisions:
            del alternate, nearby
            write(w / f"room-{scene}.json", {i: result[i] for i in ids})
        print("prefixes", scene, len(result), round(perf_counter()-begin, 1),
              "peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)
    if result.keys() != samples.keys() or not result:
        raise ValueError("Training roster mismatch")
    write(w / ("decisions.json" if args.decisions else "prefixes.json"), result)
    write(w / "counts.json", counts)
    if args.decisions:
        write(w / "room-counts.json", pairs)
        print("Room contrasts", pairs, flush=True)
    print("Training only", counts, flush=True)


if __name__ == "__main__":
    main()

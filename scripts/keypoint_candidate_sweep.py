"""Nested candidate counts on one frozen model. Separate generation and Habitat scoring."""

import argparse
from collections import Counter, defaultdict
import gzip
from itertools import groupby
import json
import math
from pathlib import Path
import random
from time import perf_counter

from keypoint_wait import exit_if_paused


COUNTS = (1, 5, 10, 20, 50)
SIZES = {"r2r": 1839, "rxr-en": 3669, "val_seen": 778, "train": 2048, "heldout": 512}


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def choose(scores, complete, count):
    """Same feasibility, first-index tie break and all-failed fallback as ranking.winners."""
    if len(scores) != len(complete) or not 1 <= count <= len(scores):
        raise ValueError("Invalid candidate prefix")
    if not all(math.isfinite(x) for x in scores[:count]):
        raise ValueError("Nonfinite candidate score")
    return max(range(count), key=lambda i: scores[i] if complete[i] else -math.inf)


def more_routes(net, state, starts, geometry, seed):
    import torch
    from keypoint_grpo import sample
    from keypoint_ranking import DRAWS, expand

    gen = torch.Generator(device=state.here.device).manual_seed(seed)
    draws, _, _, _ = sample(net, state, geometry, gen, shared_noise=True)
    # A truncated block should not always take the shortest length stratum first.
    order = list(range(DRAWS))
    random.Random(seed).shuffle(order)
    return [[expand(state.index, start.node, draws[i*DRAWS + j], net.budget)
             for j in order] for i, start in enumerate(starts)]


def sweep(net, encoded, starts, times):
    """One shared map read. Preserve the first five candidates, scores and ordering."""
    import torch
    from keypoint_plan import decision_geometry
    from keypoint_ranking import DRAWS, EVAL_SEED, EndpointCritic, propose

    torch.cuda.synchronize()
    begin = perf_counter()
    state = net(encoded, starts)
    geo = decision_geometry(state.index, state.here.device, net.radius)
    groups = propose(net, state, starts, geo, None)
    rows = [dict(options=[], scores={}, chosen={}, complete=[]) for _ in starts]
    for count in COUNTS:
        while len(groups[0]) < count:
            block = (len(groups[0])-1) // DRAWS
            for g, new in zip(groups, more_routes(net, state, starts, geo, EVAL_SEED+block), strict=True):
                g.extend(new)
        # Comparisons are set-dependent. A larger prefix must not change the five-way scores.
        inputs = EndpointCritic.inputs(state, [g[:count] for g in groups], geo[1], starts)
        scores = net.critic(*inputs).sigmoid().tolist()
        for row, group, values in zip(rows, groups, scores, strict=True):
            for q in group[len(row["options"]):count]:
                row["options"].append([state.index.graph.ids[u] for u in q.points])
                row["complete"].append(q.complete)
            row["scores"][count] = values
            row["chosen"][count] = choose(values, row["complete"], count)
        if count > 1:
            times[len(groups[0])] += perf_counter() - begin
    return rows


def batches(ctx, split):
    """Match the evaluator's input order and initial single-episode latency batch."""
    from cognitive_vln.map_policy.rollout import Start
    from cognitive_vln.static_map.common import load
    from c8_rxr_validation import POOL, SPLIT

    if split == "rxr-en":
        for scene, records in sorted(read(POOL/"inputs.json").items()):
            if scene not in ctx.maps.unseen:
                raise ValueError("Unexpected RxR scene")
            words = load(POOL/"data/words"/f"{SPLIT}-{scene}.pt")
            starts = []
            for row in records:
                text, x = words[row["id"]]
                if text != row["text"] or set(row) != {"id", "node", "orientation", "text"}:
                    raise ValueError("Unverified RxR instruction")
                starts.append(Start(row["id"], row["node"], row["orientation"], x))
            yield scene, starts
    elif split in ("r2r", "val_seen"):
        yield from (ctx.ev if split == "r2r" else ctx.seen).roster.scenes.items()
    else:
        pools = [ctx.held] if split == "heldout" else ctx.pools.values()
        for pool in pools:
            yield from pool.starts.items()


def generate(ctx, split):
    import torch

    started = perf_counter()
    times = Counter()
    count = active = 0
    ids = set()
    with gzip.open(ctx.out/f"{split}.jsonl.gz", "wt", compresslevel=1) as output:
        for scene, starts in batches(ctx, split):
            graph = ctx.maps.graphs[scene]
            encoded = ctx.net.encode(ctx.maps(ctx.maps.memories[scene]))
            parts = [starts[i:i+32] for i in range(0, len(starts), 32)]
            if split not in ("train", "heldout"):
                parts[:1] = [starts[:1], starts[1:32]]
            for part in parts:
                exit_if_paused(ctx.out)
                ready = [s for s in part if s.node is not None]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    results = sweep(ctx.net, encoded, ready, times) if ready else []
                if len(ready) != len(results):
                    raise ValueError("Missing plans")
                plans = iter(results)
                for s in part:
                    row = dict(scene=scene, episode=s.eid, start=None)
                    if s.node is not None:
                        row.update(next(plans), start=graph.ids[s.node])
                    print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=output)
                    ids.add(s.eid)
                count += len(part)
                active += len(ready)
            if split in ("r2r", "rxr-en") or count % 100 < 5:
                print("Generated", split, scene, count, round(perf_counter()-started, 2), flush=True)
    if count != len(ids) or count != SIZES[split]:
        raise ValueError("Missing or duplicate evaluation ID")
    cost = dict(n=count, attached=active, seconds=perf_counter()-started,
                read_and_rank_seconds=dict(times), peak_gib=torch.cuda.max_memory_allocated()/2**30)
    write(ctx.out/f"{split}-time.json", cost)
    print("Generation", split, cost, flush=True)


def run(args):
    import torch
    from keypoint_ranking import EndpointCritic, EVAL_SEED
    from train_route_adaptation import setup, check_frozen

    ctx = setup(args.base, args.snapshot, args.prepared, args.out, "sweep")
    rank = read(args.rank/"config.json")
    best = read(args.rank/"endpoint/summary.json")
    state = torch.load(args.rank/"endpoint/best.pt", weights_only=True, map_location="cpu")
    if (rank["tag"] != ctx.tag or Path(rank["source"]) != ctx.base
            or rank["mode"] != "ranking" or best["tag"] != state["tag"]
            or best["baseline"] != ctx.tag or read(args.rank/"verify.exit") != 0):
        raise ValueError("Scorer and generator do not share the same verified parent")
    head = EndpointCritic(ctx.c["model"], rank["widths"]["endpoint"])
    head.load_state_dict(state["weights"], strict=True)
    ctx.net.critic = head.cuda().eval().requires_grad_(False)
    ctx.frozen.extend((p, p._version) for p in ctx.net.critic.parameters())
    check_frozen(ctx)
    write(args.out/"sweep.json", dict(tag=ctx.tag, rank=str(args.rank), critic=state["tag"],
                                     prefixes=COUNTS, first_seed=EVAL_SEED, budget=ctx.net.budget))
    with torch.inference_mode():
        for split in SIZES:
            torch.cuda.reset_peak_memory_stats()
            generate(ctx, split)
            check_frozen(ctx)


def old_runs(folder, split):
    from keypoint_plan_audit import verify_plan
    result = {}
    for f in (folder/split).glob("*.jsonl.gz"):
        with gzip.open(f, "rt") as fp:
            for trace in map(json.loads, fp):
                verify_plan(trace)
                eid = trace["episode"]
                if eid in result:
                    raise ValueError("Duplicate original episode")
                result[eid] = {k: trace[k] for k in ("nodes", "scene", "status")}
                if trace["nodes"]:
                    result[eid]["ranking"] = trace["ranking"]
                if "metrics" in trace:
                    result[eid]["success"] = trace["metrics"]["success"]
    if split not in ("r2r", "val_seen"):
        metrics = read(folder/split/"metrics.json")
        for group in ([metrics] if split == "rxr-en" else metrics.values()):
            for eid, row in group.items():
                result[eid]["success"] = row["success"]
    if len(result) != SIZES[split]:
        raise ValueError("Incomplete original evaluation")
    return result


def references(cfg, split):
    from cognitive_vln.map_policy.ce_data import episodes, group_episodes
    if split == "rxr-en":
        from c8_rxr_validation import RAW, SPLIT
        def raw(name):
            with gzip.open(RAW/f"val_unseen_guide_{name}.json.gz", "rt") as f:
                return json.load(f)
        return group_episodes(raw("en")["episodes"], raw("gt"), SPLIT)
    if split in ("train", "heldout"):
        return None
    return episodes(cfg, "val_unseen" if split == "r2r" else split)


def replay(index, start, plan, complete):
    """Expand exactly the directed legs and physical edge budget used by execute()."""
    graph = index.graph
    nodes = [start]
    path = [graph.xyz[start]]
    status, length = "STOP", 0.
    if not plan and not complete:
        status = "INCOMPLETE"
    for point, _ in groupby(plan):
        for nxt in index.path(nodes[-1], point):
            if len(nodes) == 118:
                status = "MOVE_LIMIT"
                break
            edge = graph.edge(nodes[-1], nxt)
            path.extend(edge.path[1:])
            nodes.append(nxt)
            length += edge.length
        if status == "MOVE_LIMIT":
            break
    if complete != (status == "STOP"):
        raise ValueError("Candidate completion and route execution disagree")
    return dict(nodes=[graph.ids[i] for i in nodes], path=path, length_m=length, status=status)


def outcomes(row, reference, index, positions, surface, episode):
    from cognitive_vln.map_policy.scoring import score

    record = reference["ranking"]
    scores, complete, options = row["scores"], row["complete"], row["options"]
    if (len(options) != max(COUNTS) or any(len(scores[str(k)]) != k for k in COUNTS) or
            record["options"] != options[:5] or record["complete"] != complete[:5]
            or record["chosen"] != row["chosen"]["5"]):
        raise ValueError(f"Original five or scorer decision changed for {row['episode']}")
    picks = {k: choose(scores[str(k)], complete[:k], k) for k in COUNTS}
    if any(row["chosen"][str(k)] != j for k, j in picks.items()):
        raise ValueError("Selection changed during scoring")
    runs, success, metrics = {}, [], {}
    for j, plan in enumerate(options):
        key = (tuple(plan), complete[j])
        if key not in runs:
            run = replay(index, positions[row["start"]], [positions[p] for p in plan], complete[j])
            final = run["path"][-1]
            hit = run["status"] == "STOP" and surface.distance(final, episode["goal"]) < 3.
            runs[key] = run, hit
        run, hit = runs[key]
        success.append(hit)
        if j == picks[5] and (run["status"] != reference["status"] or
                              run["nodes"] != reference["nodes"] or hit != reference["success"]):
            raise ValueError("Original five-way execution changed")
        if j in picks.values():
            if key not in metrics:
                metrics[key] = score(surface, episode, run, 3.)
            if metrics[key]["success"] != hit:
                raise ValueError("Actual and diagnostic outcomes disagree")
    result = {}
    for k, j in picks.items():
        m = metrics[(tuple(options[j]), complete[j])]
        result[k] = Counter(n=1, hit=int(success[j]), available=int(any(success[:k])),
                            won=int(success[j] and not success[0]), lost=int(success[0] and not success[j]),
                            entered=int(m["entered"]), missed=int(m["missed"]),
                            ndtw_sum=m["ndtw"], spl_sum=m["spl"],
                            distinct=len(set(map(tuple, options[:k]))),
                            endpoints=len({tuple(t[-1:]) for t in options[:k]}))
    return result


def measure(args, split, cfg):
    from cognitive_vln.map_policy.geometry_graph import GeometryGraph, Surface
    from keypoint_paths import PointIndex
    from rxr_fit_pool import jobs

    started = perf_counter()
    prior = old_runs(args.rank/"endpoint/best-eval", split)
    refs = references(cfg, split)
    counts = defaultdict(lambda: defaultdict(Counter))
    lengths = {}
    for tag in (["T", "Y"] if split == "train" else
                [{"r2r": "R", "val_seen": "S", "rxr-en": "X", "heldout": "T"}[split]]):
        lengths[tag] = read(args.prepared.parent.parent/"coverage24"/f"traces-{tag}.json")["I09"]
    with gzip.open(args.out/f"{split}.jsonl.gz", "rt") as fp:
        for scene, rows in groupby(map(json.loads, fp), key=lambda r: r["scene"]):
            exit_if_paused(args.out)
            gold = ({e["id"]: e for _, e in jobs(scene)} if refs is None
                    else {e["id"]: e for e in refs[scene]})
            graph = GeometryGraph.load(cfg, scene)
            index = PointIndex(graph)
            positions = {name: j for j, name in enumerate(graph.ids)}
            surface = Surface(cfg, next(iter(gold.values()))["asset"])
            for row in rows:
                eid = row["episode"]
                old = prior.pop(eid)
                tag = ("Y" if eid.startswith("rxr/") else "T") if split == "train" else next(iter(lengths))
                ref = lengths[tag][eid.split("/")[-1]]
                if (scene != old["scene"] or ref["scene"] != scene or
                        old["nodes"][:1] != ([] if row["start"] is None else [row["start"]])):
                    raise ValueError("Wrong scene or initial node")
                if row["start"] is None:
                    stats = {k: Counter(n=1, unattached=1) for k in COUNTS}
                else:
                    stats = outcomes(row, old, index, positions, surface, gold[eid])
                name = ("train-rxr" if tag == "Y" else "train-r2r") if split == "train" else split
                for k, stat in stats.items():
                    counts[name]["all", k].update(stat)
                    counts[name]["long" if ref["gt"] >= 12 else "short", k].update(stat)
    if prior:
        raise ValueError("Missed episodes")
    result = {}
    for name, bins in counts.items():
        result[name] = {}
        for label in ["all", "short", "long"]:
            detail = {k: dict(bins[label, k]) for k in COUNTS}
            for k in COUNTS:
                a = bins[label, k]
                if (a["hit"] != bins[label, 1]["hit"]+a["won"]-a["lost"] or
                        not a["hit"] <= a["available"] <= a["n"]):
                    raise ValueError("Unpaired result")
            result[name][label] = detail
        print("Verified", name, [(k, bins["all", k]["hit"], bins["all", k]["available"])
                                for k in COUNTS], flush=True)
    elapsed = perf_counter()-started
    write(args.out/f"{split}-scores.json", dict(results=result, seconds=elapsed))
    print("Scoring seconds", split, round(elapsed, 2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    for name in ["base", "snapshot", "prepared", "rank", "out"]:
        parser.add_argument(name, type=Path)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if not args.score:
        run(args)
        return
    cfg = read(args.base/"data/config.json")
    if cfg["navigation"]["success_m"] != 3 or read(args.out/"sweep.json")["budget"] != 117:
        raise ValueError("Wrong scoring conditions")
    all_results = {}
    for split in SIZES:
        all_results.update(measure(args, split, cfg))
    write(args.out/"summary.json", all_results)


if __name__ == "__main__":
    main()

"""Fixed-budget ablations. Training data are physically separate from C diagnostics."""
import gzip
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch
from c8_generalization import stage
from keypoint_wait import exit_if_paused
from keypoint_model import configure, initialize
from keypoint_rollout import Evaluation
from rxr_fit_pool import POOL, SEED, read
from rxr_scratch_batches import (
    BATCH, joint_schedule, load_training, training_probes, update,
)
from train_k4 import (
    FOLDER, PHASES, evaluate_epoch, optimizer, record, restore, seed_all, select_r2r,
)
from train_c8_joint import outcomes
from cognitive_vln.map_policy.config import write
from cognitive_vln.static_map.common import load, save


def route_sets(pool, seed=SEED):
    """Nested trajectory samples, not independent draws of paraphrases."""
    by_scene = defaultdict(list)
    for key, ids in sorted(pool.routes.items()):
        if any(i in pool.demos for i in ids):
            by_scene[key[0]].append(key)
    rng = random.Random(f"trajectory/{seed}")
    order = []
    for keys in by_scene.values():
        rng.shuffle(keys)
        order.extend(((i + 0.5)/len(keys), rng.random(), key) for i, key in enumerate(keys))
    order = [k for _, _, k in sorted(order)]
    n = len(order)
    sets = {name: set(order[:round(f*n)]) for name, f in (("A1", .25), ("A2", .5), ("A3", 1))}
    # Ensure even buildings with one route are represented, without enlarging a subset.
    for name in ("A2", "A1"):
        eligible = sets["A3" if name == "A2" else "A2"]
        selected = sets[name] & eligible
        for k in order:
            if len(selected) == round(n * (.25 if name == "A1" else .5)):
                break
            if k in eligible:
                selected.add(k)
        sizes = Counter(k[0] for k in selected)
        for scene in sorted(by_scene):
            if not sizes[scene]:
                add = next(k for k in order if k[0] == scene and k in eligible)
                remove = next(k for k in reversed(order) if k in selected and sizes[k[0]]>1)
                selected.remove(remove)
                selected.add(add)
                sizes[remove[0]] -= 1
                sizes[scene] += 1
        sets[name] = selected
    buildings = list(by_scene)
    rng.shuffle(buildings)
    concentrated = [k for scene in buildings for k in by_scene[scene]]
    sets["A_buildings"] = set(concentrated[:len(sets["A2"])])
    if not sets["A1"] <= sets["A2"] <= sets["A3"]:
        raise ValueError("Subsets are not nested")
    return sets


def recycle(rows, rng):
    rows = list(rows)
    if not rows:
        raise ValueError("Empty sample stream")
    while True:
        rng.shuffle(rows)
        yield from rows


def imitation_plan(pool, allowed, template, wording=None):
    """Match step sizes and the number of sampled instructions to the mixed arm."""
    rng = random.Random(f"draw/{SEED}")
    routes = defaultdict(list)
    utterances = {}
    for key in sorted(allowed):
        routes[key[0]].append(key)
        options = sorted(i for i in pool.routes[key] if i in pool.demos)
        random.Random(f"words/{SEED}/{key}").shuffle(options)
        utterances[key] = options
    scenes = sorted(routes)
    # Deterministic proportional allocation keeps scene exposure comparable.
    draws = Counter()
    streams = {s: recycle(routes[s], random.Random(f"{SEED}/{s}")) for s in scenes}
    index = Counter()
    groups = recycle(sorted(allowed), rng)
    batches = []
    for _, (ids, peers) in template:
        scene = min(scenes, key=lambda s: draws[s]/len(routes[s]))
        batch = []
        for _ in ids:
            key = next(streams[scene])
            options = utterances[key]
            choice = 0 if wording == "one" else index[key] % len(options)
            batch.append(options[choice])
            index[key] += 1
            draws[scene] += 1
        labels = []
        if not wording:
            while len(labels) < len(peers):
                key = next(groups)
                if pool.routes[key] not in labels:
                    labels.append(pool.routes[key])
        batches.append(("r2r", (batch, labels)))
    if set(index) != allowed:
        raise ValueError("Insufficient budget to cover selected routes")
    return batches


def make_plans(pools):
    # A4 consumes every executable demonstration once. Its batch sizes define
    # a common update and example budget for all other arms.
    template = joint_schedule(pools, f"{SEED}/controls")
    sets = route_sets(pools["r2r"])
    plans = {k: imitation_plan(pools["r2r"], v, template) for k,v in sets.items()}
    plans["A4"] = template
    for name in ("one", "many"):
        plans["A_" + name] = imitation_plan(pools["r2r"], sets["A3"], template, name)
    return plans


def inventory(pools, plan):
    counts = Counter()
    observed, texts, buildings = set(), set(), set()
    for source, (ids, groups) in plan:
        pool = pools[source]
        if len({pool.demos[i].scene for i in ids}) != 1:
            raise ValueError("Mixed buildings inside one update")
        buildings.add(pool.demos[ids[0]].scene)
        observed.update(ids)
        texts.update(i for g in groups for i in g)
        counts[source] += len(ids)
    keys = {(src, *key) for src,pool in pools.items() for key,ids in pool.routes.items()
            if any(i in observed for i in ids)}
    if set(counts) == {"r2r"}:
        for key,ids in pools["r2r"].routes.items():
            if any(i in texts for i in ids) and ("r2r", *key) not in keys:
                raise ValueError("Held-out route in auxiliary text supervision")
    return dict(updates=len(plan), examples=sum(counts.values()), sources=dict(counts),
                buildings=sorted(buildings), routes=len(keys), unique_action_ids=len(observed),
                unique_auxiliary_ids=len(texts))


# B1 shares all of A3. B2 and B4 fork the exact optimizer and model state at halfway.
ARMS = ("A3", "A1", "A2", "A4", "B2", "B4", "B3", "A_buildings", "A_one", "A_many")
FORKS = {"B2", "B4"}


def method(arm, block):
    if arm == "B3" or (arm == "B4" and block == 2):
        return "reinforcement"
    if arm == "B2" and block == 2:
        return "correction"
    return "imitation"


def exposure(pools, history, metrics):
    """Split fixed probes by actual exposure. An untrained RxR probe is not training fit."""
    out = {}
    for source, pool in pools.items():
        observed, text, buildings = set(), set(), set()
        for src,(ids, groups) in history:
            if src == source:
                observed.update(ids)
                text.update(i for g in groups for i in g)
                buildings.add(pool.demos[ids[0]].scene)
        same_route = {i for ids in pool.routes.values() if observed.intersection(ids) for i in ids}
        counts = defaultdict(lambda: Counter(n=0, success=0, text_seen=0))
        for i, row in metrics[source].items():
            if i in observed:
                key = "trained"
            elif i in same_route:
                key = "other_instruction"
            elif pool.demos[i].scene in buildings:
                key = "other_route"
            else:
                key = "building_without_source_actions"
            counts[key].update(n=1, success=int(row["success"]), text_seen=int(i in text))
        out[source] = dict(counts)
    return out


def fit(dest, arm, block, net, maps, pools, plan, opt, lr, stops):
    from keypoint_feedback import feedback_update
    from time import perf_counter

    seed_all(SEED + block)
    mode = method(arm, block)
    tag = f"r2r-{block:02d}"
    net.train()
    maps.train()
    checks = set()
    for src in sorted({s for s,_ in plan}):
        indices = [i for i,(s,_) in enumerate(plan,1) if s == src]
        spot = random.Random(f"{SEED}/{tag}/{src}/audit").choice(indices)
        checks.update((indices[0], spot, indices[len(indices)//2], indices[-1]))
    tic = perf_counter()
    totals = Counter()
    for step,(source,(ids, groups)) in enumerate(plan,1):
        exit_if_paused(dest.parent)
        check = step in checks
        if mode == "imitation":
            stats = update(net, maps, pools[source], (ids, groups), opt, check)
            expected = sum(1+pools[source].demos[i].cost[0] for i in ids)
            if stats["decisions"] != expected or stats["decisions"]-stats["go_labels"] != len(ids):
                raise ValueError("Wrong imitation target counts")
        else:
            if source != "r2r":
                raise ValueError("Online feedback requires training R2R labels")
            stats = feedback_update(net, maps, pools[source], ids, opt, stops,
                                    mode == "reinforcement", check, groups)
        row = dict(tag=tag, source=source, step=step, method=mode, lr=lr.get_last_lr(), **stats)
        if check:
            record(dest, "audits.jsonl", dict(paraphrases=groups, **row))
        record(dest, "batches.jsonl", {k:v for k,v in row.items() if k != "supervision"})
        totals.update(examples=len(ids), decisions=int(stats["decisions"]),
                      rollout_success=stats.get("rollout_success", 0), loss=stats["action"],
                      sampled_actions=stats.get("sampled_actions",0))
        lr.step()
        if step in (1,5,len(plan)) or step%50 == 0:
            print(arm, tag, mode, step, "/", len(plan), "examples", totals["examples"],
                  "decisions", totals["decisions"], "loss", round(totals["loss"]/step,4),
                  "rollout hits", totals["rollout_success"], "s", round(perf_counter()-tic,1), flush=True)
    opt.zero_grad(set_to_none=True)
    return dict(method=mode, steps=len(plan), seconds=perf_counter()-tic, **totals)


def save_model(dest, tag, net, maps):
    (dest/tag).mkdir()
    save(dest/tag/"weights.pt", dict(tag=tag, policy=net.state_dict(), map=maps.state_dict()))


def experiment(out, arm, c, net, maps, ev, seen_ev, pools, plan, stops):
    import c8_rxr_validation

    dest = out/arm
    dest.mkdir()
    midpoint = (len(plan)+1)//2
    rows = []
    restore(out, "initial", net, maps)
    opt, lr = optimizer(net, maps, PHASES["r2r"], len(plan))
    if arm in FORKS:
        (dest/"r2r-01").symlink_to("../A3/r2r-01", target_is_directory=True)
        restore(dest, "r2r-01", net, maps)
        state = load(out/"A3/midpoint.pt")
        opt.load_state_dict(state["optimizer"])
        lr.load_state_dict(state["schedule"])
        del state
        if lr.last_epoch != midpoint:
            raise ValueError("Optimizer did not resume at the common fork")
        with (out/"A3/epochs.jsonl").open() as f:
            rows.append(json.loads(next(f)))
        record(dest,"epochs.jsonl",rows[0])
    for block, (left,right) in enumerate(((0,midpoint),(midpoint,len(plan))),1):
        if block <= len(rows):
            continue
        tag = f"r2r-{block:02d}"
        with stage(dest, "fit-"+tag):
            stats = fit(dest, arm, block, net, maps, pools, plan[left:right], opt, lr, stops)
            if lr.last_epoch != right:
                raise ValueError("Unexpected update count")
            save_model(dest, tag, net, maps)
            write(dest/tag/"fit.json",stats)
            if arm == "A3" and block == 1:
                save(dest/"midpoint.pt", dict(optimizer=opt.state_dict(), schedule=lr.state_dict()))
        evaluate_epoch(dest,c,net,maps,ev,seen_ev,pools,rows,tag)
        write(dest/tag/"exposure.json",exposure(pools,plan[:right],read(dest/tag/"train/metrics.json")))
    result = select_r2r(rows)
    # Fixed final budget is the primary comparison, best-on-R2R is reported separately.
    winner = result["best_r2r"]["tag"]
    del opt, lr
    with stage(dest,"verify"):
        restore(dest,winner,net,maps)
        ev.run(net,maps,len(rows)+1,dest/"replay")
        if outcomes(dest/"replay") != outcomes(dest/winner/"r2r"):
            raise ValueError("R2R replay differs")
        rxr = c8_rxr_validation.validate(c,net,maps,ev,int(winner[-2:]),dest/"rxr-replay")
        if (rxr["all"] != result["best_r2r"]["rxr"] or
                read(dest/"rxr-replay/metrics.json") != read(dest/winner/"rxr-en/metrics.json")):
            raise ValueError("RxR replay differs")
        result.update(arm=arm, replay_verified=True)
        write(dest/"summary.json",result)
        print("Verified arm",arm,"best",winner,flush=True)
    return result


def scored_rows(root, split):
    if split == "rxr-en":
        import c8_rxr_validation

        scenes = read(c8_rxr_validation.POOL / "audit.json")["entries"]
        return {(scenes[i]["scene"], i): m for i,m in read(root/split/"metrics.json").items()}
    with gzip.open(root/split/"trajectories.jsonl.gz","rt") as stream:
        return {(row["scene"],row["episode"]): row["metrics"] for row in map(json.loads,stream)}


def paired(first, second):
    summary = {}
    for split, n in (("r2r",1839),("val_seen",778),("rxr-en",3669)):
        a,b = scored_rows(first,split),scored_rows(second,split)
        if a.keys() != b.keys() or len(a) != n:
            raise ValueError("Cannot compare different validation episodes")
        counts, scenes = Counter(), defaultdict(Counter)
        for key,m in a.items():
            old, new = bool(m["success"]),bool(b[key]["success"])
            for c in (counts,scenes[key[0]]):
                c.update(n=1, before=int(old), after=int(new), gained=int(new and not old),
                         lost=int(old and not new), net=int(new)-int(old))
        summary[split] = dict(**counts, buildings=dict(scenes))
    return summary


def run(data, out):
    from keypoint_feedback import success_sets

    exit_if_paused(out)
    with stage(out, "preflight"):
        info = read(FOLDER/"english.json")
        c = configure(out, dict(seed=SEED, sources=["r2r","rxr"], phases=PHASES,
                               batch=BATCH, freeze_text_backbone=True, train_probe_samples=1024,
                               selection="fixed final budget and separately best R2R validation",
                               initial_goal_share=.5, compare_routes=True,
                               experiment="fixed_budget_data_and_feedback"))
        if c["navigation"]["success_m"] != 3 or c["policy"]["edge_budget"] != 117:
            raise ValueError("Evaluation specification changed")
        seed_all(SEED)
        pools = load_training(FOLDER, info, c)
        info = training_probes(info, read(POOL/"roster.json"), pools, 1024)
        write(out/"english.json",info)
        stops = success_sets(read(data), pools["r2r"])
        plans = make_plans(pools)
        for name in ("B2", "B3", "B4"):
            midpoint = (len(plans["A3"])+1)//2
            plans[name] = [(src,(ids, [] if method(name,1+int(i>=midpoint)) == "reinforcement" else groups))
                           for i,(src,(ids,groups)) in enumerate(plans["A3"])]
        inventories = {}
        for name, plan in plans.items():
            row = inventory(pools,plan)
            if row["updates"] != 3477 or row["examples"] != 27407:
                raise ValueError("Unequal budget")
            with gzip.open(out/(name+"-batches.json.gz"),"wt") as f:
                json.dump(plan,f)
            inventories[name] = row
            print("budget",name,len(row["buildings"]),"buildings",row["routes"],"routes",row["sources"])
        if (inventories["A2"]["routes"] != inventories["A_buildings"]["routes"]
                or inventories["A_one"]["unique_action_ids"] != inventories["A3"]["routes"]
                or inventories["A4"]["sources"] != {"r2r":10176,"rxr":17231}):
            raise ValueError("Unexpected exposure contrast")
        write(out/"budgets.json",inventories)
        seed_all(SEED)
        net,maps,provenance = initialize(c,info,"cuda")
        save_model(out,"initial",net,maps)
        write(out/"initialization.json",dict(**provenance, policy=net.parameter_counts(),
                                           alias={"B1":"A3"}, order=ARMS))
        ev = Evaluation(c,"cuda",memories=maps.memories)
        seen_ev = Evaluation(c,"cuda",split="val_seen",memories=maps.memories)
        if (set(info["train"]) & set(info["unseen"]) or set(ev.roster.scenes) != maps.unseen
                or not set(seen_ev.roster.scenes) <= maps.allowed):
            raise ValueError("Unexpected evaluation split")
        (out/"B1").symlink_to("A3",target_is_directory=True)
    results = {}
    with stage(out,"controls"):
        for arm in ARMS:
            exit_if_paused(out)
            with stage(out,arm):
                results[arm] = experiment(out,arm,c,net,maps,ev,seen_ev,pools,plans[arm],stops)
                write(out/"partial.json",results)
                # Keep comparisons at exactly the same optimizer budget, regardless of peak.
                comparisons = {"A1": ["A3"], "A2": ["A1","A3"], "A4": ["A3"],
                               "B2": ["A3"], "B4": ["A3","B2"], "B3": ["A3","B4"],
                               "A_buildings": ["A2"], "A_many": ["A_one","A3"]}
                for ref in comparisons.get(arm, []):
                    diff = paired(out/ref/"r2r-02",out/arm/"r2r-02")
                    write(out/arm/("vs-"+ref+".json"),diff)
    with stage(out,"verify"):
        if any(not v["replay_verified"] or v["final"]["tag"] != "r2r-02" for v in results.values()):
            raise ValueError("Incomplete controls")
        write(out/"summary.json",dict(arms=results, alias={"B1":"A3"}))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))

"""Supervised-only continuation of the best fusion policy on independent commands."""

import argparse
import copy
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import torch
from torch.nn.utils.rnn import pad_sequence

from cognitive_vln.map_policy.config import read, write
from cognitive_vln.map_policy.rollout import Start
from goal_route_changes import outcomes
from goal_route_evidence import positions
from goal_route_expansion_data import load_external
from goal_route_locations import localize
from goal_route_precision import load_optimizer, stop_competition, supervised_geometry
from goal_route_referents import map_read, referent_loss
from goal_route_review import compare
from goal_route_scale import location_loss, schedule
from keypoint_plan import destination_loss, run_plan
from keypoint_wait import exit_if_paused
from prepare_goal_precision import TRAIN_SUCCESS_M
from train_goal_route import (encode, evaluate, evaluate_transfer, finalize_epoch,
                              language_update_audit, load_parent, optimizer, read_map, register,
                              save_checkpoint)


def restore(g, cfg):
    parent = g / "fusion10/practice08"
    model, tokenizer = load_parent(cfg, g.parent / "B/joint")
    opt = optimizer(model)
    rates = {group["name"]: group["lr"] for group in opt.param_groups}
    saved = torch.load(parent / "best.pt", map_location="cpu", mmap=True, weights_only=True)
    best = tuple(read(parent / "epoch-08/training.json")["rank"])
    if saved["epoch"] != 8 or tuple(saved["best"]) != best or best[0] != 1266:
        raise ValueError("Expected the saved fusion winner on v9 maps")
    model.load_state_dict(saved["weights"], strict=True)
    load_optimizer(model, opt, saved["optimizer"])
    rates["pointer"] = 2 * rates["policy"]
    for group in opt.param_groups:
        group["lr"] = rates[group["name"]]
    model.use_precision()
    model.eval()
    if model.training_radius != TRAIN_SUCCESS_M or model.radius != 3.:
        raise ValueError("Wrong teacher or evaluation radius")
    print("Strictly restored", parent / "best.pt", best, "Adam states", len(opt.state), "LR", rates,
          "parameters", sum(p.numel() for p in model.parameters()),
          "trainable", sum(p.numel() for p in model.parameters() if p.requires_grad), flush=True)
    return model, tokenizer, opt, best


def full_routes(pool, seed):
    """Use the real ordered demonstrations without learning an all-direct length prior."""
    direct, multi = [], []
    for rows in pool.values():
        for r in rows.values():
            if r.get("ordered") and (r["group"] == "scale_prior" or r["corroborated"]):
                (multi if len(r["labels"]) > 1 else direct).append(r["id"])
    return set(multi + random.Random(seed).sample(direct, min(len(multi), len(direct))))


def demonstrated_history(r, index, rng):
    """Return an executable teacher prefix, never an input to the departure read."""
    path = r["route"]
    if len(path) < 3 or len(set(path)) != len(path) or r["points"][-1] != path[-1]:
        raise ValueError("A non-repeating demonstration with an interior pose is required")
    if len(r["points"]) > 1:
        # Use a real dispatch and the full history leading to it.
        nodes = r["points"][:rng.randrange(1, len(r["points"]))]
        kind = "dispatch"
    else:
        # The shortest-path controller can traverse a named landmark without
        # dispatching there. Re-read at that pose, without teaching a new length.
        anchors = sorted({c["step"] for c in r["cues"]
                          if c["kind"] == "place" and c["name"] != r["anchor"]
                          and 0 < c["step"] < len(path)-1})
        nodes = [path[rng.choice(anchors or range(1, len(path)-1))]]
        kind = "landmark" if anchors else "interior"
    executed = [path[0]]
    for p in nodes:
        executed.extend(index.path(executed[-1], p))
    if len(executed) >= len(path) or executed != path[:len(executed)]:
        raise ValueError("Arrival labels must follow a strict prefix of the demonstration")
    return [int(index.column[p]) for p in nodes], kind


def arrival_objective(model, state, rows, sites, nearby, audit):
    """Predict the destination using only the confirmed portion of each walk."""
    histories = [r["history"] for r in rows]
    sizes = sites.new_tensor([len(h) for h in histories])
    width = max(map(len, histories))
    prefix = sites.new_tensor([h + [-1] * (width-len(h)) for h in histories])
    owner = torch.arange(len(rows), device=sites.device)
    readout = model.decision(state, owner, prefix, sizes)
    # All measured stops are equivalent here. Do not require a further
    # movement if the teacher prefix already reaches a valid approach.
    goal = destination_loss(readout.goal, sites).mean()
    competition, proof = stop_competition(readout.goal, sites, nearby, audit=audit)
    if audit:
        if not torch.equal(readout.here, prefix[owner, sizes-1]):
            raise ValueError("Wrong arrival pose")
        proof.update(here=readout.here.tolist(), history=histories,
                     kind=[r["history_kind"] for r in rows])
        if any(ok != (chosen in line) for ok, chosen, line in
               zip(proof["hit"], proof["chosen"], sites.tolist(), strict=True)):
            raise ValueError("Incorrect arrival supervision")
    return goal, competition, proof


def inputs(model, tokenizer, m, records):
    bank = model.bank.rows
    bank.clear()
    starts, rows, targets = [], [], []
    encoded = tokenizer([r["text"] for r in records], return_offsets_mapping=True,
                        add_special_tokens=True, truncation=False)
    for r, ids, offsets in zip(records, encoded["input_ids"], encoded["offset_mapping"], strict=True):
        key = m.scene, r["id"]
        if r["scene"] != m.scene or key in bank or len(ids) <= 2 or r["group"] not in (
                "scale_prior", "scale_extra", "reverie"):
            raise ValueError("Unverified source or duplicate instruction")
        tokens = torch.tensor(ids, dtype=torch.long)
        words = tokens[1:-1]
        bank[key].append((words, tokens))
        starts.append(Start(r["id"], r["start"], r["rotation"], words))
        targets.append([int(m.index.column[p]) for p in r["stops"]])
        cues = []
        for c in r["cues"]:
            pos = positions(r["text"], offsets, c["span"])
            if not pos:
                raise ValueError(f"Misaligned phrase {key} {c}")
            sites = c["sites"] if r["group"] == "reverie" else [int(m.index.column[r["route"][c["step"]]])]
            cues.append(dict(c, positions=pos, tokens=[ids[j] for j in pos], sites=sites,
                             weight=1. / len(r["cues"])))
        r = dict(r, cues=cues)
        if r["group"] == "reverie" and cues:
            # An official object ID and a single explicit noun can train the
            # shared map read against reachable instances of the same type.
            c, = cues
            r["landmark"] = dict(c, positive=[r["object_row"]], local=[], distant=r["rivals"])
        for c in cues + ([r["landmark"]] if "landmark" in r else []):
            if [int(words[j-1]) for j in c["positions"]] != c["tokens"]:
                raise ValueError("Training phrase does not match actual model input")
        rows.append(r)
    width = max(map(len, targets))
    sites = torch.tensor([a + [-1] * (width-len(a)) for a in targets], device=m.xyz.device)
    return starts, sites, rows


def route_objective(model, state, rows, selected, sites, nearby, audit):
    use = [i for i, r in enumerate(rows) if r["id"] in selected]
    if not use:
        return state.destination.new_zeros(()), {}, {}
    owner = torch.tensor(use, device=sites.device)
    sub = copy.copy(state)
    for key, value in vars(state).items():
        if torch.is_tensor(value):
            setattr(sub, key, value.index_select(0, owner))
    targets = pad_sequence([torch.tensor(rows[i]["labels"]) for i in use],
                           batch_first=True, padding_value=-1).to(sites.device)
    loss, terms, proof = model.objective(sub, targets, targets[..., None], sites[owner],
                                         audit=audit, nearby=nearby)
    if audit:
        proof.update(indices=use, labels=targets.tolist())
    return loss * len(use) / len(rows), terms, proof


def step_loss(model, tokenizer, m, records, selected, audit=False):
    """Teacher targets only. Closed-loop inference runs separately on the fixed sample."""
    starts, sites, rows = inputs(model, tokenizer, m, records)
    is_object = rows[0]["group"] == "reverie"
    if any((r["group"] == "reverie") != is_object for r in rows):
        raise ValueError("Mixed maps or target types")
    model.train()
    model.lower.eval()
    nearby = supervised_geometry(m, model.training_radius)
    named = any("landmark" in r for r in rows)
    encoded = encode(model, m)
    with torch.autocast(m.xyz.device.type, enabled=m.xyz.is_cuda, dtype=torch.bfloat16):
        with map_read(model.reader, named) as projections:
            state = model(encoded, starts)
        if is_object:
            goal = destination_loss(state.destination, sites).mean()
        else:
            exact = sites.new_tensor([r["labels"][-1] for r in rows])
            goal = location_loss(state.destination, exact, sites).mean()
        competition, checks = stop_competition(state.destination, sites, nearby, audit=audit)
        arrival = {}
        if not is_object:
            later, later_competition, arrival = arrival_objective(model, state, rows, sites, nearby, audit)
            if audit:
                arrival.update(departure_loss=float(goal.detach()), arrival_loss=float(later.detach()))
            # Keep a constant per-instruction weight, even on long walks.
            goal = (goal + later) * .5
            competition = (competition + later_competition) * .5
        words, phrases = localize(model, state, rows, audit=audit)
        landmark, nouns = (referent_loss(projections, rows, len(m.ids), audit=audit)
                           if named else (goal.new_zeros(()), []))
        route, terms, trace = route_objective(model, state, rows, selected, sites, nearby, audit)
    sft = goal + .5 * competition.mean() + .25 * (words + landmark) + route
    stats = dict(goal=goal.detach(), competition=competition.mean().detach(), phrase=words.detach(),
                 landmark=landmark.detach(), route_aux=route.detach(), sft=sft.detach())
    proof = {}
    if audit:
        if state.here.tolist() != [int(m.index.column[r["start"]]) for r in rows]:
            raise ValueError("The teacher read a different starting pose")
        for i, line in enumerate(sites.tolist()):
            good = set(line) - {-1}
            if good != {int(m.index.column[p]) for p in rows[i]["stops"]}:
                raise ValueError("Teacher target changed")
            if checks["hit"][i] != (checks["chosen"][i] in good):
                raise ValueError("Competition target outside strict stop set")
        proof = dict(scene=m.scene, inputs=[dict(id=r["id"], source=r["group"], text=r["text"],
                     rotation=r["rotation"], start=r["start"], stops=r["stops"],
                     route=r.get("route"), source_id=r["source_id"]) for r in rows],
                     sites=sites.tolist(), teacher=checks, arrival=arrival, phrases=phrases, landmarks=nouns,
                     route=trace, losses={k: float(v) for k, v in stats.items()},
                     route_terms={k: float(v) for k, v in terms.items()})
    return sft, stats, proof


def batch_plan(pool, memory, seed):
    widths = {}
    for sc in pool:
        # Keep the map-attention footprint bounded on large buildings.
        n = len(memory[sc].xyz)
        widths[sc] = max(1, min(128, 90000 // n))
    plan = schedule(pool, widths, math.ceil(sum(map(len, pool.values())) / 128), seed)
    ids = [pool[sc][key]["id"] for parts in plan for sc, keys in parts for key in keys]
    if (len(ids) != len(set(ids)) or len(ids) != sum(map(len, pool.values()))
            or not all(plan)):
        raise ValueError("Incomplete or repeated external updates")
    return plan


def audit_update(model, params, before, language):
    changes = {}
    if any(p.grad is not None for p in model.lower.parameters()):
        raise ValueError("The frozen language prefix received a gradient")
    for name, p in params.items():
        if p.grad is None:
            raise ValueError(f"Missing update on {name}")
        grad, change = float(p.grad.abs().max()), float((p.detach()-before[name]).abs().max())
        if not (0 < grad < math.inf and 0 < change < math.inf):
            raise ValueError(f"Invalid {name} update")
        changes[name] = dict(gradient=grad, delta=change)
    changes["tail"] = language_update_audit(model.tail, language)
    return changes


def fixed_sample(g, pool):
    probe = g / "fusion10/expand16-probe"
    sample = read(probe / "sites.json")
    if read(probe / "done.exit") or sample["radius"] != TRAIN_SUCCESS_M:
        raise ValueError("Wrong training probe threshold")
    result = defaultdict(list)
    for key, v in sample["rows"].items():
        sc = v["scene"]
        r = pool[sc][int(key)]
        if r["route"][-1] != v["target"] or r["stops"] != v["positive"]:
            raise ValueError("Training probe disagrees with measured stops")
        result[sc].append(r)
    objects = sorted((sc, k) for sc in pool for k, r in pool[sc].items() if r["group"] == "reverie")
    for sc, key in random.Random(42016).sample(objects, 6):
        result[sc].append(pool[sc][key])
    groups = Counter(r["group"] for rows in result.values() for r in rows)
    if groups != dict(scale_prior=800, scale_extra=218, reverie=6):
        raise ValueError("Unexpected fixed training sample")
    return result


@torch.no_grad()
def sample_accuracy(model, tokenizer, memory, sample, out, step):
    """Execute a fixed set of commands with the deployed rule, then score against training sites."""
    model.eval()
    details, hits, groups = {}, Counter(), Counter()
    started = perf_counter()
    for sc, rows in sorted(sample.items()):
        exit_if_paused(out)
        m = memory[sc]
        register(model, tokenizer, sc, [(r["id"], r["text"]) for r in rows])
        starts = [Start(r["id"], r["start"], r["rotation"], model.bank.rows[sc, r["id"]][0][0])
                  for r in rows]
        encoded = encode(model, m)
        batch = max(1, min(32, 90000 // len(m.ids)))
        for offset in range(0, len(starts), batch):
            runs = run_plan(model, encoded, m.index.graph, starts[offset:offset+batch])
            for r, run in zip(rows[offset:offset+batch], runs, strict=True):
                if run["episode"] != r["id"] or r["id"] in details or run["status"] != "STOP":
                    raise ValueError("Incomplete external training rollout")
                end = run["nodes"][-1]
                ok = end in {m.ids[x] for x in r["stops"]}
                details[r["id"]] = dict(scene=sc, end=end, ok=ok, source=r["group"])
                groups[r["group"]] += 1
                hits[r["group"]] += int(ok)
    result = dict(step=step, n=len(details), hits=sum(hits.values()),
                  success=sum(hits.values())/len(details), sources=dict(groups), correct=dict(hits),
                  radius=TRAIN_SUCCESS_M, inference_m=model.radius, seconds=round(perf_counter()-started, 1))
    write(out / f"sample-{step:04}.json", dict(result=result, rows=details))
    print("Train sample", result, flush=True)
    return result


def fit(model, tokenizer, opt, pool, memory, out, seed, counts, monitor=None):
    rng = random.Random(seed)
    kinds = Counter()
    for sc, records in pool.items():
        exit_if_paused(out)
        for row in records.values():
            if row["group"] == "reverie":
                continue
            row["history"], kind = demonstrated_history(row, memory[sc].index, rng)
            row["history_kind"] = kind
            kinds[kind] += 1
            kinds["inside"] += int(int(memory[sc].index.rows[row["history"][-1]]) in row["stops"])
    write(out / "histories.json", dict(kinds))
    print("Verified teacher histories", kinds, flush=True)
    selected = full_routes(pool, seed)
    if not selected:
        raise ValueError("Missing executable ordered path supervision")
    batches = batch_plan(pool, memory, seed)
    write(out / "batches.json", dict(steps=batches, full_route_ids=sorted(selected)))
    print("Supervised only", dict(counts), "steps", len(batches), "balanced full paths",
          len(selected), "teacher", model.training_radius, "inference", model.radius, flush=True)
    params = dict(map=model.map_encoder.geometry.weight, reader=model.reader.spatial[0].weight,
                  pointer=model.navigation.query[-1].weight)
    seen, audited, losses = Counter(), set(), {}
    n = 0
    started = perf_counter()
    for step, parts in enumerate(batches, 1):
        exit_if_paused(out)
        opt.zero_grad(set_to_none=True)
        size = sum(len(ids) for _, ids in parts)
        proofs = []
        for sc, ids in parts:
            rows = [pool[sc][i] for i in ids]
            tags = {r["group"] + "/" + r["source"] for r in rows}
            if any(r["id"] in selected for r in rows):
                tags.add("ordered")
            if any("landmark" in r for r in rows):
                tags.add("landmark")
            audit = bool(tags - audited) or (step in {len(batches)//2, len(batches)} and not proofs)
            loss, stats, proof = step_loss(model, tokenizer, memory[sc], rows, selected, audit)
            # Reduce influence of provisional, automatically labelled maps.
            confidence = .5 if rows[0]["source"] == "auto" else 1.
            (loss * (confidence * len(ids) / size)).backward()
            del loss
            if audit:
                proofs.append(proof)
                audited.update(tags)
            seen.update(r["group"] for r in rows)
            seen["ordered"] += sum(r["id"] in selected for r in rows)
            seen["arrival"] += sum("history" in r for r in rows)
            n += len(rows)
            for key, value in stats.items():
                losses[key] = losses.get(key, 0.) + value.float() * len(ids)
        if proofs:
            inspect = dict(params)
            if any(p["arrival"] for p in proofs):
                inspect["revision"] = model.revise.weight
            before = {k: p.detach().clone() for k, p in inspect.items()}
            language = {k: p.detach().clone() for k, p in model.tail.named_parameters()}
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if proofs:
            updates = audit_update(model, inspect, before, language)
            write(out / f"audit-{step:04}.json", dict(evidence=proofs, updates=updates, norm=float(norm)))
            print("Audited", step, sorted(audited), "updates", updates, flush=True)
            del before, language
        if step in (1, 5, 20, len(batches)) or step % 50 == 0:
            stats = {k: round(float(v)/n, 6) for k, v in losses.items()}
            report = dict(steps=step, batches=len(batches), seen=dict(seen), losses=stats,
                          training="supervised_only", commands=n,
                          teacher_m=model.training_radius, inference_m=model.radius,
                          seconds=round(perf_counter()-started, 1),
                          peak_gib=round(torch.cuda.max_memory_allocated()/2**30, 2))
            write(out / "progress.json", report)
            print("fit", step, "/", len(batches), "commands", n, dict(seen), stats,
                  "s", report["seconds"], "GiB", report["peak_gib"], flush=True)
        if monitor and step in {len(batches)//2, len(batches)}:
            opt.zero_grad(set_to_none=True)
            monitor(step, step == len(batches))
    if (any(seen[k] != counts[k] for k in ("scale_prior", "scale_extra", "reverie"))
            or n != counts["total"] or seen["ordered"] != len(selected)
            or seen["arrival"] != n - counts["reverie"]):
        raise ValueError("Not every authorized command received supervision")
    return report


def record_scores(folder, sample, origin, epoch):
    if sample["n"] != 1024 or sample["radius"] != TRAIN_SUCCESS_M:
        raise ValueError("Incomplete training probe or invalid stop threshold")
    scores = {"training_sample": sample}
    for name, path, size in (("r2r", folder / f"epoch-{epoch:02}/metrics.json", 1839),
                             ("rxr", folder / "after/rxr-en/result.json", 3669)):
        item = read(path)
        if name == "rxr":
            item = item["all"]
        total = item["episodes"] if name == "r2r" else item["n"]
        hits = item["counts"]["success"]
        if total != size:
            raise ValueError("Incomplete unseen rollouts")
        scores[name] = dict(hits=hits, n=total, success=hits/total, radius=3.)
    scores["parent"] = str(origin)
    write(folder / "scores.json", scores)
    print("Sample and unseen", scores, flush=True)


def run(g, base, out, epoch):
    parent = g / "fusion10/practice08"
    folders = g / "fusion10/expand16-prior", g / "fusion10/expand16-data"
    human = g / "fusion09/inputs"
    cfg = read(human / "data/config.json")
    if (Path(cfg["run"]) != human.resolve() or cfg["navigation"]["success_m"] != 3.
            or not out.name.endswith(str(epoch)) or (out / "latest.pt").exists()):
        raise ValueError("Incompatible inputs or existing training run")
    # Match the supervised departure-only run, including optimizer and split order.
    previous = g / "fusion10/expand-sft16"
    seed = read(previous / "inventory.json")["seed"]
    torch.manual_seed(seed)
    model, tokenizer, opt, best = restore(g, cfg)
    (out / "best.pt").hardlink_to(parent / "best.pt")
    pool, memory, counts = load_external(g, base, folders, out, cfg, tokenizer, read_map)
    sample = fixed_sample(g, pool)
    initial = g / "fusion10/expand16-baseline"
    if read(initial / "done.exit") or read(initial / "check.exit"):
        raise ValueError("Missing fixed baseline rollouts")
    baseline = read(initial / "sample-0000.json")
    if (set(baseline["rows"]) != {r["id"] for rows in sample.values() for r in rows}
            or read(initial / "inventory.json")["counts"] != counts):
        raise ValueError("Probe identities or training roster changed")
    write(out / "sample-0000.json", baseline)
    write(out / "inventory.json", dict(training="supervised_only", counts=counts,
          teacher_m=TRAIN_SUCCESS_M, official_m=model.radius,
          rates={v["name"]: v["lr"] for v in opt.param_groups}, seed=seed,
          parent=str(parent / "best.pt"), parent_rank=best, data=[str(d) for d in folders]))
    (out / "data.exit").write_text("0\n")
    samples = [baseline["result"]]

    def monitor(step, final):
        nonlocal best
        exit_if_paused(out)
        samples.append(sample_accuracy(model, tokenizer, memory, sample, out, step))
        if final:
            return
        folder = out / "midpoint"
        folder.mkdir(exist_ok=True)
        metrics = evaluate(cfg, model, tokenizer, folder / f"epoch-{epoch:02}")
        rank = metrics["counts"]["success"], metrics["spl"], metrics["ndtw"]
        if rank > best:
            best = rank
            save_checkpoint(out / "latest.pt", dict(epoch=epoch, step=step, best=rank,
                            weights=model.state_dict(), optimizer=opt.state_dict(),
                            selection_m=model.training_radius, inference_selection_m=model.radius,
                            rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()), True)
        evaluate_transfer(cfg, model, tokenizer, folder, g / "inputs/data/config.json")
        record_scores(folder, samples[-1], parent, epoch)
        (folder / "scores.exit").write_text("0\n")

    report = fit(model, tokenizer, opt, pool, memory, out, seed, counts, monitor)
    report["training_sample"] = samples
    report.update(epoch=epoch, inventory=counts)
    write(out / f"fit-{epoch:02}.json", report)
    (out / "fit.exit").write_text("0\n")
    del pool, memory, sample
    model.bank.rows.clear()
    model.map_encoder._structure.clear()
    model.map_encoder._layouts.clear()
    torch.cuda.empty_cache()
    dest = out / f"epoch-{epoch:02}"
    metrics = evaluate(cfg, model, tokenizer, dest)
    rank = (metrics["counts"]["success"], metrics["spl"], metrics["ndtw"])
    report.update(rank=rank, best=max(best, rank))
    write(dest / "training.json", report)
    (out / "eval.exit").write_text("0\n")
    snapshot = dict(epoch=epoch, weights=model.state_dict(), optimizer=opt.state_dict(),
                    best=report["best"], selection_m=model.training_radius,
                    inference_selection_m=model.radius, rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state())
    finalize_epoch(lambda: save_checkpoint(out / "latest.pt", snapshot, rank > best),
                   lambda: evaluate_transfer(cfg, model, tokenizer, out, g / "inputs/data/config.json"))
    (out / "transfer.exit").write_text("0\n")
    record_scores(out, samples[-1], parent, epoch)
    paired = {name: compare(outcomes(parent, name), outcomes(out, name))
              for name in ("r2r", "rxr", "seen")}
    write(out / "comparison.json", paired)
    write(out / "versus-16.json", {name: compare(outcomes(previous, name), outcomes(out, name))
                                    for name in ("r2r", "rxr", "seen")})
    print("Paired results vs saved best", paired, flush=True)
    (out / "check.exit").write_text("0\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("goal_root", type=Path)
    parser.add_argument("scale", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--gpu-fraction", type=float, default=.43)
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(args.gpu_fraction)
    run(args.goal_root, args.scale, args.out, epoch=17)

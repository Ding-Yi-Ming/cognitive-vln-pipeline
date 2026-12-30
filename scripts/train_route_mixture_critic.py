"""Train only two independent copies of the selected route critic.

Run with the frozen policy's own source snapshot on PYTHONPATH. Compare
random stops and matched hard alternatives with identical starting weights,
positive walks, instructions, true rollouts, minibatch order and optimizer.
"""
import argparse
import copy
from dataclasses import replace
import gzip
import json
from pathlib import Path
import random
import time

import torch

import keypoint_ranking as ranking
import train_route_world as world
from keypoint_direction_probe import swap, Start
from keypoint_frozen_ranking import choices, compress_batch, expand_batch, outcomes, read_limited
from keypoint_plan import decision_geometry, departure
from keypoint_verifier import fit_selection
from keypoint_wait import exit_if_paused

t = world.t
ARMS = ("random", "mixed")


def make_arms(net, lr):
    if net.training or any(p.requires_grad for p in net.parameters()):
        raise ValueError("Policy must stay frozen")
    arms = {}
    addresses = {p.data_ptr() for p in net.parameters()}
    for name in ARMS:
        model = copy.deepcopy(net.critic).requires_grad_(True)
        opt = torch.optim.AdamW(model.parameters(), lr=lr)
        own = {p.data_ptr() for g in opt.param_groups for p in g["params"]}
        if addresses & own or own != {p.data_ptr() for p in model.parameters()}:
            raise ValueError("Scorer storage is not isolated")
        arms[name] = model, opt
        addresses.update(own)
    return arms


def contrast_inputs(net, state, starts, stops, rows, arm, nearby):
    # The caller has already recomputed every label with the simulator.
    # Strip tags, demonstrated paths and goals before calling the verifier.
    groups = [[ranking.Proposal(tuple(path[1:]), tuple(path), True)
               for _, path in r[arm]] for r in rows]
    truth, keep = ranking.targets(groups, starts, stops)
    if (not keep.all() or truth.bool().tolist() != [r["hits"] for r in rows]
            or [s.eid for s in starts] != [r["eid"] for r in rows]):
        raise ValueError("Wrong ordering, endpoint or mask")
    return net.critic.inputs(state, groups, nearby, starts), truth.cuda(), keep.cuda()


def optimize(critic, optimizer, contrasts, original, audit):
    critic.train()
    optimizer.zero_grad(set_to_none=True)
    before = [p.detach().clone() for p in critic.parameters()] if audit else []
    losses = []
    examples = [contrasts] if original is None else [contrasts, original]
    for features, truth, keep in examples:
        if any(x.requires_grad for x in features):
            raise ValueError("Only detached observations may enter the scorer")
        with torch.autocast(features[0].device.type, enabled=features[0].is_cuda, dtype=torch.bfloat16):
            values = critic(*features)
            loss = ranking.ranking_loss(values, truth, keep, listwise=True)
        # The same actual five proposals supplement both arms, never just one.
        (loss / len(examples)).backward()
        losses.append(loss.detach())
    norm = torch.nn.utils.clip_grad_norm_(critic.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    proof = None
    if audit:
        changed = max((x - p.detach()).abs().max().item() for x, p in zip(before, critic.parameters(), strict=True))
        if norm.item() <= 0 or changed <= 0 or any(p.grad is None for p in critic.parameters()):
            raise ValueError("Missing verifier gradient or update")
        proof = dict(gradient=norm.item(), max_update=changed)
    return torch.stack(losses).mean(), proof


def read_batches(folder, sc):
    return json.loads((folder / (sc + ".json")).read_text())


def check_manifest(folder):
    split, audit = t.read(folder / "split.json"), t.read(folder / "audit.json")
    if audit["mismatches"] or t.read(folder / "done.exit") != 0:
        raise ValueError("This run requires a successful independent label audit")
    if sum(map(len, split.values())) != len(set().union(*split.values())):
        raise ValueError("Overlapping buildings")
    if audit["counts"]["mixed"] != 5 * audit["counts"]["examples"]:
        raise ValueError("Missing candidate groups")
    return split, audit["counts"]["examples"]


def read_model(cfg, checkpoint, out):
    net = world.OrderedPolicy(cfg).cuda()
    tokenizer, net.lower, net.tail = t.split_encoder(Path(cfg["data"]["text_root"]))
    net.map_encoder = swap.FlatGraph(cfg).cuda()
    net.critic = world.RouteCritic(cfg["model"], t.WIDTHS["endpoint"]).cuda()
    net.navigation.refine = world.AlongRoute(cfg, "B").cuda()
    state = read_limited(checkpoint, out, 32)
    if state["tag"] != "joint-07" or world.ARRIVAL_READ != "ordered-quarter-pooled-map-and-pose":
        raise ValueError("Use the precise seventh round source and checkpoint")
    net.load_state_dict(state["weights"], strict=True)
    return net.eval().requires_grad_(False), tokenizer


@torch.no_grad()
def encode(cfg, net, sc):
    graph = swap.GeometryGraph.load(cfg, sc)
    m = swap.GraphInputs(cfg, sc).memory(graph, "cuda")
    geom = decision_geometry(m.index, "cuda", net.radius)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        n, local = net.map_encoder(m)
        enc = net.encode(replace(m, native=n, local=local))
    return enc, geom


@torch.no_grad()
def query(net, enc, tok, starts, texts):
    tokens = tok([texts[s.eid] for s in starts], padding=True, return_tensors="pt")
    if tokens.attention_mask.sum(1).tolist() != [len(s.words)+2 for s in starts]:
        raise ValueError("Mismatched instruction encoding")
    here, dist, depth, _, mask, rotation = departure(
        enc.memory.index, starts, "cuda", net.budget, include_words=False)
    frozen = here, dist, depth, tokens.input_ids.cuda(), mask, rotation
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return net(enc, starts, frozen=frozen, words=net.instruction_words(frozen))


def starts_of(batch):
    # Only lengths enter departure(). NeoBERT receives the real text above.
    return [Start(r["eid"], r["node"], r["rotation"], range(r["length"])) for r in batch["rows"]]


def text_of_scene(sc):
    return {r["id"]: r["text"] for _, r in t.k.rxr_fit_pool.jobs(sc)}


@torch.no_grad()
def generated(net, state, starts, geo, cache):
    ids = tuple(s.eid for s in starts)
    if ids not in cache:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            groups = net.generate(state, starts, geo, None)
        if not all(q.complete for g in groups for q in g):
            raise ValueError("Incomplete E7 proposal")
        cache[ids] = groups
    return cache[ids]


def examples(net, state, starts, groups, nearby, rows):
    stops = {r["eid"]: set(r["stops"]) for r in rows}
    truth, keep = ranking.targets(groups, starts, stops)
    inputs = net.critic.inputs(state, groups, nearby, starts)
    return inputs, truth, keep


def save_panel(panel, features, hits, keep, initial, sc, ids):
    # Validation never needs the bulky map or the full model again. Transfer
    # frozen batches to host memory and store static tables once per scene.
    cached, lookup = compress_batch(features, features[5])
    cpu = [x.cpu() if i != 5 else None for i, x in enumerate(cached)]
    if sc not in panel["sites"]:
        panel["sites"][sc] = features[5].cpu()
    panel["batches"].append((sc, cpu, lookup.cpu()))
    panel["ids"].extend(ids)
    for key, x in (("truth", hits), ("keep", keep), ("initial", initial)):
        panel[key].append(x.cpu())


@torch.no_grad()
def generated_batches(args, net, tok, cfg, split, partitions):
    """Replay the same policy and simulator labels for both scorer studies."""
    saved = t.read(args.reference / "decision-audit.json")["episodes"]
    with gzip.open(args.reference / "r2r/trajectories.jsonl.gz", "rt") as f:
        archive = {r["episode"]: r for r in map(json.loads, f)}
    roster = swap.ValidationRollout(cfg, split="val_unseen").scenes
    if set(roster) & set().union(*split.values()) or len(archive) != 1839:
        raise ValueError("Invalid evaluation split")
    for name in partitions:
        for sc in (roster if name == "unseen" else split[name]):
            exit_if_paused(args.out)
            enc, geom = encode(cfg, net, sc)
            index = enc.memory.index
            if name == "unseen":
                lookup = {k: j for j, k in enumerate(index.graph.ids)}
                texts = {k:v[0] for k, v in t.load(Path(cfg["run"])/"data/words"/f"val_unseen-{sc}.pt").items()}
                rows = roster[sc]
                batches = [rows[:1], rows[1:32]] + [rows[j:j+32] for j in range(32,len(rows),32)]
            else:
                texts, batches = text_of_scene(sc), read_batches(args.data, sc)
            for batch in batches:
                exit_if_paused(args.out)
                if name == "unseen":
                    starts = [s for s in batch if s.node is not None]
                    if not starts:
                        continue
                    groups = [[ranking.expand(index, s.node, tuple(lookup[n] for n in opt), net.budget)
                               for opt in archive[s.eid]["ranking"]["options"]] for s in starts]
                    hits = torch.tensor([saved[s.eid]["hit"] for s in starts], dtype=torch.float32)
                    keep = torch.ones_like(hits, dtype=torch.bool)
                    state = query(net, enc, tok, starts, texts)
                    features = net.critic.inputs(state, groups, geom[1], starts)
                else:
                    starts = starts_of(batch)
                    state = query(net, enc, tok, starts, texts)
                    groups = generated(net, state, starts, geom, {})
                    features, hits, keep = examples(net, state, starts, groups, geom[1], batch["rows"])
                ids = [s.eid for s in starts]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    initial = net.critic(*features)
                    picks = net.selection_scores(initial).argmax(1).tolist()
                if name == "unseen":
                    if picks != [saved[k]["choice"] for k in ids] or not all(
                            [index.graph.ids[n] for n in g[i].route] == archive[k]["nodes"]
                            for k, g, i in zip(ids, groups, picks, strict=True)):
                        raise ValueError("Selected policy did not replay")
                yield (name, sc, enc.memory, texts, starts, groups, features, hits, keep,
                       initial, None if name == "unseen" else batch["rows"])


@torch.no_grad()
def panels_for(args, net, tok, cfg, split):
    saved = t.read(args.reference / "decision-audit.json")["episodes"]
    panels = {name: dict(batches=[], sites={}, ids=[], truth=[], keep=[], initial=[])
              for name in ("unseen", "calibration", "select")}
    for name, sc, _, _, starts, _, features, hits, keep, initial, _ in generated_batches(
            args, net, tok, cfg, split, panels):
        save_panel(panels[name], features, hits, keep, initial, sc, [s.eid for s in starts])
    for name, panel in panels.items():
        for key in ("truth", "keep", "initial"):
            panel[key] = torch.cat(panel[key])
        if len(set(panel["ids"])) != len(panel["ids"]):
            raise ValueError("Repeated validation instruction")
        panel["old"] = choices(panel["initial"], net.selection_weights.cpu())
        if name == "unseen":
            if set(panel["ids"]) != set(saved) or len(saved) != 1827:
                raise ValueError("Incomplete replay")
            panel["long"] = torch.tensor([saved[k]["long"] for k in panel["ids"]])
            if int(panel["truth"].gather(1, panel["old"][:,None]).sum()) != 1217:
                raise ValueError("Seventh round replay did not reproduce 1,217 successes")
        print("panel", name, len(panel["ids"]), flush=True)
    return panels

@torch.no_grad()
def predict(critic, panel):
    critic.eval()
    result, sc, sites = [], None, None
    for scene, cpu, lookup in panel["batches"]:
        if sc != scene:
            sites = panel["sites"][scene].cuda()
            sc = scene
        small = [sites if i == 5 else x.cuda() for i, x in enumerate(cpu)]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result.append(critic(*expand_batch(small, lookup.cuda())).cpu())
    return torch.cat(result)


def log(path, data):
    with path.open("a") as f:
        f.write(json.dumps(data, allow_nan=False) + "\n")


def assess(out, panels, model, arm, epoch, best, start):
    def scores(name):
        return predict(model, panels[name]) if epoch else panels[name]["initial"]

    calibration = panels["calibration"]
    beta, fit = fit_selection(scores("calibration"), calibration["truth"], calibration["keep"])
    dev = panels["select"]
    on_dev = scores("select")
    picked = choices(on_dev, beta)
    correct = int(dev["truth"].gather(1, picked[:, None]).sum())
    if correct > best[0]:
        best[:] = [correct, arm, epoch]
        state = dict(critic=model.state_dict(), coefficients=beta, arm=arm, epoch=epoch,
                     select_hits=correct, parent="joint-07")
        torch.save(state, out / "selected.tmp")
        (out / "selected.tmp").replace(out / "selected.pt")
    # Never consult the 11 official validation buildings to choose a scorer.
    unseen = panels["unseen"]
    held = scores("unseen")
    if not held.isfinite().all():
        raise ValueError("Non-finite route scores")
    result = dict(arm=arm, epoch=epoch, selected=best.copy(), calibration=fit,
                  seconds=round(time.perf_counter() - start, 2))
    for name, panel, logits in (("select", dev, on_dev), ("unseen", unseen, held)):
        for tag, coeff in (("raw", (1., 0.)), ("calibrated", beta)):
            idx = choices(logits, coeff)
            result[name+"_"+tag] = outcomes(panel["truth"], idx, panel["old"], panel.get("long"))
    result["unseen_calibrated"].update(official_denominator=1839, unattached=12)
    log(out / "metrics.jsonl", result)
    torch.save(dict(ids=unseen["ids"], logits=held, coefficients=beta), out / f"{arm}-{epoch}.pt")
    print("evaluation", arm, epoch, "selection", correct, "unseen", result["unseen_calibrated"],
          "selected", best, flush=True)


def train(args):
    out = args.out
    split, expected = check_manifest(args.data)
    if (out / "metrics.jsonl").exists() or not 0 < args.lr or args.epochs <= 0:
        raise ValueError("Use an empty run and positive learning rate and epochs")
    torch.cuda.set_per_process_memory_fraction(.20)
    torch.set_num_threads(2)
    cfg = t.read(args.base / "data/config.json")
    t.k.seed_all(4607)
    begin = time.perf_counter()
    net, tok = read_model(cfg, args.checkpoint, out)
    arms = make_arms(net, args.lr)
    frozen = [(p, p._version) for p in net.parameters()]
    active = sum(p.numel() for p in arms["mixed"][0].parameters())
    if active != 8151297:
        raise ValueError("Unexpected trainable scope")
    print("two isolated scorers", active, "each, frozen parent", sum(p.numel() for p, _ in frozen),
          "lr", args.lr, "epochs", args.epochs, "train", expected, flush=True)
    panels = panels_for(args, net, tok, cfg, split)
    best = [-1, "", 0]
    assess(out, panels, net.critic, "baseline", 0, best, begin)
    cache = {}
    for epoch in range(1, args.epochs+1):
        rng = random.Random(epoch + 4607)
        scenes = split["train"].copy()
        rng.shuffle(scenes)
        totals = {k: 0. for k in ARMS}
        seen, natural, step = set(), 0, 0
        for sc in scenes:
            exit_if_paused(out)
            enc, geom = encode(cfg, net, sc)
            batches = read_batches(args.data, sc)
            rng.shuffle(batches)
            texts = text_of_scene(sc)
            for b in batches:
                exit_if_paused(out)
                step += 1
                starts = starts_of(b)
                ids = [s.eid for s in starts]
                if seen.intersection(ids) or set(ids).intersection(panels["select"]["ids"]):
                    raise ValueError("Crossed training partition")
                seen.update(ids)
                rows = b["rows"]
                audit = step <= 2 or step % 100 == 0 or (not natural and b["natural"])
                with torch.no_grad():
                    state = query(net, enc, tok, starts, texts)
                    original = None
                    if b["natural"]:
                        proposals = generated(net, state, starts, geom, cache)
                        feat, hits, keep = examples(net, state, starts, proposals, geom[1], rows)
                        original = feat, hits.cuda(), keep.cuda()
                        natural += len(ids)
                    stops = {r["eid"]: set(r["stops"]) for r in rows}
                proof = {}
                for arm, (model, opt) in arms.items():
                    with torch.no_grad():
                        contrast = contrast_inputs(net, state, starts, stops, rows, arm, geom[1])
                    torch.cuda.manual_seed(4607 + epoch * 10000 + step)
                    loss, proof[arm] = optimize(model, opt, contrast, original, audit)
                    totals[arm] += float(loss) * len(ids)
                if audit:
                    if net.training or any(p.requires_grad or p.grad is not None or p._version != v
                                           for p, v in frozen):
                        raise RuntimeError("Parent parameter or gradient changed")
                    evidence = dict(epoch=epoch, step=step, count=len(seen), natural=natural,
                                    scene=sc, example=ids[0], hits=rows[0]["hits"],
                                    kinds=[k for k, _ in rows[0]["mixed"]], update=proof,
                                    frozen_unchanged=True)
                    log(out / "audit-train.jsonl", evidence)
                    print("fit", epoch, step, len(seen), "natural", natural, "loss",
                          [round(v/len(seen), 5) for v in totals.values()], "seconds",
                          round(time.perf_counter() - begin, 1), "peak_GiB",
                          round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)
        if (len(seen) != expected or natural != t.read(args.data/"summary.json")["counts"]["natural"]
                or seen.intersection(panels["calibration"]["ids"])):
            raise ValueError("Training coverage changed")
        for name, (model, _) in arms.items():
            assess(out, panels, model, name, epoch, best, begin)
    if any(p.grad is not None or p._version != v for p, v in frozen):
        raise RuntimeError("Frozen policy changed")
    print("complete", best, "seconds", round(time.perf_counter() - begin, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "checkpoint", "reference", "data", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-5)
    train(parser.parse_args())

"""Fit ordered masked diffusion on human English navigation data from a fresh initialization."""

import argparse
from collections import Counter, defaultdict
from functools import partial
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

import train_joint_endpoints as j
import train_route_adaptation as t
import train_route_world as world
from keypoint_endpoint_data import reachable
from keypoint_ordered import OrderedPolicy, demonstrated_exits
from keypoint_verifier import RouteCritic, matched_walks
from train_keypoint_mix import DECAY_EPOCHS, RATES as BASE_RATES


RATES = dict(policy=BASE_RATES["navigation_lr"], map=BASE_RATES["map_lr"],
             language=t.RATES["language"], critic=1e-4, refine=1e-4)


def set_rates(opt, step, *, batches):
    # Count one complete batch, not the two independent AdamW steps.
    warmup, end = min(200, batches), DECAY_EPOCHS * batches
    progress = min(1., max(0., (step - warmup) / (end - warmup)))
    factor = .1 + .9 * step / warmup if step < warmup else .55 + .45 * math.cos(math.pi * progress)
    for group in opt.param_groups:
        group["lr"] = RATES[group["name"]] * factor


def verified_stops(data, maps, folder, budget):
    """Use exhaustively scored train stops for the critic and for the final move."""
    if t.read(folder / "done.exit") or t.read(folder / "summary.json")["tasks"] != sum(t.EXPECTED.values()):
        raise ValueError("Incomplete physical stop enumeration")
    tables = {sc: t.read(folder / f"{sc}.json") for sc in maps.allowed}
    changed = Counter()
    for k, (sc, src, starts, rows, y, choices, sites) in enumerate(data):
        index = maps.memories[sc].index
        for i, row in enumerate(rows):
            valid = tables[sc].pop(row["eid"])
            old = set(row["stops"])
            if old == set(valid):
                continue
            if not old < set(valid):
                raise ValueError("A previously positive site no longer passes the scorer")
            changed.update(tasks=1, additional=len(valid) - len(old))
            row["stops"] = valid
            col = torch.tensor([index.column[u] for u in valid])
            last = int((y[i] >= 0).sum()) - 1
            origin = row["node"] if not last else int(index.rows[y[i, last-1]])
            suffix = index.path(origin, row["route"][-1])
            if not suffix or list(suffix) != row["route"][-len(suffix):]:
                raise ValueError("Inconsistent final movement")
            remaining = budget - (len(row["route"]) - 1 - len(suffix))
            distance = index.tree(origin)[0]
            eligible = [index.column[u] for u in valid if u != origin
                        and math.isfinite(distance[index.column[u]])
                        and len(index.path(origin, u)) <= remaining]
            before = set(choices[i, last].tolist()) - {-1}
            if not before <= set(eligible) or int(y[i, last]) not in eligible:
                raise ValueError("Lost supervised waypoint")
            # Never edit the demonstration cache, even when the old tensor has room.
            sites = F.pad(sites, (0, max(0, len(col) - sites.size(1))), value=-1)
            choices = F.pad(choices, (0, max(0, len(eligible) - choices.size(2))), value=-1)
            sites[i].fill_(-1)[:len(col)] = col
            choices[i, last].fill_(-1)[:len(eligible)] = torch.tensor(eligible)
        data[k] = sc, src, starts, rows, y, choices, sites
    if any(tables.values()):
        raise ValueError("Stop set and training IDs differ")
    return changed


def endpoints(ctx, labels, research):
    """All other reachable commands, including new wordings for known routes."""
    missing = t.read(labels / "endpoints.json")
    by_scene, texts = defaultdict(list), []
    dense = {i for _, _, i in t.read(t.k.rxr_fit_pool.POOL / "roster.json")["dense"]}
    words = research / "rxr-scratch-checks/en/data/words"
    scenes = {row["scene"] for row in missing.values()}
    if not scenes <= ctx.maps.allowed or scenes & ctx.maps.unseen:
        raise ValueError("Held-out building in endpoint-only prompts")
    for sc in sorted(scenes):
        mem = ctx.endpoint_maps.memories[sc]
        table = t.load(words / f"train-{sc}.pt")
        other = None
        for src, e in t.k.rxr_fit_pool.jobs(sc):
            eid = e["id"]
            if eid not in missing:
                continue
            label = missing.pop(eid)
            u, stops = label["node"], label["stops"]
            if (eid in ctx.inputs or label["source"] != src or label["scene"] != sc
                    or eid in ctx.info["held_out_rxr"] or e["scene"] != sc
                    or not set(stops) <= mem.index.column.keys()
                    or not reachable(mem.index.graph.links, u, set(stops), ctx.c["policy"]["edge_budget"])):
                raise ValueError(f"Invalid endpoint for {sc}/{eid}")
            if eid in dense:
                # Nine routes failed action verification after initial tokenization.
                if other is None:
                    other = t.load(t.k.rxr_fit_pool.POOL / f"data/words/train-{sc}.pt")
                text, features = other[eid]
            else:
                text, features = table[eid]
            if text != e["text"] or not text.strip():
                raise ValueError("Broken instruction pairing")
            texts.append((sc, eid, text, features))
            start = t.Start(eid, u, e["rotation"], features)
            by_scene[sc, src].append((start, dict(eid=eid, stops=stops)))
    if missing:
        raise ValueError("Incomplete endpoint coverage")
    for (sc, src), pairs in by_scene.items():
        starts, rows = zip(*pairs, strict=True)
        ctx.data.append((sc, src + "_endpoint", starts, rows, None, None, None))
    return texts


def check_batches(data, coverage, held):
    used = set()
    counts = Counter()
    for b in data:
        src = b.source.removesuffix("_endpoint")
        if src not in ("r2r", "rxr") or (b.labels is None) != b.source.endswith("_endpoint"):
            raise ValueError("Mixed source or invented action labels")
        for start, row in zip(b.starts, b.rows, strict=True):
            i = start.eid
            if (i != row["eid"] or i in held or i in used or not row["stops"]
                    or i.startswith("rxr/") != (src == "rxr")):
                raise ValueError(f"Leaked, repeated or mismatched row {i}")
            used.add(i)
            counts[b.source] += 1
    if counts != coverage:
        raise ValueError(f"Missing supervision {counts}")
    return counts


def prepare(research, labels, reference, out):
    if t.read(labels / "done.exit") != 0:
        raise ValueError("Incomplete endpoint verification")
    manifest = t.read(labels / "coverage.json")
    prepared = research / "adapt27/preflight"
    base = Path(t.read(prepared / "prepared.json")["parent"])
    complete = research / "diffusion-complete"
    if (manifest["prepared"] != str(prepared) or manifest["complete"] != str(complete)
            or manifest["used"] != 30554):
        raise ValueError("Unexpected label provenance")
    c, info = t.read(base / "data/config.json"), t.read(base / "english.json")
    if (c["navigation"]["success_m"] != 3 or c["policy"]["edge_budget"] != 117
            or set(info["held_out_rxr"]) != set(manifest["held_out"])):
        raise ValueError("Changed navigation protocol or overlap exclusions")
    t.k.seed_all(t.k.SEED)
    # No parent model is constructed. The saved tensors are raw graphs,
    # instruction features for tokenizer checks and verified demonstration labels.
    maps = t.KeypointMaps(c, info, "cuda")
    secondary = t.KeypointMaps(t.read(complete / "data/config.json"), info, "cuda",
                               shared_training_encoder=maps.model)
    ev = t.PlanEvaluation(c, "cuda", memories=maps.memories)
    seen = t.PlanEvaluation(c, "cuda", split="val_seen", memories=maps.memories)
    if set(ev.roster.scenes) != maps.unseen or not set(seen.roster.scenes) <= maps.allowed:
        raise ValueError("Invalid evaluation partition")
    data, inputs, pools = t.get_data(prepared, base, info, out)
    held, wording = t.wording_inputs(c, base, inputs)
    truth = reference.parent / "checks/routeLabels46"
    changes = verified_stops(data, maps, truth, c["policy"]["edge_budget"])
    ctx = SimpleNamespace(out=out, base=base, c=c, info=info, inputs=inputs, pools=pools, data=data,
                          ev=ev, seen=seen, held=held, wording=wording, maps=maps, endpoint_maps=secondary,
                          geometry={}, endpoint_geometry={}, encoded=None, mode="human", end_epoch=None,
                          supervised_only=True, continuing=False, control=0, full_reference=reference,
                          ref=t.read(reference / "joint/summary.json"))
    ctx.tag = ctx.ref["tag"]
    extra = endpoints(ctx, labels, research)
    ctx.data, groups = j.regroup(ctx.data)
    ctx.expected = check_batches(ctx.data, manifest["coverage"],
                                 set(manifest["disconnected"] + manifest["held_out"]))
    ctx.points = sum(int((b.labels >= 0).sum()) for b in ctx.data if b.labels is not None)
    if ctx.points != 109802 or sum(ctx.expected.values()) != len(inputs) + len(extra):
        raise ValueError("Changed action targets or duplicate commands")
    t.write(out / "roster.json", [dict(scene=b.scene, source=b.source,
                                       ids=[s.eid for s in b.starts]) for b in ctx.data])
    print("Human data", ctx.expected, "batches", len(ctx.data), "actions", ctx.points,
          "corrected stops", changes, flush=True)
    cfg = dict(mode="human-supervised-ordered", source=str(base), prepared=str(prepared),
               human_labels=str(labels), reference_metrics=str(reference / "joint/summary.json"),
               route_stop_labels=str(truth), adjusted_stops=changes, endpoint_maps=str(complete),
               buildings=len(maps.allowed), scheduled=ctx.expected, matched_groups=groups, seed=t.k.SEED,
               unique_instructions=sum(ctx.expected.values()), action_targets=ctx.points,
               endpoint_only=len(extra), batches=len(ctx.data), initialized_from=None, inherited_tensors=0,
               grpo=False, dagger=False, expansion=False, online_policy_weight=0., critic_feedback_weight=j.JOINT_WEIGHT,
               candidates=5, rates=RATES, decay_epochs=DECAY_EPOCHS, warmup_batches=200,
               validation="R2R val_unseen", patience=t.WINDOW, min_gain=t.MIN_GAIN)
    return ctx, extra, cfg


def initialize(ctx, extra, cfg):
    net = OrderedPolicy(ctx.c).cuda()
    net.map_encoder = ctx.maps.model
    net.critic = RouteCritic(ctx.c["model"], t.WIDTHS["endpoint"]).cuda()
    language = Path(ctx.c["data"]["text_root"])
    tokenizer, net.lower, net.tail = t.split_encoder(language)
    net.bank = t.InstructionBank()
    ctx.net = net.eval()
    ctx.frozen = [(p, p._version) for p in net.lower.parameters()]
    t.check_frozen(ctx)
    checks = {}
    for source, rows in t.raw_inputs(ctx.c, ctx.info, ctx.inputs, ctx.wording):
        checks[source] = net.bank.fill(ctx.out, rows, tokenizer, net.lower, net.tail, tokens_only=True)
    checks["endpoint"] = net.bank.fill(ctx.out, extra, tokenizer, net.lower, net.tail, tokens_only=True)
    t.write(ctx.out / "text-checks.json", checks)
    net.training_exits = demonstrated_exits(ctx.data, ctx.maps.memories)
    ctx.walk_pairs = matched_walks(ctx.data, ctx.maps.memories, net.budget)
    ctx.ev.decision = ctx.seen.decision = "rank_five_rolling_prefix_plans_then_execute"
    cfg.update(neobert=t.file_info(language / "model.safetensors"),
               frozen_prefix=sum(p.numel() for p in net.lower.parameters()), frozen_map=0,
               decision=ctx.ev.decision, paired_commands=len(ctx.walk_pairs),
               trainable_language="original NeoBERT blocks 27-28 and final norm",
               navigation_initialization="random map, reader, diffusion, motion, STOP and verifier",
               frame_pool=world.FRAME_DESCRIPTION)
    t.write(ctx.out / "config.json", cfg)
    return net


def make_training_arm(root, reference, out, *, check_control):
    """Recreate immutable input tables. Never re-run a completed optimizer step."""
    research = root / "runs/v3_research"
    with t.k.stage(out, "preflight"):
        common, extra, cfg = prepare(research, research / "human47-labels", reference, out)
        if check_control:
            baseline = world.audit(root, common, reference / "joint/best-eval", out / "control.json")
            if baseline["success"] != common.ref["r2r"]["counts"]["success"]:
                raise ValueError("Invalid comparison metrics")
    with t.k.stage(out, "features"):
        cfg.update(ordered_read=world.ARRIVAL_READ, ordered_critic=world.ORDERED_CRITIC)
        net = initialize(common, extra, cfg)
        ctx, arm = world.make_arm(common, net, "B", rates=RATES)
        arm.lr_schedule = partial(set_rates, batches=len(ctx.data))
        if arm.opt.state or any(hasattr(ctx, name) for name in ("panorama", "spatial", "expansion")):
            raise ValueError("Expected a new optimizer and only human data")
    return ctx, arm


def verify_inputs(out, work):
    old, new = [t.read(path / "config.json") for path in (out, work)]
    allowed = {"frame_pool", "ordered_read", "objective_after"}
    if {k: v for k, v in old.items() if k not in allowed} != {
            k: v for k, v in new.items() if k not in allowed}:
        raise ValueError("Changed human training configuration")
    for name in ("roster.json", "B/trainable.json", "text-checks.json"):
        if t.read(out / name) != t.read(work / name):
            raise ValueError(f"Human input mismatch in {name}")


def restore_supervised(ctx, arm, out, work, epoch):
    world.check_boundary(out, epoch)
    verify_inputs(out, work)
    ctx.out, arm.folder = out / "B", out / "B/joint"
    ctx.update_dir = work
    # Compare with the actual dynamic rate saved at the last optimizer step.
    arm.lr_schedule(arm.opt, epoch * len(ctx.data))
    saved = torch.load(arm.folder / "latest.pt", map_location="cpu", mmap=True, weights_only=True)
    for k, v in arm.module.lower.state_dict().items():
        if not torch.equal(v.cpu(), saved["weights"]["lower." + k]):
            raise ValueError("NeoBERT frozen prefix differs from the public checkpoint")
    proof = j.restore_joint(ctx, arm, epoch)
    ctx.frozen = [(p, p._version) for p in arm.module.lower.parameters()]
    t.check_frozen(ctx)
    world.bind(ctx, arm)
    old = t.read(out / "config.json")
    changed = old["ordered_read"] != world.ARRIVAL_READ
    if changed:
        ctx.control = max(row["r2r"]["counts"]["success"] for row in arm.rows)
        ctx.objective_after = epoch
    elif "objective_after" in old:
        ctx.objective_after = old["objective_after"]
    for rel in ("config.json", "B/config.json"):
        prior = t.read(out / rel)
        if changed:
            t.write(work / ("previous-" + rel.replace("/", "-")), prior)
            prior.update(ordered_read=world.ARRIVAL_READ, frame_pool=world.FRAME_DESCRIPTION,
                         objective_after=epoch)
            t.write(out / rel, prior)
    proof.update(ordered_read=world.ARRIVAL_READ, completed_updates=epoch*len(ctx.data),
                 rates={g["name"]: g["lr"] for g in arm.opt.param_groups})
    t.write(work / "resumed.json", proof)
    (out / "active-code.path").write_text(str(Path(__file__).resolve().parent) + "\n")
    print("Resumed supervised training", proof, flush=True)


def run(root, reference, out, after=0):
    if after:
        world.check_boundary(out, after)
    work = world.update_dir(out, after) if after else out
    ctx, arm = make_training_arm(root, reference, work, check_control=not after)
    if after:
        restore_supervised(ctx, arm, out, work, after)
    else:
        print("Fresh supervised training. No warm start, GRPO, DAgger or synthetic data.", flush=True)
    world.train_and_evaluate(root, reference, out, [(ctx, arm)], after)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "reference", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--after", type=int, default=0)
    run(**vars(parser.parse_args()))

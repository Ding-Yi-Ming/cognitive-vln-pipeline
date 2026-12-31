"""Fit ordered masked diffusion on human English navigation data from a fresh initialization."""

import argparse
from collections import Counter, defaultdict
from functools import partial
import math
from pathlib import Path
from types import SimpleNamespace

import torch

import keypoint_human_pool as pool
import train_joint_endpoints as j
import train_route_adaptation as t
import train_route_world as world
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


def verified_dataset(research):
    """Refuse a mixture of indices even if the old and new graphs have similar sizes."""
    from cognitive_vln.semantic.navigation_protocol import OFFICIAL_PROTOCOL

    base = research / pool.POOL
    if t.read(base / "done.exit") != 0:
        raise ValueError("Incomplete route reconstruction")
    manifest = t.read(base / "coverage.json")
    cfg, info = t.read(base / "data/config.json"), t.read(base / "english.json")
    complete = research / pool.COMPLETE
    catalog = t.read(complete / "graphs.json")
    source = cfg["data"]
    if (Path(cfg["run"]) != base or Path(manifest["complete"]) != complete
            or source["surface_protocol"] != catalog["protocol"] or catalog["protocol"] != OFFICIAL_PROTOCOL
            or any(Path(source[key]) != complete / folder for key, folder in
                   (("memory_root", "memory"), ("map_text", "text"), ("rxr_inputs", "rxr")))
            or cfg["navigation"]["success_m"] != 3 or cfg["policy"]["edge_budget"] != 117
            or info["held_out_rxr"] != manifest["held_out"]
            or manifest["graphs"].keys() != catalog["maps"].keys()
            or manifest["labels"].keys() != set(info["train"])):
        raise ValueError("Changed map, roster or navigation protocol")
    for sc, stamp in manifest["graphs"].items():
        path = base / "data" / f"{sc}.graph"
        if (not path.samefile(complete / "data" / path.name) or pool.properties(path) != stamp
                or pool.input_versions(cfg, sc) != manifest["inventory"][sc]["versions"]):
            raise ValueError(f"Rebuild trajectories on the active graph in {sc}")
    for sc, stamp in manifest["labels"].items():
        if pool.properties(base / "labels" / f"{sc}.json") != stamp:
            raise ValueError(f"Changed route labels in {sc}")
    return base, cfg, info, manifest


def action_data(research, base, maps, info, manifest, out):
    """Only read human text features from prior caches. Recheck all action IDs."""
    dense = {i for _, _, i in t.read(t.k.rxr_fit_pool.POOL / "roster.json")["dense"]}
    words = research / "rxr-scratch-checks/en/data/words"
    starts = {s: t.read(base / "data" / f"{name}-episodes.json")
              for s, name in (("r2r", "train"), ("rxr", "rxr_train"))}
    inputs, data = {}, []
    rejected = set(manifest["disconnected"]) | manifest["excluded"].keys()
    for sc in sorted(maps.allowed):
        t.exit_if_paused(out)
        labels = t.read(base / "labels" / f"{sc}.json")
        index = maps.memories[sc].index
        tables = {}
        for src, e in t.k.rxr_fit_pool.jobs(sc):
            eid = e["id"]
            if eid in rejected:
                continue
            r = labels.pop(eid)
            route, y, choices, valid = r["route"], r["labels"], r["choices"], r["stops"]
            if (src != r["source"] or sc != e["scene"] or eid in inputs
                    or r["trajectory"] != str(e["trajectory"]) or r["rotation"] != e["rotation"]
                    or starts[src][eid] != dict(scene=sc, start=route[0])
                    or route[-1] not in valid or not 1 <= len(route)-1 <= 117 or not y
                    or len(y) != len(choices) or any(u not in index.column for u in valid)):
                raise ValueError(f"Unpaired or repeated demonstration at {sc}/{eid}")
            walk = [route[0]]
            for k, group in zip(y, choices, strict=True):
                if k not in group or not all(0 <= v < len(index.rows) for v in group):
                    raise ValueError("Missing or invalid action choice")
                walk.extend(index.path(walk[-1], int(index.rows[k])))
            if walk != route:
                raise ValueError(f"Decoded route changed for {sc}/{eid}")
            folder = t.k.rxr_fit_pool.POOL / "data/words" if eid in dense else words
            if folder not in tables:
                tables[folder] = t.load(folder / f"train-{sc}.pt")
            text, features = tables[folder][eid]
            if text != r["text"] or text != e["text"] or not text.strip():
                raise ValueError("Mismatched original English text")
            start = t.Start(eid, route[0], r["rotation"], features)
            inputs[eid] = sc, start
            row = dict(eid=eid, node=route[0], rotation=start.rotation, words=features, route=route, stops=valid)
            opts = torch.nn.utils.rnn.pad_sequence([torch.tensor(g) for g in choices],
                                                   batch_first=True, padding_value=-1)
            sites = torch.tensor([[index.column[u] for u in valid]])
            data.append((sc, src, [start], [row], torch.tensor([y]), opts[None], sites))
        if labels:
            raise ValueError(f"Unpaired labels in {sc}")
    if inputs.keys() | rejected != starts["r2r"].keys() | starts["rxr"].keys():
        raise ValueError("Missing instruction disposition")
    pools = {}
    for source, items in info["diagnostic"].items():
        probe = defaultdict(list)
        for sc, i in items:
            actual, start = inputs[i]
            if actual != sc:
                raise ValueError("Probe building changed")
            probe[sc].append(start)
        pools[source] = SimpleNamespace(starts=probe)
    return data, inputs, pools


def check_batches(data, coverage, held):
    used = set()
    counts = Counter()
    for b in data:
        src = b.source
        if src not in pool.SOURCES or b.labels is None:
            raise ValueError("Human batches require a certified action sequence")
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


def prepare(research, reference, out, *, device="cuda"):
    base, c, info, manifest = verified_dataset(research)
    t.k.seed_all(t.k.SEED)
    maps = t.KeypointMaps(c, info, device)
    ev = t.PlanEvaluation(c, device, memories=maps.memories)
    seen = t.PlanEvaluation(c, device, split="val_seen", memories=maps.memories)
    if set(ev.roster.scenes) != maps.unseen or not set(seen.roster.scenes) <= maps.allowed:
        raise ValueError("Invalid evaluation partition")
    data, inputs, pools = action_data(research, base, maps, info, manifest, out)
    held, wording = t.wording_inputs(c, base, inputs)
    ctx = SimpleNamespace(out=out, base=base, c=c, info=info, inputs=inputs, pools=pools,
                          ev=ev, seen=seen, held=held, wording=wording, maps=maps,
                          geometry={}, encoded=None, mode="human", end_epoch=None,
                          supervised_only=True, continuing=False, control=0, full_reference=reference,
                          ref=t.read(reference / "joint/summary.json"))
    ctx.tag = ctx.ref["tag"]
    ctx.data, groups = j.regroup(data)
    rejected = set(manifest["disconnected"] + manifest["held_out"]) | manifest["excluded"].keys()
    ctx.expected = check_batches(ctx.data, manifest["coverage"], rejected)
    ctx.points = sum(int((b.labels >= 0).sum()) for b in ctx.data)
    if (ctx.points != manifest["points"] or sum(ctx.expected.values()) != len(inputs)
            or len(inputs) != manifest["used"] or len(inputs) + len(rejected) != 30806+9):
        raise ValueError("Changed action targets or duplicate commands")
    t.write(out / "roster.json", [dict(scene=b.scene, source=b.source,
                                       ids=[s.eid for s in b.starts]) for b in ctx.data])
    print("Human data", ctx.expected, "batches", len(ctx.data), "actions", ctx.points, flush=True)
    cfg = dict(mode="human-supervised-ordered", source=str(base), human_labels=str(base / "labels"),
               reference_metrics=str(reference / "joint/summary.json"), surface=c["data"]["surface_protocol"],
               buildings=len(maps.allowed), scheduled=ctx.expected, matched_groups=groups, seed=t.k.SEED,
               unique_instructions=len(inputs), action_targets=ctx.points,
               endpoint_only=0, batches=len(ctx.data), initialized_from=None, inherited_tensors=0,
               grpo=False, dagger=False, expansion=False, online_policy_weight=0., critic_feedback_weight=j.JOINT_WEIGHT,
               candidates=5, rates=RATES, decay_epochs=DECAY_EPOCHS, warmup_batches=200,
               validation="R2R val_unseen", patience=t.WINDOW, min_gain=t.MIN_GAIN)
    return ctx, cfg


def initialize(ctx, cfg):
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
    # Exercise the evaluator's real Start representation before any optimizer step.
    for evaluation in (ctx.ev, ctx.seen):
        roster = evaluation.roster
        checked = 0
        for scene, starts in roster.scenes.items():
            for start in starts:
                net.bank.lookup(scene, start)
                checked += 1
        if checked != checks[roster.split]["inputs"]:
            raise ValueError(f"Incomplete rollout instruction bank for {roster.split}")
        print("Verified rollout inputs", roster.split, checked, flush=True)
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
        common, cfg = prepare(research, reference, out)
        if check_control:
            baseline = world.audit(root, common, reference / "joint/best-eval", out / "control.json")
            if baseline["success"] != common.ref["r2r"]["counts"]["success"]:
                raise ValueError("Invalid comparison metrics")
    with t.k.stage(out, "features"):
        cfg.update(ordered_read=world.ARRIVAL_READ, ordered_critic=world.ORDERED_CRITIC)
        net = initialize(common, cfg)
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

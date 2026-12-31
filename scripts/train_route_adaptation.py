"""Controlled adaptations from one frozen single-route checkpoint."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import shutil
import time
from types import SimpleNamespace

import torch

import train_k4 as k
import keypoint_policy_pair as policy_pair
import keypoint_ranking as ranking
from cognitive_vln.map_policy.config import read, write
from cognitive_vln.map_policy.rollout import Start
from cognitive_vln.static_map.common import file_info, load
from keypoint_language import InstructionBank, LanguagePolicy, split_encoder
from keypoint_model import KeypointMaps
from keypoint_plan import PlanEvaluation, RoutePolicy, decision_geometry
from keypoint_plan_audit import plan_outcomes
from keypoint_transfer_data import EXPECTED
from keypoint_wait import exit_if_paused
from train_keypoint_mix import wording_probe


WIDTHS = {"endpoint": 1024}
ADAPTATION_EPOCHS = 6
NOVEL_DRAWS = 4
RATES = {"language": 2e-6, "endpoint": 3e-5}
RATES.update(dict.fromkeys(policy_pair.NAMES, policy_pair.LEARNING_RATE))
WINDOW = 2
MIN_GAIN = 4


def low_return(control, successes):
    """Stop on two full validations without a material gain over the prior best."""
    if len(successes) < WINDOW:
        return False
    previous = max([control, *successes[:-WINDOW]])
    return max(successes[-WINDOW:]) - previous < MIN_GAIN


def candidate_audit(hits, keep):
    """Count distinct feasible hits and misses, before and after training-only mining."""
    ok = hits.bool() & keep
    mixed = ok.any(1) & (keep & ~ok).any(1)
    return Counter(groups=len(hits), distinct=int(keep.sum()), hits=int(ok.sum()),
                   anchor=int(hits[:, 0].sum()), available=int(ok.any(1).sum()), mixed=int(mixed.sum()))


class RankedPolicy(RoutePolicy):
    def forward(self, encoded, starts):
        state = super().forward(encoded, starts)
        state.map_memory = encoded.memory
        return state

    def select(self, state, starts):
        if not hasattr(self, "critic"):
            return super().select(state, starts)
        return ranking.choose(self, state, starts)


def get_data(prepared, base, info, out):
    spec = read(prepared / "prepared.json")
    if (spec["parent"] != str(base) or spec["source"] != EXPECTED
            or read(prepared / "runner.exit") != 0):
        raise ValueError("Unverified demonstration cache")
    manifest = read(prepared / "plan.json")
    cache = Path(spec["cache"])
    result, inputs = [], {}
    counts = Counter()
    for batch in manifest:
        exit_if_paused(out)
        scene, src = batch["scene"], batch["source"]
        if scene not in info["train"] or scene in info["unseen"] or src not in EXPECTED:
            raise ValueError("Invalid training building or split")
        # Map the shared, immutable tensor storage instead of duplicating the
        # tmpfs corpus in each worker's anonymous host memory.
        rows, labels, choices, sites = torch.load(cache / batch["file"], map_location="cpu",
                                                  weights_only=True, mmap=True)
        if (batch["ids"] != [r["eid"] for r in rows]
                or len(rows) != len(labels) or labels.shape != choices.shape[:2]
                or not torch.equal((choices == labels.unsqueeze(-1)).logical_and(choices >= 0).any(-1),
                                   labels >= 0)):
            raise ValueError("Corrupt route supervision")
        starts = []
        for row in rows:
            i = row["eid"]
            if (i in inputs or row["route"][0] != row["node"] or row["route"][-1] not in row["stops"]
                    or i.startswith("rxr/") != (src == "rxr")):
                raise ValueError("Unpaired or repeated demonstration")
            inputs[i] = scene, Start(i, row["node"], row["rotation"], row["words"])
            starts.append(inputs[i][1])
        counts[src] += len(rows)
        result.append((scene, src, starts, rows, labels, choices, sites))
    if counts != EXPECTED or len(result) != spec["batches"]:
        raise ValueError("Missing action labels")
    pools = {}
    for source, items in info["diagnostic"].items():
        starts = defaultdict(list)
        for scene, i in items:
            actual, start = inputs[i]
            if scene != actual:
                raise ValueError("Incorrect probe building")
            starts[scene].append(start)
        pools[source] = SimpleNamespace(starts=starts)
    return result, inputs, pools


def wording_inputs(c, base, inputs):
    held, texts = defaultdict(list), []
    folder = Path(c["training"]["data"])
    for sc, i in read(base/"paired/english.json")["diagnostic"]["r2r"]:
        held[sc].append(i)
    for scene, ids in held.items():
        table = load(folder/"data/words"/f"train-{scene}.pt")
        starts = []
        for i in ids:
            original_scene, start = inputs[i]
            if original_scene != scene:
                raise ValueError("Unexpected held-out route")
            text, words = table["heldout/" + i]
            starts.append(Start(i, start.node, start.rotation, words))
            texts.append((scene, i, text, words))
        held[scene] = starts
    if len(texts) != 512:
        raise ValueError("Incomplete wording probes")
    return SimpleNamespace(starts=held), texts


def raw_inputs(c, info, originals, wording):
    train = []
    for scene in info["train"]:
        for _, row in k.rxr_fit_pool.jobs(scene):
            i = row["id"]
            if i in originals:
                origin, start = originals[i]
                if origin != scene:
                    raise ValueError("Mismatched training instruction")
                train.append((scene, i, row["text"], start.words))
    if len(train) != len(originals) or {r[1] for r in train} != set(originals):
        raise ValueError("Missing original English instruction")
    yield "train", train
    for split, folder, scenes, count in (
        ("val_unseen", Path(c["run"]), info["unseen"], 1839),
        ("val_seen", Path(c["run"]), info["train"], 778),
        (k.c8_rxr_validation.SPLIT, k.c8_rxr_validation.input_pool(c), info["unseen"], 3669),
    ):
        rows = []
        for scene in scenes:
            path = folder/"data/words"/f"{split}-{scene}.pt"
            if not path.exists() and split == "val_seen":
                continue
            for key, (text, x) in load(path).items():
                rows.append((scene, key, text, x))
        if len(rows) != count:
            raise ValueError(f"Expected {count} {split} texts, got {len(rows)}")
        yield split, rows
    yield "wording", wording


def extra_endpoints(folder, base, tag, info, inputs):
    """Four different proposal draws per previously unexposed training instruction."""
    meta = read(folder/"verified.json")
    stamp = read(folder/"data/words/metadata.json")
    parent = read(base/"data/words/metadata.json")
    if (meta != read(folder/"coverage.json") or meta["tag"] != tag or meta["base"] != str(base)
            or meta["split"] != "train" or stamp["count"] != meta["count"]
            or any(stamp[k] != parent[k] for k in ("repo", "revision", "weights"))):
        raise ValueError("Invalid novel endpoint feature provenance")
    by_group, seen = defaultdict(list), set()
    for scene, entries in read(folder/"commands.json").items():
        if scene not in info["train"] or scene in info["unseen"]:
            raise ValueError("Unexpected endpoint training building")
        table = load(folder/"data/words"/f"train-{scene}.pt")
        for e in entries:
            i = e["id"]
            text, words = table.pop(i)
            if (i in inputs or i in seen or text != e["text"] or not e["stops"]
                    or e["node"] in e["stops"] or e["source"] not in EXPECTED):
                raise ValueError("Unverified or duplicate new endpoints")
            seen.add(i)
            start = Start(i, e["node"], e["rotation"], words)
            by_group[scene, e["source"]+"_endpoint"].append((start, dict(eid=i, stops=e["stops"])))
        if table:
            raise ValueError("Extra features in endpoint-only roster")
    if len(seen) != meta["count"]:
        raise ValueError("Missing endpoint-only instructions")
    data = []
    for (scene, source), values in sorted(by_group.items()):
        values.sort(key=lambda p: (len(p[0].words), p[0].eid))
        for j in range(0, len(values), 16):
            starts, rows = zip(*values[j:j+16])
            data.append((scene, source, list(starts), list(rows), None, None, None))
    return data, meta


def setup(base, snapshot, prepared, out, mode):
    c = read(base/"data/config.json")
    ref = read(snapshot/"best.json")
    tag = ref["tag"]
    if (snapshot/"revision.txt").read_text() != (base/"revision.txt").read_text():
        raise ValueError("Changed base revision")
    if (read(base/f"r2r-{tag}.exit") or c["policy"]["draws"] != 1
            or c["training"]["freeze_text_backbone"] is not True
            or file_info(Path(c["data"]["text_root"])/"model.safetensors")
            != read(base/"initialization.json")["neobert"]):
        raise ValueError("Expected the verified single-plan parent")
    info = read(base/"english.json")
    k.seed_all(k.SEED)
    model = LanguagePolicy if mode == "language" else RankedPolicy
    net, maps = model(c).cuda(), KeypointMaps(c, info, "cuda")
    k.restore(snapshot, tag, net, maps)
    net.requires_grad_(False)
    maps.requires_grad_(False)
    frozen = [(p, p._version) for module in (net, maps) for p in module.parameters()]
    ev = PlanEvaluation(c, "cuda", memories=maps.memories)
    seen = PlanEvaluation(c, "cuda", split="val_seen", memories=maps.memories)
    if set(ev.roster.scenes) != maps.unseen or not set(seen.roster.scenes) <= maps.allowed:
        raise ValueError("Invalid evaluation partition")
    data, inputs, pools = get_data(prepared, base, info, out)
    held, wording = wording_inputs(c, base, inputs)
    cfg = dict(source=str(base), tag=tag, snapshot=str(snapshot), mode=mode,
               frozen=sum(p.numel() for p, _ in frozen), batches=len(data),
               training=EXPECTED, seed=k.SEED, validation="R2R val_unseen",
               patience=WINDOW, min_gain=MIN_GAIN, rates=RATES, widths=WIDTHS)
    if mode in ("policy", "ranking", "joint"):
        cfg.update(patience=None, planned_epochs=ADAPTATION_EPOCHS)
    expected = dict(EXPECTED)
    deployment_draws = range(0)
    if mode == "ranking":
        extra, meta = extra_endpoints(prepared.parent/"endpoint-only", base, tag, info, inputs)
        for _, src, starts, *_ in extra:
            expected[src] = expected.get(src, 0) + len(starts)*NOVEL_DRAWS
        deployment_draws = range(len(data), len(data)+len(extra))
        data.extend(extra*NOVEL_DRAWS)
        cfg.update(novel=meta, novel_draws=NOVEL_DRAWS, scheduled=expected,
                   batches=len(data), contrasts=ranking.CONTRASTS)
        cfg.update(criterion="executed endpoint success", extra_train_peaks=ranking.EXTRA_STOPS,
                   candidates=ranking.DRAWS+1, features="raw instruction, map landmarks, rooms, fork motion and predicted coverage",
                   loss="five natural and augmented groups, binary endpoints only")
    if mode == "policy":
        cfg["comparison"] = policy_pair.describe()
        cfg["frozen_map"] = sum(p.numel() for p in maps.parameters())
    write(out/"config.json", cfg)
    print("Transfer", cfg, flush=True)
    return SimpleNamespace(base=base, out=out, tag=tag, c=c, ref=ref, info=info, net=net, maps=maps,
                           frozen=frozen, ev=ev, seen=seen, data=data, inputs=inputs,
                           pools=pools, held=held, wording=wording, mode=mode, expected=expected,
                           deployment_draws=deployment_draws)


def human_data(ctx):
    """The two human-only phases share the same frozen prefix and validation."""
    return getattr(ctx, "supervised_only", False) or getattr(ctx, "decision_phase", False)


def check_frozen(ctx):
    locked = ctx.net.lower if human_data(ctx) else ctx.net
    if locked.training or ctx.maps.training or any(
            p.requires_grad or p.grad is not None or p._version != version
            for p, version in ctx.frozen):
        raise RuntimeError("The base generator or map encoder changed")


def compare(parent, candidate):
    a, b = plan_outcomes(parent), plan_outcomes(candidate)
    if a.keys() != b.keys() or len(a) != 1839:
        raise ValueError("Incomplete paired replay")
    return dict(won=sum(not a[i][3] and b[i][3] for i in a),
                lost=sum(a[i][3] and not b[i][3] for i in a))


def baseline(ctx):
    old = ctx.base/ctx.tag/"r2r"
    dest = ctx.out/"baseline"
    score = ctx.ev.run(ctx.net, ctx.maps, 0, dest)
    if (k.validation_rank(score) != k.validation_rank(ctx.ref["r2r"])
            or plan_outcomes(old) != plan_outcomes(dest)):
        raise ValueError("Frozen control does not reproduce original R2R routes")
    print("Baseline verified", ctx.tag, score["counts"], flush=True)
    ctx.control = score["counts"]["success"]


@torch.no_grad()
def make_features(ctx):
    # The same encoded training map is valid throughout both experiments.
    encoded = {sc: ctx.net.encode(ctx.maps(ctx.maps.memories[sc])) for sc in sorted(ctx.maps.allowed)}
    if ctx.mode == "policy":
        ctx.geometry = {}
        return policy_pair.duplicate(ctx.net), encoded
    if ctx.mode == "language":
        tok, lower, tail = split_encoder(Path(ctx.c["data"]["text_root"]))
        bank = InstructionBank()
        checks = {}
        for label, rows in raw_inputs(ctx.c, ctx.info, ctx.inputs, ctx.wording):
            checks[label] = bank.fill(ctx.out, rows, tok, lower, tail)
        ctx.net.bank, ctx.net.tail = bank, tail
        write(ctx.out/"text-checks.json", checks)
        print("Text verified", checks, flush=True)
        return {"language": tail}, encoded
    examples, counts = [], Counter()
    natural, augmented = defaultdict(Counter), defaultdict(Counter)
    contrasts = defaultdict(Counter)
    started = time.perf_counter()
    for j, (scene, src, starts, rows, *_) in enumerate(ctx.data):
        exit_if_paused(ctx.out)
        if scene not in ctx.maps.allowed or scene in ctx.maps.unseen:
            raise ValueError("Labels are only available in training scenes")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            state = ctx.net(encoded[scene], starts)
            geom = decision_geometry(state.index, state.here.device, ctx.net.radius)
            # Include the exact deployment sampler on one pass over novel tasks.
            seed = None if j in ctx.deployment_draws else k.SEED+j
            groups = ranking.propose(ctx.net, state, starts, geom, seed)
            groups = ranking.alternatives(state, groups, geom[1], ctx.net.budget)
            features = ranking.EndpointCritic.inputs(state, groups, geom[1], starts)
        stops = {r["eid"]: set(r["stops"]) for r in rows}
        labels, keep = ranking.targets(groups, starts, stops)
        check_labels(labels, keep, len(rows))
        cols = ranking.DRAWS + 1
        first_batch = not natural[src]
        for col, name in enumerate(ranking.CONTRASTS, start=cols+ranking.EXTRA_STOPS):
            contrasts[name].update(distinct=int(keep[:, col].sum()),
                                   failures=int((keep[:, col] & ~labels[:, col].bool()).sum()),
                                   anchor_hit_miss=int((keep[:, col] & labels[:, 0].bool()
                                                       & ~labels[:, col].bool()).sum()))
        natural[src].update(candidate_audit(labels[:, :cols], keep[:, :cols]))
        batch = candidate_audit(labels, keep)
        augmented[src].update(batch)
        counts.update(batch)
        # Frozen inputs are reusable. No labels participate in proposing alternatives.
        examples.append((features, labels.cuda(non_blocking=True), keep.cuda(non_blocking=True)))
        if first_batch or j % 97 == 0 or j == len(ctx.data)-1:
            if not torch.equal(features[-2].cpu(), keep):
                raise ValueError("Endpoint masks disagree with the independent label join")
            # A real execution audit, using no scores or teacher trajectory as input.
            from keypoint_grpo import score
            for i, (start, group) in enumerate(zip(starts, groups, strict=True)):
                for col, candidate in enumerate(group):
                    plan = None if not candidate.complete and not candidate.points else candidate.points
                    hit, status = score(state.index, start, plan, ctx.net.budget, stops[start.eid])
                    if bool(labels[i, col]) != hit or candidate.complete != (status == "STOP"):
                        raise ValueError("Endpoint label disagrees with the deployment executor")
            k.record(ctx.out, "candidates.jsonl", dict(batch=j, scene=scene, source=src,
                     ids=[s.eid for s in starts], labels=labels.tolist(), keep=keep.tolist(),
                     points=[[list(map(int, r.points)) for r in g] for g in groups]))
        if j % 100 == 0:
            print("Frozen candidates", j+1, "/", len(ctx.data), dict(counts),
                  "device GiB", round(torch.cuda.memory_allocated()/2**30, 2),
                  round(time.perf_counter()-started, 1), flush=True)
    if not counts["mixed"] or counts["groups"] != sum(ctx.expected.values()):
        raise ValueError("No independent ranking signal or incomplete candidate coverage")
    write(ctx.out/"candidate-summary.json", dict(counts))
    write(ctx.out/"candidate-pools.json", dict(natural=dict(natural), augmented=dict(augmented),
                                              contrasts=dict(contrasts)))
    print("Endpoint pairs", dict(natural), dict(augmented), flush=True)
    heads = {name: ranking.EndpointCritic(ctx.c["model"], width).cuda() for name, width in WIDTHS.items()}
    return heads, examples


def check_labels(labels, keep, n):
    if (labels.shape != (n, ranking.DRAWS+1+ranking.EXTRA_STOPS+len(ranking.CONTRASTS))
            or labels.shape != keep.shape or keep.dtype != torch.bool
            or not ((labels == 0) | (labels == 1)).all() or not keep.any()):
        raise ValueError("Invalid endpoint labels or eligibility")


def update(loss, module, optimizer, audit, feedback=None):
    params = list(module.parameters())
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if feedback is not None:
        feedback()
    norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
    if not torch.isfinite(loss) or not norm > 0:
        raise ValueError("Invalid transfer update")
    if audit:
        if any(p.grad is None for p in params):
            raise ValueError("No gradient to part of the adaptation")
        before = [p.detach().clone() for p in params]
    optimizer.step()
    if audit:
        changes = [float((p.detach()-b).abs().amax()) for p, b in zip(params, before, strict=True)]
        if not all(math.isfinite(v) for v in changes) or not max(changes)>0:
            raise ValueError("Failed parameter update")
        return dict(norm=float(norm), max_change=max(changes), changed=sum(x > 0 for x in changes))


def train_one(ctx, arms, features, epoch):
    order = list(range(len(ctx.data)))
    random.Random(k.SEED+epoch).shuffle(order)
    totals = {s.name: torch.zeros((), device="cuda") for s in arms}
    seen = Counter()
    batches = Counter()
    feedback_stats = defaultdict(Counter)
    policy = ctx.mode == "policy"
    points = 0
    started = time.perf_counter()
    for step, j in enumerate(order, 1):
        exit_if_paused(ctx.out)
        sc, src, starts, rows, labels, choices, sites = ctx.data[j]
        audit = not seen[src] or step % 250 == 0 or step == len(order)
        sample = policy and batches[src] % policy_pair.INTERVAL == 0
        audit |= sample and batches[src] % (policy_pair.INTERVAL * 40) == 0
        batches[src] += 1
        seed = k.SEED + epoch * len(order) + step
        seen[src] += len(starts)
        if ctx.mode == "ranking":
            data, truth, keep = features[j]
            points += int(keep.sum())
        else:
            points += int((labels >= 0).sum())
        for arm in arms:
            arm.module.train()
            if policy:
                # Match archived supervised dropout and denoising masks.
                torch.cuda.manual_seed(seed)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if ctx.mode == "language" or policy:
                    net = arm.module if policy else ctx.net
                    state = net(features[sc], starts)
                    y, opts, goals = [x.cuda(non_blocking=True) for x in (labels, choices, sites)]
                    loss, stats, evidence = net.objective(state, y, opts, goals, audit=audit)
                    if audit:
                        if evidence["here"] != [state.index.column[s.node] for s in starts]:
                            raise ValueError("Start pose mismatch")
                        expected = stats[1] + (stats[2]+stats[3]+stats[11])/3
                        torch.testing.assert_close(loss.detach(), expected)
                        evidence = dict(clean=evidence["clean"], here=evidence["here"], seed=seed if policy else None)
                else:
                    n = ranking.DRAWS + 1
                    logits, ordinary = arm.module(*data, natural=n)
                    loss = .5 * (ranking.ranking_loss(logits, truth, keep)
                                 + ranking.ranking_loss(ordinary, truth[:, :n], keep[:, :n]))
                    if audit:
                        evidence = dict(labels=truth.tolist(), keep=keep.tolist(),
                                        winner=logits.masked_fill(~keep, -torch.inf).argmax(1).tolist())
            def add_feedback():
                before = time.perf_counter()
                trial = policy_pair.feedback(ctx, arm.module, features[sc], starts, rows,
                                             seed, audit, feedback_stats[src])
                feedback_stats[src]["seconds"] += time.perf_counter()-before
                if audit:
                    evidence["grpo"] = trial

            feedback = sample and arm.name == "endpoint_grpo"
            change = update(loss, arm.module, arm.opt, audit, add_feedback if feedback else None)
            totals[arm.name] += loss.detach()
            if audit:
                check_frozen(ctx)
                k.record(ctx.out, "audits.jsonl", dict(arm=arm.name, epoch=epoch, step=step,
                         scene=sc, source=src, ids=[s.eid for s in starts], loss=float(loss.detach()),
                         change=change, **evidence))
        if step in (1, 5, len(order)) or step % 100 == 0:
            elapsed = time.perf_counter()-started
            print("fit", epoch, step, "/", len(order), "demos", seen.total(), "targets", points,
                  "loss", {k: round(float(v)/step, 5) for k, v in totals.items()},
                  "s", round(elapsed, 2), "ms/batch", round(1000*elapsed/step, 2),
                  "stops/s" if ctx.mode == "ranking" else "keypoints/s", round(points/elapsed, 1),
                  "peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 2),
                  flush=True)
    if seen != ctx.expected:
        raise ValueError("Expected all human English demonstrations")
    if "endpoint_grpo" in totals:
        for src, n in batches.items():
            s = feedback_stats[src]
            if (s["batches"] != math.ceil(n/policy_pair.INTERVAL)
                    or s["groups"] * ranking.DRAWS != s["rollouts"] or not s["policy_steps"]):
                raise ValueError("Missing policy feedback")
        print("Online policy rollouts", epoch, dict(feedback_stats), flush=True)
    check_frozen(ctx)
    return {name: dict(loss=float(value)/len(order), steps=len(order), sources=dict(seen), points=points,
                       feedback=dict(feedback_stats) if name=="endpoint_grpo" else {},
                       seconds=time.perf_counter()-started) for name, value in totals.items()}


def evaluation_context(ctx, arm):
    if ctx.mode not in ("policy", "joint"):
        return ctx
    # Preserve the locked parent and the same map cache between epochs.
    return SimpleNamespace(**{**vars(ctx), "net": arm.module})


def activate(ctx, arm):
    if ctx.mode == "ranking":
        ctx.net.critic = arm.module
        ctx.ev.decision = ctx.seen.decision = "rank_diffusion_routes_at_departure_then_follow_one_to_stop"
    ctx.net.eval()
    check_frozen(ctx)


def save_atomic(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def retain_best_state(folder):
    """Both readers use the same immutable checkpoint, even after latest is replaced."""
    for name in ("best-state", "best"):
        tmp = folder / (name + ".tmp")
        tmp.unlink(missing_ok=True)
        tmp.hardlink_to(folder / "latest.pt")
        tmp.replace(folder / (name + ".pt"))


def restore_arm(arm, source, batches):
    """Continue the last update, keeping the possibly earlier best for final replay."""
    src = source / arm.name
    rows = [json.loads(line) for line in (src/"epochs.jsonl").read_text().splitlines()]
    status = k.phase_status(rows, "joint")
    best = read(src/"best.json")
    last = torch.load(src/"latest.pt", weights_only=True, map_location="cpu", mmap=True)
    if (not rows or status["epochs"] != len(rows) or last["tag"] != rows[-1]["tag"]
            or status["best"] != best["tag"] or best not in rows
            or any(row["training"]["steps"] != batches for row in rows)):
        raise ValueError("Incomplete policy history or inconsistent checkpoint")
    steps = batches * len(rows)
    opt = last["optimizer"]
    params = list(arm.module.parameters())
    if (opt["param_groups"] != arm.opt.state_dict()["param_groups"]
            or len(opt["state"]) != len(params)):
        raise ValueError("Different optimizer settings or incomplete AdamW state")
    for i, param in enumerate(params):
        state = opt["state"][i]
        if (state["step"].item() != steps or state["exp_avg"].shape != param.shape
                or state["exp_avg_sq"].shape != param.shape):
            raise ValueError("AdamW steps or moments disagree with the completed epochs")
    arm.module.load_state_dict(last["weights"], strict=True)
    arm.opt.load_state_dict(opt)
    arm.rows.extend(rows)
    # This run remains self-contained. A new best replaces the link atomically.
    (arm.folder/"best.pt").hardlink_to(src/"best.pt")
    write(arm.folder/"best.json", best)
    shutil.copyfile(src/"epochs.jsonl", arm.folder/"epochs.jsonl")
    for row in rows:
        shutil.copytree(src/row["tag"], arm.folder/row["tag"])
    print("Resumed", arm.name, last["tag"], "AdamW steps", steps,
          "tensors", len(params), "best", best["tag"], flush=True)
    return len(rows)


def resume_pair(ctx, arms, source, extra_epochs):
    if (ctx.mode != "policy" or extra_epochs < 1 or (source/"user-paused.json").exists()
            or {arm.name for arm in arms} != set(policy_pair.NAMES)
            or read(source/"config.json") != read(ctx.out/"config.json")
            or any(read(source/f"{s}.exit") != 0 for s in ("runner", "fit", "verify"))):
        raise ValueError("Expected the verified pair with unchanged model and training settings")
    epochs = {restore_arm(arm, source, len(ctx.data)) for arm in arms}
    if len(epochs) != 1:
        raise ValueError("Inconsistent completed epoch")
    epoch = epochs.pop()
    # The shuffle, denoising/dropout and online draws all use absolute epoch/step seeds.
    ctx.end_epoch = epoch + extra_epochs
    write(ctx.out/"resume.json", dict(source=str(source), completed=epoch, end=ctx.end_epoch,
                                      optimizer_steps=epoch*len(ctx.data), added=extra_epochs))
    return epoch


def validate(ctx, arm, epoch, training):
    activate(ctx, arm)
    tag = f"joint-{epoch:02d}"
    dest = arm.folder/tag
    dest.mkdir()
    # Keep the previous validated checkpoint usable while running the simulator.
    # A failed rollout leaves the new weights and optimizer available for replay.
    pending = arm.folder/"pending.pt"
    save_atomic(pending, dict(tag=tag, weights=arm.module.state_dict(), optimizer=arm.opt.state_dict()))
    write(dest/"training.json", training)
    t0 = time.perf_counter()
    result = ctx.ev.run(ctx.net, ctx.maps, epoch, dest/"r2r")
    changes = compare(ctx.out/"baseline", dest/"r2r")
    if (result["counts"]["success"] != ctx.ref["r2r"]["counts"]["success"]
            + changes["won"] - changes["lost"]):
        raise ValueError("Validation changes disagree with success count")
    row = dict(tag=tag, phase="joint", training=training, r2r=result, changes=changes,
               validation_seconds=time.perf_counter()-t0)
    if hasattr(ctx, "full_reference") and not human_data(ctx):
        row["vs_parent"] = compare(ctx.out/"untrained", dest/"r2r")
        print("Replanning vs full parent", tag, row["vs_parent"], flush=True)
    elif ctx.mode in ("ranking", "joint"):
        row["vs_coverage"] = compare(ctx.out/"untrained", dest/"r2r")
        print("Learned vs coverage", tag, row["vs_coverage"], flush=True)
    arm.rows.append(row)
    state = k.phase_status(arm.rows, "joint")
    successes = [r["r2r"]["counts"]["success"] for r in arm.rows]
    # A changed objective needs its own measurements. Ranking above still
    # compares every validated epoch, including the ones before the change.
    boundary = getattr(ctx, "objective_after", 0)
    if boundary:
        if not 0 < boundary < epoch:
            raise ValueError("Invalid objective update boundary")
        state["objective_after"] = boundary
    state.update(stop=low_return(ctx.control, successes[boundary:]), control=ctx.control,
                 patience=WINDOW, min_gain=MIN_GAIN)
    if ctx.end_epoch is not None:
        state.update(stop=epoch >= ctx.end_epoch, end_epoch=ctx.end_epoch,
                     low_return=state["stop"], patience=None)
    arm.stop = state["stop"]
    pending.replace(arm.folder/"latest.pt")
    if state["best"] == tag:
        if getattr(arm.module, "ordered", False):
            retain_best_state(arm.folder)
        else:
            save_atomic(arm.folder/"best.pt", dict(tag=tag, weights=arm.module.state_dict()))
        write(arm.folder/"best.json", row)
    k.record(arm.folder, "epochs.jsonl", row)
    write(arm.folder/"selection.json", state)
    print("validation", arm.name, tag, result["counts"], changes, state, flush=True)


def finish(ctx, arm):
    activate(ctx, arm)
    best = read(arm.folder/"best.json")
    checkpoint = torch.load(arm.folder/"best.pt", weights_only=True, map_location="cpu")
    tag = best["tag"]
    if checkpoint["tag"] != tag:
        raise ValueError("Different best epoch")
    if human_data(ctx):
        for key, value in arm.module.lower.state_dict().items():
            if not torch.equal(value.cpu(), checkpoint["weights"]["lower." + key]):
                raise ValueError("Frozen NeoBERT prefix changed in selected checkpoint")
    arm.module.load_state_dict(checkpoint["weights"], strict=True)
    if human_data(ctx):
        # load_state_dict increments version counters even for identical values.
        ctx.frozen = [(p, p._version) for p in arm.module.lower.parameters()]
    epoch = int(tag.split("-")[1])
    dest = arm.folder/"best-eval"
    resume = getattr(ctx, "resume_train_probes", False)
    identity = dict(tag=tag, selection="R2R val_unseen")
    if resume:
        if read(dest/"checkpoint.json") != identity:
            raise ValueError("Interrupted evaluation used a different checkpoint")
        replay = read(dest/"r2r/rollout.json")
    else:
        dest.mkdir()
        write(dest/"checkpoint.json", identity)
        replay = ctx.ev.run(ctx.net, ctx.maps, epoch, dest/"r2r")
    if (k.validation_rank(replay) != k.validation_rank(best["r2r"]) or
            plan_outcomes(dest/"r2r") != plan_outcomes(arm.folder/tag/"r2r")):
        raise ValueError("Independent adapter replay changed")
    if resume:
        extra = k.resume_auxiliary(arm.folder, ctx.c, ctx.net, ctx.maps, ctx.pools, dest)
    else:
        extra = k.evaluate_auxiliary(arm.folder, ctx.c, ctx.net, ctx.maps, ctx.seen,
                                     ctx.ev, ctx.pools, dest, "best", epoch)
    wording_probe(ctx.base, ctx.c, ctx.net, ctx.maps, ctx.held, dest)
    check_frozen(ctx)
    summary = dict(**best, **extra, wording=read(dest/"paired.json"), baseline=ctx.tag,
                   improved=k.validation_rank(replay)>k.validation_rank(ctx.ref["r2r"]))
    if hasattr(ctx, "full_reference"):
        parent = read(ctx.full_reference / "joint/summary.json")
        summary.update(baseline=str(ctx.full_reference / "joint" / parent["tag"]),
                       improved=k.validation_rank(replay)>k.validation_rank(parent["r2r"]))
    write(arm.folder/"summary.json", summary)
    print("Verified", arm.name, tag, replay["success"], extra["rxr"]["sr"], flush=True)


def evaluate_combined(ctx, arm, source):
    """Lock each independently selected checkpoint before any joint evaluation."""
    config = read(source/"config.json")
    policy = source/"endpoint_grpo"
    if (config["mode"] != "policy" or config["source"] != str(ctx.base) or config["tag"] != ctx.tag
            or config["comparison"]["map"] != "frozen" or config["comparison"]["neobert"] != "frozen"
            or config["comparison"]["credit"] != "endpoint reveal only"
            or (source/"user-paused.json").exists()
            or any(read(source/(s + ".exit")) != 0 for s in ("runner", "fit", "verify"))):
        raise ValueError("Expected verified endpoint GRPO from the same parent and map")
    best = read(policy/"summary.json")
    checkpoint = torch.load(policy/"best.pt", weights_only=True, map_location="cpu")
    if (best["tag"] != checkpoint["tag"] or best["baseline"] != ctx.tag
            or best["tag"] != read(policy/"selection.json")["best"]):
        raise ValueError("Inconsistent GRPO checkpoint")
    net = RankedPolicy(ctx.c).cuda()
    net.load_state_dict(checkpoint["weights"], strict=True)
    net.requires_grad_(False).eval()
    dest = ctx.out/"combined"
    dest.mkdir()
    epoch = int(best["tag"].split("-")[1])
    scorer = read(arm.folder/"summary.json")
    write(dest/"checkpoint.json", dict(policy=str(policy), policy_tag=best["tag"],
                                       critic=str(arm.folder), critic_tag=scorer["tag"]))
    ctx.ev.decision = PlanEvaluation.decision
    single = ctx.ev.run(net, ctx.maps, epoch, dest/"single")
    if (k.validation_rank(single) != k.validation_rank(best["r2r"])
            or plan_outcomes(dest/"single") != plan_outcomes(policy/"best-eval/r2r")):
        raise ValueError("GRPO single-route replay changed")
    ctx.ev.decision = ctx.seen.decision
    net.critic = arm.module.eval()
    r2r = ctx.ev.run(net, ctx.maps, epoch, dest/"r2r")
    changes = compare(dest/"single", dest/"r2r")
    if r2r["counts"]["success"] != single["counts"]["success"] + changes["won"] - changes["lost"]:
        raise ValueError("Combined selector comparison disagrees with execution")
    extra = k.evaluate_auxiliary(dest, ctx.c, net, ctx.maps, ctx.seen, ctx.ev, ctx.pools,
                                 dest, "combined", epoch)
    wording_probe(ctx.base, ctx.c, net, ctx.maps, ctx.held, dest)
    check_frozen(ctx)
    write(dest/"summary.json", dict(r2r=r2r, **extra, wording=read(dest/"paired.json"),
                                    vs_policy=changes, vs_parent=compare(ctx.out/"baseline", dest/"r2r"),
                                    vs_critic=compare(arm.folder/"best-eval/r2r", dest/"r2r")))
    print("Verified combined", best["tag"], scorer["tag"], r2r["success"],
          changes, extra["rxr"]["sr"], flush=True)


def verify_parent(ctx):
    """Complete the inherited evaluation without loading the mixed training pool."""
    with (ctx.base/"epochs.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream]
    for i, row in enumerate(rows, 1):
        if row["tag"] != f"joint-{i:02d}" or any(
                read(ctx.base/f"{part}-{row['tag']}.exit") != 0 for part in ("fit", "r2r")):
            raise ValueError("Incomplete history for inherited control")
    best = max(rows, key=lambda r: k.validation_rank(r["r2r"]))
    if best["tag"] != ctx.tag or best["r2r"] != ctx.ref["r2r"]:
        raise ValueError("The selected parent is not the best complete epoch")
    dest = ctx.out/"best-eval"
    dest.mkdir()
    (dest/"r2r").symlink_to("../baseline", target_is_directory=True)
    write(dest/"checkpoint.json", dict(tag=ctx.tag, selection="R2R val_unseen"))
    epoch = int(ctx.tag.split("-")[1])
    extra = k.evaluate_auxiliary(ctx.out, ctx.c, ctx.net, ctx.maps, ctx.seen, ctx.ev, ctx.pools,
                                 dest, "best", epoch)
    wording_probe(ctx.base, ctx.c, ctx.net, ctx.maps, ctx.held, dest)
    check_frozen(ctx)
    full = dict(best, **extra, evaluation_dir=dest.name, wording=read(dest/"paired.json"))
    write(ctx.out/"best.json", full)
    write(ctx.out/"summary.json", dict(best_r2r=full, final=rows[-1], replay_verified=True,
                                      completed_epochs=len(rows), source=str(ctx.base)))
    print("Verified control", ctx.tag, best["r2r"]["counts"], extra["rxr"]["sr"], flush=True)


def run(base, snapshot, prepared, out, mode, resume=None, extra_epochs=None, with_policy=None):
    if with_policy is not None and mode != "ranking":
        raise ValueError("Joint evaluation requires an endpoint critic")
    with k.stage(out, "preflight"):
        if ((resume is None) != (extra_epochs is None)
                or resume is not None and (mode != "policy" or extra_epochs < 1)):
            raise ValueError("Policy continuation requires both a source and positive epoch count")
        ctx = setup(base, snapshot, prepared, out, mode)
        if with_policy:
            write(out/"joint-evaluation.json", dict(policy=str(with_policy), selection="independent"))
        ctx.end_epoch = ADAPTATION_EPOCHS if mode in ("policy", "ranking") else None
        baseline(ctx)
    if mode == "control":
        with k.stage(out, "verify"):
            verify_parent(ctx)
        return
    with k.stage(out, "features"):
        start = time.perf_counter()
        modules, features = make_features(ctx)
        check_frozen(ctx)
        arms = []
        for name, module in modules.items():
            folder = out/name
            folder.mkdir()
            if not all(p.requires_grad for p in module.parameters()):
                raise ValueError("Incomplete trainable module")
            opt = torch.optim.AdamW(module.parameters(), lr=RATES[name], weight_decay=.01, fused=True)
            arms.append(SimpleNamespace(name=name, module=module, opt=opt, folder=folder,
                                        rows=[], stop=False))
            print("Trainable", name, sum(p.numel() for p in module.parameters()),
                  "lr", RATES[name], flush=True)
        epoch = 0 if resume is None else resume_pair(ctx, arms, resume, extra_epochs)
        if mode in ("language", "ranking"):
            if mode == "ranking":
                activate(ctx, arms[0])
            # Isolate precision changes from fine-tuning when reconstructing
            # embeddings with the same official layers and a new padding order.
            initial = ctx.ev.run(ctx.net, ctx.maps, 0, out/"untrained")
            control = compare(out/"baseline", out/"untrained")
            ctx.control = max(ctx.control, initial["counts"]["success"])
            write(out/"untrained.json", dict(r2r=initial, changes=control))
            print("Zero-update", mode, "control", initial["counts"], control, flush=True)
        print("Prepared features in seconds", round(time.perf_counter()-start, 2), flush=True)
    with k.stage(out, "fit"):
        while active := [a for a in arms if not a.stop]:
            epoch += 1
            stats = train_one(ctx, active, features, epoch)
            for arm in active:
                exit_if_paused(out)
                validate(evaluation_context(ctx, arm), arm, epoch, stats[arm.name])
    del features
    with k.stage(out, "verify"):
        for arm in arms:
            exit_if_paused(out)
            finish(evaluation_context(ctx, arm), arm)
        if with_policy:
            exit_if_paused(out)
            evaluate_combined(ctx, arms[0], with_policy)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("mode", choices=["language", "ranking", "control", "policy"])
    parser.add_argument("--with-policy", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--extra-epochs", type=int)
    run(**vars(parser.parse_args()))

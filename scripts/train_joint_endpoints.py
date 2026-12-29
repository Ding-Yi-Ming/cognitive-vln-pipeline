"""Train an online diffusion policy and an endpoint comparator on matched English tasks."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import random
import time
from types import SimpleNamespace

import torch
from torch.nn.utils.rnn import pad_sequence

import keypoint_grpo as pg
import keypoint_ranking as ranking
import train_route_adaptation as t
from keypoint_plan import destination_loss

RATES = {"policy": 5e-6, "language": 5e-7, "critic": t.RATES["endpoint"]}
JOINT_WEIGHT = .2
GROUP_COUNTS = {"r2r": 3389, "rxr": 5746, "r2r_endpoint": 38, "rxr_endpoint": 182}


class JointPolicy(t.LanguagePolicy):
    def read_departure(self, memory, inputs):
        state = super().read_departure(memory, inputs)
        state.map_memory = memory
        state.joint_words = inputs[3]
        return state

    def select(self, state, starts):
        return ranking.choose(self, state, starts)


@dataclass
class Batch:
    scene: str
    source: str
    starts: list
    rows: list
    spans: list
    labels: torch.Tensor | None
    choices: torch.Tensor | None
    sites: torch.Tensor | None


def route_key(source, scene, e):
    return (source, scene, str(e["trajectory"]), tuple(e["start"]), tuple(e["rotation"]),
            tuple(e["goal"]), tuple(map(tuple, e["anchors"])))


def pack(scene, source, groups):
    spans, items = [], []
    for group in groups:
        if len(group) < 2 or len({(s.node, tuple(s.rotation), frozenset(r["stops"]))
                                  for s, r, *_ in group}) != 1:
            raise ValueError("Cannot share proposals across different poses or success sets")
        spans.append(range(len(items), len(items)+len(group)))
        items.extend(group)
    starts, rows, y, opts, stops = zip(*items, strict=True)
    labels = choices = sites = None
    if not source.endswith("_endpoint"):
        labels = pad_sequence(y, batch_first=True, padding_value=-1)
        sites = pad_sequence(stops, batch_first=True, padding_value=-1)
        choices = labels.new_full((*labels.shape, max(x.size(1) for x in opts)), -1)
        for i, x in enumerate(opts):
            choices[i, :len(x), :x.size(1)] = x
        if not torch.equal(((choices == labels[..., None]) & (choices >= 0)).any(-1), labels >= 0):
            raise ValueError("Regrouping changed action supervision")
    return Batch(scene, source, list(starts), list(rows), spans, labels, choices, sites)


def regroup(data):
    """Keep each instruction's own trajectory targets. Never split a matched task."""
    by_scene = defaultdict(list)
    for sc, src, starts, rows, labels, choices, sites in data:
        for i, (s, r) in enumerate(zip(starts, rows, strict=True)):
            if s.eid != r["eid"] or (labels is None) != src.endswith("_endpoint"):
                raise ValueError("Instruction or supervision type mismatch")
            if labels is None:
                item = (s, r, None, None, None)
            else:
                n = int((labels[i] >= 0).sum())
                item = (s, r, labels[i, :n], choices[i, :n], sites[i][sites[i] >= 0])
            by_scene[sc, src].append(item)
    result, counts = [], Counter()
    for (sc, src), items in sorted(by_scene.items()):
        base = src.removesuffix("_endpoint")
        keys = {e["id"]: route_key(source, sc, e) for source, e in t.k.rxr_fit_pool.jobs(sc)
                if source == base}
        groups = defaultdict(list)
        for item in items:
            groups[keys[item[0].eid]].append(item)
        counts[src] += len(groups)
        pending, size = [], 0
        for group in sorted(groups.values(), key=lambda g: max(len(i[0].words) for i in g)):
            if size + len(group) > 16:
                result.append(pack(sc, src, pending))
                pending, size = [], 0
            pending.append(group)
            size += len(group)
        if pending:
            result.append(pack(sc, src, pending))
    return result, counts


def prepare(ctx, prepared):
    folder = prepared.parent/"endpoint-only"
    extra, meta = t.extra_endpoints(folder, ctx.base, ctx.tag, ctx.info, ctx.inputs)
    texts = {e["id"]: e["text"] for entries in t.read(folder/"commands.json").values() for e in entries}
    novel = [(sc, s.eid, texts[s.eid], s.words) for sc, _, starts, *_ in extra for s in starts]
    batches, counts = regroup(ctx.data + extra)
    if counts != GROUP_COUNTS:
        raise ValueError(f"Unexpected matched English tasks: {counts}")
    ctx.data = []
    expected = Counter(t.EXPECTED)
    for _, src, starts, *_ in extra:
        expected[src] += len(starts)*t.NOVEL_DRAWS
    for b in batches:
        ctx.data.extend([b] * (t.NOVEL_DRAWS if b.labels is None else 1))
    ctx.expected = expected
    ctx.points = sum(int((b.labels >= 0).sum()) for b in batches if b.labels is not None)
    if ctx.points != 109802 or sum(expected.values()) != 30047:
        raise ValueError("Unexpected volume of supervised actions or endpoints")
    cfg = t.read(ctx.out/"config.json")
    cfg["frozen_reference_and_map"] = cfg.pop("frozen")
    cfg.update(rates=RATES, batches=len(ctx.data), scheduled=expected, novel=meta,
               matched_groups=counts, novel_draws=t.NOVEL_DRAWS, action_targets=ctx.points,
               candidates=ranking.DRAWS+1, extra_train_peaks=ranking.EXTRA_STOPS,
               contrasts=ranking.CONTRASTS, policy=dict(draws=pg.DRAWS, weight=pg.WEIGHT, temperature=pg.EXPLORATION_TEMP,
                            credit="terminal reveal only", neobert="top two blocks and norm"),
               grpo_interval=t.policy_pair.INTERVAL, critic_feedback_weight=JOINT_WEIGHT,
               updates="critic on detached proposals then policy + last two NeoBERT blocks and norm",
               reward="own online terminal action only, executable success",
               frozen_map=sum(p.numel() for p in ctx.maps.parameters()))
    t.write(ctx.out/"config.json", cfg)
    print("Matched tasks", counts, "scheduled", expected, "actions", ctx.points,
          "batches", len(ctx.data), flush=True)
    return novel


def make_arm(ctx, text_sets):
    net = JointPolicy(ctx.c).cuda()
    net.load_state_dict(ctx.net.state_dict(), strict=True)
    parts = {"policy": list(net.parameters())}
    tok, lower, net.tail = t.split_encoder(Path(ctx.c["data"]["text_root"]))
    net.bank = t.InstructionBank()
    net.eval()
    checks = {label: net.bank.fill(ctx.out, rows, tok, lower, net.tail) for label, rows in text_sets}
    t.write(ctx.out/"text-checks.json", checks)
    del lower
    net.critic = ranking.EndpointCritic(ctx.c["model"], t.WIDTHS["endpoint"]).cuda()
    parts.update(language=list(net.tail.parameters()), critic=list(net.critic.parameters()))
    if (len(set(net.parameters())) != sum(map(len, parts.values()))
            or not all(p.requires_grad for p in net.parameters())):
        raise ValueError("Incomplete parameter groups")
    opt = torch.optim.AdamW([dict(params=p, name=name, lr=RATES[name]) for name, p in parts.items()],
                            weight_decay=.01, fused=True)
    sizes = {k: sum(p.numel() for p in v) for k, v in parts.items()}
    print("Trainable", sizes, "rates", RATES, flush=True)
    t.write(ctx.out/"trainable.json", sizes)
    ctx.geometry = {}
    with torch.no_grad():
        ctx.encoded = {sc: net.encode(ctx.maps(ctx.maps.memories[sc])) for sc in sorted(ctx.maps.allowed)}
    dest = ctx.out/"joint"
    dest.mkdir()
    return SimpleNamespace(name="joint", module=net.eval(), opt=opt, parts=parts,
                           folder=dest, rows=[], stop=False)


def common_candidates(groups, augmented, spans, turn):
    """Each wording sees the same unordered set of executable endpoints for its task."""
    shared = [None] * len(groups)
    for span in spans:
        first = span[turn % len(span)]
        pool = [q for i in span for q in groups[i]] + augmented[first][len(groups[first]):]
        by_end = {}
        for q in pool:
            end = q.route[-1]
            if q.complete and (end not in by_end or q.route < by_end[end].route):
                by_end[end] = q
        selected = [by_end[u] for u in sorted(by_end)]
        for i in span:
            shared[i] = selected
    width = max(1, max(map(len, shared)))
    return [row + [ranking.Proposal((), (g[0].route[0],), False)] * (width-len(row))
            for row, g in zip(shared, groups, strict=True)]


def online(net, state, starts, stops, seed, audit):
    """The four rollouts here always belong to their own instruction."""
    generator = torch.Generator(device=state.here.device).manual_seed(seed)
    plans, logp, active, terminal = pg.sample(net, state, state.geometry, generator, branch_endpoints=True)
    anchors = net.plan(state)
    own = [[ranking.expand(state.index, s.node, seq, net.budget)
            for seq in (anchors[i], *plans[i*pg.DRAWS:(i+1)*pg.DRAWS])]
           for i, s in enumerate(starts)]
    results = [pg.score(state.index, starts[i//pg.DRAWS], plan, net.budget,
                        stops[starts[i//pg.DRAWS].eid]) for i, plan in enumerate(plans)]
    hits = [h for h, _ in results]
    if any(q.complete != (status == "STOP") or hit != (q.complete and q.route[-1] in stops[s.eid])
           for (hit, status), (s, q) in zip(results, ((s, q) for s, g in zip(starts, own)
                                                      for q in g[1:]), strict=True)):
        raise ValueError("GRPO reward disagrees with shortest-path execution")
    rewards = logp.new_tensor(hits, dtype=torch.bool).view(len(starts), pg.DRAWS)
    loss, advantage = pg.success_loss(logp, active, rewards, credit=terminal)
    mixed = sum(0 < sum(hits[n:n+pg.DRAWS]) < pg.DRAWS for n in range(0, len(hits), pg.DRAWS))
    stats = Counter(batches=1, groups=len(starts), mixed=mixed, updates=int(bool(mixed)),
                    rollouts=len(plans), successes=sum(hits),
                    limited=sum(status == "MOVE_LIMIT" for _, status in results))
    evidence = {}
    if audit:
        masks = terminal.view(len(starts), pg.DRAWS, -1)
        grad, = torch.autograd.grad(loss, logp, retain_graph=True)
        if (terminal[:, 0].any() or (terminal.sum(1) > 1).any() or (terminal & ~active).any()
                or not torch.equal(masks, masks[:, :1].expand_as(masks))
                or grad[~terminal].any() or bool(grad.any()) != bool(mixed)):
            raise ValueError("Invalid terminal credit in online samples")
        evidence = dict(advantages=advantage.tolist(), outcomes=results, terminal=terminal.tolist(),
                        credit_norm=float(grad.norm()))
    return own, loss if mixed else None, stats, evidence


def critic_examples(state, starts, groups, stops, counts):
    truth, keep = ranking.targets(groups, starts, stops)
    counts.update(t.candidate_audit(truth, keep))
    device = state.here.device
    features = ranking.EndpointCritic.inputs(state, groups, state.geometry[1], starts)
    return features, truth.to(device, non_blocking=True), keep.to(device, non_blocking=True)


def score_loss(critic, examples, detach):
    losses = []
    for features, truth, keep in examples:
        if detach:
            features = tuple(x.detach() for x in features)
        logits = critic(*features)
        losses.append(ranking.ranking_loss(logits, truth, keep))
    return torch.stack(losses).mean()


def supervision(net, encoded, b, audit):
    state = net(encoded, b.starts)
    if b.labels is None:
        # These additional human instructions have no verified action sequence.
        sites = pad_sequence([torch.tensor([state.index.column[u] for u in r["stops"]])
                              for r in b.rows], batch_first=True, padding_value=-1)
        loss = destination_loss(state.destination, sites.cuda(non_blocking=True)).mean()
        return loss, {}
    y, opts, sites = [x.cuda(non_blocking=True) for x in (b.labels, b.choices, b.sites)]
    loss, stats, evidence = net.objective(state, y, opts, sites, audit=audit)
    if audit:
        if evidence["here"] != [state.index.column[s.node] for s in b.starts]:
            raise ValueError("Changed departure")
        torch.testing.assert_close(loss.detach(), stats[1] + (stats[2]+stats[3]+stats[11])/3)
    return loss, evidence


def update(ctx, arm, b, seed, use_rl, deploy, audit, stats):
    net, opt = arm.module, arm.opt
    encoded = ctx.encoded[b.scene]
    geom = t.policy_pair.geometry(ctx, encoded.memory)
    stops = {r["eid"]: set(r["stops"]) for r in b.rows}
    torch.cuda.manual_seed(seed)
    opt.zero_grad(set_to_none=True)
    net.eval()
    reinforcement, trace = None, {}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        state = net(encoded, b.starts)
        state.geometry = geom
        if use_rl:
            groups, reinforcement, counts, trace = online(net, state, b.starts, stops, seed, audit)
            stats["online"].update(counts)
        else:
            groups = ranking.propose(net, state, b.starts, geom, None if deploy else seed)
        augmented = ranking.alternatives(state, groups, geom[1], net.budget)
        shared = common_candidates(groups, augmented, b.spans, seed)
        examples = [critic_examples(state, b.starts, groups, stops, stats["own"]),
                    critic_examples(state, b.starts, shared, stops, stats["shared"])]
        # Detached activations allow an optimizer step exclusively on the critic.
        critic = score_loss(net.critic.train(), examples, True)
    critic.backward()
    clip = torch.nn.utils.clip_grad_norm_
    norms = {"critic": clip(arm.parts["critic"], 1., error_if_nonfinite=True)}
    if audit and any(p.grad is not None for k in ("policy", "language") for p in arm.parts[k]):
        raise ValueError("Critic update reached the sampling policy")
    opt.step()
    opt.zero_grad(set_to_none=True)

    # Differentiate endpoint labels through the updated, fixed comparator into
    # the policy's coverage and language tokens. The comparator is never a reward.
    net.critic.eval().requires_grad_(False)
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            feedback = score_loss(net.critic, examples, False)
            loss = JOINT_WEIGHT * feedback
            if reinforcement is not None:
                loss = loss + pg.WEIGHT * reinforcement
        if audit:
            gradients = torch.autograd.grad(feedback, (state.destination, state.joint_words),
                                            retain_graph=True)
            link = [float(g.float().norm()) for g in gradients]
        loss.backward()
    finally:
        net.critic.requires_grad_(True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        supervised, evidence = supervision(net.train(), encoded, b, audit)
    supervised.backward()
    for k in ("policy", "language"):
        norms[k] = clip(arm.parts[k], 1., error_if_nonfinite=True)
    if audit and any(p.grad is not None for p in arm.parts["critic"]):
        raise ValueError("Policy update reached the critic")
    opt.step()
    values = torch.stack([supervised.detach(), critic.detach(), feedback.detach()])
    if audit:
        t.check_frozen(ctx)
        labels, mask = examples[1][1:]
        for span in b.spans:
            ix = list(span)
            if not (labels[ix] == labels[ix[0]]).all() or not (mask[ix] == mask[ix[0]]).all():
                raise ValueError("Mismatched shared endpoints")
        checks = dict(norms={k: float(v) for k, v in norms.items()}, feedback_norms=link, seed=seed,
                      grpo=trace, natural=examples[0][1].tolist(), shared=labels.tolist(),
                      keep=mask.tolist(), spans=[list(span) for span in b.spans],
                      clean=evidence.get("clean"), loss=values.tolist())
    else:
        checks = None
    return values, checks


def schedule(data, epoch):
    """One quarter online per source, remaining batches include deployment-like draws."""
    order = list(range(len(data)))
    random.Random(t.k.SEED + epoch).shuffle(order)
    batches, draws = Counter(), Counter()
    for index in order:
        batch = data[index]
        source = batch.source
        use_rl = batches[source] % t.policy_pair.INTERVAL == 0
        # At most one fixed-noise proposal set for each repeated novel batch.
        deploy = not use_rl and (not draws[id(batch)] if batch.labels is None
                                 else batches[source] % 2 == 1)
        batches[source] += 1
        draws[id(batch)] += int(deploy)
        yield batch, use_rl, deploy


def train_epoch(ctx, arm, epoch):
    seen, points, batch_counts = Counter(), 0, Counter()
    stats = {src: {key: Counter() for key in ("own", "shared", "online")} for src in ctx.expected}
    total = torch.zeros(3, device="cuda")
    seconds = Counter()
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for step, (b, use_rl, deploy) in enumerate(schedule(ctx.data, epoch), 1):
        t.exit_if_paused(ctx.out)
        before = time.perf_counter()
        src, n = b.source, len(b.starts)
        audit = not seen[src] or step % 250 == 0 or step == len(ctx.data)
        seed = t.k.SEED + epoch * len(ctx.data) + step
        values, checks = update(ctx, arm, b, seed, use_rl, deploy, audit, stats[src])
        total += values
        seen[src] += n
        points += int((b.labels >= 0).sum()) if b.labels is not None else 0
        batch_counts[src] += 1
        seconds["with_grpo" if use_rl else "without_grpo"] += time.perf_counter()-before
        if audit:
            t.k.record(ctx.out, "audits.jsonl", dict(epoch=epoch, step=step, scene=b.scene,
                       source=src, ids=[s.eid for s in b.starts], **checks))
        if step in (1, 10, len(ctx.data)) or step % 100 == 0:
            avg = (total/step).tolist()
            elapsed = time.perf_counter()-started
            print("fit", epoch, step, "/", len(ctx.data), "examples", seen.total(), "keypoints", points,
                  "supervised/critic/feedback", [round(x, 5) for x in avg], "s", round(elapsed, 2),
                  "ms/batch", round(1000*elapsed/step, 2), "keypoints/s", round(points/elapsed, 1),
                  "GRPO mixed", sum(s["online"]["mixed"] for s in stats.values()),
                  "peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)
    if seen != ctx.expected or points != ctx.points or not torch.isfinite(total).all():
        raise ValueError("Missing supervision or nonfinite objective")
    for src, count in batch_counts.items():
        online_counts = stats[src]["online"]
        interval = t.policy_pair.INTERVAL
        if (online_counts["batches"] != (count+interval-1)//interval
                or online_counts["rollouts"] != online_counts["groups"]*pg.DRAWS
                or stats[src]["own"]["groups"] != seen[src] or stats[src]["shared"]["groups"] != seen[src]):
            raise ValueError("Incomplete joint updates")
    t.check_frozen(ctx)
    print("Online policy rollouts", epoch, {src: s["online"] for src, s in stats.items()}, flush=True)
    return dict(batches=len(ctx.data), examples=seen, points=points, seconds=elapsed, times=seconds,
                loss=avg[0], critic=avg[1], feedback=avg[2], proposals=stats)


def run(base, snapshot, prepared, out):
    with t.k.stage(out, "preflight"):
        ctx = t.setup(base, snapshot, prepared, out, "joint")
        ctx.end_epoch = t.ADAPTATION_EPOCHS
        novel = prepare(ctx, prepared)
        t.baseline(ctx)
    with t.k.stage(out, "features"):
        started = time.perf_counter()

        def text_sets():
            yield from t.raw_inputs(ctx.c, ctx.info, ctx.inputs, ctx.wording)
            yield "endpoint", novel

        arm = make_arm(ctx, text_sets())
        t.check_frozen(ctx)
        ctx.ev.decision = ctx.seen.decision = "rank_diffusion_routes_at_departure_then_follow_one_to_stop"
        initial = ctx.ev.run(arm.module, ctx.maps, 0, out/"untrained")
        changes = t.compare(out/"baseline", out/"untrained")
        ctx.control = max(ctx.control, initial["counts"]["success"])
        t.write(out/"untrained.json", dict(r2r=initial, changes=changes))
        print("Zero-update five plans", initial["counts"], changes, "feature seconds",
              round(time.perf_counter()-started, 2), flush=True)
    evaluation = t.evaluation_context(ctx, arm)
    with t.k.stage(out, "fit"):
        for epoch in range(1, ctx.end_epoch+1):
            stats = train_epoch(ctx, arm, epoch)
            t.exit_if_paused(out)
            t.validate(evaluation, arm, epoch, stats)
    with t.k.stage(out, "verify"):
        t.exit_if_paused(out)
        t.finish(evaluation, arm)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("base", "snapshot", "prepared", "out"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))

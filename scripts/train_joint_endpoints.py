"""Train an online diffusion policy and an endpoint comparator on matched English tasks."""

import argparse
import copy
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import random
import time
from types import SimpleNamespace

import torch
from torch.nn.utils.rnn import pad_sequence

import keypoint_decisions as decisions
import keypoint_paired as paired
import keypoint_grpo as pg
import keypoint_plan_recovery as recovery
import keypoint_ranking as ranking
import keypoint_replan as replan
import keypoint_verifier as verifier
import train_route_adaptation as t
from keypoint_language import FrozenPrefixCache
from keypoint_masking import check_descriptions
from keypoint_plan import destination_loss
from keypoint_yaw import check_view, pose_view

RATES = {"policy": 5e-6, "language": 5e-7, "critic": t.RATES["endpoint"]}
JOINT_WEIGHT = .2
GROUP_COUNTS = {"r2r": 3389, "rxr": 5746, "r2r_endpoint": 38, "rxr_endpoint": 182}


class JointPolicy(t.LanguagePolicy):
    record_coverage = False

    def read_departure(self, memory, inputs):
        state = super().read_departure(memory, inputs)
        state.map_memory = memory
        state.joint_words = inputs[3]
        state.rotation = inputs[5]
        return state

    def select(self, state, starts):
        if hasattr(self.critic, "review") and not getattr(self, "verify_parent", False):
            return replan.choose(self, state, starts)
        return ranking.choose(self, state, starts, record_coverage=self.record_coverage)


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


def reader_parameters(net):
    """The block tested in the paired inference swaps. Language projection stays live."""
    return {k: p for k, p in net.reader.named_parameters()
            if k.startswith(("rounds.", "pose.", "spatial.", "norm."))}


def check_reader(net, reference):
    expected = reader_parameters(reference)
    actual = reader_parameters(net)
    if (not actual or actual.keys() != expected.keys() or
            any(p.requires_grad or p.grad is not None or not torch.equal(p, expected[k])
                for k, p in actual.items())):
        raise RuntimeError("Fixed reader differs from the original reader")


def inherit_full(ctx, net, source):
    """Start a new optimizer only after a verified full-encoder parent."""
    if any(t.read(source/f"{stage}.exit") != 0 for stage in ("runner","fit","verify")):
        raise ValueError("Full-encoder training did not complete")
    parent = t.read(source/"config.json")
    cfg = t.read(ctx.out/"config.json")
    keys = ("source", "tag", "snapshot", "training", "scheduled", "action_targets", "batches", "seed")
    if (parent["mode"] != "full" or parent["frozen_map"] or not hasattr(net, "map_encoder")
            or any(cfg[k] != parent[k] for k in keys)):
        raise ValueError("Incompatible full training reference")
    info = t.read(source/"joint/summary.json")
    checkpoint = torch.load(source/"joint/best.pt", mmap=True, weights_only=True, map_location="cpu")
    if checkpoint["tag"] != info["tag"]:
        raise ValueError("Unexpected parent checkpoint")
    net.load_state_dict(checkpoint["weights"], strict=True)
    net.critic.review = replan.Review(ctx.c["model"]["hidden_dim"]).cuda()
    ctx.full_reference = source
    ctx.competitors = replan.rivals(ctx.data)
    cfg.update(mode="replan", initialized_from=str(source), initialized_tag=info["tag"],
               max_retries=1, per_pass=replan.WIDTH, auxiliary_weight=replan.AUX_WEIGHT,
               reject_label="no complete proposal stops in the accepted set",
               contrasted_commands=sum(bool(r) for r in ctx.competitors.values()))
    t.write(ctx.out/"config.json", cfg)
    print("Verified parent", source, info["tag"], "rival commands", cfg["contrasted_commands"], flush=True)


def make_arm(ctx, text_sets, *, fixed_reader=False, full=False, parent=None):
    if full and (fixed_reader or getattr(ctx, "expansion", None) is not None):
        raise ValueError("Full training uses the joint schedule with all modules active")
    net = JointPolicy(ctx.c).cuda()
    net.load_state_dict(ctx.net.state_dict(), strict=True)
    locked = set(reader_parameters(net).values()) if fixed_reader else set()
    if fixed_reader:
        for p in locked:
            p.requires_grad_(False)
        check_reader(net, ctx.net)
        net.record_coverage = True
    parts = {"policy": [p for p in net.parameters() if p not in locked]}
    tok, lower, net.tail = t.split_encoder(Path(ctx.c["data"]["text_root"]))
    rates = dict(RATES)
    if full:
        # Retain the exact parent in ctx.frozen. Evaluation and checkpoint
        # restore must both use the very same live copy of the graph encoder.
        net.map_encoder = copy.deepcopy(ctx.maps.model).requires_grad_(True)
        ctx.maps.model = net.map_encoder
        net.lower = lower.requires_grad_(True)
        parts.update(map=list(net.map_encoder.parameters()), prefix=list(net.lower.parameters()))
        rates.update(map=RATES["policy"], prefix=RATES["language"])
        cfg = t.read(ctx.out/"config.json")
        cfg.update(mode="full", frozen_reference=cfg.pop("frozen_reference_and_map"),
                   frozen_map=0, rates=rates, updates="all navigation, map, instruction and critic parameters")
        cfg["policy"]["neobert"] = "embedding, all 28 blocks and final norm for instructions"
        t.write(ctx.out/"config.json", cfg)
    net.bank = t.InstructionBank()
    net.eval()
    checks = {label: net.bank.fill(ctx.out, rows, tok, lower, net.tail) for label, rows in text_sets}
    t.write(ctx.out/"text-checks.json", checks)
    if getattr(ctx, "expansion", None) is not None:
        ctx.expansion.encoder = tok, lower
    del lower
    net.critic = ranking.EndpointCritic(ctx.c["model"], t.WIDTHS["endpoint"]).cuda()
    if parent is not None:
        inherit_full(ctx, net, parent)
    parts.update(language=list(net.tail.parameters()), critic=list(net.critic.parameters()))
    trained = [p for group in parts.values() for p in group]
    if (len(set(trained)) != len(trained) or set(net.parameters()) != set(trained) | locked
            or not all(p.requires_grad for p in trained)):
        raise ValueError("Incomplete parameter groups")
    opt = torch.optim.AdamW([dict(params=p, name=name, lr=rates[name]) for name, p in parts.items()],
                            weight_decay=.01, fused=True)
    sizes = {k: sum(p.numel() for p in v) for k, v in parts.items()}
    print("Trainable", sizes, "rates", rates, flush=True)
    t.write(ctx.out/"trainable.json", sizes)
    if fixed_reader:
        cfg = t.read(ctx.out/"config.json")
        cfg.update(fixed_reader=sum(p.numel() for p in locked),
                   fixed_reader_names=list(reader_parameters(net)),
                   selection="learned endpoint score", diagnostic="same candidates without learned vote")
        t.write(ctx.out/"config.json", cfg)
        print("Fixed reader", cfg["fixed_reader"], "parameters", flush=True)
    ctx.geometry = {}
    with torch.no_grad():
        ctx.encoded = None if full else {
            sc: net.encode(ctx.maps(ctx.maps.memories[sc])) for sc in sorted(ctx.maps.allowed)}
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
    for span in spans:
        row = shared[span[0]]
        start = groups[span[0]][0].route[0]
        row.extend([ranking.Proposal((), (start,), False)] * (width-len(row)))
    return shared


def shared_five(groups, batch, stops, seed):
    """Reuse an intact proposal set across equivalent training instructions.

    Sample a mixed set when possible. The reward selects the training group
    only. It never changes an individual candidate, its order or online credit.
    """
    shared = [None] * len(groups)
    sources = []
    rng = random.Random(seed)
    for span in batch.spans:
        mixed = []
        accepted = stops[batch.starts[span[0]].eid]
        for i in span:
            if len(groups[i]) != ranking.DRAWS + 1 or stops[batch.starts[i].eid] != accepted:
                raise ValueError("Mismatched training tasks or proposal width")
            outcomes = {q.route[-1] in accepted for q in groups[i] if q.complete}
            if len(outcomes) == 2:
                mixed.append(i)
        source = rng.choice(mixed or span)
        sources.append(source)
        for i in span:
            shared[i] = groups[source]
    return shared, sources


def executed_outcome(q, stops):
    """Use the directed walk already executed by expand, including its edge cap."""
    if not q.complete:
        return False, "MOVE_LIMIT" if q.points else "INCOMPLETE"
    return q.route[-1] in stops, "STOP"


def online(net, state, starts, stops, seed, audit, *, recover=None):
    """The four rollouts here always belong to their own instruction."""
    generator = torch.Generator(device=state.here.device).manual_seed(seed)
    reveals = [] if recover is not None else None
    ordered = getattr(net, "ordered", False)
    if ordered:
        if recover is not None:
            raise ValueError("Terminal-only corrections cannot supervise rolling plans")
        own, logp, active = net.generate(state, starts, state.geometry, seed, reinforce=True)
        plans = [q.points for group in own for q in group[1:]]
        credit = active
    else:
        plans, logp, active, credit = pg.sample(net, state, state.geometry, generator,
                                               branch_endpoints=True, reveals=reveals)
        anchors = net.plan(state)
        own = [[ranking.expand(state.index, s.node, seq, net.budget)
                for seq in (anchors[i], *plans[i*pg.DRAWS:(i+1)*pg.DRAWS])]
               for i, s in enumerate(starts)]
    results = [executed_outcome(q, stops[s.eid])
               for s, g in zip(starts, own, strict=True) for q in g[1:]]
    hits = [h for h, _ in results]
    if audit:
        replay = [pg.score(state.index, starts[i//pg.DRAWS], plan, net.budget,
                           stops[starts[i//pg.DRAWS].eid]) for i, plan in enumerate(plans)]
        if results != replay:
            raise ValueError("GRPO reward disagrees with shortest-path execution")
    rewards = logp.new_tensor(hits, dtype=torch.bool).view(len(starts), pg.DRAWS)
    loss, advantage = pg.success_loss(logp, active, rewards, credit=credit)
    totals = [sum(hits[n:n+pg.DRAWS]) for n in range(0, len(hits), pg.DRAWS)]
    failed = [i for i, n in enumerate(totals) if not n]
    mixed = sum(0 < n < pg.DRAWS for n in totals)
    stats = Counter(batches=1, groups=len(starts), mixed=mixed, updates=int(bool(mixed)),
                    all_wrong=len(failed), all_right=totals.count(pg.DRAWS),
                    rollouts=len(plans), successes=sum(hits),
                    limited=sum(status == "MOVE_LIMIT" for _, status in results))
    evidence = {}
    if audit:
        masks = credit.view(len(starts), pg.DRAWS, -1)
        grad, = torch.autograd.grad(loss, logp, retain_graph=True)
        if ordered:
            # One horizon decision and one move per point, then exactly one STOP.
            if credit.sum(1).tolist() != [2*len(p)+1 for p in plans]:
                raise ValueError("An executed decision was skipped")
        elif (credit[:, 0].any() or (credit.sum(1) > 1).any()
              or not torch.equal(masks, masks[:, :1].expand_as(masks))):
            raise ValueError("Invalid terminal credit in online samples")
        if (credit & ~active).any() or grad[~credit].any() or bool(grad.any()) != bool(mixed):
            raise ValueError("Invalid credit on skipped or padded decisions")
        evidence = dict(advantages=advantage.tolist(), outcomes=results, credit_norm=float(grad.norm()))
        evidence["decisions" if ordered else "terminal"] = credit.tolist()
        if ordered:
            evidence["points"] = plans
    objective = loss if mixed else None
    if recover is not None and failed:
        correction, counts, examples = recovery.correct(
            state, recover, own, failed, stops, net.budget, reveals, audit)
        stats.update(counts)
        # Keep the normalized on-policy term intact. The corrective
        # likelihood is separately weighted, including in a zero-mixed batch.
        objective = loss + (recovery.WEIGHT / pg.WEIGHT) * correction
        if audit:
            evidence.update(correction=float(correction.detach()), examples=examples,
                            corrected=counts)
    return own, objective, stats, evidence


def critic_examples(state, starts, groups, stops, counts, critic=ranking.EndpointCritic):
    truth, keep = ranking.targets(groups, starts, stops)
    counts.update(t.candidate_audit(truth, keep))
    device = state.here.device
    features = critic.inputs(state, groups, state.geometry[1], starts)
    return features, truth.to(device, non_blocking=True), keep.to(device, non_blocking=True)


def score_loss(critic, examples, detach, *, listwise=False):
    losses = []
    for features, truth, keep in examples:
        if detach:
            features = tuple(x.detach() for x in features)
        logits = critic(*features)
        losses.append(ranking.ranking_loss(logits, truth, keep, listwise=listwise))
    return torch.stack(losses).mean()


def supervision(net, encoded, b, audit, frozen, *, words=None, geometry=None):
    state = net(encoded, b.starts, frozen=frozen, words=words)
    if getattr(net, "ordered", False):
        if b.labels is None:
            raise ValueError("No demonstrated actions for this instruction")
        y, opts, sites = [x.cuda(non_blocking=True) for x in (b.labels, b.choices, b.sites)]
        loss, _, proof = net.objective(state, y, opts, sites, audit=audit)
        extra, proof["experience"] = net.navigation.refine.supervision(
            net.navigation, state, y, opts, audit)
        if audit and proof["here"] != [state.index.column[s.node] for s in b.starts]:
            raise ValueError("Incorrect ordered start")
        return loss + extra, proof
    if b.labels is None:
        # These additional human instructions have no verified action sequence.
        sites = pad_sequence([torch.tensor([state.index.column[u] for u in r["stops"]])
                              for r in b.rows], batch_first=True, padding_value=-1)
    else:
        sites = b.sites
    sites = sites.cuda(non_blocking=True)
    destination, proof = None, {}
    if hasattr(net, "stop_comparison"):
        destination, proof = net.stop_comparison(state, sites, geometry, audit=audit)
    if b.labels is None:
        if destination is None:
            destination = destination_loss(state.destination, sites).mean()
        return destination, {"decision": proof}
    y, opts = [x.cuda(non_blocking=True) for x in (b.labels, b.choices)]
    loss, stats, evidence = net.objective(state, y, opts, sites, audit=audit, destination=destination)
    if proof:
        evidence["decision"] = proof
    if audit:
        if evidence["here"] != [state.index.column[s.node] for s in b.starts]:
            raise ValueError("Changed departure")
        torch.testing.assert_close(loss.detach(), stats[1] + (stats[2]+stats[3]+stats[11])/3)
        if proof:
            with torch.no_grad():
                online = net.count_logits(state)
                supervised = net.supervised_count_logits(state)
                if not torch.equal(online, supervised):
                    raise ValueError("Supervised and deployed count logits differ")
                evidence["count"] = {
                    "loss": float(stats[1]),
                    "correct": int(stats[4]),
                    "target": (y >= 0).sum(1).tolist(),
                    "predicted": evidence["length_prediction"],
                }
    if hasattr(net.navigation, "refine"):
        extra, evidence["experience"] = net.navigation.refine.supervision(
            net.navigation, state, y, opts, audit)
        if extra is not None:
            loss = loss + extra
    if hasattr(net.critic, "review"):
        conditional = replan.conditioned_loss(net, state, y, opts)
        loss = loss + replan.AUX_WEIGHT * conditional
        if audit:
            evidence["conditioned"] = float(conditional.detach())
    return loss, evidence


def training_map(ctx, net, scene, *, turns=0, text_mask=None):
    if hasattr(net, "map_encoder"):
        if ctx.encoded is not None or net.map_encoder is not ctx.maps.model:
            raise RuntimeError("Trainable map encoder cannot use a stale map or another model")
        base = ctx.maps.memories[scene]
        if text_mask is not None:
            return net.encode(ctx.maps(base, turns=turns, text_mask=text_mask))
        return net.encode(ctx.maps(base, turns=turns) if turns else ctx.maps(base))
    if turns or text_mask is not None:
        raise ValueError("A coordinate change requires a fresh map encoding")
    return ctx.encoded[scene]


def audit_modules(net):
    modules = {"map": net.map_encoder, "embedding": net.lower.encoder,
            "prefix": net.lower.transformer_encoder, "tail": net.tail.blocks, "norm": net.tail.norm,
            "reader": net.reader, "generator": net.navigation, "critic": net.critic}
    if hasattr(net.navigation, "refine"):
        modules["refine"] = net.navigation.refine
        modules["generator"] = net.navigation.mix
        if hasattr(net, "stop_comparison") or getattr(net, "ordered", False):
            modules["length"] = net.navigation.count
            modules["empty"] = net.empty
            if getattr(net, "ordered", False):
                modules["halt"] = net.halt
    return modules


def sample_weights(net):
    # Include the token embedding and each layer without saving a second model.
    return {k: torch.cat([p.detach().reshape(-1)[::max(1, p.numel()//1024)] for p in module.parameters()])
            for k, module in audit_modules(net).items()}


@torch.no_grad()
def verify_norm_step(opt, weight, previous_step, change):
    """Check the actual AdamW step before accepting an unchanged FP32 norm."""
    group, = (g for g in opt.param_groups if any(p is weight for p in g["params"]))
    state = opt.state[weight]
    if (not weight.requires_grad or weight.grad is None or group["lr"] <= 0
            or "step" not in state or int(state["step"]) != previous_step + 1):
        raise RuntimeError("Missing NeoBERT norm optimizer step")
    step = int(state["step"])
    grad = float(weight.grad.norm())
    if not 0 < grad < float("inf"):
        raise RuntimeError("Missing or invalid NeoBERT norm gradient")
    proof = dict(step=step, grad=grad, rounded=False)
    if change == 0:
        # At 3e-7, the decoupled decay multiplier itself rounds to one.
        # Reconstruct from the *updated* moments, including bias correction.
        lr = group["lr"]
        a, b = group["betas"]
        if (weight.dtype != torch.float32 or group["amsgrad"] or
                float(torch.tensor(1 - lr * group["weight_decay"], dtype=torch.float32)) != 1.):
            raise RuntimeError("Unexpected norm optimizer configuration")
        den = (state["exp_avg_sq"].double() / (1-b**step)).sqrt() + group["eps"]
        delta = (-lr / (1-a**step)) * state["exp_avg"].double() / den
        toward = torch.where(delta > 0, torch.inf, -torch.inf).to(weight.dtype)
        spacing = (torch.nextafter(weight, toward) - weight).abs().double()
        ratio = float((delta.abs() / spacing).max())
        if not 0 < ratio <= .50001:
            raise RuntimeError(f"Unexplained unchanged NeoBERT norm, max step in ULPs: {ratio}")
        proof.update(rounded=True, max_ulp=ratio, max_proposed=float(delta.abs().max()))
    return proof


def backward_online(loss, words, proxy):
    """Free the rollout graph while keeping the text graph for supervision."""
    loss.backward()
    if words is not None:
        if proxy.grad is None:
            raise RuntimeError("Missing gradient from the online instruction")
        words.backward(proxy.grad, retain_graph=True)


def decision_objectives(ctx):
    critical = getattr(ctx, "decision_phase", False)
    objectives = getattr(ctx, "objectives", decisions.SUPERVISED)
    if not critical and objectives != decisions.SUPERVISED:
        raise ValueError("Decision updates require a verified parent")
    if critical and getattr(ctx, "supervised_only", False):
        raise ValueError("Decision learning is forbidden in the supervised phase")
    if critical and objectives not in decisions.OBJECTIVES.values():
        raise ValueError("Decision learning requires explicit objectives")
    return objectives


def update(ctx, arm, b, seed, use_rl, deploy, audit, stats, *, extra=None, average=None, turns=0,
           step=None, text_mask=None):
    net, opt = arm.module, arm.opt
    critical = getattr(ctx, "decision_phase", False)
    objectives = decision_objectives(ctx)
    masking = hasattr(ctx, "description_sampler")
    if (text_mask is not None) != (masking and b.labels is not None):
        raise ValueError("Only supervised map demonstrations may have a mask draw")
    if masking and (critical or not getattr(ctx, "supervised_only", False) or use_rl
                    or b.scene not in ctx.maps.allowed or b.scene in ctx.maps.unseen
                    or any(s.eid not in ctx.train_ids for s in b.starts)):
        raise ValueError("Map masking requires verified supervised training data")
    if t.human_data(ctx) and (
            use_rl or extra is not None or getattr(arm, "recover", False)
            or any(hasattr(ctx, key) for key in ("panorama", "spatial", "expansion"))):
        raise ValueError("Unexpected reinforcement, recovery or additional data in supervised training")
    ordered = getattr(net, "ordered", False)
    walking = getattr(net.critic, "route_verifier", False)
    retrain = hasattr(net.critic, "review")
    matched = getattr(arm, "matched_five", False)
    sources = None
    fork_pairs, captured, decision_audit, peer_audit = None, None, None, None
    arrivals = None
    critic_step, choice_audit, pair_audit = True, None, None
    if critical:
        if (not ordered or not matched or not walking or b.scene not in ctx.maps.allowed
                or b.scene in ctx.maps.unseen or step is None
                or any(s.eid not in ctx.train_ids for s in b.starts)):
            raise ValueError("Critical updates require checked training tasks and the ordered verifier")
        if objectives.dagger or (objectives.grpo and (step-1) % decisions.INTERVAL == 0):
            captured = []
    review_audit, task_audit = [], None
    before = sample_weights(net) if audit and hasattr(net, "map_encoder") else None
    stops = {r["eid"]: set(r["stops"]) for r in b.rows}
    opt.zero_grad(set_to_none=True)
    panorama = getattr(ctx, "panorama", None)
    if panorama is not None:
        panorama.gradients(ctx, arm, step, seed, audit)
    torch.cuda.manual_seed(seed)
    net.eval()
    encoded = training_map(ctx, net, b.scene, turns=turns)
    if masking and audit:
        online_text = check_descriptions(ctx.maps.memories[b.scene], encoded.memory)
    geom = t.policy_pair.geometry(ctx, encoded.memory)
    reinforcement, trace = None, {}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        frozen = net.frozen_inputs(encoded, b.starts)
        # Only the neural representation changes basis. Fork geometry uses
        # original starts together with the original physical executor graph.
        rotation = frozen[-1]
        frozen = (*frozen[:-1], pose_view(rotation, turns))
        if audit and getattr(arm, "turn_maps", False):
            online_view = check_view(ctx.maps.memories[b.scene], encoded.memory, frozen[0],
                                     rotation, frozen[-1], turns)
        # This NeoBERT encoder has zero attention dropout and no train-mode
        # state. The critic-only step never updates it. Use one text forward
        # for this batch, but keep both backward passes in their original
        # order so the two gradients are not summed in BF16 at the boundary.
        if ordered:
            words = net.instruction_words(frozen, prefix_cache=getattr(ctx, "prefix_cache", None))
        else:
            words = net.instruction_words(frozen) if hasattr(net, "lower") else None
        proxy = words.detach().requires_grad_(not objectives.critic_only) if words is not None else None
        state = net(encoded, b.starts, frozen=frozen, words=proxy)
        state.geometry = geom
        if use_rl:
            groups, reinforcement, counts, trace = online(
                net, state, b.starts, stops, seed, audit, recover=b if getattr(arm, "recover", False) else None)
            stats["online"].update(counts)
        elif ordered:
            with torch.no_grad():
                likelihood = [] if objectives.hard_pairs else None
                groups = net.generate(state, b.starts, geom, None if deploy else seed,
                                      **({"likelihood": likelihood} if objectives.hard_pairs else {}))
        else:
            groups = ranking.propose(net, state, b.starts, geom, None if deploy else seed)
        if matched:
            shared, sources = shared_five(groups, b, stops, seed)
        else:
            augmented = ranking.alternatives(state, groups, geom[1], net.budget)
            shared = common_candidates(groups, augmented, b.spans, seed)
        comparator = net.critic if ordered else ranking.EndpointCritic
        examples = [critic_examples(state, b.starts, groups, stops, stats["own"], comparator),
                    critic_examples(state, b.starts, shared, stops, stats["shared"], comparator)]
        # Detached activations allow an optimizer step exclusively on the critic.
        if walking:
            verification, walk_audit = verifier.train_evidence(
                net.critic, state, b, groups, stops, examples, ctx.walk_pairs, audit)
            hits, valid, pairs = verification
            stats["own"].update(prefixes=valid.sum(), prefix_hits=(valid & hits).sum(),
                                paired=0 if pairs is None else len(pairs[1]))
            if objectives.hard_pairs:
                fork_pairs, pair_audit = decisions.hard_pairs(
                    groups, [stops[s.eid] for s in b.starts],
                    decisions.observations_for(state), stats["decisions"], audit, likelihood)
            if objectives.selected_only or objectives.arrivals:
                # Decide which mistake belongs to this policy before the
                # verifier has been trained against this batch's answers.
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    captured.append(net.critic.eval()(*examples[0][0]))
                    if objectives.arrivals:
                        arrival_scores = net.selection_scores(captured[0])
                        arrival_pairs, arriving = decisions.arrival_pairs(
                            state.index, b.starts, groups, stops, arrival_scores, net.budget)
                        arrivals = decisions.arrival_columns(arrival_pairs, examples[0][0], state.index)
                        stats["decisions"].update(arriving)
                        if arrivals is not None and not torch.equal(
                                hits[arrivals].bool().view(-1, 2),
                                hits.new_tensor([[True, False]], dtype=torch.bool).expand(len(arrival_pairs), 2)):
                            raise ValueError("Mismatched positive and negative STOP outcomes")
            if objectives.paired:
                # Snapshot the deployed winner before this batch updates the
                # verifier. Only the critic gets the calibrated choice loss.
                features, truth, _ = examples[0]
                inputs = tuple(x.detach() for x in features)
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    with torch.no_grad():
                        reference = ctx.reference_critic(*inputs)
                    raw = net.critic.eval()(*inputs)
                    captured.append(raw.detach())
                    choice, mixed, _, _, _ = verifier.choice_loss(
                        raw, reference, truth, inputs[2], net.selection_weights)
                    selected = net.selection_scores(raw.detach()).argmax(1)
                    correct = truth.gather(1, selected[:, None]).flatten().bool()
                    n, kept = torch.stack((mixed.sum(), (mixed & correct).sum())).tolist()
                    stats["decisions"].update(choice_mixed_actual=n, choice_kept=kept, choice_error=n-kept)
                critic = verifier.verification_loss(net.critic.train(), examples, verification, True)
                critic = critic + paired.CHOICE_WEIGHT * choice
            elif objectives.choice_only:
                critic, critic_step, choice_audit = verifier.fit_choices(
                    net.critic.eval(), ctx.reference_critic, examples[0], net.selection_weights,
                    stats["decisions"], audit)
            else:
                critic = verifier.verification_loss(net.critic.train(), examples, verification, True,
                                                     fork_pairs=fork_pairs, arrivals=arrivals)
        elif retrain:
            items = replan.train_review(net, state, b, groups, examples, stops, geom, deploy, audit)
            reviewed, review_audit = replan.review_loss(net.critic.train(), items, audit)
            critic = .5 * (reviewed + score_loss(net.critic, examples[1:], True))
        else:
            critic = score_loss(net.critic.train(), examples, True, listwise=matched)
    critic.backward()
    if panorama is not None:
        panorama.merge(arm, "critic")
    clip = torch.nn.utils.clip_grad_norm_
    norms = {"critic": clip(arm.parts["critic"], 1., error_if_nonfinite=True)}
    if retrain and audit:
        grad = net.critic.review.read[-1].weight.grad
        if grad is None or not torch.isfinite(grad).all():
            raise RuntimeError("Missing rejection gradient")
        norms["review_after_clip"] = grad.norm()
    groups_to_update = [k for k in arm.parts if k != "critic"]
    if audit and any(p.grad is not None for k in groups_to_update for p in arm.parts[k]):
        raise ValueError("Critic update reached the sampling policy")
    if critic_step:
        opt.step()
    opt.zero_grad(set_to_none=True)

    if objectives.critic_only:
        # Only the verifier and its train-only calibration can change. No
        # policy gradients, feedback pass, teacher forcing or weight decay on
        # the upstream modules. Verify all frozen tensors, not only samples.
        net.critic.eval()
        values = torch.stack((critic.new_zeros(()), critic.detach(), critic.new_zeros(())))
        checks = None
        if audit:
            t.check_frozen(ctx)
            changes = {k: float((v-before[k]).abs().max()) for k, v in sample_weights(net).items()}
            if (changes["critic"] > 0) != critic_step or any(v for k, v in changes.items() if k != "critic"):
                raise RuntimeError("Invalid isolated verifier update")
            checks = dict(seed=seed, critic_only=True, sampled_max_change=changes,
                          norms={"critic": float(norms["critic"])}, loss=values.tolist(),
                          policy_gradient=False, endpoint_only=b.labels is None,
                          choice=choice_audit,
                          map_view=online_view, walk_verifier=walk_audit, hard_pairs=pair_audit,
                          natural=examples[0][1].tolist(), keep=examples[0][2].tolist(),
                          proposals=[[p.points for p in group] for group in groups])
        return values, checks

    # The verifier reads the shared map and language directly. It does not
    # backpropagate through the generator's choices or supply a policy reward.
    net.critic.eval().requires_grad_(False)
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            feedback = (verifier.verification_loss(net.critic, examples, verification, False,
                                                    fork_pairs=fork_pairs,
                                                    capture=None if objectives.selected_only or objectives.arrivals or objectives.paired
                                                    else captured, arrivals=arrivals)
                        if walking else score_loss(net.critic, examples, False, listwise=matched))
            loss = JOINT_WEIGHT * feedback
            if reinforcement is not None:
                loss = loss + pg.WEIGHT * reinforcement
            if retrain:
                contrast, task_audit = replan.task_loss(state, b, groups, ctx.competitors, audit)
                loss = loss + replan.AUX_WEIGHT * contrast
        if captured is not None:
            # Separate autocast cache from earlier no-grad proposal generation.
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                if objectives.arrivals:
                    extra_loss, decision_audit = decisions.learn_arrivals(
                        net, state, arrival_pairs, arriving, audit)
                    if audit:
                        decision_audit["scores"] = arrival_scores.tolist()
                        if arrivals is not None:
                            decision_audit["columns"] = arrivals[1].tolist()
                else:
                    extra_loss, decision_audit = decisions.learn(
                        net, state, b, groups, captured[0], seed, step, stats["decisions"], audit,
                        objectives=objectives)
                loss = loss + extra_loss
            if audit:
                decision_audit["hard_pairs"] = pair_audit if objectives.hard_pairs else []
                if objectives.arrivals and arrivals is not None:
                    grad, = torch.autograd.grad(extra_loss, net.halt.weight, retain_graph=True)
                    decision_audit["arrival_grad_norm"] = float(grad.float().norm())
                    if not 0 < decision_audit["arrival_grad_norm"] < float("inf"):
                        raise ValueError("Missing arrival gradient")
                if decision_audit["counts"].get("gradient_batches", 0):
                    # A group-centered loss can be numerically zero. Check
                    # the isolated derivative before supervised gradients mix in.
                    grad, = torch.autograd.grad(extra_loss, state.joint_words, retain_graph=True)
                    decision_audit["decision_grad_norm"] = float(grad.float().norm())
                    if not 0 < decision_audit["decision_grad_norm"] < float("inf"):
                        raise ValueError("Missing decision gradient")
        if objectives.peer and b.labels is not None:
            # The donor walk is training evidence only, never a GRPO sample.
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                peer_loss, peer_audit = decisions.learn_from_peers(
                    net, state, b, groups, stats["decisions"], audit)
                loss = loss + peer_loss
        if audit:
            observation = state.map_memory.local if walking else (state.nodes if ordered else state.destination)
            gradients = torch.autograd.grad(feedback, (observation, state.joint_words),
                                            retain_graph=True)
            link = [float(g.float().norm()) for g in gradients]
        backward_online(loss, words, proxy)
    finally:
        net.critic.requires_grad_(True)
    net.train()
    if hasattr(net.navigation, "refine"):
        net.lower.eval()
    if ordered and b.labels is None:
        # No human action targets. Decision-phase returns can still train the generator.
        supervised, evidence = feedback.new_zeros(()), {"decision": {"outcome_only": True}}
    else:
        encoded = training_map(ctx, net, b.scene, turns=turns, text_mask=text_mask)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            supervised, evidence = supervision(net, encoded, b, audit, frozen, words=words, geometry=geom)
        supervised.backward()
    if audit and evidence.get("count"):
        for name, head in (("length", net.navigation.count), ("empty", net.empty)):
            grad = head.weight.grad
            if grad is None or not torch.isfinite(grad).all():
                raise ValueError(f"Missing or nonfinite {name} gradient")
            evidence["count"][name + "_norm"] = float(grad.norm())
    auxiliary = None
    spatial_checks = None
    if hasattr(ctx, "spatial"):
        spatial_checks = ctx.spatial.backward(net, step, turns, audit)
    if extra is not None:
        auxiliary = ctx.expansion.backward(ctx, net, extra, average, audit)
    for k in groups_to_update:
        if panorama is not None:
            panorama.merge(arm, k)
        norms[k] = clip(arm.parts[k], 1., error_if_nonfinite=True)
    if audit and any(p.grad is not None for p in arm.parts["critic"]):
        raise ValueError("Policy update reached the critic")
    check_norm = audit and hasattr(net.navigation, "refine")
    if check_norm:
        previous_step = int(opt.state[net.tail.norm.weight].get("step", 0))
    opt.step()
    values = torch.stack([supervised.detach(), critic.detach(), feedback.detach()])
    if audit:
        t.check_frozen(ctx)
        changes = None
        norm_proof = None
        if before is not None:
            changes = {k: float((v-before[k]).abs().max()) for k, v in sample_weights(net).items()}
            exempt = set()
            if hasattr(net.navigation, "refine"):
                exempt.update(("embedding", "prefix"))
                if (any(p.requires_grad or p.grad is not None for p in net.lower.parameters())
                        or any(changes[k] != 0 for k in exempt)):
                    raise RuntimeError("Frozen NeoBERT prefix changed")
                # Complete routes supervise both heads. The empty-plan
                # probability can become too small to move a sampled weight.
                exempt.add("empty")
                norm_proof = verify_norm_step(opt, net.tail.norm.weight, previous_step, changes["norm"])
                if norm_proof["rounded"]:
                    exempt.add("norm")
                if b.labels is None:
                    # Endpoint-only supervision may have no mixed policy group.
                    exempt.update(("refine", "generator", "length", "halt"))
            if not all(changes[k] > 0 for k in changes.keys() - exempt):
                raise RuntimeError(f"Missing update in full training: {changes}")
        labels, mask = examples[1][1:]
        if matched:
            donor = [i for i, span in zip(sources, b.spans, strict=True) for _ in span]
            if (not torch.equal(labels, examples[0][1][donor])
                    or not torch.equal(mask, examples[0][2][donor])):
                raise ValueError("Peer proposal supervision disagrees with its own outcomes")
        anchors = [group[0] for group in groups]
        if matched and not ordered and any(not p.complete or len(p.points) > 1 for p in anchors):
            raise ValueError("The global alternative must reach its stop directly")
        for span in b.spans:
            ix = list(span)
            if not (labels[ix] == labels[ix[0]]).all() or not (mask[ix] == mask[ix[0]]).all():
                raise ValueError("Mismatched shared endpoints")
        checks = dict(norms={k: float(v) for k, v in norms.items()}, feedback_norms=link, seed=seed,
                      review=review_audit, task_pairs=task_audit, conditioned=evidence.get("conditioned"),
                      auxiliary=auxiliary, spatial=spatial_checks, sampled_max_change=changes, norm_step=norm_proof,
                      grpo=trace, natural=examples[0][1].tolist(), shared=labels.tolist(),
                      keep=mask.tolist(), spans=[list(span) for span in b.spans], donors=sources,
                      anchors=[p.route[-1] for p in anchors],
                      clean=evidence.get("clean"), experience=evidence.get("experience"),
                      decision=evidence.get("decision"), count=evidence.get("count"), loss=values.tolist())
        if getattr(arm, "turn_maps", False):
            teacher_view = check_view(ctx.maps.memories[b.scene], encoded.memory, frozen[0],
                                      rotation, frozen[-1], turns)
            if teacher_view != online_view:
                raise ValueError("Online and supervised map frames disagree")
            checks["map_view"] = teacher_view
        if ordered:
            if masking:
                checks["map_text"] = dict(online=online_text, demonstration=(
                    check_descriptions(ctx.maps.memories[b.scene], encoded.memory, text_mask)
                    if b.labels is not None else None))
            checks["policy_gradient"] = use_rl
            if decision_audit is not None:
                checks["critical"] = decision_audit
                checks["policy_gradient"] = decision_audit["counts"].get("gradient_batches", 0) > 0
            checks["endpoint_only"] = b.labels is None
            checks["map_view_source"] = ctx.maps.config["data"]["memory_root"]
            checks["greedy_plans"] = [p.points for p in anchors]
            if objectives.peer:
                checks["peer"] = peer_audit
            checks["proposals"] = [[p.points for p in group] for group in groups]
            if walking:
                checks["walk_verifier"] = walk_audit
            if panorama is not None:
                checks["panorama"] = panorama.proof
    else:
        checks = None
    return values, checks


def schedule(data, epoch, *, supervised_only=False):
    """Shuffle every ID, with optional online policy-gradient batches."""
    order = list(range(len(data)))
    random.Random(t.k.SEED + epoch).shuffle(order)
    batches, draws = Counter(), Counter()
    for index in order:
        batch = data[index]
        source = batch.source
        use_rl = not supervised_only and batches[source] % t.policy_pair.INTERVAL == 0
        # At most one fixed-noise proposal set for each repeated novel batch.
        deploy = not use_rl and (not draws[id(batch)] if batch.labels is None
                                 else batches[source] % 2 == 1)
        batches[source] += 1
        draws[id(batch)] += int(deploy)
        yield batch, use_rl, deploy


def train_epoch(ctx, arm, epoch, *, added=None):
    for result in train_steps(ctx, arm, epoch, added=added):
        if result is not None:
            return result
    raise RuntimeError("Missing epoch measurements")


def train_steps(ctx, arm, epoch, *, added=None):
    """Yield at optimizer boundaries so matched arms can share immutable inputs."""
    if getattr(arm.module, "ordered", False) and not hasattr(ctx, "prefix_cache"):
        ctx.prefix_cache = FrozenPrefixCache()
    cache = getattr(ctx, "prefix_cache", None)
    if cache is not None:
        prior_hits, prior_misses = cache.hits, cache.misses
    spatial = getattr(ctx, "spatial", None)
    if spatial is not None:
        spatial.start(len(ctx.data), t.k.SEED+epoch)
    panorama = getattr(ctx, "panorama", None)
    if panorama is not None:
        panorama.start(ctx, epoch)
    critical = getattr(ctx, "decision_phase", False)
    objectives = decision_objectives(ctx)
    start_norm = (arm.module.tail.norm.weight.detach().clone()
                  if hasattr(arm.module.navigation, "refine") and not objectives.critic_only else None)
    seen, points, batch_counts = Counter(), 0, Counter()
    added_counts, added_points = Counter(), 0
    view_counts = Counter()
    masked, exposures = Counter(), Counter()
    average = None
    if added is not None:
        if len(added) != len(ctx.data):
            raise ValueError("Different number of updates")
        average = sum(len(rows) for _, _, rows in added) / len(added)
    stats = {src: {key: Counter() for key in ("own", "shared", "online")} for src in ctx.expected}
    total = torch.zeros(3, device="cuda")
    seconds = Counter()
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    # Both phases exclude the older full-trajectory reinforcement sampler.
    disable_legacy = t.human_data(ctx)
    if critical:
        for counters in stats.values():
            counters["decisions"] = Counter()
    endpoint_ctx = ctx
    if hasattr(ctx, "endpoint_maps"):
        # The two audited graphs cover the same buildings with different node
        # indices. Share the encoder and text cache, never the distance tables.
        endpoint_ctx = copy.copy(ctx)
        endpoint_ctx.maps = ctx.endpoint_maps
        endpoint_ctx.geometry = ctx.endpoint_geometry
    draw_epoch = epoch + getattr(ctx, "draw_offset", 0)
    batches = schedule(ctx.data, draw_epoch, supervised_only=disable_legacy)
    for step, (b, use_rl, deploy) in enumerate(batches, 1):
        t.exit_if_paused(ctx.out)
        before = time.perf_counter()
        src, n = b.source, len(b.starts)
        audit = not seen[src] or step % 250 == 0 or step == len(ctx.data)
        if hasattr(arm.module.navigation, "refine"):
            audit |= (step + epoch * 173) % 409 == 0
        audit |= use_rl and stats[src]["online"]["batches"] % 40 == 0
        seed = t.k.SEED + draw_epoch * len(ctx.data) + step
        extra = added[step-1] if added is not None else None
        if extra is not None:
            source, _, rows = extra
            audit |= not added_counts[source]
            added_counts[source] += len(rows)
            added_points += sum(len(r["labels"]) for r in rows)
        # Independent of batch ordering, policy sampling and dropout streams.
        turns = random.Random(seed).randrange(4) if getattr(arm, "turn_maps", False) else 0
        view_counts[turns] += 1
        current = endpoint_ctx if b.labels is None else ctx
        text_mask = None
        if hasattr(ctx, "description_sampler") and b.labels is not None:
            sampler = ctx.description_sampler
            text_mask = sampler.draw(b.scene, seed, step)
            key = f"{src}/{text_mask.stage}/{text_mask.mode}"
            audit |= not masked[key]
            masked[key] += n
            for kind, pool in sampler.pools[b.scene].items():
                exposures[kind + "/total"] += n * len(pool)
                exposures[kind + "/masked"] += n * len(getattr(text_mask, kind + "s"))
        if hasattr(arm, "lr_schedule"):
            arm.lr_schedule(arm.opt, (epoch - 1) * len(ctx.data) + step)
        values, checks = update(current, arm, b, seed, use_rl, deploy, audit, stats[src],
                                extra=extra, average=average, turns=turns, step=step, text_mask=text_mask)
        total += values
        seen[src] += n
        points += int((b.labels >= 0).sum()) if b.labels is not None else 0
        batch_counts[src] += 1
        compare = objectives.grpo and (objectives.paired or (step-1) % decisions.INTERVAL == 0)
        seconds["with_grpo" if use_rl or compare else "without_grpo"] += time.perf_counter()-before
        if audit:
            t.k.record(ctx.out, "audits.jsonl", dict(arm=arm.name, epoch=epoch, step=step, scene=b.scene,
                       source=src, ids=[s.eid for s in b.starts], **checks))
        if step in (1, 10, len(ctx.data)) or step % 100 == 0:
            avg = (total/step).tolist()
            elapsed = time.perf_counter()-started
            novel = panorama.totals if panorama is not None else Counter()
            executed = 0 if objectives.critic_only else points + added_points + novel["points"]
            print("fit", arm.name, epoch, step, "/", len(ctx.data), "examples", seen.total(),
                  "added", added_counts.total() + (spatial.seen.total() if spatial else 0),
                  "panorama", novel["tasks"], "mixed five", novel["mixed"], "keypoints", executed,
                  "supervised/critic/feedback", [round(x, 5) for x in avg], "s", round(elapsed, 2),
                  "ms/batch", round(1000*elapsed/step, 2), "keypoints/s", round(executed/elapsed, 1),
                  "GRPO mixed", sum(s["online"]["mixed"] + s.get("decisions", {}).get("informative", 0)
                                    for s in stats.values()),
                  "peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)
        yield None
    if seen != ctx.expected or points != ctx.points or not torch.isfinite(total).all():
        raise ValueError("Missing supervision or nonfinite objective")
    if start_norm is not None and torch.equal(start_norm, arm.module.tail.norm.weight):
        raise RuntimeError("NeoBERT final norm unchanged across an entire epoch")
    for src, count in batch_counts.items():
        online_counts = stats[src]["online"]
        interval = t.policy_pair.INTERVAL
        expected_online = 0 if disable_legacy else (count+interval-1)//interval
        if (online_counts["batches"] != expected_online
                or (disable_legacy and online_counts)
                or online_counts["rollouts"] != online_counts["groups"]*pg.DRAWS
                or online_counts["all_wrong"] + online_counts["mixed"] + online_counts["all_right"] != online_counts["groups"]
                or (getattr(arm, "recover", False) and online_counts["all_wrong"] !=
                    sum(online_counts[k] for k in ("terminal", "turn", "destination_only")))
                or stats[src]["own"]["groups"] != seen[src] or stats[src]["shared"]["groups"] != seen[src]):
            raise ValueError("Incomplete joint updates")
    if getattr(arm.module.critic, "route_verifier", False):
        for source in stats.values():
            for key in ("prefixes", "prefix_hits"):
                source["own"][key] = int(source["own"][key])
        if sum(s["own"]["paired"] for s in stats.values()) != len(ctx.walk_pairs):
            raise ValueError("Missing reciprocal instruction contrasts")
    t.check_frozen(ctx)
    if hasattr(ctx, "description_sampler"):
        for src in ("r2r", "rxr"):
            if sum(n for k, n in masked.items() if k.startswith(src + "/")) != seen[src]:
                raise ValueError("Incomplete demonstration masking schedule")
        print("Map text on demonstrations", epoch, dict(masked), dict(exposures), flush=True)
    if critical:
        counts = sum((s["decisions"] for s in stats.values()), Counter())
        objectives.verify(counts)
        if objectives.choice_only and (counts["choice_seen"] != sum(seen.values())
                or counts["choice_updates"] + counts["choice_skipped_batches"] != len(ctx.data)
                or counts["choice_protect"] + counts["choice_fix"] != counts["choice_mixed"]):
            raise ValueError("Incomplete selection supervision")
        if (objectives.selected_only or objectives.paired) and counts["screened"] != sum(seen.values()):
            raise ValueError("Incomplete correction screening")
        if objectives.arrivals and counts["arrival_seen"] != sum(seen.values()):
            raise ValueError("Incomplete arrival screening")
        if objectives.peer and counts["peer_seen"] != sum(n for src, n in seen.items()
                                                        if not src.endswith("_endpoint")):
            raise ValueError("Incomplete peer supervision")
        print("Critical decisions", epoch, counts, flush=True)
    else:
        print("Online policy rollouts", epoch, {src: s["online"] for src, s in stats.items()}, flush=True)
    caching = None
    if cache is not None:
        caching = dict(hits=cache.hits-prior_hits, misses=cache.misses-prior_misses,
                       bytes=cache.used, limit=cache.limit)
        print("Frozen text prefix", epoch, caching, flush=True)
    yield dict(batches=len(ctx.data), examples=seen, points=0 if objectives.critic_only else points,
                draw_epoch=draw_epoch, seconds=elapsed, times=seconds,
                policy_gradient_batches=sum(s["online"]["batches"] + s.get("decisions", {}).get("gradient_batches", 0)
                                            for s in stats.values()),
                rates={g["name"]: g["lr"] for g in arm.opt.param_groups},
                prefix_cache=caching,
                batches_by_quarter_turn=view_counts, map_text=masked, text_exposures=exposures,
                spatial=spatial.finish() if spatial else None,
                panorama=panorama.finish() if panorama is not None else None,
                added=added_counts, added_points=added_points,
                loss=avg[0], critic=avg[1], feedback=avg[2], proposals=stats)


def restore_joint(ctx, arm, through, *, updated_objective=False, restart=None):
    """Resume a validated epoch, preserving each optimizer group's own counters."""
    folder = arm.folder
    rows = [json.loads(line) for line in (folder/"epochs.jsonl").read_text().splitlines()]
    selection = t.read(folder/"selection.json")
    best = t.read(folder/"best.json")
    last = torch.load(folder/"latest.pt", map_location="cpu", mmap=True, weights_only=True)
    status = t.k.phase_status(rows, "joint")
    if (through <= 0 or (ctx.end_epoch is not None and through >= ctx.end_epoch)
            or len(rows) != through or selection["epochs"] != through
            or selection.get("end_epoch") != ctx.end_epoch or status["best"] != best["tag"]
            or best not in rows or (selection["stop"] and not updated_objective)
            or last["tag"] != rows[-1]["tag"] or arm.rows
            or any(r["training"]["batches"] != len(ctx.data)
                   or r["training"]["examples"] != ctx.expected
                   or r["training"]["points"] != ctx.points for r in rows)):
        raise ValueError("Missing joint epoch or changed training data")
    checkpoint = last
    if restart is not None:
        # A completed search can change the training objective and start
        # from the winner. Never attach the last epoch's moments to it.
        if (not updated_objective or not selection["stop"] or ctx.end_epoch is not None
                or restart["tag"] != best["tag"] or restart["through"] != through
                or restart["optimizer"] not in ("fresh", "winner")):
            raise ValueError("Expected a new objective and the verified winner")
        source = "best-state.pt" if restart["optimizer"] == "winner" else "best.pt"
        checkpoint = torch.load(folder/source, map_location="cpu", mmap=True, weights_only=True)
        if checkpoint["tag"] != best["tag"]:
            raise ValueError("Best checkpoint does not match its metrics")
        if restart["optimizer"] == "fresh":
            if arm.opt.state or "optimizer" in checkpoint:
                raise ValueError("Expected fresh AdamW and a weights-only winner")
            arm.module.load_state_dict(checkpoint["weights"], strict=True)
            arm.rows.extend(rows)
            ctx.control = selection["control"]
            return dict(through=last["tag"], restored=checkpoint["tag"], steps={},
                        optimizer="fresh AdamW from the weights-only winner", best=best["tag"],
                        next_seed=t.k.SEED+(through+1)*len(ctx.data)+1)
    opt = checkpoint["optimizer"]
    if opt["param_groups"] != arm.opt.state_dict()["param_groups"]:
        raise ValueError("Changed joint optimizer")
    # Endpoint-only batches have no length or intermediate point labels, so
    # their optimizer steps can differ across tensors. Keep every original step.
    steps = {}
    for group in opt["param_groups"]:
        name = group["name"]
        counts = Counter()
        for idx, p in zip(group["params"], arm.parts[name], strict=True):
            state = opt["state"][idx]
            n = int(state["step"])
            if (not 0 < n <= through*len(ctx.data) or state["exp_avg"].shape != p.shape
                    or state["exp_avg_sq"].shape != p.shape):
                raise ValueError("Incomplete joint AdamW moments")
            counts[n] += 1
        steps[name] = dict(counts)
    arm.module.load_state_dict(checkpoint["weights"], strict=True)
    arm.opt.load_state_dict(opt)
    arm.rows.extend(rows)
    ctx.control = selection["control"]
    # schedule() has its own per-epoch RNG. update() reseeds CUDA for each
    # minibatch and passes an independent seeded generator to every sampler.
    return dict(through=last["tag"], restored=checkpoint["tag"], steps=steps, best=best["tag"],
                next_seed=t.k.SEED+(through+1)*len(ctx.data)+1)


def resume(base, snapshot, prepared, out, through, *, fixed_reader=False, full=False, parent=None):
    """Warm the immutable inputs in parallel, then wait for the old writer lock."""
    import fcntl

    root = out/"epoch-updates"/f"joint-{through:02d}"
    if not (root/"revision.txt").is_file() or (root/"resumed.json").exists():
        raise ValueError("Expected a fresh committed update directory")
    t.exit_if_paused(out)
    with t.k.stage(root, "preflight"):
        ctx = t.setup(base, snapshot, prepared, root, "joint")
        ctx.end_epoch = t.ADAPTATION_EPOCHS
        novel = prepare(ctx, prepared)
        if bool(t.read(out/"config.json").get("fixed_reader")) != fixed_reader:
            raise ValueError("Changed reader freezing on resume")
    with t.k.stage(root, "features"):
        arm = initialize(ctx, novel, fixed_reader=fixed_reader, full=full, parent=parent)
        if t.read(root/"config.json") != t.read(out/"config.json"):
            raise ValueError("Changed joint training settings")
        t.check_frozen(ctx)
        for name in ("trainable.json", "text-checks.json"):
            if t.read(out/name) != t.read(root/name):
                raise ValueError("Changed language inputs or trainable parameters")
        print("Prepared joint update, waiting for completed epoch", through, flush=True)
    # The worker launcher and this lock use the same runs directory.
    with (out.parent/"route-adaptation.lock").open("a") as slot:
        fcntl.flock(slot, fcntl.LOCK_EX)
        t.exit_if_paused(out)
        ctx.out, arm.folder = out, out/"joint"
        info = restore_joint(ctx, arm, through)
        if fixed_reader:
            check_reader(arm.module, ctx.net)
        info.update(revision=(root/"revision.txt").read_text().strip())
        t.write(root/"resumed.json", info)
        print("Resumed joint", info, flush=True)
        fit(ctx, arm, root)


def initialize(ctx, novel, *, fixed_reader=False, full=False, parent=None):
    def text_sets():
        yield from t.raw_inputs(ctx.c, ctx.info, ctx.inputs, ctx.wording)
        yield "endpoint", novel

    arm = make_arm(ctx, text_sets(), fixed_reader=fixed_reader, full=full, parent=parent)
    ctx.ev.decision = ctx.seen.decision = "rank_diffusion_routes_at_departure_then_follow_one_to_stop"
    return arm


def fit(ctx, arm, folder):
    evaluation = t.evaluation_context(ctx, arm)
    with t.k.stage(folder, "fit"):
        for epoch in range(len(arm.rows)+1, ctx.end_epoch+1):
            stats = train_epoch(ctx, arm, epoch)
            t.exit_if_paused(ctx.out)
            if arm.module.record_coverage:
                check_reader(arm.module, ctx.net)
            t.validate(evaluation, arm, epoch, stats)
    with t.k.stage(folder, "verify"):
        t.exit_if_paused(ctx.out)
        t.finish(evaluation, arm)
        if arm.module.record_coverage:
            check_reader(arm.module, ctx.net)


def run(base, snapshot, prepared, out, *, fixed_reader=False, full=False, parent=None):
    with t.k.stage(out, "preflight"):
        ctx = t.setup(base, snapshot, prepared, out, "joint")
        ctx.end_epoch = t.ADAPTATION_EPOCHS
        novel = prepare(ctx, prepared)
        t.baseline(ctx)
    with t.k.stage(out, "features"):
        started = time.perf_counter()

        arm = initialize(ctx, novel, fixed_reader=fixed_reader, full=full, parent=parent)
        t.check_frozen(ctx)
        # Replay the parent with its own inference rule, even for an initial
        # group with no feasible route. All subsequent decisions enable review.
        arm.module.verify_parent = parent is not None
        try:
            initial = ctx.ev.run(arm.module, ctx.maps, 0, out/"untrained")
        finally:
            arm.module.verify_parent = False
        if parent is not None:
            previous = parent/"joint/best-eval/r2r"
            if t.plan_outcomes(previous) != t.plan_outcomes(out/"untrained"):
                raise ValueError("Departure plans differ from the verified parent before updates")
        changes = t.compare(out/"baseline", out/"untrained")
        ctx.control = max(ctx.control, initial["counts"]["success"])
        t.write(out/"untrained.json", dict(r2r=initial, changes=changes))
        print("Zero-update five plans", initial["counts"], changes, "feature seconds",
              round(time.perf_counter()-started, 2), flush=True)
    fit(ctx, arm, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("base", "snapshot", "prepared", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--through", type=int)
    parser.add_argument("--parent", type=Path)
    training = parser.add_mutually_exclusive_group()
    training.add_argument("--fixed-reader", action="store_true")
    training.add_argument("--full", action="store_true")
    args = vars(parser.parse_args())
    if args["parent"] is not None and not args["full"]:
        parser.error("Replanning requires full encoder training")
    through = args.pop("through")
    if through is None:
        run(**args)
    else:
        resume(**args, through=through)

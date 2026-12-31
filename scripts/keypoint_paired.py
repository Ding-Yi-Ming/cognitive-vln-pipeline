"""Training-only decisions on failed deployed plans. No expert input to generation."""

from collections import Counter
from dataclasses import asdict, dataclass
import random

import torch

import keypoint_decisions as d


DRAWS = 4
MIN_LEAD = 2  # successes out of four, measured against the original dispatch
CHOICE_WEIGHT = .5


@dataclass(frozen=True)
class Fork:
    decision: d.Decision
    original: int | None  # graph id, None means STOP
    off_demo: bool
    slot: int


def collect(index, batch, groups, slots, budget, seed, counts):
    """Use the selected plan before any update. Route mixed outcomes to the verifier."""
    labels = batch.labels.tolist() if batch.labels is not None else None
    forks = []
    for i, (row, start, plans, slot) in enumerate(zip(batch.rows, batch.starts, groups, slots, strict=True)):
        stops = set(row["stops"])
        if (not stops or row["eid"] != start.eid or len(plans) != 5
                or any(not p.complete or p.route[0] != start.node for p in plans)):
            raise ValueError("Invalid paired training proposals")
        counts.update(screened=1)
        bad = plans[slot]
        if bad.route[-1] in stops:
            counts.update(protected=1)
            continue
        if any(p.route[-1] in stops for p in plans):
            counts.update(misrank=1)
            continue
        counts.update(no_hit=1)
        if labels is None:
            counts.update(without_demo=1)
            continue
        anchors = tuple(int(index.rows[col]) for col in labels[i] if col >= 0)
        found = d.corrections(index, i, bad, [], row["route"], stops, budget)
        verified = d.narrow_expert(found, bad, [], anchors)
        before = len(forks)
        for t in verified:
            n = len(t.prefix)
            if n >= budget or t.spent >= budget:
                continue
            original = bad.points[n] if n < len(bad.points) else None
            if (not t.trusted or original in t.targets or (t.stop and original is None)
                    or t.prefix != bad.points[:n] or bad.route[t.spent] != t.at):
                raise ValueError("Contradictory correction")
            forks.append(Fork(t, original, t.prefix != anchors[:n], slot))
        counts.update(unverified=int(before == len(forks)))
    # Reserve half the capacity for new histories. Leave room for the first
    # error too, and do not double-count the same task before every other one.
    random.Random(seed).shuffle(forks)
    new = [f for f in forks if f.off_demo or f.decision.recovery]
    chosen, deferred, used = [], [], set()
    priority = new[:d.FORKS // 2]
    for f in priority + [f for f in forks if f not in priority]:
        (deferred if f.decision.owner in used else chosen).append(f)
        used.add(f.decision.owner)
    selected = (chosen + deferred)[:d.FORKS]
    counts.update(eligible=len(forks), deferred=len(forks)-len(selected))
    return selected


def action_set(logp, forks, index, gen):
    """Two required actions and at most two distinct competitors. Column zero is STOP."""
    def col(u):
        return 0 if u is None else 1 + index.column[u]

    rows = [[0] if f.decision.stop else [col(u) for u in f.decision.targets] for f in forks]
    allowed = torch.zeros_like(logp, dtype=torch.bool)
    idx = [(i, a) for i, targets in enumerate(rows) for a in targets]
    if idx:
        i, a = zip(*idx)
        allowed[list(i), list(a)] = True
    allowed &= logp.isfinite()
    original = torch.tensor([col(f.original) for f in forks], device=logp.device)
    scores = logp.detach().float()
    expert = scores.masked_fill(~allowed, -torch.inf).argmax(1)
    line = torch.arange(len(forks), device=logp.device)
    if not (allowed.any(1) & ~allowed[line, original] & scores[line, original].isfinite()).all():
        raise ValueError("Unreachable original or empty/conflicting expert set")
    rest = scores.clone()
    rest[line, original] = rest[line, expert] = -torch.inf
    rival = rest.argmax(1)
    other = rest[line, rival].isfinite()
    rest[line, rival] = -torch.inf
    noise = torch.empty_like(rest).exponential_(generator=gen).log()
    sample = (rest-noise).argmax(1)
    always = torch.ones_like(other)
    active = torch.stack((always, always, other, rest[line, sample].isfinite()), 1)
    actions = torch.stack((original, expert, rival, sample), 1).masked_fill(~active, 0)
    return actions, active, allowed


def needs_repeat(hits):
    # Include a first pass with no successes. Repeating a deterministic STOP
    # costs no model calls and gives it the same denominator as the movements.
    return (hits[:, 1].sum(-1) - hits[:, 0].sum(-1)).abs() < MIN_LEAD


def objectives(logp, actions, active, allowed, hits, extra, repeated):
    """Directly integrate the group-relative update on the offered actions.

    Original and expert are forced, not independent policy samples. Normalize
    the policy on this fixed slate and integrate its single-step ratio gradient
    exactly. No inverse reward standard deviation or suffix policy gradients.
    """
    n = DRAWS * (1 + repeated.long())
    total = hits.sum(-1) + extra.sum(-1) * repeated[:, None]
    total = total.masked_fill(~active, 0)
    lead = total[:, 1] - total[:, 0]
    margin = n * MIN_LEAD // DRAWS
    failed = total.amax(1) == 0
    # Do not let a one-hit fluctuation change a decision. Keep evidence
    # about a clear third option even if the first two tie.
    best = total.amax(1)
    worst = total.masked_fill(~active, 2 * DRAWS).amin(1)
    informative = best - worst >= margin
    signed = 2 * total.float() / n[:, None] - 1
    logits = logp.float().gather(1, actions).masked_fill(~active, -torch.inf)
    prob = logits.detach().softmax(1)
    adv = (signed - (prob * signed).sum(1, keepdim=True)).masked_fill(
        ~active | ~informative[:, None], 0.).detach()
    chosen = logits.masked_fill(~active, 0.)
    ratio = (chosen - chosen.detach()).exp()
    pg = -(prob * (ratio - 1) * adv).sum(1).mean()

    # Only the verified teacher may supply fallback labels. When a continuation
    # succeeds, teach a set of tested, winning alternatives, never a losing one.
    approved = active & allowed.gather(1, actions) & (total == best[:, None])
    approved &= (total - total[:, :1]) >= margin[:, None]
    taught = approved.any(1) | failed
    cols = torch.zeros_like(allowed, dtype=torch.long)
    cols.scatter_add_(1, actions, approved.long())
    targets = torch.where(failed[:, None], allowed, cols.bool())
    positive = logp.float().masked_fill(~targets, -torch.inf)
    logmass = positive.masked_fill(~taught[:, None], 0.).logsumexp(1)
    dagger = -logmass.masked_fill(~taught, 0.).mean()
    return pg, dagger, dict(advantage=adv, informative=informative, taught=taught, failed=failed,
                            lead=lead, totals=total, repeats=repeated, approved=approved)


def check_rollouts(index, budget, batch, forks, actions, active, ends, histories, hits):
    """Reconstruct executed legs independently of vectorized target lookup."""
    from keypoint_ranking import expand
    for i, f in enumerate(forks):
        t = f.decision
        initial = batch.starts[t.owner].node
        seen = set()
        for j, on in enumerate(active[i].tolist()):
            if not on:
                continue
            col = int(actions[i, j])
            move = int(index.rows[col-1]) if col else None
            if (move in seen or (j == 0 and move != f.original)
                    or (j == 1 and not (move is None and t.stop or move in t.targets))):
                raise ValueError("Wrong action in the paired rollout")
            seen.add(move)
            prefix = t.prefix + (() if move is None else (move,))
            for k, sample in enumerate(histories[i, j].tolist()):
                plan = tuple(int(index.rows[u]) for u in sample if u >= 0)
                walk = expand(index, initial, plan, budget)
                if (not walk.complete or plan[:len(prefix)] != prefix
                        or (move is None and plan != prefix)
                        or walk.route[t.spent] != t.at
                        or index.column[walk.route[-1]] != int(ends[i, j, k])
                        or (walk.route[-1] in batch.rows[t.owner]["stops"]) != bool(hits[i, j, k])):
                    raise ValueError("Paired rollout differs from execution")


def learn(net, state, batch, groups, scores, seed, stats, audit):
    counts = Counter()
    slots = net.selection_scores(scores.detach()).argmax(1).tolist()
    forks = collect(state.index, batch, groups, slots, net.budget, seed, counts)
    proof = dict(selected_slots=slots) if audit else {}
    if not forks:
        stats.update(counts)
        return scores.new_zeros(()), dict(**proof, counts=dict(counts))

    owner, prefix = d.pack(state, [f.decision for f in forks])
    gen = torch.Generator(device=owner.device).manual_seed(seed + 12037)
    near = state.geometry[1]
    logp, here, left = d.local_policy(net, state, owner, prefix, near, gen, sample=False)
    actions, active, allowed = action_set(logp, forks, state.index, gen)
    stops = torch.zeros_like(logp[:, 1:], dtype=torch.bool)
    rows, cols = zip(*[(i, state.index.column[u]) for i, f in enumerate(forks)
                       for u in batch.rows[f.decision.owner]["stops"]])
    stops[list(rows), list(cols)] = True

    def draw(ids):
        ends, histories = d.finish_routes(net, state, owner[ids], prefix[ids], actions[ids],
                                        active[ids], near, gen, repeats=DRAWS)
        hits = stops[ids[:, None, None], ends] & active[ids, :, None]
        if audit:
            check_rollouts(state.index, net.budget, batch, [forks[k] for k in ids.tolist()],
                           actions[ids], active[ids], ends, histories, hits)
        return hits

    hits = draw(torch.arange(len(forks), device=owner.device))
    repeated = needs_repeat(hits)
    redo = repeated.nonzero().flatten()
    extra = torch.zeros_like(hits)
    if redo.numel():
        extra[redo] = draw(redo)
    pg, dagger, ev = objectives(logp, actions, active, allowed, hits, extra, repeated)
    good, taught, failed = ev["informative"], ev["taught"], ev["failed"]
    loss = d.GRPO_WEIGHT * pg + d.DAGGER_WEIGHT * dagger
    back = owner.new_tensor([f.decision.recovery for f in forks]).bool()
    metrics = dict(gradient_batches=good.any(), informative=good.sum(),
                   all_failed=failed.sum(), fallback=failed.sum(), dagger=taught.sum(),
                   recovery=(taught & back).sum(), dagger_stop=(taught & (actions[:, 1] == 0)).sum(),
                   alternatives=active.sum(), repeat_alternatives=(active & repeated[:, None]).sum(),
                   repeated=repeated.sum(), successes=ev["totals"].sum(),
                   original_better=(ev["lead"] < 0).sum(), teacher_better=(ev["lead"] > 0).sum(),
                   original_hits=ev["totals"][:, 0].sum(), expert_hits=ev["totals"][:, 1].sum())
    counts.update(dict(zip(metrics, torch.stack(tuple(metrics.values())).tolist(), strict=True)))
    counts.update(branch_batches=1, forks=len(forks), after_start=sum(bool(f.decision.prefix) for f in forks),
                  off_demo=sum(f.off_demo for f in forks), recovery_seen=sum(f.decision.recovery for f in forks),
                  interior=sum(f.decision.spent < f.decision.split for f in forks),
                  continuations=DRAWS * (counts["alternatives"] + counts["repeat_alternatives"]))
    if audit:
        if (not torch.isfinite(loss) or not logp.requires_grad or hits.requires_grad
                or here.tolist() != [state.index.column[f.decision.at] for f in forks]
                or left.tolist() != [net.budget-f.decision.spent for f in forks]):
            raise ValueError("Invalid paired supervision")
        proof.update(forks=[asdict(f) for f in forks], active=active.tolist(), actions=actions.tolist(),
                     hits=hits.tolist(), extra=extra.tolist(), dagger=float(dagger.detach()),
                     **{k: x.tolist() for k, x in ev.items()})
        for name, term, mask in (("relative", pg, good), ("expert", dagger, taught)):
            grad, = torch.autograd.grad(term, logp, retain_graph=True)
            if not torch.isfinite(grad).all() or (grad[~mask] != 0).any():
                raise ValueError("Invalid or unrequested decision gradient")
            proof[name + "_grad"] = float(grad.norm())
    stats.update(counts)
    return loss, dict(**proof, counts=dict(counts))


def verify(c):
    if (not c["dagger"] or not c["informative"] or not c["gradient_batches"]
            or c["screened"] != c["protected"] + c["misrank"] + c["no_hit"]
            or c["choice_error"] != c["misrank"]
            or c["choice_mixed_actual"] != c["choice_error"] + c["choice_kept"]
            or c["eligible"] != c["forks"] + c["deferred"]
            or not 2*c["forks"] <= c["alternatives"] <= d.BRANCHES*c["forks"]
            or c["continuations"] != DRAWS * (c["alternatives"] + c["repeat_alternatives"])
            or c["all_failed"] != c["fallback"] or c["fallback"] > c["dagger"]
            or c["informative"] + c["all_failed"] > c["forks"]
            or c["recovery"] > c["recovery_seen"]):
        raise ValueError("Invalid paired GRPO, DAgger or selection accounting")

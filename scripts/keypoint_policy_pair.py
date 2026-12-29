"""On-policy comparison from a single verified navigation policy.

Use the live executor and four online draws from keypoint_grpo. Compare a
success-only policy update with matched supervised training. The original
hit + 0.5 nDTW objective is evaluated on audit batches but never applied.
"""

import copy
import math
from types import SimpleNamespace

import torch

import keypoint_grpo as pg
from keypoint_plan import decision_geometry
from keypoint_ranking import expand

NAMES = ("supervised", "success_grpo")
INTERVAL = 4
LEARNING_RATE = 1.e-5


def describe():
    return dict(arms=NAMES, map="frozen", neobert="frozen", train="reader and route policy",
                draws=pg.DRAWS, interval_per_source=INTERVAL, weight=pg.WEIGHT,
                lr=LEARNING_RATE, reward="executed_success", rollout_updates=1,
                reduction="bnpo", steps="paired supervised updates",
                training_dropout="shared seed", sampling_dropout=False)


def duplicate(parent):
    if parent.training or any(p.requires_grad for p in parent.parameters()):
        raise ValueError("Expected locked initialization")
    return {name: copy.deepcopy(parent).requires_grad_(True) for name in NAMES}


def success_loss(logp, active, hits):
    """GRPO with binary rewards and TRL's batch token reduction.

    The detached behavior policy is the current sampling policy for one update.
    All active decisions in the same successful plan get the same coefficient,
    without dividing long plans by more tokens than short plans. Groups with
    identical outcomes (including four failures) carry no policy gradient.
    Keep their real decisions in the denominator to avoid amplifying a single
    informative group when the rest of the batch is already solved.
    """
    if (hits.ndim != 2 or hits.size(1) != pg.DRAWS or hits.dtype != torch.bool
            or logp.ndim != 2 or logp.shape != active.shape or active.dtype != torch.bool
            or logp.size(0) != hits.numel()):
        raise ValueError("Expected a binary outcome for each sampled full route")
    y = hits.float()
    advantage = (y - y.mean(1, keepdim=True)) / (y.std(1, keepdim=True) + 1.e-4)
    ratio = (logp - logp.detach()).exp()
    loss = -(ratio * advantage.flatten()[:, None]).masked_fill(~active, 0).sum()
    return loss / active.sum().clamp_min(1), advantage


def geometry(ctx, memory):
    if memory.scene not in ctx.maps.allowed or memory.scene in ctx.maps.unseen:
        raise ValueError("The policy reward is training-only")
    if memory.scene not in ctx.geometry:
        ctx.geometry[memory.scene] = decision_geometry(
            memory.index, memory.xyz.device, ctx.net.radius)
    return ctx.geometry[memory.scene]


def gradient_audit(logp, active, outcomes, current, params):
    """Measure the three gradient directions before clipping or optimizer updates."""
    old_rewards = logp.new_tensor([float(h)+pg.TRACKING*t for h, t, _ in outcomes])
    old, _ = pg.group_loss(logp, active, old_rewards.view(-1, pg.DRAWS))
    def grads(loss):
        return torch.autograd.grad(pg.WEIGHT * loss, params, allow_unused=True, retain_graph=True)
    vectors = ([p.grad for p in params], grads(old), grads(current))
    def dot(x, y):
        terms = [torch.sum(a.detach().float()*b.detach().float())
                 for a,b in zip(x,y,strict=True) if a is not None and b is not None]
        return torch.stack(terms).sum() if terms else logp.new_zeros(())
    norms = [float(dot(v, v).sqrt()) for v in vectors]
    if not all(math.isfinite(n) for n in norms) or norms[0] == 0:
        raise ValueError("Invalid policy gradients")
    def cosine(i, j):
        if norms[i] == 0 or norms[j] == 0:
            return None
        return float(dot(vectors[i], vectors[j])) / (norms[i] * norms[j])
    return dict(supervised_norm=norms[0], old_norm=norms[1], new_norm=norms[2],
                old_supervised=cosine(0,1), new_supervised=cosine(0,2), old_new=cosine(1,2))


def feedback(ctx, net, encoded, starts, rows, seed, check, counts):
    """Add only the new on-policy gradient to this batch's supervised gradient."""
    m = encoded.memory
    if any(s.eid != row["eid"] or s.node != row["route"][0]
           for s, row in zip(starts, rows, strict=True)):
        raise ValueError("Start and training reference disagree")
    geom = geometry(ctx, m)
    generator = torch.Generator(device=m.xyz.device).manual_seed(seed)
    demos = [SimpleNamespace(eid=r["eid"], route=r["route"]) for r in rows]
    stops = {r["eid"]: set(r["stops"]) for r in rows}
    if not net.training or ctx.maps.training:
        raise ValueError("Invalid sampling state")
    net.eval()
    try:
        with torch.autocast(m.xyz.device.type, dtype=torch.bfloat16):
            state = net(encoded, starts)
            plans, logp, active = pg.sample(net, state, geom, generator)
        outcomes = pg.rewards(m.index, starts, plans, demos, stops, net.budget, net.radius)
        hits = [int(h) for h, _, _ in outcomes]
        mixed = sum(0 < sum(hits[i:i+pg.DRAWS]) < pg.DRAWS
                    for i in range(0, len(hits), pg.DRAWS))
        rewards = logp.new_tensor(hits, dtype=torch.bool).reshape(len(rows), pg.DRAWS)
        loss, advantage = success_loss(logp, active, rewards)
        evidence = {}
        if check:
            for j, (plan, (hit, _, status)) in enumerate(zip(plans, outcomes, strict=True)):
                start = starts[j//pg.DRAWS]
                route = expand(m.index, start.node, plan, net.budget)
                if (route.complete != (status == "STOP")
                        or hit != (route.complete and route.route[-1] in stops[start.eid])):
                    raise ValueError("Training reward disagrees with independent shortest path expansion")
            angles = gradient_audit(logp, active, outcomes, loss, tuple(net.parameters()))
            if (angles["new_norm"] > 0) != bool(mixed):
                raise ValueError("Success gradient disagrees with outcome diversity")
            evidence = dict(seed=seed, advantages=advantage.tolist(), gradients=angles,
                            plans=plans, outcomes=outcomes, active=active.tolist())
        if mixed:
            (pg.WEIGHT * loss).backward()
        counts.update(batches=1, groups=len(starts), mixed=mixed, policy_steps=int(bool(mixed)),
                      rollouts=len(plans), successes=sum(hits), tracking_sum=sum(t for _,t,_ in outcomes),
                      limited=sum(status=="MOVE_LIMIT" for _,_,status in outcomes))
        return evidence
    finally:
        net.train()

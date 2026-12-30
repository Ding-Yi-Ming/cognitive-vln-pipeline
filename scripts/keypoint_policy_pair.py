"""Conditional endpoint GRPO matched to the archived supervised control."""

import copy
import math
from types import SimpleNamespace

import torch

import keypoint_grpo as pg
from keypoint_plan import decision_geometry
from keypoint_ranking import expand

NAMES = ("endpoint_grpo",)
INTERVAL = 4
LEARNING_RATE = 1.e-5


def describe():
    return dict(arms=NAMES, map="frozen", neobert="frozen", train="reader and route policy",
                draws=pg.DRAWS, interval_per_source=INTERVAL, weight=pg.WEIGHT,
                lr=LEARNING_RATE, reward="executed_success", rollout_updates=1,
                credit="endpoint reveal only", share="count and pre-endpoint reveals",
                stop_mass_temperature=pg.EXPLORATION_TEMP,
                reduction="bnpo", steps="supervised plus online endpoint credit",
                training_dropout="same seed as supervised control", sampling_dropout=False)


def duplicate(parent):
    if parent.training or any(p.requires_grad for p in parent.parameters()):
        raise ValueError("Expected locked initialization")
    return {name: copy.deepcopy(parent).requires_grad_(True) for name in NAMES}


def geometry(ctx, memory):
    if memory.scene not in ctx.maps.allowed or memory.scene in ctx.maps.unseen:
        raise ValueError("The policy reward is training-only")
    if hasattr(ctx, "graph_cache"):
        ctx.graph_cache.visit(memory, ctx.geometry)
        if memory.scene not in ctx.geometry:
            # A bounded cache may revisit the same building frequently.
            # Compute the physical paths and the two masks in one traversal.
            from keypoint_world import prepare_scene
            from keypoint_plan import distance_masks
            tables = memory.index.distances(events=True)
            memory.index._route_observations = prepare_scene(memory, tables=tables)
            ctx.geometry[memory.scene] = distance_masks(tables[0], memory.xyz.device, ctx.net.radius)
    if memory.scene not in ctx.geometry:
        ctx.geometry[memory.scene] = decision_geometry(
            memory.index, memory.xyz.device, ctx.net.radius)
    return ctx.geometry[memory.scene]


def gradient_audit(logp, active, rewards, current, params):
    """Measure the three gradient directions before clipping or optimizer updates."""
    # Same sampled plans, different credit assignment. Only current is applied.
    old, _ = pg.success_loss(logp, active, rewards)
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
            plans, logp, active, terminal = pg.sample(net, state, geom, generator, branch_endpoints=True)
        outcomes = pg.rewards(m.index, starts, plans, demos, stops, net.budget)
        hits = [int(h) for h, _ in outcomes]
        mixed = sum(0 < sum(hits[i:i+pg.DRAWS]) < pg.DRAWS
                    for i in range(0, len(hits), pg.DRAWS))
        rewards = logp.new_tensor(hits, dtype=torch.bool).reshape(len(rows), pg.DRAWS)
        loss, advantage = pg.success_loss(logp, active, rewards, credit=terminal)
        evidence = {}
        if check:
            grouped = terminal.view(len(rows), pg.DRAWS, -1)
            if (terminal[:, 0].any() or (terminal.sum(1) > 1).any() or (terminal & ~active).any()
                    or not torch.equal(grouped, grouped[:, :1].expand_as(grouped))):
                raise ValueError("Endpoint decisions must branch at the same reveal")
            by_stop = {}
            for j, (plan, (hit, status)) in enumerate(zip(plans, outcomes, strict=True)):
                start = starts[j//pg.DRAWS]
                if plan:
                    key = (j//pg.DRAWS, plan[-1])
                    if by_stop.setdefault(key, plan) != plan:
                        raise ValueError("A repeated endpoint changed the coupled completion")
                route = expand(m.index, start.node, plan, net.budget)
                if (route.complete != (status == "STOP")
                        or hit != (route.complete and route.route[-1] in stops[start.eid])):
                    raise ValueError("Training reward disagrees with independent shortest path expansion")
            angles = gradient_audit(logp, active, rewards, loss, tuple(net.parameters()))
            if (angles["new_norm"] > 0) != bool(mixed):
                raise ValueError("Success gradient disagrees with outcome diversity")
            evidence = dict(seed=seed, advantages=advantage.tolist(), gradients=angles,
                            plans=plans, outcomes=outcomes, active=active.tolist(), terminal=terminal.tolist())
        if mixed:
            (pg.WEIGHT * loss).backward()
        counts.update(batches=1, groups=len(starts), mixed=mixed, policy_steps=int(bool(mixed)),
                      rollouts=len(plans), successes=sum(hits), endpoint_actions=int(terminal.sum()),
                      limited=sum(status=="MOVE_LIMIT" for _,status in outcomes))
        return evidence
    finally:
        net.train()

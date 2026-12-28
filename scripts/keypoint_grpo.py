"""On-policy GRPO for a single masked-diffusion itinerary at departure."""

import math
from itertools import groupby

import torch
from scipy.spatial.distance import cdist
from torch.utils.checkpoint import checkpoint

from cognitive_vln.map_policy.rollout import initialize
from cognitive_vln.map_policy.scoring import resample
from keypoint_paths import alignment_cost
from keypoint_plan import decision_geometry, legal_slots
from keypoint_ranking import DRAWS, TRACKING
from keypoint_rollout import execute

INTERVAL = 8
WEIGHT = 2.
MASS_TEMP = .35


def group_loss(logp, active, rewards):
    """One on-policy update per draw, per-route reduction as in TRL GRPO.

    With one iteration the old policy is the sampling policy and the ratio
    is 1 in value. Its derivative gives the policy gradient. There is no
    off-policy reuse, clipping effect or separate KL reference model.
    """
    if (rewards.ndim != 2 or rewards.size(1) < 2 or logp.shape != active.shape
            or logp.size(0) != rewards.numel()):
        raise ValueError("Expected a group of plans per instruction")
    rewards = rewards.detach().float()
    diff = rewards - rewards.mean(1, keepdim=True)
    advantage = diff / (rewards.std(1, keepdim=True) + 1e-4)
    advantage = torch.where(rewards.amax(1, True) == rewards.amin(1, True), 0., advantage)
    ratio = (logp - logp.detach()).exp()
    objective = (ratio * active).sum(1) / active.sum(1)
    return -(objective * advantage.flatten()).mean(), advantage


def point_logits(scores, terminal, nearby):
    """Sample stops by covered probability, ordinary turns by node logits."""
    with torch.autocast(scores.device.type, enabled=False):
        mass = scores.float().softmax(-1) @ nearby.T
        covered = (mass.clamp_min(1e-30).log() / MASS_TEMP).masked_fill(
            ~scores.isfinite(), -torch.inf)
        return torch.where(terminal[:, None], covered, scores.float())


def sample(net, state, geometry, generator, *, shared_noise=False):
    """Sample a length and successive conditional reveals, never using labels."""
    if net.training:
        raise ValueError("Sampling requires dropout off")
    logits = net.count_logits(state).float()
    device = logits.device
    mobile = (state.reachable & (state.depth > 0) &
              (state.depth <= state.remaining[:, None])).any(1)
    options = torch.arange(logits.size(1), device=device)
    logits = logits.masked_fill(~mobile[:, None] & (options > 0), -torch.inf)

    def draw(scores, initial=False):
        probs = scores.detach().softmax(1)
        if not shared_noise:
            return torch.multinomial(probs, DRAWS if initial else 1, True, generator=generator)
        # Fixed stratified lengths and fixed per-step quantiles for deployment.
        # No dependence on example ID, other routes in a batch or training RNG.
        u = torch.rand(DRAWS, device=device, generator=generator)
        if initial:
            u = (torch.arange(DRAWS, device=device) + u) / DRAWS
            u = u[None].expand(len(probs), -1)
        else:
            u = u.repeat(len(probs)//DRAWS)[:, None]
        cumulative = probs.cumsum(1)
        quantile = u.clamp_max(1.-1.e-6) * cumulative[:, -1:]
        return torch.searchsorted(cumulative, quantile.contiguous(), right=True)

    draws = draw(logits, initial=True)
    count = draws.flatten()
    logps = [logits.log_softmax(1).gather(1, draws).flatten()]
    live = [torch.ones_like(count, dtype=torch.bool)]
    width = int(count.max())
    tokens = count.new_full((len(count), width), -1)
    if width:
        reach, nearby = geometry
        slots = torch.arange(width, device=device)
        rows = torch.arange(len(count), device=device)
        owners = rows // DRAWS
        lengths = count.clamp_min(1)

        def reveal(previous):
            scores = net.navigation(state, previous, lengths, owners, keys=state.keys, draws=DRAWS)
            scores = legal_slots(scores, previous, reach, state.here[owners])
            with torch.no_grad():
                pending = (previous < 0) & (slots < count[:, None])
                possible = scores.isfinite().any(-1)
                prob = scores.masked_fill(~possible[..., None], 0.).softmax(-1).amax(-1)
                top = prob.masked_fill(~(pending & possible), -1.).argmax(1)
                active = (pending & possible)[rows, top]
            chosen = scores[rows, top].masked_fill(~active[:, None], 0.)
            return point_logits(chosen, top == count-1, nearby), top, active

        for _ in range(width):
            # Bound activation memory for unusually long sampled plans.
            if width <= 12 or not torch.is_grad_enabled():
                predicted, top, active = reveal(tokens)
            else:
                predicted, top, active = checkpoint(
                    reveal, tokens, use_reentrant=False, preserve_rng_state=False)
            node = draw(predicted)
            chosen = predicted.log_softmax(1).gather(1, node).flatten()
            logps.append(chosen.masked_fill(~active, 0.))
            live.append(active)
            tokens = torch.where((top[:, None] == slots) & active[:, None], node, tokens)
    plans = []
    for row, length in zip(tokens.tolist(), count.tolist(), strict=True):
        # An impossible prefix is a failed rollout, never a free early STOP.
        plan = row[:length]
        plans.append(None if -1 in plan else tuple(int(state.index.rows[j]) for j in plan))
    return plans, torch.stack(logps, 1), torch.stack(live, 1)


def score(index, start, plan, budget, reference, stops, radius):
    """Use the deployment executor and training-only stop sets and map traces."""
    if plan is None:
        return False, 0., "INCOMPLETE"
    state, run = initialize(index.graph, start)
    for target, _ in groupby(plan):
        execute(index.graph, index, state, run, target, budget)
        if run["status"] is not None:
            break
    else:
        execute(index.graph, index, state, run, None, budget)
    hit = run["status"] == "STOP" and state.node in stops
    cost = alignment_cost(cdist(resample(run["path"]), reference))
    tracking = math.exp(-cost / (radius * len(reference)))
    return hit, tracking, run["status"]


def rewards(index, starts, plans, demos, stops, budget, radius):
    if len(plans) != len(starts) * DRAWS:
        raise ValueError("Missing sampled itinerary")
    result = []
    for i, (start, demo) in enumerate(zip(starts, demos, strict=True)):
        if start.eid != demo.eid or start.node != demo.route[0] or demo.route[-1] not in stops[demo.eid]:
            raise ValueError("Mismatched training reference")
        trace = [index.graph.xyz[start.node]]
        for u, v in zip(demo.route, demo.route[1:]):
            trace.extend(index.graph.edge(u, v).path[1:])
        trace = resample(trace)
        for plan in plans[i*DRAWS:(i+1)*DRAWS]:
            result.append(score(index, start, plan, budget, trace, stops[demo.eid], radius))
    return result


class RouteGRPO:
    def __init__(self):
        # Only immutable geometry of primary training maps is cached.
        self.geometry = {}

    def apply(self, net, maps, base, starts, demos, stops, seed, check):
        if (base.scene not in maps.allowed or base.scene in maps.unseen
                or base.scene in maps.auxiliary or any(d.scene != base.scene for d in demos)
                or not (net.training and maps.training)):
            raise ValueError("Expected one verified primary training map")
        device = base.xyz.device
        generator = torch.Generator(device=device).manual_seed(seed)
        if base.scene not in self.geometry:
            with torch.no_grad():
                self.geometry[base.scene] = decision_geometry(base.index, device, net.radius)
        net.eval()
        maps.eval()
        try:
            with torch.autocast(device.type, dtype=torch.bfloat16):
                state = net(net.encode(maps(base)), starts)
                plans, logp, active = sample(net, state, self.geometry[base.scene], generator)
            outcomes = rewards(base.index, starts, plans, demos, stops, net.budget, net.radius)
            values = [[float(hit) + TRACKING * tracking for hit, tracking, _ in outcomes[j:j+DRAWS]]
                      for j in range(0, len(plans), DRAWS)]
            loss, advantage = group_loss(logp, active, logp.new_tensor(values))
            (WEIGHT * loss).backward()
        finally:
            net.train()
            maps.train()
        hits = [int(hit) for hit, _, _ in outcomes]
        stats = dict(rl_batches=1, rl_groups=len(starts), rl_rollouts=len(plans),
                     rl_successes=sum(hits), rl_tracking=sum(row[1] for row in outcomes),
                     rl_mixed=sum(0 < sum(hits[i:i+DRAWS]) < DRAWS for i in range(0, len(hits), DRAWS)),
                     rl_signal=sum(max(group) > min(group) for group in values),
                     rl_incomplete=plans.count(None), rl_limited=sum(s == "MOVE_LIMIT" for _, _, s in outcomes))
        evidence = {}
        if check:
            evidence = dict(seed=seed, plans=plans, outcomes=outcomes, rewards=values,
                            advantages=advantage.tolist(), active=active.tolist(), logp=logp.detach().tolist())
        return stats, evidence

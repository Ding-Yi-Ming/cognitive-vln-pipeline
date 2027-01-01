"""On-policy GRPO for a single masked-diffusion itinerary at departure."""

from itertools import groupby

import torch
from torch.utils.checkpoint import checkpoint

from cognitive_vln.map_policy.rollout import initialize
from keypoint_plan import decision_geometry, legal_slots
from keypoint_ranking import DRAWS
from keypoint_rollout import execute

INTERVAL = 8
WEIGHT = 2.
MASS_TEMP = .35
EXPLORATION_TEMP = .7


def success_loss(logp, active, hits, *, credit=None, draws=DRAWS):
    """One on-policy update with binary group advantages and BNPO reduction.

    Keep the same all-decision denominator as the supervised comparison.
    Restricting credit to the stop must not also amplify it by route length.
    Uniform groups have zero advantage and count towards the denominator.
    """
    if (hits.ndim != 2 or draws < 2 or hits.size(1) != draws or hits.dtype != torch.bool
            or logp.ndim != 2 or logp.shape != active.shape or active.dtype != torch.bool
            or logp.size(0) != hits.numel()):
        raise ValueError("Expected a binary outcome for each sampled full route")
    if credit is None:
        credit = active
    if credit.shape != active.shape or credit.dtype != torch.bool:
        raise ValueError("Expected a credit mask for every reveal")
    # Signed rewards. Doubling epsilon as well keeps the standardized
    # advantages identical to the previous binary convention.
    y = 2 * hits.float() - 1
    advantage = (y - y.mean(1, keepdim=True)) / (y.std(1, keepdim=True) + 2.e-4)
    ratio = (logp - logp.detach()).exp()
    loss = -(ratio * advantage.flatten()[:, None]).masked_fill(~(active & credit), 0).sum()
    return loss / active.sum().clamp_min(1), advantage


def point_logits(scores, terminal, nearby, temperature=MASS_TEMP):
    """Sample stops by covered probability, ordinary turns by node logits."""
    with torch.autocast(scores.device.type, enabled=False):
        mass = scores.float().softmax(-1) @ nearby.T
        covered = (mass.clamp_min(1e-30).log() / temperature).masked_fill(
            ~scores.isfinite(), -torch.inf)
        return torch.where(terminal[:, None], covered, scores.float())


def sample(net, state, geometry, generator, *, shared_noise=False, branch_endpoints=False,
           reveals=None):
    """Sample in confidence order. In RL share all draws until the stop slot.

    The stop can be revealed before intermediate turns. After branching, finish
    each plan conditioned on its own stop. The credit mask records the actual
    reveal of the endpoint, independent of its position in the sampling loop.
    """
    if branch_endpoints and shared_noise:
        raise ValueError("Deployment stratification cannot be used for RL")
    if reveals is not None and (not branch_endpoints or reveals):
        raise ValueError("Corrections require fresh online draws")
    if net.training:
        raise ValueError("Sampling requires dropout off")
    logits = net.count_logits(state).float()
    device = logits.device
    mobile = (state.reachable & (state.depth > 0) &
              (state.depth <= state.remaining[:, None])).any(1)
    options = torch.arange(logits.size(1), device=device)
    logits = logits.masked_fill(~mobile[:, None] & (options > 0), -torch.inf)

    def draw(scores, initial=False, stop=None):
        probs = scores.detach().softmax(1)
        if branch_endpoints and not initial:
            # Couple the random quantile of every nonterminal decision, even
            # after branching. Duplicate stops then get the same completion.
            u = torch.rand((len(probs), 1), device=device, generator=generator)
            u = torch.where(stop[:, None], u, u[::DRAWS].repeat_interleave(DRAWS, 0))
        elif not shared_noise:
            return torch.multinomial(probs, DRAWS if initial else 1, True, generator=generator)
        else:
            # Fixed deployment quantiles independent of batch composition.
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
    if branch_endpoints:
        draws = draws[:, :1].expand_as(draws)
    count = draws.flatten()
    logps = [logits.log_softmax(1).gather(1, draws).flatten()]
    live = [torch.ones_like(count, dtype=torch.bool)]
    terminal = [torch.zeros_like(count, dtype=torch.bool)]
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
            temp = EXPLORATION_TEMP if branch_endpoints else MASS_TEMP
            return point_logits(chosen, top == count-1, nearby, temp), top, active

        for _ in range(width):
            # Bound activation memory for unusually long sampled plans.
            if width <= 12 or not torch.is_grad_enabled():
                predicted, top, active = reveal(tokens)
            else:
                predicted, top, active = checkpoint(
                    reveal, tokens, use_reentrant=False, preserve_rng_state=False)
            stop = active & (top == count-1)
            terminal.append(stop)
            if reveals is not None:
                # Choose draw zero before observing any of the outcomes.
                reveals.append((top[::DRAWS], predicted[::DRAWS]))
            node = draw(predicted, stop=stop)
            chosen = predicted.log_softmax(1).gather(1, node).flatten()
            logps.append(chosen.masked_fill(~active, 0.))
            live.append(active)
            tokens = torch.where((top[:, None] == slots) & active[:, None], node, tokens)
    plans = []
    for row, length in zip(tokens.tolist(), count.tolist(), strict=True):
        # An impossible prefix is a failed rollout, never a free early STOP.
        plan = row[:length]
        plans.append(None if -1 in plan else tuple(int(state.index.rows[j]) for j in plan))
    return plans, torch.stack(logps, 1), torch.stack(live, 1), torch.stack(terminal, 1)


def score(index, start, plan, budget, stops):
    """Check the actual stopped node with the deployment executor."""
    if plan is None:
        return False, "INCOMPLETE"
    state, run = initialize(index.graph, start)
    for target, _ in groupby(plan):
        execute(index.graph, index, state, run, target, budget)
        if run["status"] is not None:
            break
    else:
        execute(index.graph, index, state, run, None, budget)
    hit = run["status"] == "STOP" and state.node in stops
    return hit, run["status"]


def rewards(index, starts, plans, demos, stops, budget):
    if len(plans) != len(starts) * DRAWS:
        raise ValueError("Missing sampled itinerary")
    result = []
    for i, (start, demo) in enumerate(zip(starts, demos, strict=True)):
        if start.eid != demo.eid or start.node != demo.route[0] or demo.route[-1] not in stops[demo.eid]:
            raise ValueError("Mismatched training reference")
        for plan in plans[i*DRAWS:(i+1)*DRAWS]:
            result.append(score(index, start, plan, budget, stops[demo.eid]))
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
                plans, logp, active, terminal = sample(net, state, self.geometry[base.scene], generator,
                                                  branch_endpoints=True)
            outcomes = rewards(base.index, starts, plans, demos, stops, net.budget)
            values = [[bool(hit) for hit, _ in outcomes[j:j+DRAWS]]
                      for j in range(0, len(plans), DRAWS)]
            loss, advantage = success_loss(logp, active, logp.new_tensor(values, dtype=torch.bool),
                                           credit=terminal)
            (WEIGHT * loss).backward()
        finally:
            net.train()
            maps.train()
        hits = [int(hit) for hit, _ in outcomes]
        stats = dict(rl_batches=1, rl_groups=len(starts), rl_rollouts=len(plans),
                     rl_successes=sum(hits), rl_endpoint_actions=int(terminal.sum()),
                     rl_mixed=sum(0 < sum(hits[i:i+DRAWS]) < DRAWS for i in range(0, len(hits), DRAWS)),
                     rl_signal=sum(max(group) > min(group) for group in values),
                     rl_incomplete=plans.count(None), rl_limited=sum(s == "MOVE_LIMIT" for _, s in outcomes))
        evidence = {}
        if check:
            evidence = dict(seed=seed, plans=plans, outcomes=outcomes, rewards=values,
                            advantages=advantage.tolist(), terminal=terminal.tolist(), logp=logp.detach().tolist())
        return stats, evidence

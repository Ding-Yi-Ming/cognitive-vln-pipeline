"""Training-only localization of the ordered route in the actor's own map.

The fused logits already guide waypoint ranking and STOP. Demonstrations
identify the four intended positions. On a sampled detour only the intended
destination is invariant. Targets never enter the forward pass.
"""

import torch
from torch.nn import functional as F

# Match C8's waypoint weight and one-metre bandwidth. This is a supplemental
# objective for each source, independent of the number of decisions.
ROUTE_WEIGHT = 0.2


def route_targets(segment, width, device):
    labels = segment.samples[0]["label"]["route"]
    if len(labels) != width or any(
        r["label"]["route"] != labels for r in segment.samples
    ):
        raise ValueError("Inconsistent ordered demonstration")
    return torch.tensor(labels, device=device, dtype=torch.long)


def localization(logits, travel, target, radius):
    """C8's directed graph heat distribution, restricted to reachable centers.

    Emit zero loss for an unrepresentable stage. The mask is separate so
    dropping a stage does not lower the weight of the other stages.
    """
    if (
        logits.ndim != 3
        or target.shape != logits.shape[:2]
        or travel.ndim != 2
        or logits.size(-1) != travel.size(1)
        or target.dtype != torch.long
        or radius <= 0
        or not ((target >= 0) & (target < travel.size(0))).all()
    ):
        raise ValueError("Invalid route target dimensions or indices")
    scores = logits.float()
    legal = scores.isfinite()
    distance = travel[target].float()
    if (
        not legal.any(-1).all()
        or not (legal | scores.isneginf()).all()
        or not (distance >= 0).all()
    ):
        raise ValueError("Invalid center scores or distances")
    distance = distance.masked_fill(~legal, torch.inf)
    covered = distance.amin(-1) < radius
    # Avoid all -inf softmax rows even if a directed component has no support.
    kernel = (-0.5 * distance.square()).masked_fill(~covered[..., None], 0)
    heat = kernel.softmax(-1).masked_fill(~covered[..., None], 0)
    logp = scores.log_softmax(-1).masked_fill(~legal, 0)
    loss = F.kl_div(logp, heat, reduction="none").sum(-1)
    return loss, covered


def demo_localization(logits, travel, segments, episode, radius):
    """Average over supported stages, then over time within each instruction."""
    targets = torch.stack(
        [route_targets(s, logits.size(1), logits.device) for s in segments]
    )
    loss, active = localization(logits, travel, targets[episode], radius)
    count = torch.bincount(episode, minlength=len(segments))
    if (count == 0).any():
        raise ValueError("Missing demonstration")
    per_step = loss.sum(-1) / active.sum(-1).clamp_min(1)
    per_task = loss.new_zeros(len(segments)).index_add(0, episode, per_step) / count
    first = count.cumsum(0) - count
    return per_task, (~active[first]).sum(-1)


def prefix_weights(stop, present):
    """Give each path equal weight, then weight decisions by chance of arrival.

    Sampling continues past likely stops. A STOP cannot reduce the localization
    cost by receiving gradients through these weights.
    """
    if (
        stop.shape != present.shape
        or not present[:, 0].all()
        or (present[:, 1:] & ~present[:, :-1]).any()
    ):
        raise ValueError("Invalid path prefix mask")
    survival = (1 - stop.detach()).cumprod(1)
    reach = torch.cat([torch.ones_like(stop[:, :1]), survival[:, :-1]], 1)
    reach = reach.masked_fill(~present, 0)
    return (reach / reach.sum(1, keepdim=True))[present] / len(stop)


def online_localization(goal_logits, weights, travel, demo, trials, radius):
    """Align a sampled history with its own goal, never with its final visit."""
    if (
        not trials
        or any(t.trace.eid != demo.eid or t.trace.scene != demo.scene for t in trials)
        or weights.requires_grad
        or len(weights) != sum(len(t.slots) for t in trials)
        or weights.shape != goal_logits.shape[:1]
    ):
        raise ValueError("Online goal and sampled histories disagree")
    goal = route_targets(demo, 4, goal_logits.device)[-1]
    loss, active = localization(
        goal_logits[:, None, :], travel, goal.expand(len(weights), 1), radius
    )
    return (loss[:, 0] * weights).sum(), ~active[0, 0]

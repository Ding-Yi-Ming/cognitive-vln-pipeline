"""A single on-policy GRPO step at the last decision of a generated route."""

import torch

from keypoint_grpo import MASS_TEMP, point_logits, success_loss
from keypoint_plan import decision_geometry, destination_choice, destination_loss

DRAWS = 16
WEIGHT = 0.5
RESCUE = 0.05


def terminal_loss(scores, nearby, sites, generator, *, audit):
    """Compare legal final legs from one prefix. Read train labels only after sampling."""
    terminal = torch.ones(len(scores), device=scores.device, dtype=torch.bool)
    logits = point_logits(scores, terminal, nearby)
    logp = logits.log_softmax(1)
    with torch.no_grad():
        picks = torch.multinomial(logits.softmax(1), DRAWS, replacement=True, generator=generator)
        hits = (picks[:, :, None] == sites[:, None]).any(-1)
        mixed = hits.any(1) & ~hits.all(1)
        # A group of misses has no relative preference. Only use a positive
        # supervised target if at least one verified stop remains executable.
        legal = scores.isfinite()
        valid = (sites >= 0) & legal.gather(1, sites.clamp_min(0))
        reachable = valid.any(1)
        recover = ~hits.any(1) & reachable
        greedy = destination_choice(scores, nearby)
        correct = (greedy[:, None] == sites).any(1)
        # Avoid logsumexp(-inf, ...) and its NaN derivative in unreachable rows.
        safe = torch.where(reachable[:, None], sites.masked_fill(~valid, -1), greedy[:, None])

    chosen = logp.gather(1, picks).flatten()[:, None]
    pg, advantage = success_loss(chosen, torch.ones_like(chosen, dtype=torch.bool), hits,
                                 draws=DRAWS)
    rescue = destination_loss(scores, safe).masked_fill(~recover, 0.).mean()
    loss = WEIGHT * pg + RESCUE * rescue
    counters = dict(groups=terminal, mixed=mixed, all_hit=hits.all(1), recover=recover,
                    unreachable=~reachable, greedy_ok=correct, can_reverse=mixed & ~correct,
                    hit_rate=hits.float().mean(1))
    proof = {}
    if audit:
        deriv, = torch.autograd.grad(pg, chosen, retain_graph=True)
        torch.testing.assert_close(deriv.view_as(hits), -advantage / hits.numel())
        if (not legal.gather(1, picks).all() or not torch.isfinite(loss)
                or not (advantage[~mixed] == 0).all()
                or not ((advantage[mixed] > 0) == hits[mixed]).all()):
            raise ValueError("Invalid sampled leg, reward or advantage")
        grad, = torch.autograd.grad(loss, scores, retain_graph=True)
        if not grad.isfinite().all() or grad[~legal].count_nonzero():
            raise ValueError("Invalid terminal policy gradient")
        proof = dict(picks=picks.tolist(), greedy=greedy.tolist(), hits=hits.tolist(),
                     recover=recover.tolist(), grad=grad.norm(dim=1).tolist())
    return loss, {k: v.detach().sum() for k, v in counters.items()}, proof


class TerminalGRPO:
    """Keep map geometry only. Every update regenerates the learner's own history."""

    def __init__(self, device, seed):
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.nearby = {}
        self.total = {}

    def backward(self, model, memory, starts, sites, weight, encode, *, audit):
        device = sites.device
        if memory.index not in self.nearby:
            self.nearby[memory.index] = decision_geometry(memory.index, device, model.radius)[1]
        model.eval()
        try:
            encoded = encode(model, memory)
            with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.bfloat16):
                state = model(encoded, starts)
                prefix, count = model.plan(state, intermediates_only=True)
            # New autocast scope so casts cached by the no-grad rollout cannot
            # detach the trainable weights used for the final decision.
            with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.bfloat16):
                owner = torch.arange(len(starts), device=device)
                d = model.decision(state, owner, prefix, count)
                scores = d.goal.masked_fill(d.depth > d.left[:, None], -torch.inf)
            loss, counts, proof = terminal_loss(scores, self.nearby[memory.index], sites,
                                                 self.rng, audit=audit)
            if audit:
                proof.update(prefix=prefix.tolist(), here=d.here.tolist(), left=d.left.tolist())
                if (d.left < 0).any() or not d.goal.requires_grad:
                    raise ValueError("Invalid terminal state")
            (weight * loss).backward()
            for k, value in counts.items():
                self.total[k] = self.total.get(k, 0) + value
            return proof
        finally:
            model.train()
            model.lower.eval()

    def stats(self):
        values = {k: v.item() for k, v in self.total.items()}
        values["hit_rate"] /= values["groups"]
        return dict(**values, draws=DRAWS, temperature=MASS_TEMP, weight=WEIGHT,
                    recovery_weight=RESCUE)

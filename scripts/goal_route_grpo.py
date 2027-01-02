"""Credit each goal prediction in its own state, before and after the real prefix.

For a fixed pose we have all the legal nodes and can verify every stop against
the training goal. Integrate the finite binary GRPO estimator exactly at that
pose. Only the executed greedy prefix supplies the later pose. No enumeration
of routes, expert input during planning, or change to the deployed policy.
"""

from math import comb, sqrt

import numpy as np
import torch

from goal_route_room import room_preference
from keypoint_grpo import MASS_TEMP, point_logits
from keypoint_plan import destination_loss
from keypoint_world import prepare_scene

DRAWS = 4
WEIGHT = 0.5
RESCUE = 0.05


def exact_credit(p, q, draws):
    """Magnitude multiplying d(p) for the old on-policy single-step estimator.

    With k hits, averaging the advantage times the score gives a coefficient
    on d(log p - log q). Multiply by the binomial probability of k and cancel
    p*q analytically. Use the sample standard deviation and signed rewards of
    keypoint_grpo.success_loss. No singularity even at probabilities 0 and 1.
    """
    if draws < 2:
        raise ValueError("GRPO needs at least two choices per group")
    with torch.no_grad():
        gain = 0.
        for k in range(1, draws):
            deviation = 2 * sqrt(k * (draws-k) / (draws * (draws-1)))
            factor = 2 * k * (draws-k) / (draws**2 * (deviation + 2e-4))
            gain = gain + (comb(draws, k) * factor * p.pow(k-1) * q.pow(draws-k-1))
        return gain


def shared_departure(logits, policy, good, correct, peers, *, audit):
    """Cross-score verified proposals from alternative descriptions of this walk.

    Adapted from CPC-GRPO's cross-prompt scoring (ACL Findings 2026,
    https://aclanthology.org/2026.findings-acl.1486/). Here the walk verifies
    success, so shared mistakes never earn a reward. For a missed departure,
    draw a positive from a successful peer and a negative from the miss.
    Score BOTH under the missed wording. The signed advantage is that of a
    size-two group. Integrate the independent draws exactly with the old
    probabilities held fixed. This is a cross-prompt surrogate, not an
    additional on-policy draw. Later states differ and must never be pooled.
    """
    n = len(logits)
    group_ids = [-1] * n
    for i, group in enumerate(peers):
        for j in group:
            if not 0 <= j < n or group_ids[j] != -1:
                raise ValueError("Overlapping or invalid route groups")
            group_ids[j] = i
    ids = torch.tensor(group_ids, device=logits.device)
    with torch.no_grad():
        same = (ids[:, None] == ids[None]) & (ids[:, None] >= 0)
        transfer = same & ~correct[:, None] & correct[None]
        donors = transfer.sum(1)
        # Only stop sites supported by the other wording and physically valid
        # under the receiving wording can be positives.
        weights = transfer.float() / donors.clamp_min(1)[:, None]
        pos = (weights @ policy.masked_fill(~good, 0.)).masked_fill(~good, 0.)
        neg = policy.masked_fill(good, 0.)
        p, q = pos.sum(1), neg.sum(1)
        signed = pos * q[:, None] - neg * p[:, None]
    # d(log pi_i(a+) - log pi_i(a-)) equals the difference of logit
    # derivatives. No ratio between prompts, and no log(0) for masked nodes.
    finite = logits.isfinite()
    value = (signed * logits.masked_fill(~finite, 0.)).sum(1)
    loss = -.5 * value / (sqrt(2.) + 2.e-4)
    stats = dict(peer_rows=same.sum(1) > 1, peer_receivers=donors > 0,
                 peer_pairs=donors, peer_mixed=p * q)
    proof = {}
    if audit:
        receiver, donor = transfer.nonzero(as_tuple=True)
        if (not torch.equal(good[receiver], good[donor])
                or not torch.equal(finite[receiver], finite[donor])
                or not torch.isfinite(loss).all() or signed[~finite].count_nonzero()
                or (signed[good] < 0).any() or (signed[~good] > 0).any()):
            raise ValueError("Invalid cross-instruction advantage")
        torch.testing.assert_close(signed.sum(1), torch.zeros_like(p), rtol=0, atol=2e-6)
        proof = dict(groups=peers, receiver=receiver.tolist(), donor=donor.tolist(),
                     mixed=(p*q).tolist(), positive=pos.argmax(1).tolist(),
                     negative=neg.argmax(1).tolist())
    return loss, stats, proof


def goal_credit(scores, nearby, sites, *, audit, draws=DRAWS, peers=None, rooms=None):
    """One loss per pose. Use raw node mass for auxiliary localization tasks."""
    legal = scores.isfinite()
    if nearby is None:
        logits = scores.float()
        preferred = logits.argmax(1)
    else:
        terminal = torch.ones(len(scores), device=scores.device, dtype=torch.bool)
        logits = point_logits(scores, terminal, nearby)
        winners = logits == logits.amax(1, keepdim=True)
        preferred = scores.masked_fill(~winners, -torch.inf).argmax(1)
    policy = logits.softmax(1)
    # The state and policy above are label-free. Padded sites must never
    # overwrite column zero, even when column zero is the sole legal goal.
    valid = (sites >= 0) & legal.gather(1, sites.clamp_min(0))
    good = torch.zeros_like(scores, dtype=torch.int32)
    good.scatter_add_(1, sites.clamp_min(0), valid.int())
    good = good.bool()
    reachable = good.any(1)
    p = policy.masked_fill(~good, 0.).sum(1)
    q = policy.masked_fill(good, 0.).sum(1)
    gain = exact_credit(p, q, draws)
    # Differentiate through the smaller tail to reduce cancellation at p~1.
    # As in a single on-policy GRPO update, sampling weights are held fixed.
    pg = gain * torch.where(p <= q, -p, q)
    safe = torch.where(reachable[:, None], sites.masked_fill(~valid, -1), preferred[:, None])
    all_wrong = q.detach().pow(draws)
    rescue = destination_loss(scores, safe).masked_fill(~reachable, 0.)
    loss = WEIGHT * pg + RESCUE * all_wrong * rescue
    greedy_ok = good.gather(1, preferred[:, None]).flatten()
    mixed = (1. - all_wrong - p.detach().pow(draws)).clamp(0., 1.)
    info = dict(greedy=preferred, correct=greedy_ok, reachable=reachable,
                p=p.detach(), mixed=mixed, recovery=all_wrong * reachable,
                gain=gain, alternatives=legal.sum(1), valid=good.sum(1))
    if peers is not None:
        if nearby is None:
            raise ValueError("Only departure poses can exchange proposals")
        shared, counts, proof = shared_departure(logits, policy, good, greedy_ok, peers, audit=audit)
        info["exchange"] = counts, proof
        loss = loss + WEIGHT * shared
    if rooms is not None:
        if nearby is None:
            raise ValueError("Room comparisons require real departure stops")
        extra, counts, proof = room_preference(logits, good, rooms, audit=audit)
        info["rooms"] = counts, proof
        loss = loss + WEIGHT * extra
    if audit:
        if not legal.any(1).all() or not torch.isfinite(loss).all():
            raise ValueError("Non-finite policy credit")
        torch.testing.assert_close(p + q, torch.ones_like(p))
        grad, = torch.autograd.grad(loss.sum(), scores, retain_graph=True)
        if not grad.isfinite().all() or grad[~legal].count_nonzero() or grad[~reachable].count_nonzero():
            raise ValueError("Non-finite or illegal endpoint gradient")
        info.update(grad=grad.norm(dim=1), best=logits.topk(min(5, logits.size(1)), dim=1).indices)
    return loss, info


def decision_credit(model, state, nearby, sites, *, audit, draws, peers=None, rooms=None):
    """Balance departure and actual final dispatch, counting a direct action once."""
    if model.training:
        raise ValueError("Disable dropout before collecting the on-policy prefix")
    device = state.here.device
    direct = nearby is None
    with torch.no_grad(), torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.bfloat16):
        if direct:
            prefix = state.here.new_empty((len(sites), 0))
            count = torch.zeros_like(state.here)
        else:
            prefix, count = model.plan(state, intermediates_only=True)
    moved = count > 0
    owner = moved.nonzero(as_tuple=True)[0]
    loss, initial = goal_credit(state.destination, nearby, sites, audit=audit, draws=draws,
                                peers=peers, rooms=rooms)
    shared_counts, shared_proof = initial.pop("exchange", ({}, {}))
    room_counts, room_proof = initial.pop("rooms", ({}, {}))
    final = {k: x.clone() for k, x in initial.items()}
    here = state.here.clone()
    if len(owner):
        # Keep gradient through the current map/language features and the
        # re-estimator. The discrete executed history is held fixed.
        with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.bfloat16):
            d = model.decision(state, owner, prefix[owner], count[owner])
        last, revised = goal_credit(d.goal, nearby, sites[owner], audit=audit, draws=draws)
        for key, value in revised.items():
            final[key][owner] = value
        here[owner] = d.here
        both = torch.where(revised["reachable"], .5 * (loss[owner] + last), loss[owner])
        loss = loss.index_copy(0, owner, both)
    counters = dict(groups=torch.ones_like(moved), multi=moved, poses=1 + moved.long(),
                    location_only=torch.full_like(moved, direct),
                    unreachable=~initial["reachable"], lost_access=~final["reachable"],
                    first_ok=initial["correct"], final_ok=final["correct"],
                    lost=initial["correct"] & ~final["correct"],
                    gained=~initial["correct"] & final["correct"],
                    changed=initial["greedy"] != final["greedy"])
    for name, info in (("initial", initial), ("final", final)):
        for key in ("p", "mixed", "recovery", "alternatives"):
            counters[name + "_" + key] = info[key]
    counters.update(shared_counts)
    counters.update(room_counts)
    proof = {}
    if audit:
        if not torch.equal(here[owner], prefix[owner, count[owner]-1]):
            raise ValueError("Policy credit outside the executed final position")
        proof = dict(here=state.here.tolist(), last_here=here.tolist(),
                     sites=sites.tolist(), endpoint_only=direct,
                     prefixes=[[v for v in line if v >= 0] for line in prefix.tolist()],
                     initial={k: x.tolist() for k, x in initial.items()},
                     final={k: x.tolist() for k, x in final.items()})
        if shared_proof:
            proof["exchange"] = shared_proof
        if room_proof:
            proof["rooms"] = room_proof
    return loss.mean(), {k: v.detach().sum() for k, v in counters.items()}, proof


class DepartureGRPO:
    """One exact binary group calculation per decision with known stop rewards."""

    def __init__(self, draws=DRAWS):
        self.draws = draws
        self.coverage = {}
        self.total = {}
        self.by_source = {}

    def _nearby(self, memory, device, radius):
        index = memory.index
        key = (index, radius)
        if key not in self.coverage:
            needs_paths = not hasattr(index, "_route_observations")
            tables = index.distances(events=needs_paths)
            if needs_paths:
                index._route_observations = prepare_scene(memory, tables=tables)
            self.coverage[key] = np.packbits(tables[0] < radius, axis=1)
        mask = np.unpackbits(self.coverage[key], axis=1, count=len(index.rows))
        return torch.from_numpy(mask).to(device=device, dtype=torch.float32)

    def backward(self, model, memory, starts, sites, weight, encode, *, audit, endpoint_only=False,
                 source=None, peers=None, rooms=None, nearby=None):
        device = sites.device
        if not endpoint_only and nearby is None:
            nearby = self._nearby(memory, device, model.radius)
        training = model.training
        model.eval()
        try:
            encoded = encode(model, memory)
            with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.bfloat16):
                state = model(encoded, starts)
            loss, counts, proof = decision_credit(model, state, nearby, sites,
                                                   audit=audit, draws=self.draws, peers=peers, rooms=rooms)
            if audit:
                idx = memory.index
                proof["graph_rows"] = [int(x) for x in idx.rows]
                for start, prefix, end in zip(proof["here"], proof["prefixes"],
                                              proof["final"]["greedy"], strict=True):
                    path = [start, *prefix, end]
                    for a, b in zip(path, path[1:]):
                        if a != b:
                            leg = idx.path(idx.rows[a], idx.rows[b])
                            if not leg or leg[-1] != idx.rows[b]:
                                raise ValueError("Unexecutable audited decision")
            (weight * loss).backward()
            accumulators = [self.total]
            if source is not None:
                accumulators.append(self.by_source.setdefault(source, {}))
            for totals in accumulators:
                for k, value in counts.items():
                    totals[k] = totals.get(k, 0) + value
            return proof
        finally:
            model.train(training)
            if hasattr(model, "lower"):
                model.lower.eval()

    def stats(self, source=None):
        totals = self.total if source is None else self.by_source[source]
        values = {k: v.item() for k, v in totals.items()}
        for name in ("initial", "final"):
            for key in ("p", "mixed", "recovery", "alternatives"):
                if values:
                    values[name + "_" + key] /= values["groups"]
        direct = values and values["groups"] == values["location_only"]
        return dict(**values, expected_draws=self.draws, temperature=1. if direct else MASS_TEMP,
                    weight=WEIGHT, recovery_weight=RESCUE)

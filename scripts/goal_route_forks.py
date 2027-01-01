"""Contrast real intermediate choices on the same approach to a junction."""

from collections import Counter, defaultdict
from itertools import combinations
import random

import torch
from torch.nn import functional as F

from goal_route_dagger import contrast_loss
from keypoint_decisions import shared_end


def _through(index, row, step, shared):
    """Only accepted points which actually cross the divergence on this leg."""
    at = row["offsets"][step]
    route = row["route"]
    cols = []
    for col in row["choices"][step]:
        end = int(index.rows[col])
        if end == route[at]:
            continue
        path = index.path(route[at], end)
        if len(path) > shared and list(path) == route[at + 1:at + 1 + len(path)]:
            cols.append(col)
    if row["labels"][step] not in cols:
        raise ValueError("Contrasted leg does not reproduce the verified demonstration")
    return sorted(set(cols))


def attach_forks(maps, samples, seed):
    """At most one contrast per instruction, with no new forward passes.

    At departure require identical initial orientation. Later, require the
    same preceding keypoint and the same current one. Directed execution
    therefore gives both demonstrations the same incoming physical leg.
    """
    groups = defaultdict(list)
    for eid, (scene, row) in samples.items():
        row.pop("fork", None)
        offsets, route = row["offsets"], row["route"]
        for k in range(len(row["labels"]) - 1):  # terminal belongs to the goal head
            origin = route[offsets[k]]
            approach = route[offsets[k-1]] if k else tuple(row["rotation"])
            groups[scene, origin, approach].append((eid, k))

    options = defaultdict(list)
    for (scene, _, _), group in groups.items():
        index = maps[scene].index
        for (a, i), (b, j) in combinations(group, 2):
            x, y = samples[a][1], samples[b][1]
            if (x["text"].strip().casefold() == y["text"].strip().casefold()
                    or not set(x["stops"]).isdisjoint(y["stops"])):
                continue
            u, v = x["offsets"][i], y["offsets"][j]
            left, right = x["route"][u:], y["route"][v:]
            shared = shared_end(left, right)
            # Both policy actions must cross the fork. A later dispatch
            # cannot be used to label an earlier choice on a shared road.
            if (u + shared >= x["offsets"][i+1] or v + shared >= y["offsets"][j+1]
                    or not set(left[shared+1:]).isdisjoint(right[shared+1:])):
                continue
            cx = _through(index, x, i, shared)
            cy = _through(index, y, j, shared)
            for eid, step, row, at, good, peer, other in (
                    (a, i, x, u, cx, b, cy), (b, j, y, v, cy, a, cx)):
                forbidden = set(row["route"]) | set(row["stops"])
                accepted = {col for choices in row["choices"] for col in choices}
                bad = [c for c in other if c not in accepted and int(index.rows[c]) not in forbidden]
                if bad:
                    options[eid].append(dict(peer=peer, step=step, dispatch=at, split=at+shared,
                                             positive=good, negative=bad))
    rng = random.Random(seed)
    counts = defaultdict(Counter)
    for eid, candidates in options.items():
        row = samples[eid][1]
        fork = row["fork"] = rng.choice(candidates)
        stats = counts[row["source"]]
        stats["arrival" if fork["step"] else "departure"] += 1
        stats["inside_leg"] += int(fork["dispatch"] < fork["split"])
    return {source: dict(stats) for source, stats in counts.items()}


def fork_loss(scores, forks, batch):
    """Use the departure draft for k=0 and the confirmed prefix for k>0."""
    def columns(name):
        width = max(len(f[name]) for _, f in forks)
        return torch.tensor([f[name] + [-1] * (width - len(f[name])) for _, f in forks],
                            device=scores.device)

    slots = torch.tensor([(2 * i + int(f["step"] > 0), f["step"]) for i, f in forks],
                         device=scores.device)
    selected = scores[slots[:, 0], slots[:, 1]]
    return contrast_loss(selected, columns("positive"), columns("negative")).sum() / batch


def stop_ranking(scores, sites, nearby, *, audit=False):
    """Compare the strongest accepted stop with the strongest competing stop.

    Select both on the same unconditioned map distribution used at rollout.
    Only the selection uses detached values. Backpropagate through the actual
    mass of both neighbourhoods, including any destinations shared by both.
    """
    with torch.autocast(scores.device.type, enabled=False):
        logits = scores.float()
        n = logits.size(1)
        with torch.no_grad():
            legal = logits.isfinite()
            ok = legal.new_zeros((len(scores), n + 1))
            ok.scatter_(1, sites.masked_fill(sites < 0, n), True)
            ok = ok[:, :n]
            positive, negative = legal & ok, legal & ~ok
            active = positive.any(1) & negative.any(1)
            mass = logits.softmax(1) @ nearby.T

            def strongest(mask):
                # Use the policy's single-node tie break within each set.
                peak = mass.masked_fill(~mask, -torch.inf).amax(1, keepdim=True)
                select = mask & (mass == peak)
                select = torch.where(active[:, None], select, legal)
                return logits.masked_fill(~select, -torch.inf).argmax(1)

            good, bad = strongest(positive), strongest(negative)

        def log_mass(points):
            return logits.masked_fill(~nearby[points].bool(), -torch.inf).logsumexp(1)

        loss = F.softplus(log_mass(bad) - log_mass(good)).masked_fill(~active, 0.).mean()
        proof = {}
        if audit:
            if not positive.any(1).all() or not torch.isfinite(loss):
                raise ValueError("No reachable expert stop in training comparison")
            proof = dict(accepted=good.tolist(), rival=bad.masked_fill(~active, -1).tolist(),
                         active=int(active.sum()), loss=float(loss.detach()))
    return loss, proof

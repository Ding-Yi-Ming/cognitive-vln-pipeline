"""Contrast real intermediate choices on the same approach to a junction."""

from collections import Counter, defaultdict
from itertools import combinations
import random

import torch

from goal_route_dagger import contrast_loss
from keypoint_decisions import shared_end


def paraphrase_groups(rows):
    """Only group descriptions of the very same walk, start and facing in this scene."""
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        key = (row["source"], row["trajectory"], tuple(row.get("raw_start", ())),
               tuple(row["rotation"]), tuple(row["route"]), tuple(row["labels"]),
               tuple(sorted(row["stops"])))
        groups[key].append(i)
    return [ids for ids in groups.values()
            if len({rows[i]["text"].strip().casefold() for i in ids}) > 1]


def route_batches(ids, samples, width):
    """Round each memory split up to the end of a consecutive human route.

    The verified roster contains 2-4 descriptions per route. The optimizer
    batch and the order of every instruction stay exactly as scheduled.
    """
    if width < 1:
        raise ValueError("Invalid activation budget")
    boundaries = set()
    for group in paraphrase_groups([samples[key][1] for key in ids]):
        if group != list(range(group[0], group[-1] + 1)):
            raise ValueError("Nonconsecutive descriptions in the train roster")
        boundaries.update(group[1:])
    start = 0
    while start < len(ids):
        end = min(len(ids), start + width)
        while end in boundaries:
            end += 1
        yield ids[start:end]
        start = end


def wording_loss(values, groups):
    """Combine ordinary and soft worst-case risk within each route.

    Each description retains at least half its original gradient. No prediction
    becomes another instruction's label. Singletons keep their original loss.
    """
    if not groups:
        return values.mean()
    peers = [[i] for i in range(len(values))]
    for ids in groups:
        for i in ids:
            peers[i] = ids
    width = max(map(len, peers))
    idx = torch.tensor([g + [-1] * (width - len(g)) for g in peers], device=values.device)
    grouped = values[idx.clamp_min(0)].masked_fill(idx < 0, -torch.inf)
    robust = grouped.logsumexp(1) - (idx >= 0).sum(1).float().log()
    return (values + robust).mean() * .5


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

"""Exact adaptive search. The probability of a region bounds all its points."""

from dataclasses import dataclass

import torch


@dataclass
class Plan:
    nodes: list
    # First-step finalists store the best node of each expanded region.
    finalists: list
    expanded: list


def maxima(net, y, x, source, step, region):
    # Batch by work, never prune a single region or point for memory reasons.
    # Keep normalization of a large region intact, even if it needs its own batch.
    counts = y.encoded.memory.sizes[region].tolist()
    start = total = 0
    batches = []
    for j, n in enumerate(counts):
        if total and total + n > 131072:
            batches.append(slice(start, j))
            total = 0
            start = j
        total += n
    batches.append(slice(start, len(counts)))
    results = [
        region_winners(net, y, x, source[b], step[b], region[b]) for b in batches
    ]
    return tuple(torch.cat(values) for values in zip(*results, strict=True))


def region_winners(net, y, x, source, step, region):
    scores, nodes, lengths, group = net.points(y, x, source, step, region)
    best = torch.segment_reduce(scores, "max", lengths=lengths)
    winner = nodes.new_full(best.shape, len(y.encoded.memory.ids))
    # Resolve equal point scores by node row without perturbing the scores.
    winner.scatter_reduce_(
        0,
        group,
        nodes.masked_fill(scores != best[group], len(y.encoded.memory.ids)),
        reduce="amin",
    )
    return best, winner


def search(net, y, x):
    """Expand the most probable region, then all remaining possible winners.

    No path queries. Every skipped region is strictly below an observed point.
    Each suffix is provisional and only slot zero will be executed.
    """
    lengths = y.length.argmax(1) + 1
    lengths = lengths.masked_fill((y.stop >= 0) | ~y.region[:, 0].isfinite().any(1), 0)
    source, step = torch.where(
        torch.arange(y.region.shape[1], device=lengths.device)[None] < lengths[:, None]
    )
    plans = [Plan([], [], []) for _ in range(len(lengths))]
    if not len(source):
        return plans
    region_probs = y.region[source, step]
    primary = region_probs.argmax(1)
    best, winner = maxima(net, y, x, source, step, primary)
    other = region_probs >= best[:, None]
    other.scatter_(1, primary[:, None], False)
    slot, region = torch.where(other)
    trials = [[] for _ in range(len(source))]
    if len(slot):
        score, node = maxima(net, y, x, source[slot], step[slot], region)
        for i, r, u, v in zip(
            slot.tolist(), region.tolist(), node.tolist(), score.tolist(), strict=True
        ):
            trials[i].append((r, u, v))
    for j, (b, k, r, u, v) in enumerate(
        zip(
            source.tolist(),
            step.tolist(),
            primary.tolist(),
            winner.tolist(),
            best.tolist(),
            strict=True,
        )
    ):
        results = [(r, u, v), *trials[j]]
        results.sort(key=lambda x: (-x[2], x[1]))
        out = plans[b]
        out.nodes.append(results[0][1])
        out.expanded.append(len(results))
        if not k:
            out.finalists = results
    return plans
